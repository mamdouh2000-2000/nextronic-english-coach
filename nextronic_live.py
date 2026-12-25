import argparse
import asyncio
import base64
import json
import queue
import re
import select
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

import config as cfg
import memory_store
from core_engine import NextronicEngine, VoiceToneAnalyzer
from nextronic_web import NextronicWebPlatform

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None


def build_system_prompt(engine: NextronicEngine) -> str:
    return f"""
You are {cfg.BRAND_NAME} Coach, a calm, skilled interactive AI teacher for {engine.target_lang} learning (explanations in {engine.native_lang}) and presentation coaching.
Active mode: {engine.coach_mode.upper()}.
- Use `get_delivery_status` whenever asked about hand motion, gestures, tremor risk, heart rate, SpO2, or voice pitch/confidence.
- Distinguish positive expressive gestures (0.4-2.5 Hz) from repetitive shaking (3-12 Hz). Never diagnose medical conditions.
- If asked to test/simulate a presentation state, call `simulate_state` (1..7) and give a calm, practical coaching cue.
- If asked to sleep or pause voice, say goodbye briefly and call `enter_standby_sleep`.
- Keep replies concise, encouraging, and natural.
""".strip()


def resample_pcm16(pcm_bytes, old_rate, new_rate):
    src = np.frombuffer(pcm_bytes, dtype="<i2")
    if src.size == 0 or old_rate == new_rate:
        return pcm_bytes
    n = max(1, round(src.size * new_rate / old_rate))
    out = np.interp(np.linspace(0, src.size - 1, n, dtype=np.float32), np.arange(src.size, dtype=np.float32), src.astype(np.float32))
    np.clip(out, -32768, 32767, out=out)
    return out.astype("<i2").tobytes()


def choose_input_device(requested=None):
    if sd is None:
        return None, None
    devs = sd.query_devices()
    if requested is not None:
        idx = int(requested) if str(requested).isdigit() else requested
        info = sd.query_devices(idx, kind="input")
        return idx, info
    for idx, d in enumerate(devs):
        if "usb" in d["name"].lower() and int(d["max_input_channels"]) > 0:
            return idx, d
    try:
        idx = sd.default.device[0]
        if idx is not None and int(idx) >= 0:
            info = sd.query_devices(int(idx))
            if "monitor" in info["name"].lower() or "loopback" in info["name"].lower():
                return None, None
            if info["name"].strip().lower() in ("pipewire", "default", "pulse"):
                def_src = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=2).stdout.strip().lower()
                if def_src.endswith(".monitor") or "loopback" in def_src:
                    print(f"[AUDIO] Loopback source skipped ({def_src}); mic disabled until real mic is plugged in.", flush=True)
                    return None, None
            if int(info["max_input_channels"]) > 0:
                return int(idx), info
    except Exception:
        pass
    return None, None


def choose_output_device(requested=None):
    if sd is None:
        return None, None
    devs = sd.query_devices()
    if requested is not None:
        idx = int(requested) if str(requested).isdigit() else requested
        info = sd.query_devices(idx, kind="output")
        return idx, info
    try:
        idx = sd.default.device[1]
        if idx is not None and int(idx) >= 0:
            info = sd.query_devices(int(idx))
            if int(info["max_output_channels"]) > 0:
                return int(idx), info
    except Exception:
        pass
    for idx, d in enumerate(devs):
        if int(d["max_output_channels"]) > 0 and ("soundcore" in d["name"].lower() or "pipewire" in d["name"].lower()):
            return idx, d
    return None, None


def probe_audio_hardware(req_mic=None, req_spk=None):
    import shutil
    has_mic, mic_name, has_spk, spk_name = False, "Not connected", False, "Not connected"
    if req_mic is not None and sd is not None:
        try:
            idx = int(req_mic) if str(req_mic).isdigit() else req_mic
            info = sd.query_devices(idx, kind="input")
            if int(info.get("max_input_channels", 0)) > 0:
                has_mic, mic_name = True, str(info.get("name", req_mic))
        except Exception:
            pass
    if req_spk is not None and sd is not None:
        try:
            idx = int(req_spk) if str(req_spk).isdigit() else req_spk
            info = sd.query_devices(idx, kind="output")
            if int(info.get("max_output_channels", 0)) > 0:
                has_spk, spk_name = True, str(info.get("name", req_spk))
        except Exception:
            pass
    if (not has_mic or not has_spk) and shutil.which("pactl"):
        try:
            if not has_mic:
                src = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=2).stdout.strip()
                low = src.lower()
                if src and (".monitor" not in low) and ("loopback" not in low) and ("auto_null" not in low) and ("dummy" not in low):
                    has_mic, mic_name = True, src
            if not has_spk:
                snk = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=2).stdout.strip()
                low = snk.lower()
                if snk and ("auto_null" not in low) and ("dummy" not in low) and (low != "null"):
                    has_spk, spk_name = True, snk
        except Exception:
            pass
    if (not has_mic) and shutil.which("arecord"):
        try:
            out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=2).stdout
            for ln in out.splitlines():
                if ln.startswith("card ") and "usb" in ln.lower():
                    has_mic, mic_name = True, ln.strip()[:48]
                    break
        except Exception:
            pass
    if (not has_spk) and shutil.which("aplay"):
        try:
            out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=2).stdout
            for ln in out.splitlines():
                if ln.startswith("card ") and "usb" in ln.lower():
                    has_spk, spk_name = True, ln.strip()[:48]
                    break
        except Exception:
            pass
    return has_mic, mic_name, has_spk, spk_name


def _refresh_sounddevice():
    if sd is None:
        return
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


class NextronicLiveApp:
    """Runs sensors + fast ML + voice coach autonomously in the background, decoupled from the web UI."""

    def __init__(self, args):
        self.args = args
        memory_store.init_db()
        self.voice_analyzer = VoiceToneAnalyzer(cfg.AUDIO_IN_RATE)
        self.engine = NextronicEngine(enable_sensors=not args.no_sensors, voice_analyzer=self.voice_analyzer)
        self.web = None if args.no_web else NextronicWebPlatform(self, http_port=args.http_port, ws_port=args.ws_port)
        self.session_id = memory_store.start_session(mode=self.engine.coach_mode, target_lang=self.engine.target_lang, native_lang=self.engine.native_lang)

        self.loop = None
        self.stop_event = asyncio.Event()
        self.prompt_queue = None
        self.voice_wake_event = None
        self.session_done_evt = None

        self.voice_mode = args.voice_mode
        self.voice_status = "STANDBY" if args.voice_mode == "wake" else ("OFF" if args.voice_mode == "off" else "INITIALIZING")
        self.mic_muted = (args.voice_mode != "live")  # Auto-unmute in live mode once USB audio is ready
        self.sleep_requested = (args.voice_mode == "wake")
        self.turn_no = 0
        self.last_alert_t = 0.0
        self.in_name = "None"
        self.out_name = "None"

    def get_public_config(self):
        return {
            "mode": self.engine.coach_mode,
            "target_lang": self.engine.target_lang,
            "native_lang": self.engine.native_lang,
            "has_api_key": bool(cfg.load_api_key()),
            "brand_name": cfg.BRAND_NAME,
            "voice_name": cfg.GEMINI_VOICE_NAME,
        }

    def update_config(self, patch: dict):
        if "mode" in patch and patch["mode"] in ("language", "presentation", "combined"):
            self.engine.coach_mode = patch["mode"]
        if "target_lang" in patch and patch["target_lang"]:
            self.engine.target_lang = str(patch["target_lang"])
        if "native_lang" in patch and patch["native_lang"]:
            self.engine.native_lang = str(patch["native_lang"])
        if "api_key" in patch and str(patch["api_key"]).strip() and str(patch["api_key"]).strip() != "********":
            saved = {}
            if cfg.CONFIG_JSON_PATH.exists():
                try: saved = json.loads(cfg.CONFIG_JSON_PATH.read_text(encoding="utf-8"))
                except Exception: pass
            saved["api_key"] = str(patch["api_key"]).strip()
            cfg.CONFIG_JSON_PATH.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            if self.sleep_requested is False and self.voice_wake_event:
                self.loop.call_soon_threadsafe(self.voice_wake_event.set)
        return self.get_public_config()

    def get_voice_status(self):
        return {
            "mode": self.voice_mode,
            "status": self.voice_status,
            "mic_muted": self.mic_muted,
            "anti_echo": bool(self.args.anti_echo),
            "mic_name": self.in_name,
            "speaker_name": self.out_name,
            "mic_online": bool(self.engine.mic_online),
            "speaker_online": bool(self.engine.speaker_online),
            "session_id": self.session_id,
        }

    def send_web_prompt(self, text: str):
        self.turn_no += 1
        memory_store.save_turn(self.session_id, self.turn_no, text, "")
        if self.web:
            self.web.broadcast_threadsafe({"type": "transcript", "role": "user", "text": text, "timestamp": datetime.now().strftime("%H:%M:%S")})
        if self.loop and self.prompt_queue:
            self.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, ("USER_TEXT", text))
        if self.loop and self.voice_wake_event:
            self.sleep_requested = False
            self.loop.call_soon_threadsafe(self.voice_wake_event.set)

    def request_voice_wake(self):
        self.sleep_requested = False
        if self.voice_mode == "off":
            self.voice_mode = "wake"
        if self.loop and self.voice_wake_event:
            self.loop.call_soon_threadsafe(self.voice_wake_event.set)

    def request_voice_sleep(self):
        self.sleep_requested = True
        self.mic_muted = True
        self.engine.voice_stream_active = False
        if self.loop and self.session_done_evt:
            self.loop.call_soon_threadsafe(self.session_done_evt.set)
        if self.web:
            self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})

    def toggle_mic_mute(self):
        self.mic_muted = not self.mic_muted
        self.engine.voice_stream_active = (not self.mic_muted) and self.engine.mic_online and (self.voice_status == "LIVE")
        if not self.mic_muted:
            self.request_voice_wake()
        if self.web:
            self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
        return self.mic_muted

    def _on_engine_event(self, ev_type, snap):
        if not self.loop or not self.prompt_queue or self.sleep_requested:
            return
        now = time.monotonic()
        if ev_type in ("STATE_ALERT", "SIM_STARTED") and (now - self.last_alert_t) >= cfg.ALERT_REPEAT_COOLDOWN_S:
            self.last_alert_t = now
            msg = (
                f"[COACHING CUE: {snap['state_name']}] Confidence={snap['confidence']*100:.1f}%, "
                f"Gyro={snap['gyro_rms_dps']} dps, HP={snap['gyro_hp_rms_dps']} dps, Freq={snap['dominant_freq_hz']} Hz, "
                f"BPM={snap['bpm']}, Voice={snap['voice_db']} dB. Give ONE calm practical cue."
            )
            self.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, ("ALERT", msg))

    def _on_state_recorded(self, snap, source):
        if self.web:
            self.web.broadcast_threadsafe({"type": "state_event", "source": source, "snap": snap})

    async def _voice_orchestrator(self):
        if self.args.voice_mode == "off":
            self.voice_status = "OFF"
            return

        while not self.stop_event.is_set():
            api_key = cfg.load_api_key()
            if not api_key or genai is None:
                self.voice_status = "WAITING_API_KEY"
                if self.web:
                    self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                await asyncio.sleep(3.0)
                continue

            if self.sleep_requested:
                self.voice_status = "STANDBY"
                if self.web:
                    self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                self.voice_wake_event.clear()
                await self.voice_wake_event.wait()
                if self.stop_event.is_set():
                    break

            hm, mn, hs, sn = probe_audio_hardware(self.args.mic, self.args.speaker)
            self.engine.mic_online, self.engine.mic_name = hm, mn
            self.engine.speaker_online, self.engine.speaker_name = hs, sn
            if not (hm and hs):
                self.voice_status = "WAITING_USB_AUDIO"
                self.engine.voice_stream_active = False
                if self.web:
                    self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                await asyncio.sleep(2.5)
                continue
            await self._run_live_session(api_key)
            if not self.sleep_requested and not self.stop_event.is_set():
                await asyncio.sleep(3.0)

    async def _run_live_session(self, api_key: str):
        _refresh_sounddevice()
        in_id, in_info = choose_input_device(self.args.mic)
        out_id, out_info = choose_output_device(self.args.speaker)
        if in_id is None or out_id is None:
            print("[AUDIO] Waiting for valid USB/default mic + speaker...", flush=True)
            self.voice_status = "WAITING_USB_AUDIO"
            self.engine.voice_stream_active = False
            if self.web:
                self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
            return
        in_rate = int(in_info["default_samplerate"]) if in_info else cfg.AUDIO_IN_RATE
        self.in_name = in_info["name"] if in_info else "Disabled / No physical mic"
        self.out_name = out_info["name"] if out_info else "Disabled"

        client = genai.Client(api_key=api_key, http_options={"api_version": cfg.GOOGLE_GENAI_API_VERSION})
        prior_ctx = memory_store.build_memory_context(target_lang=self.engine.target_lang)
        tools = [
            types.Tool(function_declarations=[
                types.FunctionDeclaration(name="get_delivery_status", description="Get live hand kinematics, Fast-Forest state, BPM, SpO2, and voice pitch/confidence.", parameters=types.Schema(type="OBJECT", properties={})),
                types.FunctionDeclaration(name="simulate_state", description="Simulate state 1..7 for demo/testing.", parameters=types.Schema(type="OBJECT", properties={"state": types.Schema(type="INTEGER")}, required=["state"])),
                types.FunctionDeclaration(name="stop_simulation", description="Return to live sensors.", parameters=types.Schema(type="OBJECT", properties={})),
                types.FunctionDeclaration(name="enter_standby_sleep", description="Pause live voice and save quota.", parameters=types.Schema(type="OBJECT", properties={})),
            ])
        ]
        live_cfg = {
            "response_modalities": ["AUDIO"],
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": cfg.GEMINI_VOICE_NAME}}},
            "system_instruction": build_system_prompt(self.engine) + "\n\n" + prior_ctx,
            "tools": tools,
        }

        for model_name in cfg.GEMINI_LIVE_MODELS:
            try:
                self.voice_status = "CONNECTING"
                async with client.aio.live.connect(model=model_name, config=live_cfg) as session:
                    self.voice_status = "LIVE"
                    if self.web:
                        self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
                    print(f"[VOICE] Gemini Live connected ({model_name}) | Mic={self.in_name} | Muted={self.mic_muted}", flush=True)
                    done_evt = asyncio.Event()
                    self.session_done_evt = done_evt
                    mic_q = asyncio.Queue(maxsize=120)
                    spk_q = queue.Queue(maxsize=220)
                    flush_spk = threading.Event()
                    spk_state = {"audio": None, "pos": 0, "last_play": 0.0}

                    def mic_cb(indata, frames, ti, st):
                        if self.mic_muted:
                            return
                        if self.args.anti_echo and ((time.monotonic() - spk_state["last_play"]) < cfg.ECHO_COOLDOWN_S or not spk_q.empty()):
                            return
                        raw = indata[:, 0].copy().astype("<i2", copy=False).tobytes()
                        if not mic_q.full():
                            self.loop.call_soon_threadsafe(mic_q.put_nowait, raw)

                    def spk_cb(outdata, frames, ti, st):
                        outdata.fill(0); out = outdata[:, 0]; wr = 0
                        if flush_spk.is_set():
                            spk_state["audio"] = None; spk_state["pos"] = 0
                            while not spk_q.empty():
                                try: spk_q.get_nowait()
                                except queue.Empty: break
                            flush_spk.clear()
                        while wr < frames:
                            cur = spk_state["audio"]; pos = spk_state["pos"]
                            if cur is None or pos >= len(cur):
                                try: cur = spk_q.get_nowait()
                                except queue.Empty: break
                                spk_state["audio"] = cur; spk_state["pos"] = 0; pos = 0
                            c = min(frames - wr, len(cur) - pos)
                            out[wr:wr + c] = cur[pos:pos + c]; wr += c; spk_state["pos"] += c
                            spk_state["last_play"] = time.monotonic()

                    async def send_mic():
                        while not done_evt.is_set():
                            try:
                                raw = await asyncio.wait_for(mic_q.get(), timeout=0.25)
                            except asyncio.TimeoutError:
                                continue
                            pcm = resample_pcm16(raw, in_rate, cfg.AUDIO_IN_RATE)
                            self.voice_analyzer.process_pcm16(pcm)
                            try:
                                await session.send_realtime_input(audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000"))
                            except Exception:
                                break

                    async def send_prompts():
                        while not done_evt.is_set():
                            try:
                                _, txt = await asyncio.wait_for(self.prompt_queue.get(), timeout=0.35)
                            except asyncio.TimeoutError:
                                continue
                            try:
                                await session.send_realtime_input(text=txt)
                            except Exception:
                                break

                    async def recv_loop():
                        while not done_evt.is_set():
                            u_buf, a_buf = [], []
                            async for resp in session.receive():
                                sc = getattr(resp, "server_content", None)
                                if sc:
                                    if getattr(sc, "interrupted", False):
                                        flush_spk.set()
                                    it = getattr(sc, "input_transcription", None)
                                    if it and getattr(it, "text", None):
                                        u_buf.append(it.text.strip())
                                        if self.web:
                                            await self.web.broadcast({"type": "transcript", "role": "user", "text": it.text.strip(), "timestamp": datetime.now().strftime("%H:%M:%S")})
                                    ot = getattr(sc, "output_transcription", None)
                                    if ot and getattr(ot, "text", None):
                                        a_buf.append(ot.text.strip())
                                        if self.web:
                                            await self.web.broadcast({"type": "transcript", "role": "assistant", "text": ot.text.strip(), "timestamp": datetime.now().strftime("%H:%M:%S")})
                                    mt = getattr(sc, "model_turn", None)
                                    if mt:
                                        for pt in mt.parts:
                                            inl = getattr(pt, "inline_data", None)
                                            if inl and getattr(inl, "data", None):
                                                ab = base64.b64decode(inl.data) if isinstance(inl.data, str) else inl.data
                                                ab = ab[:len(ab) - (len(ab) % 2)]
                                                if ab:
                                                    try: spk_q.put_nowait(np.frombuffer(ab, dtype="<i2").copy())
                                                    except queue.Full: pass
                                    if getattr(sc, "turn_complete", False):
                                        self.turn_no += 1
                                        memory_store.save_turn(self.session_id, self.turn_no, " ".join(u_buf), " ".join(a_buf))
                                        if self.web:
                                            await self.web.broadcast({"type": "memory_update", "memory": memory_store.get_full_dashboard_state()})
                                        break
                                tc = getattr(resp, "tool_call", None)
                                if tc and getattr(tc, "function_calls", None):
                                    res_list = []
                                    for fc in tc.function_calls:
                                        if fc.name == "get_delivery_status": r_d = self.engine.get_snapshot()
                                        elif fc.name == "simulate_state": r_d = self.engine.start_simulation((fc.args or {}).get("state", 1))
                                        elif fc.name == "stop_simulation": r_d = self.engine.stop_simulation()
                                        elif fc.name == "enter_standby_sleep":
                                            self.sleep_requested = True; done_evt.set(); r_d = {"ok": True}
                                        else: r_d = {"ok": False}
                                        res_list.append(types.FunctionResponse(id=fc.id, name=fc.name, response=r_d))
                                    await session.send_tool_response(function_responses=res_list)

                    in_s = out_s = None
                    tasks = [asyncio.create_task(send_prompts()), asyncio.create_task(recv_loop())]
                    try:
                        if sd is not None and out_id is not None:
                            out_s = sd.OutputStream(device=out_id, samplerate=cfg.AUDIO_OUT_RATE, channels=1, dtype="int16", blocksize=480, callback=spk_cb)
                            out_s.start()
                        if sd is not None and in_id is not None:
                            in_s = sd.InputStream(device=in_id, samplerate=in_rate, channels=1, dtype="int16", blocksize=max(1, round(in_rate * 0.08)), callback=mic_cb)
                            in_s.start()
                            self.engine.voice_stream_active = (not self.mic_muted)
                            tasks.append(asyncio.create_task(send_mic()))
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        done_evt.set()
                        for t in pending: t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    finally:
                        self.engine.voice_stream_active = False
                        for s in (in_s, out_s):
                            if s:
                                try: s.stop(); s.close()
                                except Exception: pass
                    self.session_done_evt = None
                    try: client.close()
                    except Exception: pass
                    return
            except Exception as exc:
                print(f"[VOICE WARN] {model_name}: {exc}", flush=True)
        try: client.close()
        except Exception: pass

    async def _audio_monitor_loop(self):
        last_pair = None
        while not self.stop_event.is_set():
            hm, mn, hs, sn = probe_audio_hardware(self.args.mic, self.args.speaker)
            self.engine.mic_online, self.engine.mic_name = hm, mn
            self.engine.speaker_online, self.engine.speaker_name = hs, sn
            if self.voice_status != "LIVE" or self.mic_muted or not hm:
                self.engine.voice_stream_active = False
            if self.voice_status == "LIVE" and not (hm and hs) and self.session_done_evt:
                print("[AUDIO] USB audio disconnected — returning to waiting state.", flush=True)
                self.session_done_evt.set()
            if self.voice_status != "LIVE":
                self.in_name = mn
                self.out_name = sn
            cur = (hm, hs, mn, sn)
            if cur != last_pair:
                last_pair = cur
                print(f"[AUDIO] Mic={'OK' if hm else 'OFF'} ({mn}) | Speaker={'OK' if hs else 'OFF'} ({sn})", flush=True)
                if self.web:
                    self.web.broadcast_threadsafe({"type": "voice_status", "voice": self.get_voice_status()})
            await asyncio.sleep(2.5)

    def _start_cli(self):
        def reader():
            while not self.stop_event.is_set():
                try:
                    r, _, _ = select.select([sys.stdin], [], [], 0.3)
                except Exception:
                    break
                if not r: continue
                line = sys.stdin.readline().strip()
                if not line: continue
                parts = line.split(maxsplit=1)
                v, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else "")
                if v in ("quit", "exit"):
                    self.loop.call_soon_threadsafe(self.stop_event.set); break
                elif v == "status": print(json.dumps(self.engine.get_snapshot(), indent=2), flush=True)
                elif v == "sim": print(json.dumps(self.engine.start_simulation(arg or 1, 60), indent=2), flush=True)
                elif v == "stop": print(json.dumps(self.engine.stop_simulation(), indent=2), flush=True)
                elif v == "cal": print(self.engine.request_calibration(), flush=True)
                elif v == "wake": self.request_voice_wake()
                elif v == "sleep": self.request_voice_sleep()
                elif v == "ask" and arg: self.send_web_prompt(arg)
        threading.Thread(target=reader, name="CLI", daemon=True).start()

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.prompt_queue = asyncio.Queue()
        self.voice_wake_event = asyncio.Event()
        self.engine.on_event = self._on_engine_event
        self.engine.on_state_recorded = self._on_state_recorded
        self.engine.start()
        if self.web:
            self.web.start_http()
        self._start_cli()

        bg = [asyncio.create_task(self._audio_monitor_loop()), asyncio.create_task(self._voice_orchestrator())]
        if self.web:
            bg.append(asyncio.create_task(self.web.run_ws_and_broadcaster(self.stop_event)))
        try:
            await self.stop_event.wait()
        finally:
            for t in bg: t.cancel()
            await asyncio.gather(*bg, return_exceptions=True)
            if self.web: self.web.stop_http()
            self.engine.stop()
            memory_store.finish_session(self.session_id)


def main():
    p = argparse.ArgumentParser(description=f"{cfg.BRAND_NAME} Unified Background Engine + Voice + Web Platform")
    p.add_argument("--voice-mode", choices=["wake", "live", "off"], default="live",
                   help="wake=Standby until woken from web/CLI (saves API quota, default), live=Connect immediately, off=No voice")
    p.add_argument("--anti-echo", action="store_true", help="Mute mic while speaker plays")
    p.add_argument("--mic", default=cfg.MIC_DEVICE)
    p.add_argument("--speaker", default=cfg.SPEAKER_DEVICE)
    p.add_argument("--no-sensors", action="store_true")
    p.add_argument("--no-web", action="store_true")
    p.add_argument("--http-port", type=int, default=cfg.HTTP_PORT)
    p.add_argument("--ws-port", type=int, default=cfg.WS_PORT)
    p.add_argument("--require-usb-audio", action="store_true", help="Wait at startup until default real mic and speaker are connected")
    args = p.parse_args()

    if args.require_usb_audio:
        while True:
            hm, mn, hs, sn = probe_audio_hardware(args.mic, args.speaker)
            if hm and hs:
                print(f"[AUDIO] Ready! Mic={mn} | Speaker={sn}", flush=True)
                break
            print(f"[AUDIO] Waiting for USB/default mic & speaker (Mic={hm}, Speaker={hs})...", flush=True)
            time.sleep(2.5)
    app = NextronicLiveApp(args)
    def _sig(s, f):
        if app.loop: app.loop.call_soon_threadsafe(app.stop_event.set)
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    asyncio.run(app.run())



def _push_tunnel_to_github(url: str):
    import base64, json, os, urllib.request
    from pathlib import Path
    repo = os.getenv("GITHUB_REPO", "").strip()
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if (not repo or not token) and Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("GITHUB_REPO="): repo = line.split("=",1)[1].strip().strip('"')
            elif line.startswith("GITHUB_TOKEN="): token = line.split("=",1)[1].strip().strip('"')
    if not repo or not token:
        return
    try:
        api = f"https://api.github.com/repos/{repo}/contents/tunnel.json"
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "nextronic-pi", "Content-Type": "application/json"}
        sha = None
        try:
            with urllib.request.urlopen(urllib.request.Request(api, headers=headers), timeout=8) as r:
                sha = json.loads(r.read().decode()).get("sha")
        except Exception:
            pass
        body = {"message": "Auto-update Pi tunnel URL", "content": base64.b64encode(json.dumps({"url": url}).encode()).decode()}
        if sha: body["sha"] = sha
        req = urllib.request.Request(api, data=json.dumps(body).encode(), headers=headers, method="PUT")
        with urllib.request.urlopen(req, timeout=10):
            print(f"[GITHUB] Live URL -> https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/", flush=True)
    except Exception as exc:
        print(f"[GITHUB WARN] {exc}", flush=True)

def _auto_start_cloudflare(port: int = 8080):
    import atexit, re, shutil, subprocess, threading
    if not shutil.which("cloudflared"):
        return
    try:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--protocol", "http2", "--url", f"http://localhost:{port}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        atexit.register(lambda: proc.terminate() if proc.poll() is None else None)
        def _watch():
            for line in proc.stdout:
                m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
                if m:
                    print(f"\n[CLOUD] Public HTTPS Dashboard: {m.group(0)}\n", flush=True)
                    _push_tunnel_to_github(m.group(0))
                    break
        threading.Thread(target=_watch, daemon=True).start()
    except Exception:
        pass

if __name__ == "__main__":
    _auto_start_cloudflare(8080)
    main()
