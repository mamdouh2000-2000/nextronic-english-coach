import csv
import json
import math
import random
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

import config as cfg

try:
    from smbus2 import SMBus, i2c_msg
except Exception:
    SMBus = i2c_msg = None


STATE_GUIDANCE = {
    0: {
        "level": "CALM",
        "is_alert": False,
        "steps": [
            "Posture, vocal tone, and resting pulse are balanced and composed.",
            "Keep your breathing natural and maintain steady eye contact while speaking.",
        ],
        "tip": "Ideal baseline for delivering key presentation points clearly.",
    },
    1: {
        "level": "POSITIVE",
        "is_alert": False,
        "steps": [
            "Deliberate expressive hand gestures (0.4-2.5 Hz) are enhancing your message.",
            "Keep gestures open and within shoulder width for strong audience engagement.",
        ],
        "tip": "Strong presentation presence! Pair key gestures with brief pauses.",
    },
    2: {
        "level": "ADVISORY",
        "is_alert": True,
        "steps": [
            "Wide or frequent arm relocation detected (non-tremor ordinary movement).",
            "Anchor your stance and bring hands back near waist/chest level between points.",
        ],
        "tip": "Avoid pacing or fidgeting with notes; let purposeful pauses do the work.",
    },
    3: {
        "level": "ADVISORY",
        "is_alert": True,
        "steps": [
            "Vocal projection dropped or pitch fluctuated noticeably.",
            "Take a quick diaphragm breath, speak slightly slower, and project clearly toward listeners.",
        ],
        "tip": "Record one sentence louder and steadier to build vocal confidence.",
    },
    4: {
        "level": "ADVISORY",
        "is_alert": True,
        "steps": [
            "Experimental optical pulse estimate is elevated while hands remain calm.",
            "Pause for one 4-second inhale / 4-second exhale cycle before continuing.",
        ],
        "tip": "Non-diagnostic prototype reading: hydration and slow exhales help steady pace.",
    },
    5: {
        "level": "CAUTION",
        "is_alert": True,
        "steps": [
            "Mild repetitive 3-9 Hz wrist oscillation detected above calibrated baseline.",
            "Loosen your grip on notes/clicker, drop your shoulders, and keep wrists neutral.",
        ],
        "tip": "Rest forearms lightly for a moment and repeat your sentence calmly.",
    },
    6: {
        "level": "HIGH",
        "is_alert": True,
        "steps": [
            "Sustained rapid hand oscillation (3.8-11.5 Hz) paired with elevated pulse.",
            "Pause speaking for 5 seconds, plant both feet firmly, unclench hands, and breathe slowly.",
        ],
        "tip": "Ground both hands comfortably at your sides or lectern before resuming.",
    },
    7: {
        "level": "CRITICAL",
        "is_alert": True,
        "steps": [
            "Combined peak: intense rapid hand motion, elevated pulse, and strained vocal tone.",
            "Stop the presentation segment, sit or rest safely, take slow deep breaths, and hydrate.",
        ],
        "tip": "Non-medical educational prototype cue: prioritize comfort and take a full reset break.",
    },
}


class VoiceToneAnalyzer:
    """Lightweight real-time 16 kHz PCM16 acoustic pitch (Hz), dBFS, stability & clarity engine."""

    def __init__(self, sample_rate: int = 16000):
        self.fs = int(sample_rate)
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._frame_size = 1024
        self._pitch_win = deque(maxlen=45)
        self._db_win = deque(maxlen=45)
        self._speak_win = deque(maxlen=60)
        self._clarity_win = deque(maxlen=30)
        self._last_audio_t = 0.0
        self.latest = {
            "pitch_hz": 0.0,
            "voice_db": -60.0,
            "energy_pct": 0.0,
            "pitch_cv": 0.0,
            "is_speaking": False,
            "pitch_stability_pct": 0.0,
            "voice_clarity_hz": 0.0,
            "speech_cadence_pct": 0.0,
            "voice_confidence_pct": 0.0,
            "tone_label": "Listening",
        }

    def process_pcm16(self, pcm_bytes: bytes) -> dict:
        if not pcm_bytes:
            return self.get_metrics()
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if samples.size == 0:
            return self.get_metrics()
        with self._lock:
            self._buf = np.concatenate((self._buf, samples))
            if self._buf.size > self._frame_size * 4:
                self._buf = self._buf[-self._frame_size:]
            if self._buf.size < self._frame_size:
                return dict(self.latest)
            frame = self._buf[-self._frame_size:].copy()
            self._buf = self._buf[-self._frame_size // 2:]

        rms = float(np.sqrt(np.mean(frame * frame))) + 1e-9
        db = float(max(-60.0, min(0.0, 20.0 * math.log10(rms))))
        energy_pct = float(max(0.0, min(100.0, (db + 55.0) / 48.0 * 100.0)))
        is_speaking = db > -40.0
        pitch_hz = 0.0
        clarity_hz = 0.0
        if is_speaking:
            centered = frame - float(np.mean(frame))
            windowed = centered * np.hanning(len(centered))
            n_fft = 2048
            spec = np.fft.rfft(windowed, n=n_fft)
            acf = np.fft.irfft(np.abs(spec) ** 2, n=n_fft)[: len(centered)]
            if acf[0] > 1e-8:
                acf /= acf[0]
                lo = max(1, int(self.fs / 420.0))
                hi = min(len(acf) - 2, int(self.fs / 75.0))
                if hi > lo:
                    seg = acf[lo:hi]
                    pk = int(np.argmax(seg))
                    if float(seg[pk]) >= 0.30:
                        lag = lo + pk
                        y0, y1, y2 = acf[lag - 1], acf[lag], acf[lag + 1]
                        denom = y0 - 2.0 * y1 + y2
                        shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
                        pitch_hz = round(self.fs / max(float(lo), min(float(hi), lag + shift)), 1)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.fs)
            mag = np.abs(spec)
            clarity_hz = round(float(np.sum(freqs * mag) / (float(np.sum(mag)) + 1e-9)), 1)

        with self._lock:
            self._last_audio_t = time.monotonic()
            self._speak_win.append(1 if is_speaking else 0)
            self._db_win.append(db)
            if pitch_hz > 0.0:
                self._pitch_win.append(pitch_hz)
            if clarity_hz > 0.0:
                self._clarity_win.append(clarity_hz)
            cadence_pct = round(100.0 * sum(self._speak_win) / max(1, len(self._speak_win)), 1)

            pitch_cv = 0.10
            if len(self._pitch_win) >= 4:
                pa = np.array(self._pitch_win, dtype=np.float64)
                pitch_cv = round(float(np.std(pa) / (float(np.mean(pa)) + 1e-6)), 3)
                if pitch_cv < 0.02:
                    p_stab = 65.0
                elif pitch_cv <= 0.18:
                    p_stab = 95.0 - abs(pitch_cv - 0.10) * 140.0
                else:
                    p_stab = max(25.0, 88.0 - (pitch_cv - 0.18) * 240.0)
                p_stab = round(max(0.0, min(100.0, p_stab)), 1)
            else:
                p_stab = 0.0

            voiced_db = [x for x in self._db_win if x > -40.0]
            if voiced_db:
                mean_db = float(np.mean(voiced_db))
                if -28.0 <= mean_db <= -10.0:
                    proj = 92.0
                elif mean_db < -28.0:
                    proj = max(30.0, 92.0 - (-28.0 - mean_db) * 3.5)
                else:
                    proj = max(55.0, 92.0 - (mean_db + 10.0) * 3.0)
            else:
                proj = 0.0

            if voiced_db and p_stab > 0:
                vconf = round(0.45 * p_stab + 0.35 * proj + 0.20 * min(100.0, 45.0 + cadence_pct * 0.75), 1)
            elif is_speaking:
                vconf = round(max(45.0, proj * 0.8), 1)
            else:
                vconf = round(self.latest["voice_confidence_pct"] * 0.96, 1)

            if not is_speaking and cadence_pct < 10.0:
                tone = "Listening"
            elif vconf >= 78.0:
                tone = "Confident & Clear"
            elif vconf >= 58.0:
                tone = "Moderate"
            else:
                tone = "Soft or Hesitant"

            self.latest = {
                "pitch_hz": pitch_hz if is_speaking else 0.0,
                "voice_db": round(db, 1),
                "energy_pct": round(energy_pct, 1),
                "pitch_cv": pitch_cv,
                "is_speaking": bool(is_speaking),
                "pitch_stability_pct": p_stab,
                "voice_clarity_hz": clarity_hz if is_speaking else (round(float(np.mean(self._clarity_win)), 1) if self._clarity_win else 0.0),
                "speech_cadence_pct": cadence_pct,
                "voice_confidence_pct": round(max(0.0, min(100.0, vconf)), 1),
                "tone_label": tone,
            }
            return dict(self.latest)

    def get_metrics(self) -> dict:
        with self._lock:
            out = dict(self.latest)
            active = (time.monotonic() - self._last_audio_t) < 2.5
            out["audio_active"] = active
            if not active:
                out["is_speaking"] = False
            return out


class NextronicEngine:
    """Unified background Dual-MPU + MAX30100/102 + Fast-Forest ML + Simulation + Manual Lab Engine."""

    def __init__(self, enable_sensors: bool = True, voice_analyzer: VoiceToneAnalyzer | None = None):
        self.enable_sensors = enable_sensors
        self.voice_analyzer = voice_analyzer or VoiceToneAnalyzer(cfg.AUDIO_IN_RATE)
        self.lock = threading.RLock()
        self.running = False
        self._thread = None
        self._sensor_thread = None

        # ML Artifacts
        self.model = None
        self.fast_fn = None
        self.fast_forest = None
        self.model_features = [
            "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
            "dominant_freq_hz", "gesture_band_ratio", "tremor_band_ratio",
            "bpm", "voice_db", "pitch_cv",
        ]
        self.last_inference_ms = 0.0
        self.cal = {}
        self.meta = {}
        self.state_name_to_id = {}

        # Hardware state (silent background thread — auto-retries if unplugged)
        self.mpu_a_online = False
        self.mpu_b_online = False
        self.max_online = False
        self.max_chip = "AUTO"
        self.finger_present = False
        self.mpu_a_win = deque(maxlen=150)  # 3s @ 50Hz
        self.mpu_b_win = deque(maxlen=150)
        self.mpu_a_cal = {"status": "pending", "valid": False, "gyro_bias_dps": [0.0, 0.0, 0.0], "gyro_noise_rms_dps": None, "accel_noise_rms_g": None}
        self.mpu_b_cal = {"status": "pending", "valid": False, "gyro_bias_dps": [0.0, 0.0, 0.0], "gyro_noise_rms_dps": None, "accel_noise_rms_g": None}
        self.cal_requested = threading.Event()
        self.live_ir = 0
        self.live_red = 0
        self.live_bpm = None
        self.live_spo2 = None
        self.ppg_wave = deque(maxlen=40)
        self.mpu_a_who = None
        self.mpu_b_who = None
        self.max_part_id = None
        self.mic_online = False
        self.speaker_online = False
        self.mic_name = "Not connected"
        self.speaker_name = "Not connected"
        self.voice_stream_active = False

        # Control, debounce, simulation & manual injection
        self.coach_mode = cfg.DEFAULT_COACH_MODE
        self.target_lang = cfg.DEFAULT_TARGET_LANG
        self.native_lang = cfg.DEFAULT_NATIVE_LANG
        self.current_state_id = 0
        self.pending_state_id = 0
        self.pending_ticks = 0
        self.sim_state_id = None
        self.sim_until = 0.0
        self.sim_rng = random.Random()
        self.manual_override = None

        self._csv_ready = False
        self.latest_snapshot = {}
        self.on_event = None            # (ev_type, snap)
        self.on_state_recorded = None   # (snap, source)

        cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Artifacts & Ultra-Fast Compiled Forest Loader (< 0.1 ms)
    # ------------------------------------------------------------------
    def load_artifacts(self):
        if cfg.CAL_PATH.exists():
            self.cal = json.loads(cfg.CAL_PATH.read_text(encoding="utf-8"))
        else:
            self.cal = {
                "gyro_rms_base": 0.39, "gyro_hp_base": 0.26, "dyn_accel_base": 0.0069,
                "bpm_base": 75.0, "spo2_base": 98.0, "voice_db_base": -18.0,
                "pitch_hz_base": 155.0, "pitch_cv_base": 0.10,
            }
        if cfg.META_PATH.exists():
            self.meta = json.loads(cfg.META_PATH.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"Missing {cfg.META_PATH}. Run generate_dataset.py first!")

        for sid_s, info in self.meta.items():
            sid = int(sid_s)
            self.state_name_to_id[info["state_name"].upper()] = sid
            self.state_name_to_id[info["display_name"].upper()] = sid

        if cfg.MODEL_PATH.exists():
            bundle = joblib.load(cfg.MODEL_PATH)
            self.model = bundle["model"]
            self.fast_forest = bundle.get("fast_forest")
            self.model_features = bundle.get("features", self.model_features)
            ff_py = cfg.MODELS_DIR / "fast_forest.py"
            if ff_py.is_file():
                try:
                    ns = {}
                    exec(compile(ff_py.read_text(encoding="utf-8"), str(ff_py), "exec"), ns)
                    self.fast_fn = ns["fast_predict_proba"]
                    print(f"[OK] Loaded Compiled Fast-Forest ({ff_py.name}) — sub-0.3ms inference active!", flush=True)
                except Exception as e:
                    print(f"[WARN] Fast-forest compile skipped: {e}", flush=True)
            print(f"[OK] Loaded AI model: {cfg.MODEL_PATH.name}", flush=True)
        else:
            raise FileNotFoundError(f"Missing {cfg.MODEL_PATH}. Run train_model.py first!")

    def _predict_probs(self, x_vals: tuple[float, ...]) -> tuple[list[float], float]:
        t0 = time.perf_counter()
        if self.fast_fn is not None:
            probs = list(self.fast_fn(x_vals))
        elif self.fast_forest is not None:
            n_cls = len(self.meta)
            totals = [0.0] * n_cls
            for node in self.fast_forest:
                while len(node) == 4 and isinstance(node[0], int):
                    node = node[2] if x_vals[node[0]] <= node[1] else node[3]
                for ci, p in node:
                    totals[ci] += p
            inv = 1.0 / len(self.fast_forest)
            probs = [v * inv for v in totals]
        else:
            arr = np.array([x_vals], dtype=np.float32)
            probs = [float(p) for p in self.model.predict_proba(arr)[0]]
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        self.last_inference_ms = lat_ms
        return probs, lat_ms

    # ------------------------------------------------------------------
    # Background I2C Sensor Reader (Dual MPU + Auto MAX30100/MAX30102)
    # ------------------------------------------------------------------
    @staticmethod
    def _s16(hi: int, lo: int) -> int:
        v = (hi << 8) | lo
        return v - 65536 if v >= 32768 else v

    def _sensor_loop(self):
        if SMBus is None or not self.enable_sensors:
            return
        bus = None
        last_probe = 0.0
        bias_a = np.zeros(3); bias_b = np.zeros(3)
        ppg_base = None; ppg_sm = 0.0; ppg_env = 0.0
        p2 = p1 = 0.0; ppg_idx = 0; last_pk = None
        rr_ms = deque(maxlen=8); ir_buf = deque(maxlen=150); red_buf = deque(maxlen=150)

        def probe_mpu(addr):
            try:
                who = bus.read_byte_data(addr, 0x75)
                if who not in (0x68, 0x69, 0x70, 0x71, 0x73):
                    return False
                if addr == cfg.MPU_A_ADDR:
                    self.mpu_a_who = f"0x{who:02X}"
                elif addr == cfg.MPU_B_ADDR:
                    self.mpu_b_who = f"0x{who:02X}"
                bus.write_byte_data(addr, 0x6B, 0x01)
                time.sleep(0.02)
                bus.write_byte_data(addr, 0x1A, 0x03)
                bus.write_byte_data(addr, 0x19, 0x13)
                bus.write_byte_data(addr, 0x1B, 0x00)
                bus.write_byte_data(addr, 0x1C, 0x00)
                return True
            except Exception:
                return False

        def probe_max():
            try:
                pid = bus.read_byte_data(cfg.MAX_ADDR, 0xFF)
                self.max_part_id = f"0x{pid:02X}"
                mode = str(cfg.MAX_CHIP_MODE or "auto")
                if mode == "MAX30100" or (mode == "auto" and pid == 0x11):
                    bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x40); time.sleep(0.08)
                    for r in (0x01, 0x02, 0x03, 0x04): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x07, 0x43)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x24)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x06, 0x03)
                    self.max_chip = "MAX30100"
                    return True
                elif mode == "MAX30102" or (mode == "auto" and pid == 0x15):
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x40); time.sleep(0.08)
                    for r in (0x04, 0x05, 0x06): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x08, 0x4F)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0A, 0x27)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0C, 0x24)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x0D, 0x24)
                    bus.write_byte_data(cfg.MAX_ADDR, 0x09, 0x03)
                    self.max_chip = "MAX30102"
                    return True
            except Exception:
                pass
            return False

        def read_mpu(addr, bias):
            raw = bus.read_i2c_block_data(addr, 0x3B, 14)
            vals = [self._s16(raw[i], raw[i + 1]) for i in (0, 2, 4, 6, 8, 10, 12)]
            a = np.array([v / 16384.0 for v in vals[:3]], dtype=np.float64)
            g = np.array([v / 131.0 for v in vals[4:7]], dtype=np.float64) - bias
            return a, g

        def calibrate_now():
            nonlocal bias_a, bias_b
            for on, addr, lbl in ((self.mpu_a_online, cfg.MPU_A_ADDR, "A"), (self.mpu_b_online, cfg.MPU_B_ADDR, "B")):
                if not on:
                    continue
                as_, gs_ = [], []
                for _ in range(100):
                    try:
                        a, g = read_mpu(addr, np.zeros(3))
                        as_.append(a); gs_.append(g)
                    except OSError:
                        break
                    time.sleep(0.02)
                if len(gs_) >= 40:
                    ga, aa = np.vstack(gs_), np.vstack(as_)
                    mb = np.mean(ga, axis=0)
                    gn = float(np.sqrt(np.mean(np.sum((ga - mb) ** 2, axis=1))))
                    an = float(np.sqrt(np.mean(np.sum((aa - np.mean(aa, axis=0)) ** 2, axis=1))))
                    cal_d = {
                        "status": "calibrated" if gn <= 6.0 and an <= 0.09 else "low_confidence",
                        "valid": bool(gn <= 6.0 and an <= 0.09),
                        "gyro_bias_dps": [round(float(x), 4) for x in mb],
                        "gyro_noise_rms_dps": round(gn, 4),
                        "accel_noise_rms_g": round(an, 4),
                    }
                    if lbl == "A":
                        bias_a = mb; self.mpu_a_cal = cal_d
                    else:
                        bias_b = mb; self.mpu_b_cal = cal_d

        while self.running:
            try:
                if bus is None:
                    bus = SMBus(cfg.I2C_BUS)
                    last_probe = 0.0
                now = time.monotonic()
                if self.cal_requested.is_set():
                    self.cal_requested.clear()
                    calibrate_now()
                if (now - last_probe) >= 3.0:
                    last_probe = now
                    if not self.mpu_a_online:
                        self.mpu_a_online = probe_mpu(cfg.MPU_A_ADDR)
                        if self.mpu_a_online:
                            calibrate_now()
                    if not self.mpu_b_online:
                        self.mpu_b_online = probe_mpu(cfg.MPU_B_ADDR)
                        if self.mpu_b_online:
                            calibrate_now()
                    if not self.max_online:
                        self.max_online = probe_max()

                if self.mpu_a_online:
                    try:
                        a, g = read_mpu(cfg.MPU_A_ADDR, bias_a)
                        with self.lock:
                            self.mpu_a_win.append((now, a, g))
                    except OSError:
                        self.mpu_a_online = False

                if self.mpu_b_online:
                    try:
                        a, g = read_mpu(cfg.MPU_B_ADDR, bias_b)
                        with self.lock:
                            self.mpu_b_win.append((now, a, g))
                    except OSError:
                        self.mpu_b_online = False

                if self.max_online:
                    try:
                        samples = []
                        if self.max_chip == "MAX30100":
                            ovf = bus.read_byte_data(cfg.MAX_ADDR, 0x03) & 0x0F
                            wr = bus.read_byte_data(cfg.MAX_ADDR, 0x02) & 0x0F
                            rd = bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x0F
                            n = (wr - rd) & 0x0F
                            if ovf > 0 or n >= 15:
                                for r in (0x02, 0x03, 0x04): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                            else:
                                for _ in range(min(n, 6)):
                                    d = bus.read_i2c_block_data(cfg.MAX_ADDR, 0x05, 4)
                                    samples.append((((d[2] << 8) | d[3]), ((d[0] << 8) | d[1]), 50.0))
                        else:
                            ovf = bus.read_byte_data(cfg.MAX_ADDR, 0x05) & 0x1F
                            wr = bus.read_byte_data(cfg.MAX_ADDR, 0x04) & 0x1F
                            rd = bus.read_byte_data(cfg.MAX_ADDR, 0x06) & 0x1F
                            n = (wr - rd) & 0x1F
                            if ovf >= 31:
                                for r in (0x04, 0x05, 0x06): bus.write_byte_data(cfg.MAX_ADDR, r, 0)
                            else:
                                for _ in range(min(n, 8)):
                                    d = bus.read_i2c_block_data(cfg.MAX_ADDR, 0x07, 6)
                                    red = ((d[0] & 0x03) << 16) | (d[1] << 8) | d[2]
                                    ir = ((d[3] & 0x03) << 16) | (d[4] << 8) | d[5]
                                    samples.append((red, ir, 100.0))

                        for red, ir, fs_p in samples:
                            self.live_red, self.live_ir = int(red), int(ir)
                            ir_buf.append(ir); red_buf.append(red)
                            ppg_idx += 1
                            if ppg_base is None:
                                ppg_base = float(ir); continue
                            ppg_base += 0.02 * (ir - ppg_base)
                            ppg_sm = 0.25 * (ir - ppg_base) + 0.75 * ppg_sm
                            ppg_env += 0.04 * (abs(ppg_sm) - ppg_env)
                            self.ppg_wave.append(round(ppg_sm, 2))
                            ok = (ir > cfg.MAX30100_IR_THRESH or red > cfg.MAX30100_RED_THRESH) if self.max_chip == "MAX30100" else (ir > cfg.MAX30102_IR_THRESH and red > cfg.MAX30102_RED_THRESH)
                            self.finger_present = bool(ok)
                            if not ok:
                                self.live_bpm = None; self.live_spo2 = None; rr_ms.clear(); continue
                            if ppg_idx > 40 and p2 < p1 and p1 >= ppg_sm and p1 > max(6.0, ppg_env * 0.50):
                                if last_pk is None or (ppg_idx - last_pk) >= int(fs_p * 0.34):
                                    if last_pk is not None:
                                        dt_s = (ppg_idx - last_pk) / fs_p
                                        est = 60.0 / dt_s
                                        if 42.0 <= est <= 190.0:
                                            rr_ms.append(dt_s * 1000.0)
                                    last_pk = ppg_idx
                            p2, p1 = p1, ppg_sm
                            if len(rr_ms) >= 3:
                                bpms = 60000.0 / np.array(rr_ms, dtype=np.float64)
                                if float(np.std(bpms) / (np.mean(bpms) + 1e-6)) <= 0.28:
                                    self.live_bpm = round(float(np.median(bpms)), 1)
                            if len(ir_buf) >= 50:
                                ia = np.array(list(ir_buf)[-100:], dtype=np.float64)
                                ra = np.array(list(red_buf)[-100:], dtype=np.float64)
                                iac, rac = float(np.std(ia)), float(np.std(ra))
                                if iac > 1.0 and rac > 0.5:
                                    r_val = (rac / (float(np.mean(ra)) + 1e-6)) / (iac / (float(np.mean(ia)) + 1e-6))
                                    self.live_spo2 = round(float(max(88.0, min(100.0, 108.0 - 18.0 * r_val))), 1)
                    except OSError:
                        self.max_online = False
                        self.finger_present = False
                time.sleep(cfg.SENSOR_PERIOD)
            except OSError:
                if bus is not None:
                    try: bus.close()
                    except Exception: pass
                    bus = None
                time.sleep(2.5)
            except Exception:
                time.sleep(0.5)
        if bus is not None:
            try: bus.close()
            except Exception: pass

    def _compute_imu_features(self, win):
        if len(win) < 25:
            return (
                float(self.cal.get("gyro_rms_base", 0.39)),
                float(self.cal.get("gyro_hp_base", 0.26)),
                float(self.cal.get("dyn_accel_base", 0.0069)),
                1.0, 0.25, 0.25,
            )
        t = np.array([r[0] for r in win], dtype=np.float64)
        a = np.vstack([r[1] for r in win])
        g = np.vstack([r[2] for r in win])
        dur = max(0.2, float(t[-1] - t[0]))
        fs = max(10.0, len(t) / dur)
        dyn_a = a - np.mean(a, axis=0, keepdims=True)
        alpha = math.exp(-2.0 * math.pi * 2.0 / fs)
        lp = np.zeros_like(g); lp[0] = g[0]
        for i in range(1, len(g)):
            lp[i] = alpha * lp[i - 1] + (1.0 - alpha) * g[i]
        hp = g - lp
        gm = np.linalg.norm(g, axis=1)
        dm = np.linalg.norm(dyn_a, axis=1)
        hm = np.linalg.norm(hp, axis=1)
        axis = int(np.argmax(np.var(g, axis=0)))
        sig = g[:, axis] - float(np.mean(g[:, axis]))
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
        tp = float(np.sum(spec[1:])) + 1e-9
        g_rat = float(min(1.0, max(0.0, np.sum(spec[(freqs >= 0.4) & (freqs <= 2.5)]) / tp)))
        tm = (freqs >= 3.0) & (freqs <= 12.0)
        t_rat = float(min(1.0, max(0.0, np.sum(spec[tm]) / tp)))
        dom_f = float(freqs[tm][int(np.argmax(spec[tm]))]) if (np.any(tm) and t_rat > 0.25) else (float(freqs[1:][int(np.argmax(spec[1:]))]) if len(freqs) > 1 else 0.0)
        return (
            round(float(np.sqrt(np.mean(gm ** 2))), 3),
            round(float(np.sqrt(np.mean(hm ** 2))), 3),
            round(float(np.sqrt(np.mean(dm ** 2))), 4),
            round(dom_f, 2),
            round(g_rat, 3),
            round(t_rat, 3),
        )

    # ------------------------------------------------------------------
    # Simulation, Manual Sensor Lab & Mode Controls
    # ------------------------------------------------------------------
    def resolve_state_id(self, q):
        if isinstance(q, int) and str(q) in self.meta:
            return q
        s = str(q).strip().upper().replace("-", "_").replace(" ", "_")
        if s.isdigit() and s in self.meta:
            return int(s)
        aliases = {
            "NORMAL": 0, "CALM": 0, "STEADY": 0, "CALM_STEADY": 0,
            "GESTURE": 1, "EXPRESSIVE": 1, "EXPRESSIVE_GESTURE": 1,
            "MOVING": 2, "MOVE": 2, "ORDINARY_MOVEMENT": 2,
            "SOFT": 3, "HESITANT": 3, "VOICE": 3, "SOFT_HESITANT_VOICE": 3,
            "PULSE": 4, "HR": 4, "BPM": 4, "ELEVATED_PULSE": 4,
            "TREMOR": 5, "MILD": 5, "MICRO_TREMOR": 5, "MICRO_TREMOR_MILD": 5,
            "SHAKE": 6, "TENSION": 6, "RAPID_SHAKE": 6, "RAPID_SHAKE_TENSION": 6,
            "CRITICAL": 7, "OVERLOAD": 7, "CRITICAL_OVERLOAD": 7,
        }
        if s in aliases:
            return aliases[s]
        for k, v in self.state_name_to_id.items():
            if s in k:
                return v
        return None

    def list_states(self):
        return [
            {
                "state_id": int(k),
                "state_name": v["state_name"],
                "display_name": v["display_name"],
                "alert_level": v["alert_level"],
                "voice_tone": v["voice_tone"],
                "advice": v["advice"],
                "level": STATE_GUIDANCE.get(int(k), STATE_GUIDANCE[0])["level"],
            }
            for k, v in sorted(self.meta.items(), key=lambda kv: int(kv[0]))
        ]

    def _draw_simulated(self, sid: int):
        info = self.meta[str(sid)]
        def mid(rng_pair, dec=3):
            lo, hi = rng_pair
            sp = hi - lo
            return round(self.sim_rng.uniform(lo + 0.22 * sp, hi - 0.22 * sp), dec)
        g_rms = mid(info["gyro_rms_range"], 3)
        hp_rms = min(g_rms * 0.92, mid(info["gyro_hp_rms_range"], 3))
        a_rms = mid(info["dyn_accel_range"], 4)
        freq = mid(info["dominant_freq_range"], 2)
        g_rat = mid(info["gesture_ratio_range"], 3)
        t_rat = mid(info["tremor_ratio_range"], 3)
        bpm = mid(info["bpm_range"], 1)
        spo2 = mid(info["spo2_range"], 1)
        vdb = mid(info["voice_db_range"], 1)
        phz = mid(info["pitch_hz_range"], 1)
        pcv = mid(info["pitch_cv_range"], 3)
        return g_rms, hp_rms, a_rms, freq, g_rat, t_rat, bpm, spo2, vdb, phz, pcv

    def evaluate_manual_readings(self, params: dict) -> dict:
        x = (
            float(params.get("gyro_rms_dps", 0.4)),
            float(params.get("gyro_hp_rms_dps", 0.25)),
            float(params.get("dyn_accel_rms_g", 0.008)),
            float(params.get("dominant_freq_hz", 1.2)),
            float(params.get("gesture_band_ratio", 0.30)),
            float(params.get("tremor_band_ratio", 0.20)),
            float(params.get("bpm", 75.0)),
            float(params.get("voice_db", -18.0)),
            float(params.get("pitch_cv", 0.10)),
        )
        probs, lat_ms = self._predict_probs(x)
        sid = int(np.argmax(probs))
        conf = round(float(probs[sid]), 4)
        info = self.meta[str(sid)]
        g = STATE_GUIDANCE.get(sid, STATE_GUIDANCE[0])
        prob_map = {self.meta[str(i)]["state_name"]: round(float(probs[i]) * 100.0, 2) for i in range(len(probs))}
        return {
            "ok": True, "dry_run": True,
            "state_id": sid, "state_name": info["state_name"], "display_name": info["display_name"],
            "confidence": conf, "inference_ms": lat_ms, "level": g["level"], "is_alert": g["is_alert"],
            "safety_steps": g["steps"], "tip": g["tip"], "advice": info["advice"],
            "class_probabilities": prob_map,
            "readings": {k: v for k, v in zip(self.model_features, x)},
        }

    def inject_manual_readings(self, params: dict, duration_s: int = 60) -> dict:
        with self.lock:
            self.sim_state_id = None
            self.sim_until = 0.0
            self.manual_override = {
                "gyro_rms_dps": float(params.get("gyro_rms_dps", 0.4)),
                "gyro_hp_rms_dps": float(params.get("gyro_hp_rms_dps", 0.25)),
                "dyn_accel_rms_g": float(params.get("dyn_accel_rms_g", 0.008)),
                "dominant_freq_hz": float(params.get("dominant_freq_hz", 1.2)),
                "gesture_band_ratio": float(params.get("gesture_band_ratio", 0.30)),
                "tremor_band_ratio": float(params.get("tremor_band_ratio", 0.20)),
                "bpm": float(params.get("bpm", 75.0)),
                "spo2_pct": float(params.get("spo2_pct", 98.0)),
                "voice_db": float(params.get("voice_db", -18.0)),
                "pitch_hz": float(params.get("pitch_hz", 155.0)),
                "pitch_cv": float(params.get("pitch_cv", 0.10)),
                "until": time.monotonic() + max(10, min(300, int(duration_s))),
            }
        snap = self.step_once(force_emit=True)
        return {"ok": True, "injected": True, "snapshot": snap}

    def start_simulation(self, state_query, duration_s: int = 60) -> dict:
        sid = self.resolve_state_id(state_query)
        if sid is None:
            return {"ok": False, "error": f"Unknown state '{state_query}'"}
        with self.lock:
            self.manual_override = None
            self.sim_state_id = sid
            self.sim_until = time.monotonic() + max(10, min(300, int(duration_s)))
            self.current_state_id = sid
            self.pending_state_id = sid
            self.pending_ticks = cfg.STATE_DEBOUNCE_TICKS
        snap = self.step_once(force_emit=True)
        return {"ok": True, "simulation_active": True, "state_id": sid, "state_name": snap["state_name"], "display_name": snap["display_name"], "snapshot": snap}

    def stop_simulation(self) -> dict:
        with self.lock:
            self.sim_state_id = None
            self.sim_until = 0.0
            self.manual_override = None
            self.pending_ticks = 0
        snap = self.step_once()
        return {"ok": True, "simulation_active": False, "live_state": snap.get("state_name", "CALM_STEADY")}

    def request_calibration(self):
        self.cal_requested.set()
        return {"ok": True, "message": "MPU calibration triggered (keep hands still briefly)."}

    def get_snapshot(self):
        with self.lock:
            return dict(self.latest_snapshot)

    # ------------------------------------------------------------------
    # Single Inference Step & Background Loop
    # ------------------------------------------------------------------
    def step_once(self, force_emit: bool = False):
        now = time.monotonic()
        event_to_emit = None
        record_src = None

        with self.lock:
            if self.sim_state_id is not None and now >= self.sim_until:
                self.sim_state_id = None; self.sim_until = 0.0; self.pending_ticks = 0
            if self.manual_override is not None and now >= self.manual_override["until"]:
                self.manual_override = None; self.pending_ticks = 0

            manual_active = self.manual_override is not None
            sim_active = self.sim_state_id is not None
            override = manual_active or sim_active

            vm = self.voice_analyzer.get_metrics()
            mpu_a_feats = None
            mpu_b_feats = None
            mpu_a_rms = 0.0
            imu_real = override
            bpm_real = override
            spo2_real = override
            voice_real = override
            voice_spk_real = override
            if manual_active:
                mo = self.manual_override
                g_rms, hp_rms, a_rms = mo["gyro_rms_dps"], mo["gyro_hp_rms_dps"], mo["dyn_accel_rms_g"]
                freq, g_rat, t_rat = mo["dominant_freq_hz"], mo["gesture_band_ratio"], mo["tremor_band_ratio"]
                bpm, spo2 = mo["bpm"], mo["spo2_pct"]
                vdb, phz, pcv = mo["voice_db"], mo["pitch_hz"], mo["pitch_cv"]
                rem = max(0, int(mo["until"] - now))
                mpu_a_rms = g_rms
                mpu_b_rms = round(g_rms * 0.92, 3)
            elif sim_active:
                g_rms, hp_rms, a_rms, freq, g_rat, t_rat, bpm, spo2, vdb, phz, pcv = self._draw_simulated(self.sim_state_id)
                rem = max(0, int(self.sim_until - now))
                mpu_a_rms = g_rms
                mpu_b_rms = round(g_rms * self.sim_rng.uniform(0.84, 1.05), 3)
            else:
                mpu_a_feats = self._compute_imu_features(self.mpu_a_win) if self.mpu_a_online else None
                mpu_b_feats = self._compute_imu_features(self.mpu_b_win) if self.mpu_b_online else None
                if mpu_a_feats is not None:
                    g_rms, hp_rms, a_rms, freq, g_rat, t_rat = mpu_a_feats
                elif mpu_b_feats is not None:
                    g_rms, hp_rms, a_rms, freq, g_rat, t_rat = mpu_b_feats
                else:
                    g_rms, hp_rms, a_rms, freq, g_rat, t_rat = (
                        float(self.cal.get("gyro_rms_base", 0.39)),
                        float(self.cal.get("gyro_hp_base", 0.26)),
                        float(self.cal.get("dyn_accel_base", 0.0069)),
                        1.0, 0.25, 0.25,
                    )
                mpu_a_rms = mpu_a_feats[0] if mpu_a_feats is not None else 0.0
                mpu_b_rms = mpu_b_feats[0] if mpu_b_feats is not None else 0.0
                imu_real = bool(self.mpu_a_online or self.mpu_b_online)
                bpm_real = bool(self.max_online and self.finger_present and self.live_bpm is not None)
                spo2_real = bool(self.max_online and self.finger_present and self.live_spo2 is not None)
                voice_real = bool(self.mic_online and self.voice_stream_active and vm.get("audio_active", False))
                voice_spk_real = bool(voice_real and vm.get("is_speaking", False))
                bpm = float(self.live_bpm) if bpm_real else float(self.cal.get("bpm_base", 75.0))
                spo2 = float(self.live_spo2) if spo2_real else float(self.cal.get("spo2_base", 98.0))
                vdb = float(vm["voice_db"]) if voice_real else float(self.cal.get("voice_db_base", -18.0))
                phz = float(vm["pitch_hz"]) if voice_spk_real else float(self.cal.get("pitch_hz_base", 155.0))
                pcv = float(vm["pitch_cv"]) if voice_spk_real else float(self.cal.get("pitch_cv_base", 0.10))
                rem = 0

            x_vals = (g_rms, hp_rms, a_rms, freq, g_rat, t_rat, bpm, vdb, pcv)
            probs, inf_ms = self._predict_probs(x_vals)
            raw_sid = int(np.argmax(probs))
            conf = round(float(probs[raw_sid]), 4)

            prev_sid = self.current_state_id
            if override:
                self.current_state_id = raw_sid
                self.pending_state_id = raw_sid
                self.pending_ticks = cfg.STATE_DEBOUNCE_TICKS
            else:
                if raw_sid == self.pending_state_id:
                    self.pending_ticks += 1
                else:
                    self.pending_state_id = raw_sid
                    self.pending_ticks = 1
                if self.pending_ticks >= cfg.STATE_DEBOUNCE_TICKS:
                    self.current_state_id = raw_sid

            info = self.meta[str(self.current_state_id)]
            guid = STATE_GUIDANCE.get(self.current_state_id, STATE_GUIDANCE[0])

            # Composite metrics for sleek dashboard KPIs
            tremor_risk = round(min(100.0, (probs[5] * 45.0 + probs[6] * 82.0 + probs[7] * 100.0)), 1)
            steadiness = round(max(0.0, min(100.0, 100.0 - tremor_risk * 0.85)), 1)
            voice_conf = round(max(20.0, min(98.0, 96.0 - max(0.0, (-22.0 - vdb) * 1.9) - max(0.0, (pcv - 0.14) * 120.0))), 1)
            pulse_score = 92.0 if 58 <= bpm <= 100 else max(35.0, 92.0 - (bpm - 100.0) * 0.9)
            pres_conf = round(0.45 * voice_conf + 0.35 * steadiness + 0.20 * pulse_score, 1)
            sym = round(max(0.0, min(100.0, 100.0 - abs(mpu_a_rms - mpu_b_rms) / max(8.0, mpu_a_rms + mpu_b_rms) * 100.0)), 1) if (override or (self.mpu_a_online and self.mpu_b_online)) else None

            prob_map = {self.meta[str(i)]["state_name"]: round(float(probs[i]) * 100.0, 1) for i in range(len(probs))}
            wave_pt = round(math.sin(now * 2.0 * math.pi * (bpm / 60.0)) * 28.0, 2) if override else (list(self.ppg_wave)[-1] if (self.max_online and self.finger_present and self.ppg_wave) else 0.0)

            snap = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "coach_mode": self.coach_mode,
                "target_lang": self.target_lang,
                "native_lang": self.native_lang,
                "simulation_active": sim_active,
                "manual_active": manual_active,
                "remaining_s": rem,
                "state_id": self.current_state_id,
                "state_name": info["state_name"],
                "display_name": info["display_name"],
                "alert_level": info["alert_level"],
                "level": guid["level"],
                "is_alert": guid["is_alert"],
                "confidence": conf,
                "inference_ms": inf_ms,
                "class_probabilities": prob_map,
                "advice": info["advice"],
                "safety_steps": guid["steps"],
                "tip": guid["tip"],
                "gyro_rms_dps": round(g_rms, 2),
                "mpu_b_gyro_dps": round(mpu_b_rms, 2),
                "gyro_hp_rms_dps": round(hp_rms, 2),
                "dyn_accel_rms_g": round(a_rms, 4),
                "dominant_freq_hz": round(freq, 2),
                "gesture_band_ratio": round(g_rat, 3),
                "tremor_band_ratio": round(t_rat, 3),
                "bpm": round(bpm, 1),
                "spo2_pct": round(spo2, 1),
                "ppg_wave": wave_pt,
                "voice_db": round(vdb, 1),
                "pitch_hz": round(phz, 1),
                "pitch_cv": round(pcv, 3),
                "voice_confidence": voice_conf,
                "hand_steadiness": steadiness,
                "tremor_risk_pct": tremor_risk,
                "presentation_confidence": pres_conf,
                "bilateral_symmetry": sym,
                "mpu_a_online": self.mpu_a_online,
                "mpu_b_online": self.mpu_b_online,
                "max_online": self.max_online,
                "max_chip": self.max_chip,
                "finger_present": self.finger_present,
                "mpu_a_addr": f"0x{cfg.MPU_A_ADDR:02X}",
                "mpu_b_addr": f"0x{cfg.MPU_B_ADDR:02X}",
                "max_addr": f"0x{cfg.MAX_ADDR:02X}",
                "mpu_a_who": self.mpu_a_who,
                "mpu_b_who": self.mpu_b_who,
                "max_part_id": self.max_part_id,
                "mpu_a_cal": self.mpu_a_cal.get("status", "pending"),
                "mpu_b_cal": self.mpu_b_cal.get("status", "pending"),
                "imu_is_real": bool(imu_real),
                "mpu_a_gyro_dps": round(mpu_a_rms, 2) if (override or self.mpu_a_online) else 0.0,
                "mpu_a_hp_dps": round(mpu_a_feats[1], 2) if mpu_a_feats else (round(hp_rms, 2) if override else 0.0),
                "mpu_a_accel_g": round(mpu_a_feats[2], 4) if mpu_a_feats else (round(a_rms, 4) if override else 0.0),
                "mpu_a_freq_hz": round(mpu_a_feats[3], 2) if mpu_a_feats else (round(freq, 2) if override else 0.0),
                "mpu_b_hp_dps": round(mpu_b_feats[1], 2) if mpu_b_feats else (round(hp_rms * 0.9, 2) if override else 0.0),
                "mpu_b_accel_g": round(mpu_b_feats[2], 4) if mpu_b_feats else (round(a_rms * 0.92, 4) if override else 0.0),
                "mpu_b_freq_hz": round(mpu_b_feats[3], 2) if mpu_b_feats else (round(freq, 2) if override else 0.0),
                "live_ir": int(self.live_ir) if self.max_online else 0,
                "live_red": int(self.live_red) if self.max_online else 0,
                "bpm_is_real": bool(bpm_real),
                "spo2_is_real": bool(spo2_real),
                "bpm_display": round(bpm, 1) if bpm_real else None,
                "spo2_display": round(spo2, 1) if spo2_real else None,
                "voice_is_real": bool(voice_real),
                "voice_speaking_real": bool(voice_spk_real),
                "voice_db_display": round(vdb, 1) if voice_real else None,
                "pitch_hz_display": round(phz, 1) if voice_spk_real else None,
                "voice_conf_display": voice_conf if voice_real else None,
                "pitch_cv_display": round(pcv, 3) if voice_spk_real else None,
                "mic_online": bool(self.mic_online),
                "speaker_online": bool(self.speaker_online),
                "mic_name": self.mic_name,
                "speaker_name": self.speaker_name,
                "voice_stream_active": bool(self.voice_stream_active),
            }
            self.latest_snapshot = snap

            if force_emit and self.current_state_id >= 2:
                event_to_emit = ("SIM_STARTED", dict(snap))
            elif (not override) and self.current_state_id != prev_sid:
                if self.current_state_id >= 2:
                    event_to_emit = ("STATE_ALERT", dict(snap))
                elif prev_sid >= 2:
                    event_to_emit = ("RETURN_CALM", dict(snap))

            if force_emit:
                record_src = "MANUAL" if manual_active else "SIMULATION"
            elif self.current_state_id != prev_sid:
                record_src = "LIVE"

        # Atomic JSON snapshot & runtime CSV log
        try:
            tmp = cfg.STATE_JSON_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            tmp.replace(cfg.STATE_JSON_PATH)
        except OSError:
            pass

        if record_src and callable(self.on_state_recorded):
            try:
                self.on_state_recorded(dict(snap), record_src)
            except Exception:
                pass
        if event_to_emit and callable(self.on_event):
            try:
                self.on_event(event_to_emit[0], event_to_emit[1])
            except Exception:
                pass
        return snap

    def _poll_command_file(self):
        if not cfg.COMMAND_JSON_PATH.exists():
            return
        try:
            cmd = json.loads(cfg.COMMAND_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            cmd = {}
        finally:
            cfg.COMMAND_JSON_PATH.unlink(missing_ok=True)
        act = str(cmd.get("action") or "").lower()
        if act == "simulate":
            self.start_simulation(cmd.get("state", 0), cmd.get("duration", 60))
        elif act == "stop_simulation":
            self.stop_simulation()

    def _loop(self):
        tick = 0
        while self.running:
            t0 = time.monotonic()
            self._poll_command_file()
            snap = self.step_once()
            tick += 1
            if tick % 10 == 0:
                try:
                    fields = ["timestamp", "state_name", "confidence", "inference_ms", "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g", "dominant_freq_hz", "bpm", "spo2_pct", "voice_db", "pitch_hz", "presentation_confidence"]
                    need_hdr = not self._csv_ready and not cfg.RUNTIME_LOG_CSV.exists()
                    with cfg.RUNTIME_LOG_CSV.open("a", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=fields)
                        if need_hdr: w.writeheader()
                        w.writerow({k: snap.get(k, "") for k in fields})
                    self._csv_ready = True
                except OSError:
                    pass
            time.sleep(max(0.05, cfg.LOOP_INTERVAL_S - (time.monotonic() - t0)))

    def start(self):
        self.load_artifacts()
        self.running = True
        if self.enable_sensors and SMBus is not None:
            self._sensor_thread = threading.Thread(target=self._sensor_loop, name="NextronicI2C", daemon=True)
            self._sensor_thread.start()
        self.step_once()
        self._thread = threading.Thread(target=self._loop, name="NextronicEngine", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        for th in (self._thread, self._sensor_thread):
            if th and th.is_alive():
                th.join(timeout=2.0)
