"""Clean HTTP Dashboard, Real-Time WebSocket, AI Results Gallery & Excel Export for Nextronic / Speak."""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import mimetypes
import re
import socket
import threading
import zlib
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import config as cfg
import memory_store

try:
    import websockets
except ImportError:
    websockets = None

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
except ImportError:
    openpyxl = None

try:
    from pypdf import PdfReader as PyPdfReader
except ImportError:
    PyPdfReader = None

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = types = None


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "raspberrypi.local"


def _read_csv_matrix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_ai_reports_payload() -> dict[str, Any]:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sp = cfg.REPORTS_DIR / "metrics_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    images, files = [], []
    for p in sorted(cfg.REPORTS_DIR.iterdir()):
        if not p.is_file() or p.suffix == ".zip":
            continue
        info = {
            "name": p.name,
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "url": f"/reports/{p.name}",
            "download_url": f"/reports/{p.name}?download=1",
            "ext": p.suffix.lower(),
        }
        files.append(info)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            title = p.stem.split("_", 1)[-1].replace("_", " ").title()
            images.append({**info, "title": title})
    return {
        "summary": summary,
        "cm_8class": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_8class.csv"),
        "cm_binary": _read_csv_matrix(cfg.REPORTS_DIR / "confusion_matrix_binary.csv"),
        "classification_report": _read_csv_matrix(cfg.REPORTS_DIR / "classification_report.csv"),
        "images": images,
        "files": files,
    }


def _extract_pdf_text(raw_bytes: bytes, filename: str) -> str:
    if filename.lower().endswith((".txt", ".md")):
        return raw_bytes.decode("utf-8", errors="replace")
    if PyPdfReader is not None:
        try:
            reader = PyPdfReader(io.BytesIO(raw_bytes))
            txt = "\n".join((p.extract_text() or "") for p in reader.pages[:50]).strip()
            if txt:
                return txt
        except Exception:
            pass
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, flags=re.S):
        try:
            dec = zlib.decompress(m.group(1))
        except Exception:
            dec = m.group(1)
        for tm in re.finditer(rb"\(([^()]{2,200})\)", dec):
            s = re.sub(r"\\([()\\])", r"\1", tm.group(1).decode("latin-1", errors="ignore"))
            if any(c.isalpha() for c in s):
                chunks.append(s)
    return " ".join(chunks) if chunks else raw_bytes.decode("utf-8", errors="ignore")


def analyze_pdf_sync(raw_bytes: bytes, filename: str, engine) -> dict[str, Any]:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:120] or "study.pdf"
    (cfg.UPLOADS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}").write_bytes(raw_bytes)
    text = _extract_pdf_text(raw_bytes, safe_name)
    clean = re.sub(r"\s+", " ", text).strip()
    vocab = []
    summary = clean[:400]
    key = cfg.load_api_key()
    if key and genai is not None and len(clean) >= 20:
        try:
            client = genai.Client(api_key=key)
            prompt = (
                f"Extract 12-20 useful {engine.target_lang} study terms (meanings in {engine.native_lang}) "
                f"and a short summary from this PDF text. Return JSON only: "
                '{"summary":"...","vocabulary":[{"word":"...","meaning":"...","example":"...","needs_review":true}]}\n\n'
                + clean[:12000]
            )
            resp = client.models.generate_content(
                model=cfg.GEMINI_ANALYSIS_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.15),
            )
            raw_j = (resp.text or "").strip()
            s_i, e_i = raw_j.find("{"), raw_j.rfind("}")
            if s_i >= 0 and e_i > s_i:
                parsed = json.loads(raw_j[s_i:e_i + 1])
                vocab = parsed.get("vocabulary") or []
                summary = str(parsed.get("summary") or summary).strip()
            client.close()
        except Exception:
            pass
    if not vocab:
        stop = {"the", "and", "for", "that", "with", "this", "from", "have", "were", "been", "their", "which"}
        freq = {}
        for tok in re.findall(r"[A-Za-z]{5,24}", clean):
            low = tok.lower()
            if low not in stop:
                freq[low] = freq.get(low, 0) + 1
        vocab = [{"word": w, "meaning": f"From {safe_name}", "example": "", "needs_review": True} for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:15]]
    added = memory_store.add_vocabulary_items(vocab, source_doc=safe_name, target_lang=engine.target_lang, native_lang=engine.native_lang)
    memory_store.save_uploaded_document(safe_name, engine.target_lang, engine.native_lang, len(clean.split()), summary, added)
    return {"filename": safe_name, "extracted_words_count": added, "summary": summary}


def build_excel_bytes(app) -> tuple[str, bytes]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    db = memory_store.get_full_dashboard_state()
    tel = memory_store.get_daily_telemetry(limit=3000)
    reports = load_ai_reports_payload()
    snap = app.engine.get_snapshot()

    if openpyxl is None:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Timestamp", "Mode", "GyroRMS", "BPM", "SpO2", "PitchHz", "VoiceConf", "Steadiness", "TremorRisk", "PresConf"])
        for r in tel:
            w.writerow([r["created_at"], r["mode"], r["mpu_a_gyro_dps"], r["bpm"], r["spo2"], r["pitch_hz"], r["voice_confidence"], r["hand_steadiness"], r["tremor_risk_pct"], r["presentation_confidence"]])
        return f"{cfg.BRAND_NAME}_Report_{stamp}.csv", buf.getvalue().encode("utf-8-sig")

    wb = openpyxl.Workbook()
    hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=11)
    title_font = Font(color="0F172A", bold=True, size=14)
    ok_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    warn_fill = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    thin = Border(left=Side(style="thin", color="CBD5E1"), right=Side(style="thin", color="CBD5E1"), top=Side(style="thin", color="CBD5E1"), bottom=Side(style="thin", color="CBD5E1"))

    def style_hdr(ws, ri, cols):
        for ci, h in enumerate(cols, 1):
            c = ws.cell(row=ri, column=ci, value=h)
            c.fill = hdr_fill; c.font = hdr_font; c.border = thin
            c.alignment = Alignment(horizontal="center", vertical="center")

    def auto_fit(ws):
        for col in ws.columns:
            ml = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max(ml + 4, 13), 46)

    # Sheet 1: Executive Summary
    ws1 = wb.active; ws1.title = "Executive_Summary"
    ws1["A1"] = f"{cfg.BRAND_NAME.upper()} — Smart Presentation, Language & Biometric ML Report"
    ws1["A1"].font = title_font
    ws1["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Mode: {snap.get('coach_mode')} | State: {snap.get('state_name')}"
    style_hdr(ws1, 4, ["Metric", "Value", "Notes"])
    rep_s = reports.get("summary") or {}
    m8 = rep_s.get("metrics_8class") or {}
    mb = rep_s.get("metrics_binary") or {}
    for ri, row in enumerate([
        ("8-Class Model Accuracy", f"{float(m8.get('accuracy', 0))*100:.2f}%" if m8 else "N/A", "Held-out synthetic benchmark (n=60,000)"),
        ("Macro F1 / ROC-AUC", f"{m8.get('macro_f1', 'N/A')} / {m8.get('macro_roc_auc', 'N/A')}", "8-state RandomForestClassifier"),
        ("Binary Accuracy (Positive vs Alert)", f"{float(mb.get('accuracy', 0))*100:.2f}%" if mb else "N/A", f"Brier={mb.get('brier_score', 'N/A')}"),
        ("Edge Inference Response Time", f"{rep_s.get('fast_inference_ms', 'N/A')} ms/sample", f"Compiled Fast-Forest (sklearn: {rep_s.get('sklearn_inference_ms', 'N/A')} ms)"),
        ("Vocabulary Mastered", f"{db['improvement']['vocab_mastered']} / {db['improvement']['vocab_total']}", f"{db['improvement']['vocab_mastery_pct']}% mastery"),
        ("Total Sessions / Messages", f"{db['stats']['sessions']} / {db['stats']['messages']}", "Stored in local SQLite"),
        ("Telemetry Rows Logged", len(tel), "Persistent background monitoring"),
    ], 5):
        for ci, v in enumerate(row, 1):
            ws1.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws1)

    # Sheet 2: Vocabulary Bank
    ws2 = wb.create_sheet("Vocabulary_Bank")
    style_hdr(ws2, 1, ["Word", "Meaning", "Example", "Source", "Status", "Seen"])
    for ri, w_item in enumerate(db["vocabulary"], 2):
        st_txt = "To Review" if w_item["needs_review"] else "Mastered"
        for ci, v in enumerate([w_item["word"], w_item["meaning"], w_item["example"], w_item.get("source_doc") or "Session", st_txt, w_item["times_seen"]], 1):
            c = ws2.cell(row=ri, column=ci, value=v); c.border = thin
            c.fill = warn_fill if w_item["needs_review"] else ok_fill
    auto_fit(ws2)

    # Sheet 3: Telemetry Log
    ws3 = wb.create_sheet("Live_Telemetry_Log")
    style_hdr(ws3, 1, ["Timestamp", "Mode", "MPU-A Gyro", "MPU-A Accel", "BPM", "SpO2", "Pitch Hz", "Voice dB", "Voice Conf%", "Steadiness%", "Tremor Risk%", "Pres Conf%", "Status"])
    for ri, r in enumerate(tel, 2):
        vals = [r["created_at"], r["mode"], r["mpu_a_gyro_dps"], r["mpu_a_rms_g"], r["bpm"], r["spo2"], r["pitch_hz"], r["voice_db"], r["voice_confidence"], r["hand_steadiness"], r["tremor_risk_pct"], r["presentation_confidence"], r["status"]]
        for ci, v in enumerate(vals, 1):
            ws3.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws3)

    # Sheet 4: Classification Report
    ws4 = wb.create_sheet("AI_Classification_Report")
    cr = reports.get("classification_report") or {}
    if cr.get("headers"):
        style_hdr(ws4, 1, cr["headers"])
        for ri, row in enumerate(cr["rows"], 2):
            for ci, v in enumerate(row, 1):
                ws4.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws4)

    # Sheet 5: 8-Class Confusion Matrix
    ws5 = wb.create_sheet("Confusion_Matrix_8Class")
    cm8 = reports.get("cm_8class") or {}
    if cm8.get("headers"):
        style_hdr(ws5, 1, cm8["headers"])
        for ri, row in enumerate(cm8["rows"], 2):
            for ci, v in enumerate(row, 1):
                val = int(v) if ci > 1 and str(v).isdigit() else v
                c = ws5.cell(row=ri, column=ci, value=val); c.border = thin
                if ci > 1 and (ci - 1) == (ri - 1):
                    c.fill = ok_fill
    auto_fit(ws5)

    # Sheet 6: Voice Memory Log
    ws6 = wb.create_sheet("Voice_Memory_Log")
    style_hdr(ws6, 1, ["Timestamp", "Session", "Role", "Transcript"])
    for ri, m in enumerate(db["messages"], 2):
        for ci, v in enumerate([m["created_at"], m["session_id"], m["role"], m["content"]], 1):
            ws6.cell(row=ri, column=ci, value=v).border = thin
    auto_fit(ws6)

    buf = io.BytesIO()
    wb.save(buf)
    return f"{cfg.BRAND_NAME}_Full_Report_{stamp}.xlsx", buf.getvalue()


class NextronicWebPlatform:
    def __init__(self, app, http_port: int = cfg.HTTP_PORT, ws_port: int = cfg.WS_PORT):
        self.app = app
        self.http_port = int(http_port)
        self.ws_port = int(ws_port)
        self.httpd: ThreadingHTTPServer | None = None
        self.ws_clients: set[Any] = set()
        self.telemetry_ring: deque[dict[str, Any]] = deque(maxlen=150)

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if self.app.loop and self.ws_clients:
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.app.loop)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        raw = json.dumps(payload, ensure_ascii=False)
        await asyncio.gather(*(c.send(raw) for c in list(self.ws_clients)), return_exceptions=True)

    def get_full_state(self) -> dict[str, Any]:
        snap = self.app.engine.get_snapshot()
        hist = list(self.telemetry_ring) or memory_store.get_recent_telemetry(limit=120)
        return {
            "brand": {"name": cfg.BRAND_NAME, "badge": cfg.BRAND_BADGE},
            "telemetry": snap,
            "telemetry_history": hist[-120:],
            "states": self.app.engine.list_states(),
            "voice": self.app.get_voice_status(),
            "memory": memory_store.get_full_dashboard_state(),
            "reports": load_ai_reports_payload(),
            "config": self.app.get_public_config(),
            "network": {"ip": get_lan_ip(), "http_port": self.http_port, "ws_port": self.ws_port},
        }

    def execute_command(self, body: dict[str, Any]) -> dict[str, Any]:
        act = str(body.get("action") or "").lower()
        eng = self.app.engine
        if act == "simulate":
            res = eng.start_simulation(body.get("state", 1), body.get("duration", 60))
            if res.get("ok"):
                self.broadcast_threadsafe({"type": "toast", "message": f"Simulation: {res['display_name']}"})
            return res
        if act == "stop_simulation":
            res = eng.stop_simulation()
            self.broadcast_threadsafe({"type": "toast", "message": "Returned to live sensors."})
            return res
        if act == "calibrate":
            return eng.request_calibration()
        if act == "manual_eval":
            return eng.evaluate_manual_readings(body)
        if act == "manual_inject":
            res = eng.inject_manual_readings(body, body.get("duration", 60))
            self.broadcast_threadsafe({"type": "toast", "message": f"Injected live: {res['snapshot']['display_name']}"})
            return res
        if act == "ask_voice":
            txt = str(body.get("text") or "").strip()
            if not txt:
                return {"ok": False, "error": "Empty message"}
            self.app.send_web_prompt(txt)
            return {"ok": True, "message": "Sent to Coach."}
        if act == "wake_voice":
            self.app.request_voice_wake()
            return {"ok": True, "message": "Starting Gemini Live Coach..."}
        if act == "sleep_voice":
            self.app.request_voice_sleep()
            return {"ok": True, "message": "Coach moved to silent standby (quota saved)."}
        if act == "toggle_mute":
            muted = self.app.toggle_mic_mute()
            return {"ok": True, "mic_muted": muted, "message": "Mic Muted" if muted else "Mic Active"}
        return {"ok": False, "error": f"Unknown action '{act}'"}

    def start_http(self) -> None:
        platform = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _cors(self):
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def _send_json(self, obj: Any, code: int = 200):
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self._cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self):
                self.send_response(204); self._cors(); self.end_headers()

            def do_GET(self):
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path in ("/", "/index.html"):
                    idx = cfg.BASE_DIR / "index.html"
                    if idx.exists():
                        data = idx.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self._send_json({"error": "index.html not found"}, 404)
                    return

                if path == "/api/state":
                    self._send_json(platform.get_full_state()); return
                if path == "/api/reports":
                    self._send_json(load_ai_reports_payload()); return
                if path == "/api/memory":
                    self._send_json(memory_store.get_full_dashboard_state()); return
                if path == "/api/export/excel":
                    fname, data = build_excel_bytes(platform.app)
                    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if fname.endswith(".xlsx") else "text/csv"
                    self.send_response(200); self._cors()
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data)
                    return
                if path.startswith("/reports/"):
                    fname = Path(path.split("/reports/", 1)[1]).name
                    fp = (cfg.REPORTS_DIR / fname).resolve()
                    if not fp.exists() or not fp.is_file() or fp.parent != cfg.REPORTS_DIR.resolve():
                        self._send_json({"error": "Report not found"}, 404); return
                    data = fp.read_bytes()
                    mime = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                    self.send_response(200); self._cors()
                    self.send_header("Content-Type", mime)
                    if qs.get("download") == ["1"]:
                        self.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data)
                    return
                self._send_json({"error": "Not found"}, 404)

            def do_POST(self):
                parsed = urlparse(self.path)
                ln = int(self.headers.get("Content-Length", "0") or 0)
                try:
                    raw = self.rfile.read(min(ln, 20 * 1024 * 1024)) if ln > 0 else b"{}"
                    body = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400); return

                if parsed.path == "/api/command":
                    self._send_json(platform.execute_command(body)); return
                if parsed.path == "/api/config":
                    updated = platform.app.update_config(body)
                    platform.broadcast_threadsafe({"type": "config_updated", "config": updated})
                    self._send_json({"ok": True, "config": updated}); return
                if parsed.path == "/api/vocabulary":
                    op = body.get("op", "add")
                    if op == "add":
                        memory_store.add_vocabulary_items([{"word": body.get("word", ""), "meaning": body.get("meaning", ""), "example": body.get("example", ""), "needs_review": True}], target_lang=platform.app.engine.target_lang, native_lang=platform.app.engine.native_lang)
                    elif op == "set_status":
                        memory_store.set_word_status(body.get("id") or body.get("word"), bool(body.get("needs_review", False)))
                    elif op == "delete":
                        memory_store.delete_word(body.get("id") or body.get("word"))
                    platform.broadcast_threadsafe({"type": "memory_update", "memory": memory_store.get_full_dashboard_state()})
                    self._send_json({"ok": True}); return
                if parsed.path == "/api/upload-pdf":
                    b64 = str(body.get("data_base64") or "")
                    if "," in b64 and b64.startswith("data:"):
                        b64 = b64.split(",", 1)[1]
                    raw_b = base64.b64decode(b64)
                    res = analyze_pdf_sync(raw_b, str(body.get("filename") or "study.pdf"), platform.app.engine)
                    platform.broadcast_threadsafe({"type": "memory_update", "memory": memory_store.get_full_dashboard_state(), "toast": f"PDF analyzed (+{res['extracted_words_count']} words)"})
                    self._send_json({"ok": True, "result": res}); return
                self._send_json({"error": "Not found"}, 404)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", self.http_port), Handler)
        threading.Thread(target=self.httpd.serve_forever, name="NextronicHTTP", daemon=True).start()
        print(f"[WEB] Dashboard ready on http://{get_lan_ip()}:{self.http_port}/ (and http://localhost:{self.http_port}/)", flush=True)

    async def _ws_handler(self, websocket) -> None:
        self.ws_clients.add(websocket)
        try:
            await websocket.send(json.dumps({"type": "init", "payload": self.get_full_state()}, ensure_ascii=False))
            async for raw in websocket:
                try:
                    cmd = json.loads(raw)
                except Exception:
                    continue
                res = self.execute_command(cmd)
                await websocket.send(json.dumps({"type": "command_result", "result": res}, ensure_ascii=False))
        except Exception:
            pass
        finally:
            self.ws_clients.discard(websocket)

    async def run_ws_and_broadcaster(self, stop_event: asyncio.Event) -> None:
        async def broadcaster():
            tick = 0
            while not stop_event.is_set():
                await asyncio.sleep(0.5)
                tick += 1
                snap = self.app.engine.get_snapshot()
                if not snap:
                    continue
                compact = {
                    "created_at": snap.get("timestamp", "")[-8:],
                    "state_name": snap.get("state_name", "CALM_STEADY"),
                    "pitch_hz": snap.get("pitch_hz", 0.0),
                    "voice_db": snap.get("voice_db", -18.0),
                    "voice_confidence": snap.get("voice_confidence", 0.0),
                    "hand_steadiness": snap.get("hand_steadiness", 100.0),
                    "tremor_risk_pct": snap.get("tremor_risk_pct", 0.0),
                    "presentation_confidence": snap.get("presentation_confidence", 0.0),
                    "mpu_a_gyro_dps": snap.get("gyro_rms_dps", 0.0),
                    "mpu_b_gyro_dps": snap.get("mpu_b_gyro_dps", 0.0),
                    "bpm": snap.get("bpm", 75.0),
                    "spo2": snap.get("spo2_pct", 98.0),
                    "ppg_wave": snap.get("ppg_wave", 0.0),
                    "mode": snap.get("coach_mode", "combined"),
                    "status": snap.get("state_name", "CALM_STEADY"),
                }
                self.telemetry_ring.append(compact)
                if tick % 10 == 0:
                    try:
                        memory_store.log_telemetry_snapshot(self.app.session_id, {
                            **compact,
                            "mpu_a_rms_g": snap.get("dyn_accel_rms_g", 0.0),
                            "mpu_a_freq_hz": snap.get("dominant_freq_hz", 0.0),
                            "mpu_a_state": snap.get("state_name", "CALM_STEADY"),
                            "mpu_b_rms_g": snap.get("dyn_accel_rms_g", 0.0),
                            "mpu_b_freq_hz": snap.get("dominant_freq_hz", 0.0),
                            "mpu_b_state": snap.get("state_name", "CALM_STEADY"),
                            "ir_raw": snap.get("live_ir", 0), "red_raw": snap.get("live_red", 0),
                        })
                    except Exception:
                        pass
                if self.ws_clients:
                    await self.broadcast({"type": "telemetry", "data": snap, "voice": self.app.get_voice_status()})

        bc_task = asyncio.create_task(broadcaster())
        try:
            if websockets is not None:
                print(f"[WS] Live WebSocket listening on ws://0.0.0.0:{self.ws_port}", flush=True)
                async with websockets.serve(self._ws_handler, "0.0.0.0", self.ws_port, ping_interval=20, ping_timeout=20):
                    await stop_event.wait()
            else:
                await stop_event.wait()
        finally:
            bc_task.cancel()
            await asyncio.gather(bc_task, return_exceptions=True)

    def stop_http(self) -> None:
        if self.httpd is not None:
            try:
                self.httpd.shutdown(); self.httpd.server_close()
            except Exception:
                pass
