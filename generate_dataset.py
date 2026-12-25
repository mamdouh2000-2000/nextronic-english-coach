import argparse
import csv
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import config as cfg

HEADERS = [
    "timestamp", "data_source", "state_id", "state_name", "label",
    "alert_level", "voice_tone",
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "gesture_band_ratio", "tremor_band_ratio",
    "bpm", "spo2_pct", "voice_db", "pitch_hz", "pitch_cv",
]

# 8 Logical Educational Presentation & Biometric States (1 Normal + 7 distinct states)
# Binary label: 0 = Healthy / Positive Delivery (CALM_STEADY, EXPRESSIVE_GESTURE)
#               1 = Coaching Cue / Alert Needed (states 2..7)
# alert_level:  0 = None, 1 = Gentle Cue, 2 = Urgent Grounding / Reset
# Tuple: (id, name, binary_label, alert_lvl, tone,
#         gyro_rms, hp_rms, dyn_acc, dom_freq, g_ratio, t_ratio,
#         bpm, spo2, voice_db, pitch_hz, pitch_cv, title, advice)
STATES = [
    (
        0, "CALM_STEADY", 0, 0, "calm",
        (0.10, 2.40), (0.08, 1.45), (0.002, 0.028), (0.2, 6.0), (0.10, 0.48), (0.10, 0.48),
        (60.0, 90.0), (96.0, 99.8), (-24.0, -11.0), (110.0, 225.0), (0.04, 0.15),
        "Calm & Steady",
        "Composed posture, steady vocal tone, and relaxed pulse. Keep speaking naturally.",
    ),
    (
        1, "EXPRESSIVE_GESTURE", 0, 0, "calm",
        (8.0, 38.0), (1.0, 5.4), (0.06, 0.24), (0.4, 2.45), (0.52, 0.94), (0.04, 0.28),
        (64.0, 96.0), (95.8, 99.8), (-22.0, -9.5), (120.0, 250.0), (0.07, 0.18),
        "Expressive Gesture",
        "Great deliberate presentation gestures (0.4-2.5 Hz) paired with clear vocal projection!",
    ),
    (
        2, "ORDINARY_MOVEMENT", 1, 1, "advisory",
        (28.0, 82.0), (3.0, 10.5), (0.14, 0.44), (0.8, 2.95), (0.28, 0.62), (0.08, 0.30),
        (70.0, 104.0), (95.0, 99.5), (-28.0, -12.0), (115.0, 240.0), (0.08, 0.22),
        "Large Arm Movement",
        "Frequent wide movement (e.g., adjusting notes/posture). Keep hands centered in the presentation frame.",
    ),
    (
        3, "SOFT_HESITANT_VOICE", 1, 1, "advisory",
        (0.15, 5.50), (0.10, 2.20), (0.003, 0.045), (0.3, 4.5), (0.10, 0.45), (0.10, 0.45),
        (72.0, 102.0), (95.2, 99.6), (-48.0, -29.0), (95.0, 270.0), (0.20, 0.42),
        "Soft / Hesitant Voice",
        "Voice volume dropped or pitch fluctuated. Pause briefly, project to the back row, and slow your pace.",
    ),
    (
        4, "ELEVATED_PULSE", 1, 1, "advisory",
        (0.40, 10.50), (0.25, 3.80), (0.005, 0.075), (0.5, 4.2), (0.15, 0.55), (0.10, 0.40),
        (106.0, 136.0), (94.0, 99.2), (-29.0, -13.0), (135.0, 275.0), (0.13, 0.28),
        "Elevated Heart Rate",
        "Experimental optical pulse is elevated while hands stay mostly calm. Take a slow 4-second inhale and exhale.",
    ),
    (
        5, "MICRO_TREMOR_MILD", 1, 1, "advisory",
        (4.5, 16.5), (3.1, 10.5), (0.026, 0.115), (3.0, 8.8), (0.10, 0.38), (0.42, 0.78),
        (76.0, 112.0), (94.8, 99.5), (-32.0, -15.0), (125.0, 260.0), (0.11, 0.26),
        "Mild Repetitive Motion",
        "Subtle 3-9 Hz repetitive wrist motion detected. Loosen your grip and rest your wrist neutrally.",
    ),
    (
        6, "RAPID_SHAKE_TENSION", 1, 2, "urgent",
        (16.0, 52.0), (11.0, 34.0), (0.10, 0.38), (3.8, 11.5), (0.04, 0.26), (0.56, 0.94),
        (98.0, 138.0), (93.0, 99.0), (-36.0, -17.0), (145.0, 300.0), (0.19, 0.38),
        "Rapid Hand Shaking",
        "Sustained rapid oscillation (3.8-11.5 Hz) with raised pulse. Pause, lower your shoulders, and reset your stance.",
    ),
    (
        7, "CRITICAL_OVERLOAD", 1, 2, "urgent",
        (36.0, 105.0), (26.0, 68.0), (0.26, 0.72), (4.2, 12.2), (0.02, 0.20), (0.64, 0.97),
        (128.0, 172.0), (89.5, 97.5), (-48.0, -24.0), (165.0, 330.0), (0.28, 0.52),
        "High Stress Overload",
        "Severe combined spike (rapid shake + high pulse + strained voice). Stop briefly, breathe deeply, and drink water.",
    ),
]


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def draw(rng, lo, hi, abs_lo, abs_hi):
    if rng.random() < 0.86:
        val = rng.uniform(lo, hi)
    else:
        val = rng.gauss(0.5 * (lo + hi), max(0.005, 0.33 * (hi - lo)))
    return clamp(val, abs_lo, abs_hi)


def extract_window_feats(times, accels, gyros, bpms=None):
    t = np.asarray(times, dtype=np.float64)
    a = np.asarray(accels, dtype=np.float64)
    g = np.asarray(gyros, dtype=np.float64)
    dur = max(0.2, float(t[-1] - t[0]))
    fs = max(10.0, len(t) / dur)
    dyn_a = a - np.mean(a, axis=0, keepdims=True)
    g_mean_norm = float(np.linalg.norm(np.mean(g, axis=0)))
    g_corr = g - np.median(g, axis=0, keepdims=True) if g_mean_norm < 5.0 else g

    dt = 1.0 / fs
    lp_alpha = math.exp(-2.0 * math.pi * 2.0 * dt)
    lp = np.zeros_like(g_corr)
    lp[0] = g_corr[0]
    for i in range(1, len(g_corr)):
        lp[i] = lp_alpha * lp[i - 1] + (1.0 - lp_alpha) * g_corr[i]
    hp = g_corr - lp

    gyro_mag = np.linalg.norm(g_corr, axis=1)
    dyn_mag = np.linalg.norm(dyn_a, axis=1)
    hp_mag = np.linalg.norm(hp, axis=1)

    axis = int(np.argmax(np.var(g_corr, axis=0)))
    sig = g_corr[:, axis] - float(np.mean(g_corr[:, axis]))
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    total_pwr = float(np.sum(spec[1:])) + 1e-9
    g_ratio = float(min(1.0, max(0.0, np.sum(spec[(freqs >= 0.4) & (freqs <= 2.5)]) / total_pwr)))
    t_mask = (freqs >= 3.0) & (freqs <= 12.0)
    t_ratio = float(min(1.0, max(0.0, np.sum(spec[t_mask]) / total_pwr)))
    if np.any(t_mask) and t_ratio > 0.25 and float(np.max(spec[t_mask])) > 1e-6:
        dom_f = float(freqs[t_mask][int(np.argmax(spec[t_mask]))])
    elif len(freqs) > 1:
        dom_f = float(freqs[1:][int(np.argmax(spec[1:]))])
    else:
        dom_f = 0.0

    valid_bpm = [float(b) for b in (bpms or []) if b is not None and 45.0 <= float(b) <= 190.0]
    return {
        "gyro_rms_dps": round(float(np.sqrt(np.mean(gyro_mag ** 2))), 4),
        "gyro_hp_rms_dps": round(float(np.sqrt(np.mean(hp_mag ** 2))), 4),
        "dyn_accel_rms_g": round(float(np.sqrt(np.mean(dyn_mag ** 2))), 5),
        "dominant_freq_hz": round(dom_f, 3),
        "gesture_band_ratio": round(g_ratio, 4),
        "tremor_band_ratio": round(t_ratio, 4),
        "bpm": round(float(np.median(valid_bpm)), 1) if valid_bpm else None,
    }


def load_real_windows(logs_dir: Path, window_samples: int = 100):
    real_rows = []
    if not logs_dir.is_dir():
        return real_rows
    for jf in sorted(logs_dir.glob("*.jsonl")):
        try:
            lines = [json.loads(ln) for ln in jf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        except Exception:
            continue
        if len(lines) < window_samples:
            continue
        for start in range(0, len(lines) - window_samples + 1, window_samples):
            chunk = lines[start : start + window_samples]
            try:
                times = [float(c["time"]) for c in chunk]
                accels, gyros, bpms = [], [], []
                for c in chunk:
                    if "accel_g" in c and "gyro_dps" in c:
                        accels.append(c["accel_g"]); gyros.append(c["gyro_dps"])
                    elif isinstance(c.get("mpu_a"), dict):
                        accels.append(c["mpu_a"]["accel_g"]); gyros.append(c["mpu_a"]["gyro_dps"])
                    bpms.append(c.get("ppg_bpm_estimate") if c.get("ppg_bpm_estimate") is not None else c.get("bpm"))
                if len(accels) < window_samples:
                    continue
            except Exception:
                continue
            wf = extract_window_feats(times, accels, gyros, bpms)
            wf["timestamp"] = datetime.fromtimestamp(times[0]).isoformat(timespec="milliseconds") if times[0] > 1e9 else datetime.now().isoformat(timespec="milliseconds")
            wf["file"] = jf.name
            real_rows.append(wf)
    return real_rows


def main():
    ap = argparse.ArgumentParser(description="Nextronic / Speak 8-State 300k Dataset Builder")
    ap.add_argument("--per-class", type=int, default=37500, help="Synthetic rows per state (37500 x 8 = 300000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-real", action="store_true", help="Skip merging real sensor_logs/*.jsonl windows")
    args = ap.parse_args()

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Save rich metadata used by core_engine.py, train_model.py, and index.html
    meta = {
        str(s[0]): {
            "state_id": s[0],
            "state_name": s[1],
            "binary_label": s[2],
            "alert_level": s[3],
            "voice_tone": s[4],
            "gyro_rms_range": list(s[5]),
            "gyro_hp_rms_range": list(s[6]),
            "dyn_accel_range": list(s[7]),
            "dominant_freq_range": list(s[8]),
            "gesture_ratio_range": list(s[9]),
            "tremor_ratio_range": list(s[10]),
            "bpm_range": list(s[11]),
            "spo2_range": list(s[12]),
            "voice_db_range": list(s[13]),
            "pitch_hz_range": list(s[14]),
            "pitch_cv_range": list(s[15]),
            "display_name": s[16],
            "advice": s[17],
        }
        for s in STATES
    }
    cfg.META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Build/refresh real calibration baseline from sensor_logs/*.jsonl (and optional real CSV)
    real_wins = [] if args.skip_real else load_real_windows(cfg.SENSOR_LOGS_DIR, window_samples=100)
    steady_real = [w for w in real_wins if w["gyro_rms_dps"] < 2.5 and w["dyn_accel_rms_g"] < 0.025]
    if steady_real:
        g_vals = [w["gyro_rms_dps"] for w in steady_real]
        hp_vals = [w["gyro_hp_rms_dps"] for w in steady_real]
        a_vals = [w["dyn_accel_rms_g"] for w in steady_real]
        cal = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "normal_windows": len(steady_real),
            "gyro_rms_base": round(float(np.mean(g_vals)), 4),
            "gyro_rms_std": round(float(np.std(g_vals)), 4),
            "gyro_hp_base": round(float(np.mean(hp_vals)), 4),
            "dyn_accel_base": round(float(np.mean(a_vals)), 5),
            "dyn_accel_std": round(float(np.std(a_vals)), 5),
            "bpm_base": 75.0,
            "spo2_base": 98.0,
            "voice_db_base": -18.0,
            "pitch_hz_base": 155.0,
            "pitch_cv_base": 0.10,
            "max30100_ir_threshold": cfg.MAX30100_IR_THRESH,
            "max30100_red_threshold": cfg.MAX30100_RED_THRESH,
        }
    else:
        cal = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "normal_windows": 0,
            "gyro_rms_base": 0.39,
            "gyro_rms_std": 0.35,
            "gyro_hp_base": 0.26,
            "dyn_accel_base": 0.0069,
            "dyn_accel_std": 0.0034,
            "bpm_base": 75.0,
            "spo2_base": 98.0,
            "voice_db_base": -18.0,
            "pitch_hz_base": 155.0,
            "pitch_cv_base": 0.10,
            "max30100_ir_threshold": cfg.MAX30100_IR_THRESH,
            "max30100_red_threshold": cfg.MAX30100_RED_THRESH,
        }
    cfg.CAL_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")

    counts = {}
    t0 = datetime(2026, 12, 22, 0, 0, 0)
    tick = 0

    with cfg.DATASET_CSV_PATH.open("w", encoding="utf-8", newline="", buffering=1024 * 1024) as f:
        w = csv.writer(f)
        w.writerow(HEADERS)

        # 1) Merge real hardware windows from sensor_logs/*.jsonl (tagged hybrid_real_imu)
        #    Voice & missing BPM values are populated from calibrated baseline, strictly held out from training!
        n_real_norm = 0
        n_real_tremor = 0
        for rw in real_wins:
            g_rms = rw["gyro_rms_dps"]
            hp_rms = rw["gyro_hp_rms_dps"]
            a_rms = rw["dyn_accel_rms_g"]
            freq = rw["dominant_freq_hz"]
            g_rat = rw["gesture_band_ratio"]
            t_rat = rw["tremor_band_ratio"]

            if g_rms < 2.5 and a_rms < 0.025:
                if rw["bpm"] is not None and rw["bpm"] >= 106.0:
                    sid, sname, lbl, alvl, tone = 4, "ELEVATED_PULSE", 1, 1, "advisory"
                    bpm = rw["bpm"]
                    tag = "real_imu_high_bpm"
                else:
                    sid, sname, lbl, alvl, tone = 0, "CALM_STEADY", 0, 0, "calm"
                    bpm = rw["bpm"] if rw["bpm"] is not None else round(clamp(rng.gauss(75.0, 5.5), 62.0, 89.0), 1)
                    tag = "real_imu_steady" if rw["bpm"] is not None else "hybrid_real_imu"
                n_real_norm += 1
            elif hp_rms >= 11.0 and a_rms >= 0.10 and t_rat >= 0.45:
                sid, sname, lbl, alvl, tone = 6, "RAPID_SHAKE_TENSION", 1, 2, "urgent"
                bpm = rw["bpm"] if rw["bpm"] is not None else round(clamp(rng.gauss(114.0, 8.0), 98.0, 136.0), 1)
                tag = "hybrid_real_shake"
                n_real_tremor += 1
            elif hp_rms >= 3.1 and a_rms >= 0.026 and t_rat >= 0.40:
                sid, sname, lbl, alvl, tone = 5, "MICRO_TREMOR_MILD", 1, 1, "advisory"
                bpm = rw["bpm"] if rw["bpm"] is not None else round(clamp(rng.gauss(90.0, 6.0), 76.0, 110.0), 1)
                tag = "hybrid_real_tremor"
                n_real_tremor += 1
            else:
                continue  # Ambiguous transition windows skipped from holdout evaluation

            spo2 = round(clamp(rng.gauss(98.0, 0.8), 95.0, 99.8), 1)
            vdb = round(clamp(rng.gauss(-18.0, 3.0), -25.0, -11.0), 1)
            phz = round(clamp(rng.gauss(155.0, 22.0), 110.0, 230.0), 1)
            pcv = round(clamp(rng.gauss(0.10, 0.025), 0.04, 0.16), 3)
            w.writerow([
                rw["timestamp"], tag, sid, sname, lbl, alvl, tone,
                g_rms, hp_rms, a_rms, freq, g_rat, t_rat,
                bpm, spo2, vdb, phz, pcv,
            ])

        if n_real_norm:
            counts["REAL_HYBRID_STEADY"] = n_real_norm
        if n_real_tremor:
            counts["REAL_HYBRID_TREMOR"] = n_real_tremor

        # 2) Also merge any explicitly collected real CSV rows from collect_data.py
        if not args.skip_real and cfg.REAL_CSV_PATH.exists():
            n_col = 0
            with cfg.REAL_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as rf:
                for r in csv.DictReader(rf):
                    try:
                        sid = int(r["state_id"])
                        info = meta[str(sid)]
                        w.writerow([
                            r.get("timestamp", ""), "real", sid, info["state_name"],
                            info["binary_label"], info["alert_level"], info["voice_tone"],
                            r["gyro_rms_dps"], r["gyro_hp_rms_dps"], r["dyn_accel_rms_g"],
                            r["dominant_freq_hz"], r["gesture_band_ratio"], r["tremor_band_ratio"],
                            r.get("bpm") or 75.0, r.get("spo2_pct") or 98.0,
                            r.get("voice_db") or -18.0, r.get("pitch_hz") or 155.0, r.get("pitch_cv") or 0.10,
                        ])
                        n_col += 1
                    except Exception:
                        continue
            if n_col:
                counts["REAL_COLLECTED_CSV"] = n_col

        # 3) Generate 8-state synthetic benchmark dataset (37,500 x 8 = 300,000 rows)
        for s in STATES:
            (sid, sname, lbl, alvl, tone,
             g_rng, hp_rng, a_rng, f_rng, gr_rng, tr_rng,
             b_rng, sp_rng, vdb_rng, phz_rng, pcv_rng, _, _) = s
            for _ in range(args.per_class):
                g_rms = round(draw(rng, g_rng[0], g_rng[1], 0.05, 130.0), 3)
                hp_rms = round(draw(rng, hp_rng[0], hp_rng[1], 0.03, 95.0), 3)
                # Ensure physical constraint: high-pass RMS <= total gyro RMS
                if hp_rms > g_rms:
                    hp_rms = round(g_rms * rng.uniform(0.55, 0.92), 3)
                a_rms = round(draw(rng, a_rng[0], a_rng[1], 0.001, 0.95), 4)
                freq = round(draw(rng, f_rng[0], f_rng[1], 0.15, 15.0), 2)
                g_rat = round(draw(rng, gr_rng[0], gr_rng[1], 0.0, 0.99), 3)
                t_rat = round(draw(rng, tr_rng[0], tr_rng[1], 0.0, 0.99), 3)
                if g_rat + t_rat > 0.98:
                    scale = 0.96 / (g_rat + t_rat)
                    g_rat = round(g_rat * scale, 3)
                    t_rat = round(t_rat * scale, 3)
                bpm = round(draw(rng, b_rng[0], b_rng[1], 48.0, 185.0), 1)
                spo2 = round(draw(rng, sp_rng[0], sp_rng[1], 88.0, 100.0), 1)
                vdb = round(draw(rng, vdb_rng[0], vdb_rng[1], -55.0, -3.0), 1)
                phz = round(draw(rng, phz_rng[0], phz_rng[1], 78.0, 390.0), 1)
                pcv = round(draw(rng, pcv_rng[0], pcv_rng[1], 0.01, 0.65), 3)

                ts = (t0 + timedelta(milliseconds=tick * 200)).isoformat(timespec="milliseconds")
                tick += 1
                w.writerow([
                    ts, "synthetic", sid, sname, lbl, alvl, tone,
                    g_rms, hp_rms, a_rms, freq, g_rat, t_rat,
                    bpm, spo2, vdb, phz, pcv,
                ])
            counts[sname] = args.per_class

    size_mb = cfg.DATASET_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved dataset : {cfg.DATASET_CSV_PATH} ({size_mb:.1f} MB)")
    print(f"[OK] Saved metadata: {cfg.META_PATH}")
    print(f"[OK] Saved calib   : {cfg.CAL_PATH}")
    print(f"Total rows: {sum(counts.values()):,} | Breakdown: {counts}")


if __name__ == "__main__":
    main()
