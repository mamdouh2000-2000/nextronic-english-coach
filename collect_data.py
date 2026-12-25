import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import config as cfg

try:
    from smbus2 import SMBus
except ImportError:
    SMBus = None

CSV_FIELDS = [
    "timestamp", "state_id", "state_name",
    "gyro_rms_dps", "gyro_hp_rms_dps", "dyn_accel_rms_g",
    "dominant_freq_hz", "gesture_band_ratio", "tremor_band_ratio",
    "bpm", "spo2_pct", "voice_db", "pitch_hz", "pitch_cv",
]


def signed16(hi: int, lo: int) -> int:
    v = (hi << 8) | lo
    return v - 65536 if v >= 32768 else v


def extract_features(times, accels, gyros):
    t = np.asarray(times, dtype=np.float64)
    a = np.asarray(accels, dtype=np.float64)
    g = np.asarray(gyros, dtype=np.float64)
    dur = max(0.2, float(t[-1] - t[0]))
    fs = max(10.0, len(t) / dur)
    dyn_a = a - np.mean(a, axis=0, keepdims=True)
    g_corr = g - np.median(g, axis=0, keepdims=True) if float(np.linalg.norm(np.mean(g, axis=0))) < 5.0 else g
    dt = 1.0 / fs
    alpha = math.exp(-2.0 * math.pi * 2.0 * dt)
    lp = np.zeros_like(g_corr)
    lp[0] = g_corr[0]
    for i in range(1, len(g_corr)):
        lp[i] = alpha * lp[i - 1] + (1.0 - alpha) * g_corr[i]
    hp = g_corr - lp
    g_mag = np.linalg.norm(g_corr, axis=1)
    d_mag = np.linalg.norm(dyn_a, axis=1)
    h_mag = np.linalg.norm(hp, axis=1)
    axis = int(np.argmax(np.var(g_corr, axis=0)))
    sig = g_corr[:, axis] - float(np.mean(g_corr[:, axis]))
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    tp = float(np.sum(spec[1:])) + 1e-9
    g_rat = float(min(1.0, max(0.0, np.sum(spec[(freqs >= 0.4) & (freqs <= 2.5)]) / tp)))
    tm = (freqs >= 3.0) & (freqs <= 12.0)
    t_rat = float(min(1.0, max(0.0, np.sum(spec[tm]) / tp)))
    dom_f = float(freqs[tm][int(np.argmax(spec[tm]))]) if (np.any(tm) and t_rat > 0.25) else (float(freqs[1:][int(np.argmax(spec[1:]))]) if len(freqs) > 1 else 0.0)
    return {
        "gyro_rms_dps": round(float(np.sqrt(np.mean(g_mag ** 2))), 4),
        "gyro_hp_rms_dps": round(float(np.sqrt(np.mean(h_mag ** 2))), 4),
        "dyn_accel_rms_g": round(float(np.sqrt(np.mean(d_mag ** 2))), 5),
        "dominant_freq_hz": round(dom_f, 3),
        "gesture_band_ratio": round(g_rat, 4),
        "tremor_band_ratio": round(t_rat, 4),
    }


def main():
    p = argparse.ArgumentParser(description="Nextronic Real MPU Data Collector (appends to data/nextronic_real_dataset.csv)")
    p.add_argument("--state-id", type=int, default=0, help="0=CALM_STEADY, 1=EXPRESSIVE_GESTURE, 2=ORDINARY_MOVEMENT, 5=MICRO_TREMOR_MILD, 6=RAPID_SHAKE_TENSION")
    p.add_argument("--windows", type=int, default=20, help="Number of 2-second windows to capture")
    p.add_argument("--bpm", type=float, default=75.0)
    p.add_argument("--spo2", type=float, default=98.0)
    p.add_argument("--voice-db", type=float, default=-18.0)
    p.add_argument("--pitch-hz", type=float, default=155.0)
    p.add_argument("--pitch-cv", type=float, default=0.10)
    args = p.parse_args()

    if SMBus is None:
        raise SystemExit("[ERR] smbus2 not installed.")
    meta = json.loads(cfg.META_PATH.read_text(encoding="utf-8")) if cfg.META_PATH.exists() else {}
    sname = meta.get(str(args.state_id), {}).get("state_name", f"STATE_{args.state_id}")

    with SMBus(cfg.I2C_BUS) as bus:
        addr = None
        for cand in (cfg.MPU_A_ADDR, cfg.MPU_B_ADDR):
            try:
                who = bus.read_byte_data(cand, 0x75)
                if who in (0x68, 0x69, 0x70, 0x71, 0x73):
                    addr = cand
                    bus.write_byte_data(addr, 0x6B, 0x01)
                    time.sleep(0.05)
                    bus.write_byte_data(addr, 0x1A, 0x03)
                    bus.write_byte_data(addr, 0x19, 0x13)
                    bus.write_byte_data(addr, 0x1B, 0x00)
                    bus.write_byte_data(addr, 0x1C, 0x00)
                    break
            except OSError:
                continue
        if addr is None:
            raise SystemExit("[ERR] No MPU6050/MPU6500 detected at 0x68 or 0x69.")

        exists = cfg.REAL_CSV_PATH.exists() and cfg.REAL_CSV_PATH.stat().st_size > 0
        print(f"[OK] Recording {args.windows} x 2.0s windows for state {args.state_id} ({sname}) on MPU @ 0x{addr:02X}...")
        with cfg.REAL_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if not exists:
                w.writeheader()
            for idx in range(1, args.windows + 1):
                times, accels, gyros = [], [], []
                t0 = time.monotonic()
                for s_i in range(100):
                    raw = bus.read_i2c_block_data(addr, 0x3B, 14)
                    vals = [signed16(raw[i], raw[i + 1]) for i in (0, 2, 4, 6, 8, 10, 12)]
                    times.append(time.monotonic())
                    accels.append([v / 16384.0 for v in vals[:3]])
                    gyros.append([v / 131.0 for v in vals[4:7]])
                    time.sleep(max(0.0, t0 + (s_i + 1) * cfg.SENSOR_PERIOD - time.monotonic()))
                feats = extract_features(times, accels, gyros)
                row = {
                    "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                    "state_id": args.state_id,
                    "state_name": sname,
                    **feats,
                    "bpm": args.bpm, "spo2_pct": args.spo2,
                    "voice_db": args.voice_db, "pitch_hz": args.pitch_hz, "pitch_cv": args.pitch_cv,
                }
                w.writerow(row)
                f.flush()
                print(f"  [{idx:>2}/{args.windows}] {sname} | gyro={feats['gyro_rms_dps']:.2f} dps | hp={feats['gyro_hp_rms_dps']:.2f} | acc={feats['dyn_accel_rms_g']:.4f} g | f={feats['dominant_freq_hz']:.2f} Hz")
    print(f"[OK] Saved real hardware rows to {cfg.REAL_CSV_PATH}")


if __name__ == "__main__":
    main()
