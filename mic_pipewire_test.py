import time
import wave
import numpy as np
import sounddevice as sd

SECONDS = 8
OUTPUT_FILE = "mic_pipewire_test.wav"

devices = sd.query_devices()

matches = [
    (i, d) for i, d in enumerate(devices)
    if "pipewire" in d["name"].lower()
    and d["max_input_channels"] > 0
]

if not matches:
    print("ERROR: PipeWire input device not found.")
    print(sd.query_devices())
    raise SystemExit(1)

device_id, device = matches[0]
rate = int(device["default_samplerate"])
blocksize = round(rate * 0.04)
chunks = []

print("Input device ID:", device_id)
print("Input device:", device["name"])
print("Sample rate:", rate)
input("Press ENTER, then speak English for 8 seconds... ")

def callback(indata, frames, time_info, status):
    if status:
        print("Audio status:", status)
    chunks.append(indata[:, 0].copy())

try:
    print("Recording...")

    with sd.InputStream(
        device=device_id,
        samplerate=rate,
        blocksize=blocksize,
        channels=1,
        dtype="int16",
        callback=callback,
    ):
        time.sleep(SECONDS)

    audio = np.concatenate(chunks).astype(np.int16)
    values = audio.astype(np.int32)

    peak = int(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    clipped = float(np.mean(np.abs(values) >= 32760) * 100)

    with wave.open(OUTPUT_FILE, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(audio.astype("<i2").tobytes())

    print("\n=== PipeWire microphone test ===")
    print(f"Duration: {len(audio) / rate:.2f} seconds")
    print(f"Peak: {peak}/32768")
    print(f"RMS: {rms:.1f}")
    print(f"Clipped samples: {clipped:.3f}%")
    print("Saved:", OUTPUT_FILE)
    print("No audio was sent to Gemini.")

except Exception as error:
    print(f"TEST FAILED: {type(error).__name__}: {error}")
