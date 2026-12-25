import time
import wave
import numpy as np
import sounddevice as sd

FRAME_MS = 40
RECORD_SECONDS = 8
OUTPUT_FILE = "mic_stream_original.wav"

# Find the USB microphone explicitly.
devices = sd.query_devices()
matches = [
    (i, d) for i, d in enumerate(devices)
    if "USB2.0 Device" in d["name"]
    and d["max_input_channels"] > 0
]

if not matches:
    print("ERROR: USB microphone not found.")
    print(sd.query_devices())
    raise SystemExit(1)

device_id, device = matches[0]
rate = int(device["default_samplerate"])
blocksize = round(rate * FRAME_MS / 1000)
chunks = []

print("Selected microphone ID:", device_id)
print("Microphone:", device["name"])
print("Sample rate:", rate)
input("\nPress ENTER, then speak English for 8 seconds... ")

def callback(indata, frames, time_info, status):
    if status:
        print("Audio status:", status)
    chunks.append(indata[:, 0].copy())

try:
    print("Recording now...")
    with sd.InputStream(
        device=device_id,
        samplerate=rate,
        blocksize=blocksize,
        channels=1,
        dtype="int16",
        callback=callback,
    ):
        time.sleep(RECORD_SECONDS)

    if not chunks:
        print("ERROR: No audio frames captured.")
        raise SystemExit(1)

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

    print("\n=== USB microphone test ===")
    print(f"Captured duration: {len(audio) / rate:.2f} seconds")
    print(f"Peak level: {peak}/32768")
    print(f"RMS level: {rms:.1f}")
    print(f"Clipped samples: {clipped:.3f}%")
    print("Saved recording:", OUTPUT_FILE)
    print("No audio was sent to Gemini.")

except Exception as error:
    print(f"TEST FAILED: {type(error).__name__}: {error}")
