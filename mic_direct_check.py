import wave
import numpy as np
import sounddevice as sd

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

device_id, info = matches[0]
rate = int(info["default_samplerate"])

print("USB microphone ID:", device_id)
print("Device:", info["name"])
print("Sample rate:", rate)
input("Press ENTER, then speak normally for 8 seconds... ")

print("Recording...")
audio = sd.rec(
    int(rate * 8),
    samplerate=rate,
    channels=1,
    dtype="int16",
    device=device_id,
    blocking=True,
)

samples = audio[:, 0].astype(np.int32)
peak = int(np.max(np.abs(samples)))
rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))

with wave.open("mic_direct_check.wav", "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(rate)
    wav.writeframes(audio.astype("<i2").tobytes())

print("Peak:", peak)
print("RMS:", round(rms, 1))
print("Saved: mic_direct_check.wav")
print("No audio was sent to Gemini.")
