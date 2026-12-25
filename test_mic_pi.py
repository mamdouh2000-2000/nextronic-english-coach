import wave
import numpy as np
import sounddevice as sd

INPUT_DEVICE = 0
SECONDS = 5
OUTPUT_FILE = "mic_test_pi.wav"

try:
    info = sd.query_devices(INPUT_DEVICE)

    print("Microphone device:", info["name"])
    print("Maximum input channels:", info["max_input_channels"])

    if info["max_input_channels"] < 1:
        raise RuntimeError("This device has no microphone input.")

    rate = int(info["default_samplerate"])
    print("Sample rate:", rate)
    print(f"\nRecording for {SECONDS} seconds...")
    print("Speak normally into your wireless microphone now!")

    audio = sd.rec(
        int(SECONDS * rate),
        samplerate=rate,
        channels=1,
        dtype="float32",
        device=INPUT_DEVICE,
        blocking=True,
    )

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))

    audio_int16 = np.clip(
        audio[:, 0] * 32767, -32768, 32767
    ).astype(np.int16)

    with wave.open(OUTPUT_FILE, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(audio_int16.tobytes())

    print("\nRecording finished.")
    print(f"Peak level: {peak:.4f}")
    print(f"RMS level: {rms:.4f}")
    print("Saved locally:", OUTPUT_FILE)

    if peak < 0.005:
        print("WARNING: Signal is very low. Check the mic.")
    else:
        print("Audio signal detected successfully.")

except Exception as error:
    print(f"MIC TEST FAILED: {type(error).__name__}: {error}")
