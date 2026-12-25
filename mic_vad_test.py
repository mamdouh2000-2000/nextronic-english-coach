import queue
import time

import numpy as np
import sounddevice as sd
import webrtcvad

FRAME_MS = 20
RMS_MIN = 300
START_FRAMES = 3
END_SILENCE_FRAMES = 15

audio_queue = queue.Queue(maxsize=100)
vad = webrtcvad.Vad(3)


def audio_callback(indata, frames, time_info, status):
    if status:
        return

    data = indata[:, 0].copy().tobytes()

    try:
        audio_queue.put_nowait(data)
    except queue.Full:
        pass


def main():
    devices = sd.query_devices()

    matches = [
        (i, d) for i, d in enumerate(devices)
        if "USB2.0 Device" in d["name"]
        and d["max_input_channels"] > 0
    ]

    if not matches:
        raise RuntimeError("USB microphone not found")

    device_id, device = matches[0]
    rate = int(device["default_samplerate"])

    if rate not in (8000, 16000, 32000, 48000):
        raise RuntimeError(
            f"Unsupported VAD sample rate: {rate}"
        )

    frame_samples = rate * FRAME_MS // 1000
    speaking = False
    voiced_frames = 0
    silent_frames = 0

    print("Microphone:", device["name"])
    print("Sample rate:", rate)
    print("VAD aggressiveness: 3 (most aggressive)")
    print("Speak, pause, and make some background noises.")
    print("Nothing is sent to Gemini.")
    print("Press Ctrl+C to stop.\n")

    try:
        with sd.InputStream(
            device=device_id,
            samplerate=rate,
            blocksize=frame_samples,
            channels=1,
            dtype="int16",
            callback=audio_callback,
        ):
            while True:
                frame = audio_queue.get()

                if len(frame) != frame_samples * 2:
                    continue

                samples = np.frombuffer(frame, dtype="<i2")
                rms = float(
                    np.sqrt(
                        np.mean(samples.astype(np.float64) ** 2)
                    )
                )

                is_speech = (
                    rms >= RMS_MIN
                    and vad.is_speech(frame, rate)
                )

                if not speaking:
                    if is_speech:
                        voiced_frames += 1
                    else:
                        voiced_frames = 0

                    if voiced_frames >= START_FRAMES:
                        speaking = True
                        silent_frames = 0
                        voiced_frames = 0
                        print("[VOICE START]", flush=True)

                else:
                    if is_speech:
                        silent_frames = 0
                    else:
                        silent_frames += 1

                    if silent_frames >= END_SILENCE_FRAMES:
                        speaking = False
                        silent_frames = 0
                        voiced_frames = 0
                        print("[VOICE END]", flush=True)

    except KeyboardInterrupt:
        print("\nVAD test stopped.")


if __name__ == "__main__":
    main()
