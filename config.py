import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
SENSOR_LOGS_DIR = BASE_DIR / "sensor_logs"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
UPLOADS_DIR = BASE_DIR / "uploads"
RECORDINGS_DIR = BASE_DIR / "recordings"

MODEL_PATH = MODELS_DIR / "nextronic_model.joblib"
CAL_PATH = DATA_DIR / "calibration.json"
META_PATH = DATA_DIR / "states_metadata.json"
DATASET_CSV_PATH = DATA_DIR / "nextronic_multistate_dataset.csv"
REAL_CSV_PATH = DATA_DIR / "nextronic_real_dataset.csv"
STATE_JSON_PATH = DATA_DIR / "latest_state.json"
COMMAND_JSON_PATH = DATA_DIR / "command.json"
CONFIG_JSON_PATH = DATA_DIR / "coach_config.json"
RUNTIME_LOG_CSV = LOGS_DIR / "runtime_telemetry.csv"
MEMORY_DB_PATH = BASE_DIR / "english_coach_memory.sqlite3"
SENSOR_HISTORY_DB = BASE_DIR / "hand_motion_history.sqlite3"
ENV_FILE = BASE_DIR / ".env"

for _d in (DATA_DIR, LOGS_DIR, SENSOR_LOGS_DIR, MODELS_DIR, REPORTS_DIR, UPLOADS_DIR, RECORDINGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Hardware (I2C Bus 1 — Dual MPU + Auto MAX30100/MAX30102) ---
I2C_BUS = 1
MPU_A_ADDR = 0x68
MPU_B_ADDR = 0x69
MAX_ADDR = 0x57
SENSOR_SAMPLE_HZ = 50.0
SENSOR_PERIOD = 1.0 / SENSOR_SAMPLE_HZ
MAX_CHIP_MODE = os.getenv("MAX_CHIP_MODE", "auto")  # auto | MAX30100 | MAX30102
MAX30100_IR_THRESH = 26255
MAX30100_RED_THRESH = 8492
MAX30102_IR_THRESH = 25000
MAX30102_RED_THRESH = 15000

# --- Control & Edge ML Inference ---
LOOP_INTERVAL_S = 0.5          # 2 Hz state inference cycle
STATE_DEBOUNCE_TICKS = 2       # Require 2 consecutive votes on live sensors
WINDOW_SECONDS = 2.0           # 100 samples @ 50 Hz
SLOPE_WINDOW_S = 2.0

# Brand identity (can be changed here in one place)
BRAND_NAME = os.getenv("BRAND_NAME", "Nextronic")
BRAND_BADGE = os.getenv("BRAND_BADGE", "NX")

# --- Audio & Anti-Echo Settings ---
AUDIO_IN_RATE = 16000
AUDIO_OUT_RATE = 24000
AUDIO_CHUNK_MS = 40
MIC_DEVICE = None
SPEAKER_DEVICE = None
MIC_GAIN = 1.0
ECHO_COOLDOWN_S = 0.55

# --- Wake Word & Voice Coach Defaults ---
WAKE_WORDS = [
    "coach", "nextronic", "speak", "presento",
    "assistant", "teacher", "hello", "hey", "hi", "wake up",
]
WAKE_RMS_THRESHOLD = 450
WAKE_SILENCE_END_S = 0.75
WAKE_MAX_CLIP_S = 4.0
ALERT_REPEAT_COOLDOWN_S = 45.0
SAFE_ANNOUNCE_INTERVAL_S = 300.0

# --- Gemini Live & Analysis Models ---
GEMINI_LIVE_MODELS = [
    os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live"),
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-2.5-flash-native-audio-preview-09-2025",
]
GEMINI_ANALYSIS_MODEL = os.getenv("GEMINI_ANALYSIS_MODEL", "gemini-3.6-flash")
GEMINI_VOICE_NAME = os.getenv("GEMINI_VOICE_NAME", "Puck")
GOOGLE_GENAI_API_VERSION = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta")

# --- Default Educational Settings ---
DEFAULT_COACH_MODE = "combined"             # language | presentation | combined
DEFAULT_TARGET_LANG = "English"
DEFAULT_NATIVE_LANG = "Arabic (Egyptian)"
HTTP_PORT = 8080
WS_PORT = 8765


def load_api_key() -> str:
    import json
    # 1) Runtime config saved from web dashboard
    if CONFIG_JSON_PATH.exists():
        try:
            saved = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
            k = str(saved.get("api_key") or "").strip()
            if k:
                return k
        except Exception:
            pass
    # 2) Shell environment
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    # 3) Local .env file
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""
