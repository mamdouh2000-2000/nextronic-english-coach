#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/5] Installing Raspberry Pi OS dependencies..."
sudo apt update
sudo apt install -y python3 python3-venv python3-dev i2c-tools bluez rfkill \
  libopenblas0-pthread libportaudio2 pipewire-audio pipewire-pulse \
  wireplumber pulseaudio-utils

echo "[2/5] Enabling I2C..."
if command -v raspi-config >/dev/null 2>&1; then
  sudo raspi-config nonint do_i2c 0
else
  echo "raspi-config not found; enable I2C using your OS configuration tool."
fi

echo "[3/5] Creating a fresh virtual environment..."
if [ -d .venv ]; then
  echo "A .venv already exists; refusing to overwrite it."
  echo "Rename/remove it manually only after backing it up, then rerun this script."
  exit 2
fi
python3 -m venv .venv
source .venv/bin/activate

echo "[4/5] Installing pinned Python libraries..."
python -m pip install --upgrade pip
python -m pip install --no-cache-dir --extra-index-url https://www.piwheels.org/simple -r requirements-pi.txt

echo "[5/5] Checking imports..."
python -c "import numpy, sounddevice, smbus2; from google import genai; print('PYTHON LIBRARIES OK')"
echo
echo "Installation finished. In each new terminal run:"
echo "  cd ~/nextronic-english-coach"
echo "  source .venv/bin/activate"
echo "  export GOOGLE_GENAI_API_VERSION=v1beta"
echo "  python nextronic_hand_coach_final.py --sensor-test"
