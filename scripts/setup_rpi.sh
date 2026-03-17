#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  Smart Stethoscope — Raspberry Pi 4 Setup Script
# ═══════════════════════════════════════════════════════════════
#  Run this on a fresh Raspberry Pi OS (64-bit) installation.
#  
#  Usage:
#    chmod +x scripts/setup_rpi.sh
#    sudo bash scripts/setup_rpi.sh
# ═══════════════════════════════════════════════════════════════

set -e

echo "═══════════════════════════════════════════════════════════"
echo "  🩺 Smart Stethoscope — RPi 4 Setup"
echo "═══════════════════════════════════════════════════════════"
echo

# Check we're on a Raspberry Pi
if [ ! -f /proc/device-tree/model ]; then
    echo "  ⚠️  This doesn't appear to be a Raspberry Pi."
    echo "  This script is designed for RPi 4 running Raspberry Pi OS (64-bit)."
    read -p "  Continue anyway? (y/N): " confirm
    if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
        exit 1
    fi
else
    model=$(cat /proc/device-tree/model)
    echo "  Device: $model"
fi

# Check for root
if [ "$EUID" -ne 0 ]; then
    echo "  ❌ Please run as root: sudo bash scripts/setup_rpi.sh"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "  Project: $PROJECT_DIR"
echo

# ─── Step 1: System Updates ────────────────────────────────────
echo "[1/6] Updating system packages..."
apt-get update -qq
apt-get upgrade -y -qq
echo "  ✅ System updated"

# ─── Step 2: System Dependencies ───────────────────────────────
echo
echo "[2/6] Installing system dependencies..."
apt-get install -y -qq \
    python3-pip \
    python3-venv \
    python3-dev \
    libatlas-base-dev \
    libportaudio2 \
    libportaudiocpp0 \
    portaudio19-dev \
    bluez \
    bluetooth \
    libbluetooth-dev \
    libdbus-1-dev \
    libglib2.0-dev \
    libsndfile1 \
    libffi-dev \
    git

echo "  ✅ System dependencies installed"

# ─── Step 3: I2S Configuration ─────────────────────────────────
echo
echo "[3/6] Configuring I2S audio interface..."

CONFIG_FILE="/boot/firmware/config.txt"
if [ ! -f "$CONFIG_FILE" ]; then
    CONFIG_FILE="/boot/config.txt"
fi

# Enable I2S
if ! grep -q "dtparam=i2s=on" "$CONFIG_FILE"; then
    echo "" >> "$CONFIG_FILE"
    echo "# Smart Stethoscope — I2S microphone support" >> "$CONFIG_FILE"
    echo "dtparam=i2s=on" >> "$CONFIG_FILE"
    echo "  ✅ I2S enabled in $CONFIG_FILE"
else
    echo "  ✅ I2S already enabled"
fi

# Load I2S kernel module
if ! grep -q "snd-bcm2835" /etc/modules 2>/dev/null; then
    echo "snd-bcm2835" >> /etc/modules
fi

# Enable I2S MEMS microphone overlay
if ! grep -q "dtoverlay=googlevoicehat-soundcard" "$CONFIG_FILE" && \
   ! grep -q "dtoverlay=i2s-mmap" "$CONFIG_FILE"; then
    echo "dtoverlay=i2s-mmap" >> "$CONFIG_FILE"
    echo "  ✅ I2S memory map overlay enabled"
else
    echo "  ✅ I2S overlay already configured"
fi

echo "  ✅ I2S configuration complete"

# ─── Step 4: Bluetooth Configuration ──────────────────────────
echo
echo "[4/6] Configuring Bluetooth..."

systemctl enable bluetooth
systemctl start bluetooth

# Enable BLE advertising (BlueZ)
if ! grep -q "^ExperimentalFeatures" /etc/bluetooth/main.conf 2>/dev/null; then
    if [ -f /etc/bluetooth/main.conf ]; then
        sed -i 's/#\?AutoEnable=.*/AutoEnable=true/' /etc/bluetooth/main.conf
        # Add experimental features for BLE GATT server
        if ! grep -q "Experimental" /etc/bluetooth/main.conf; then
            echo "" >> /etc/bluetooth/main.conf
            echo "[General]" >> /etc/bluetooth/main.conf
            echo "ExperimentalFeatures = true" >> /etc/bluetooth/main.conf
        fi
    fi
fi

echo "  ✅ Bluetooth configured"

# ─── Step 5: Python Environment ───────────────────────────────
echo
echo "[5/6] Setting up Python environment..."

# Create virtual environment
VENV_DIR="$PROJECT_DIR/venv"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "  ✅ Virtual environment created: $VENV_DIR"
else
    echo "  ✅ Virtual environment exists"
fi

# Install dependencies
source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel -q
pip install -r "$PROJECT_DIR/requirements_rpi.txt" -q
echo "  ✅ Python dependencies installed"

# ─── Step 6: Systemd Service (Optional) ───────────────────────
echo
echo "[6/6] Creating systemd service..."

SERVICE_FILE="/etc/systemd/system/smart-stethoscope.service"

cat > "$SERVICE_FILE" << EOF
[Unit]
Description=Smart Stethoscope — Automated Pulmonary Disease Detection
After=bluetooth.target network.target
Wants=bluetooth.target

[Service]
Type=simple
User=$(logname 2>/dev/null || echo pi)
WorkingDirectory=$PROJECT_DIR
ExecStart=$VENV_DIR/bin/python src/main.py
Restart=on-failure
RestartSec=10
StandardOutput=append:$PROJECT_DIR/logs/stethoscope_service.log
StandardError=append:$PROJECT_DIR/logs/stethoscope_service_error.log

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
echo "  ✅ Systemd service created (not enabled by default)"
echo "     To enable auto-start: sudo systemctl enable smart-stethoscope"
echo "     To start manually:    sudo systemctl start smart-stethoscope"

# ─── Final Checks ─────────────────────────────────────────────
echo
echo "═══════════════════════════════════════════════════════════"
echo "  ✅ Setup Complete!"
echo "═══════════════════════════════════════════════════════════"
echo
echo "  Hardware Wiring (INMP441 → RPi 4):"
echo "  ┌──────────┬──────────┬──────────┐"
echo "  │ INMP441  │ RPi Pin  │ GPIO     │"
echo "  ├──────────┼──────────┼──────────┤"
echo "  │ VDD      │ Pin 1    │ 3.3V     │"
echo "  │ GND      │ Pin 6    │ GND      │"
echo "  │ L/R      │ Pin 6    │ GND      │"
echo "  │ WS       │ Pin 35   │ GPIO19   │"
echo "  │ SCK      │ Pin 12   │ GPIO18   │"
echo "  │ SD       │ Pin 38   │ GPIO20   │"
echo "  └──────────┴──────────┴──────────┘"
echo
echo "  LEDs:"
echo "    🟢 Green  → GPIO17 (Pin 11)"
echo "    🟡 Yellow → GPIO27 (Pin 13)"
echo "    🔴 Red    → GPIO22 (Pin 15)"
echo
echo "  Button: GPIO4 (Pin 7) with 10kΩ pull-up"
echo
echo "  Next steps:"
echo "    1. Copy models/respiratory_model.tflite to this device"
echo "    2. Reboot to activate I2S: sudo reboot"
echo "    3. Test: source venv/bin/activate && python src/main.py --single"
echo
echo "  ⚠️  IMPORTANT: Reboot is required for I2S to take effect!"
echo "═══════════════════════════════════════════════════════════"
