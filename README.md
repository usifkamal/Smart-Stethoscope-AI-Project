# 🩺 Smart Stethoscope for Automated Pulmonary Disease Detection

> AI-powered respiratory sound classifier engineered for the Raspberry Pi 4.
> Powered by our custom **4-Class V20 CNN Model** with Squeeze-and-Excitation attention.
> Accurately detects and distinguishes between **Normal, Crackles, Wheezes, and Both**.

## 📖 Project Summary & Results
This project provides a complete, hardware-ready medical inference pipeline. The core is a lightweight custom Convolutional Neural Network (CNN) trained from scratch to achieve state-of-the-art results on the difficult 4-class respiratory problem.
- **Dataset:** ICBHI 2017 Dataset (parsed for 4 explicit classes).
- **Training Techniques:** Aggressively augmented to ~26k segments using mixup, overlapping segments, SpecAugment, and focal loss to combat class imbalance.
- **Results:** Hit **71.7% Validation Accuracy** and **70.8% Test Accuracy**.
- **Hardware Profile:** The resulting `.tflite` model is highly optimized, requiring under **0.90 MB** of storage, making it perfect for rapid 100ms IoT Edge inference.

---

## 📋 Quick Start

### Option A: Test on PC (No Hardware Required)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate a demo model (untrained, for pipeline testing)
python scripts/download_model.py --fallback

# 3. Run the simulation demo
python tests/simulate_stethoscope.py

# 4. Run unit tests
python tests/test_without_hardware.py

# 5. Run single classification test
python src/main.py --simulate --single
```

### Option B: Deploy on Hardware (Raspberry Pi 4)


The system is fully configured to run the 4-class V20 model. Follow these exact steps to deploy to the RPi 4 hardware:

1. **Transfer Files:** Copy this entire `Smart Stethoscope Project/` repository directory to the Raspberry Pi. The trained 4-class model is already located at `models/respiratory_model.tflite`.
2. **Wire Hardware:** Connect the INMP441 I2S microphone, status LEDs, and tactile button to the specific GPIO pins listed in the [Hardware Setup](#-hardware-setup-raspberry-pi-4) section below.
3. **Install Dependencies:** On the Raspberry Pi terminal, run the setup script to install `tflite-runtime`, `RPi.GPIO`, `sounddevice`, `bluez`, and other system-level audio libraries:
   ```bash
   bash scripts/setup_rpi.sh
   ```
4. **Boot Stethoscope:** Run the main application. The CLI will boot up, turn on the standby LED, and wait for the hardware button press to begin recording:
   ```bash
   python src/main.py
   ```

---

## 🏗️ Project Structure

```
Smart Stethoscope Project/
├── config/
│   └── config.yaml              # System configuration
├── src/
│   ├── main.py                  # Main application entry point
│   ├── audio_capture.py         # I2S microphone interface
│   ├── signal_processor.py      # Bandpass filter, denoising, segmentation
│   ├── feature_extractor.py     # Mel-spectrogram, MFCC, entropy features
│   ├── model_inference.py       # TFLite CNN inference engine
│   ├── led_controller.py        # GPIO LED indicators
│   ├── ble_server.py            # BLE GATT server for mobile app
│   └── results_db.py            # SQLite results database
├── scripts/
│   ├── download_model.py        # Download RespireNet pre-trained model
│   ├── convert_to_tflite.py     # Convert PyTorch → TFLite
│   ├── train_model.py           # Train custom CNN on ICBHI data
│   └── test_inference.py        # Test model pipeline
├── tests/
│   ├── test_without_hardware.py # Unit tests (no RPi needed)
│   └── simulate_stethoscope.py  # Full end-to-end demo
├── models/                      # TFLite model files
├── data/                        # Datasets and test samples
├── logs/                        # Application logs
├── requirements.txt             # PC dependencies
└── requirements_rpi.txt         # Raspberry Pi dependencies
```

---

## 🔧 Hardware Setup (Raspberry Pi 4)

### INMP441 MEMS Microphone Wiring

| INMP441 Pin | RPi 4 Pin | GPIO |
|---|---|---|
| VDD | Pin 1 | 3.3V |
| GND | Pin 6 | GND |
| L/R | Pin 6 | GND (Left Channel) |
| WS | Pin 35 | GPIO19 (PCM_FS) |
| SCK | Pin 12 | GPIO18 (PCM_CLK) |
| SD | Pin 38 | GPIO20 (PCM_DIN) |

### LED Indicators

| LED | GPIO | Pin | Meaning |
|---|---|---|---|
| 🟢 Green | GPIO17 | Pin 11 | Normal |
| 🟡 Yellow | GPIO27 | Pin 13 | Suspicious |
| 🔴 Red | GPIO22 | Pin 15 | Critical |

### Record Button
- Tactile switch on **GPIO4** (Pin 7)
- 10kΩ pull-up to 3.3V

---

## 🤖 AI Model


```bash
# Download RespireNet checkpoint
python scripts/download_model.py

# Convert to TFLite
python scripts/convert_to_tflite.py
```

### Custom Training (Alternative)
You can also train your own model using the ICBHI 2017 dataset:

```bash
# Download ICBHI 2017 to data/icbhi/
python scripts/train_model.py --data-dir data/icbhi --epochs 100
```

### Classification Classes

| Class | Description | LED |
|---|---|---|
| Normal | Normal breath sounds | 🟢 Green |
| Crackle | Discontinuous sounds (pneumonia, fibrosis) | 🟡 Yellow |
| Wheeze | Continuous sounds (asthma, COPD) | 🟡 Yellow |
| Both | Crackles + Wheezes (urgent) | 🔴 Red |

---

## 📱 BLE Mobile Communication

The stethoscope transmits JSON results via BLE:

```json
{
  "timestamp": "2026-02-27T00:15:00",
  "class": "Wheeze",
  "class_id": 2,
  "confidence": 0.923,
  "probabilities": {
    "Normal": 0.04,
    "Crackle": 0.02,
    "Wheeze": 0.923,
    "Both": 0.017
  },
  "total_segments": 5,
  "inference_time_ms": 180.5
}
```

---

## 🧪 Testing

### Without Hardware (PC)
```bash
# Full test suite
python tests/test_without_hardware.py -v

# Interactive demo
python tests/simulate_stethoscope.py --recordings 6

# Pipeline benchmark
python scripts/test_inference.py
```

### With Hardware (RPi 4)
```bash
# Single recording test
python src/main.py --single

# Continuous mode
python src/main.py
```

---

## 🎯 Performance Targets

| Metric | Target | Method |
|---|---|---|
| Classification Accuracy | > 90% | ICBHI 2017 test set |
| Inference Latency | < 500ms | On RPi 4 |
| Total Pipeline Time | < 2s | Record + process + classify |
| Model Size | < 15 MB | TFLite with quantization |
| Battery Life | > 2 hours | RPi 4 with 5000mAh battery |

---

## 📄 License

Academic project — American University of the Middle East (AUM)
