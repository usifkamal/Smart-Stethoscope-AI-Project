# 🩺 Smart Stethoscope for Automated Pulmonary Disease Detection
## Expert Review & Complete Diagram Suite

> **Institution:** American University of the Middle East (AUM) · College of Engineering and Technology
> **Course:** CE400 — Graduation Project I · **Semester:** Fall 2025
> **Supervisor:** Dr. Ilyes Boulkaibet · **Selected Solution:** Hybrid — Solution 3 (Wearable MEMS Patch) + Solution 5 (Entropy-Based ML)

---

## 1. Expert Review (Mentor/Technical Lead Perspective)

### 1.1 Overall Assessment ✅

This is a **well-researched, clearly structured, and correctly scoped** graduation project. The team performed a rigorous 5-solution literature review using a Decision Making Matrix (DMM) and selected a **justified hybrid** of Solution 3 (wearable MEMS stethoscope) + Solution 5 (entropy-based ML classifiers). The choice is clinically sound and the implementation plan is detailed with working code stubs.

| Dimension | Verdict | Comment |
|---|---|---|
| **Literature Review** | ✅ Excellent | 20 papers, 4 AI categories, proper gap analysis |
| **Solution Selection** | ✅ Correct | DMM scores (332.3 vs others) justify Solutions 3+5 |
| **Hardware Choice** | ⚠️ Review | RPi Zero 2 W (Impl. Plan) vs RPi 4 (Final Report cost table) — must align |
| **Audio Pipeline** | ✅ Strong | 8kHz, 50–2500Hz BP filter, I2S interface is textbook correct |
| **ML Architecture** | ✅ Good | 3-block CNN + Entropy features is proven on ICBHI 2017 |
| **Budget** | ✅ 50–83 KWD | Well under 120 KWD constraint |
| **Timeline** | ✅ Realistic | 20-week plan with clear phase deliverables |

---

### 1.2 Key Issues to Resolve

> [!WARNING]
> **Hardware Inconsistency:** The Implementation Plan lists **Raspberry Pi Zero 2 W** (15 KWD) as the main controller, while the Final Report cost table lists **Raspberry Pi 4** (18 KWD). You must commit to one. **Recommendation: RPi Zero 2 W** — smaller, lower power, still sufficient for TFLite inference (proven in ref [2] with 99.94% accuracy on the same chip).

> [!WARNING]
> **Microphone Approach:** The Implementation Plan specifies a **MEMS INMP441 microphone via I2S** (correct for wearable Solution 3), but the Final Report cost table lists a **"High-quality Digital USB Stethoscope"** (Solution 1 approach). You must pick one. **Recommendation: MEMS INMP441** — matches the wearable form factor, BLE architecture, and Solution 3 selection rationale.

> [!IMPORTANT]
> **Sample Rate Consideration:** 8kHz is stated throughout, but respiratory crackles can contain energy up to 2500Hz (your bandpass limit). At 8kHz sampling, Nyquist = 4kHz, which is just barely sufficient. Consider **16kHz** for headroom. This is a one-line change in PyAudio settings.

> [!TIP]
> **Start with ICBHI 2017 immediately.** The dataset download and preprocessing often takes 1–2 weeks. Overlap this with hardware procurement in Phase 1.

---

## 2. System Block Diagram

```mermaid
flowchart LR
    subgraph SENSOR["📡 Sensing Layer"]
        CP["Patient Chest\n(Lung Sounds)"]
        MEMS["MEMS Microphone\nINMP441\nI2S Digital Output\n20Hz–20kHz / 65dB SNR"]
        AMP["Pre-Amplifier\n& Bandpass Filter\nLM358 Op-Amp\n50–2500 Hz"]
        CP --> MEMS --> AMP
    end

    subgraph COMPUTE["💻 Processing Layer — Raspberry Pi Zero 2 W"]
        ADC["I2S ADC Interface\nPCM1808\n8–16 kHz / 16-bit"]
        DSP["Signal Processing\nbandpass filter · denoise\nheart-sound removal · segmentation"]
        FEAT["Feature Extraction\nMel-Spectrogram 64×128\nMFCC 39-coeff\nEntropy Features"]
        CNN["CNN Inference\nTFLite INT8\n3× Conv2D Blocks\n4 Classes"]
        POSTPROC["Post-Processing\nMajority Vote · Confidence\nThreshold ≥ 85%"]
        AMP -->|I2S| ADC --> DSP --> FEAT --> CNN --> POSTPROC
    end

    subgraph COMM["📲 Communication Layer"]
        BLE["BLE GATT Server\n(Built-in RPi Zero 2 W)"]
        APP["Mobile App\nAndroid / iOS\nResults + History + Alerts"]
        POSTPROC --> BLE --> APP
    end

    subgraph POWER["⚡ Power System"]
        LIPO["LiPo Battery\n3.7V / 2000mAh"]
        CHRG["TP4056 Charger\nModule"]
        VREG["3.3V Step-Down\nVoltage Regulator"]
        LIPO --> VREG --> COMPUTE
        CHRG --> LIPO
    end

    subgraph OUTPUT["🚨 Local Alerts"]
        LED_G["🟢 Green LED\nNormal"]
        LED_Y["🟡 Yellow LED\nSuspicious"]
        LED_R["🔴 Red LED\nCritical"]
        POSTPROC --> LED_G & LED_Y & LED_R
    end
```

---

## 3. Circuit / Hardware Connection Diagram

> [!NOTE]
> All GPIO signals are 3.3V logic. The INMP441 is a pure digital I2S microphone — **no analog ADC needed for the microphone itself**. The PCM1808 ADC listed in the BOM may serve as an alternative or secondary analog audio path. The TP4056 charger handles micro-USB charging of the LiPo battery.

```mermaid
flowchart TD
    subgraph RPiZero["Raspberry Pi Zero 2 W — GPIO Header"]
        P3V3["3.3V (Pin 1)"]
        P5V["5V (Pin 2)"]
        GND["GND (Pins 6,14,20,25)"]
        GPIO4["GPIO4 (Pin 7)\n— Record Button"]
        GPIO17["GPIO17 (Pin 11)\n— Green LED"]
        GPIO27["GPIO27 (Pin 13)\n— Yellow LED"]
        GPIO22["GPIO22 (Pin 15)\n— Red LED"]
        GPIO18["GPIO18 / PCM_CLK (Pin 12)\n— I2S Bit Clock (BCLK)"]
        GPIO19["GPIO19 / PCM_FS (Pin 35)\n— I2S Word Select (WS/LRCLK)"]
        GPIO20["GPIO20 / PCM_DIN (Pin 38)\n— I2S Data In (SD)"]
        UART_TX["GPIO14 (Pin 8)\n— UART Debug TX"]
        MINI_USB["Mini-USB / USB-C\n— Power In"]
        BLE_INT["Built-in BLE\n— GATT Server"]
    end

    subgraph MIC_CKT["MEMS Microphone — INMP441 (I2S)"]
        MIC_VDD["VDD → 3.3V"]
        MIC_GND["GND → GND"]
        MIC_SD["SD (Data Out) → GPIO20"]
        MIC_WS["WS (Word Select) → GPIO19"]
        MIC_SCK["SCK (Clock) → GPIO18"]
        MIC_LR["L/R Select → GND (Left CH)"]
    end

    subgraph AMP_CKT["Pre-Amp + Filter (LM358 Op-Amp)"]
        R_IN["Input Resistor 10kΩ"]
        C_HP["High-Pass Cap 100µF\n(blocks DC)"]
        LM358["LM358 Op-Amp\nGain: 40–60 dB"]
        R_FEEDBACK["Feedback R: 470kΩ"]
        C_LP["Low-Pass RC\n(fcut ≈ 2500 Hz)"]
        NOTE_AMP["→ Output feeds analog\nstethoscope chest piece\n(optional path)"]
    end

    subgraph LED_CKT["LED Indicators"]
        LEDG["Green LED + 330Ω R\n→ GPIO17 → GND"]
        LEDY["Yellow LED + 330Ω R\n→ GPIO27 → GND"]
        LEDR["Red LED + 330Ω R\n→ GPIO22 → GND"]
    end

    subgraph BTN_CKT["Record Button"]
        PUR["10kΩ Pull-up\n→ 3.3V"]
        BTN_SW["Tactile Switch\n→ GPIO4 & GND"]
    end

    subgraph PWR_CKT["Power System"]
        LIPO_BAT["LiPo 3.7V 2000mAh"]
        TP4056["TP4056 Module\nMicro-USB Charge IN"]
        BUCK["3.3V Buck Converter\n(Step-Down Regulator)"]
        TP4056 --> LIPO_BAT --> BUCK
        BUCK -->|"3.3V OUT"| P3V3
        BUCK -->|"5V Boost (optional)"| P5V
    end

    P3V3 --> MIC_VDD
    GND --> MIC_GND
    GPIO18 --> MIC_SCK
    GPIO19 --> MIC_WS
    GPIO20 --> MIC_SD
    GND --> MIC_LR

    GPIO17 --> LEDG
    GPIO27 --> LEDY
    GPIO22 --> LEDR
    P3V3 --> PUR --> BTN_SW --> GPIO4

    MINI_USB --> TP4056
```

### 3.1 Pin Reference Table

| Component | RPi Pin | GPIO | Signal | Notes |
|---|---|---|---|---|
| MEMS INMP441 — SCK | Pin 12 | GPIO18 | I2S BCLK | Bit clock |
| MEMS INMP441 — WS | Pin 35 | GPIO19 | I2S LRCLK | Word/channel select |
| MEMS INMP441 — SD | Pin 38 | GPIO20 | I2S DATA IN | PCM audio data |
| MEMS INMP441 — VDD | Pin 1 | — | 3.3V | Max 3.6V |
| MEMS INMP441 — L/R | GND | — | Left CH | Tie to GND for Left |
| Green LED | Pin 11 | GPIO17 | Output | 330Ω series to GND |
| Yellow LED | Pin 13 | GPIO27 | Output | 330Ω series to GND |
| Red LED | Pin 15 | GPIO22 | Output | 330Ω series to GND |
| Record Button | Pin 7 | GPIO4 | Input | 10kΩ pull-up, btn→GND |
| Power In | USB | — | 5V via TP4056 | Or direct 5V via header |

### 3.2 I2S INMP441 Wiring Summary
```
INMP441 Pin    →    RPi Zero 2 W Pin
─────────────────────────────────────
VDD            →    3.3V  (Pin 1)
GND            →    GND   (Pin 6)
L/R            →    GND   (Left Channel)
WS             →    Pin 35 (GPIO19 / PCM_FS)
SCK            →    Pin 12 (GPIO18 / PCM_CLK)
SD             →    Pin 38 (GPIO20 / PCM_DIN)
```

---

## 4. Software & AI Pipeline Flowchart

```mermaid
flowchart TD
    START(["🟢 System Boot"])
    INIT["Initialize:\n• Load TFLite Model (.tflite)\n• Open I2S INMP441 / PyAudio\n• Init GPIO (LEDs, Button)\n• Start BLE GATT Server\n• Display: READY"]

    WAIT{"Record Button\nPressed?"}
    RECORD["🎙️ Record Audio Segment\n• Duration: 5–10 sec\n• Rate: 8kHz (16kHz recommended)\n• Bit depth: 16-bit mono\n• Buffer: 1024 samples (ring buffer)"]

    SNR{"SNR Check\n≥ 20 dB?"}
    BAD_SIG["⚠️ Poor Signal\nYellow LED Flash\nDisplay: Reposition Device"]

    PREPROC["🔧 Signal Preprocessing\n1. Bandpass filter: 50–2500 Hz (scipy butter 4th order)\n2. HP filter to remove heart sounds (< 200 Hz)\n3. Spectral subtraction denoising\n4. Amplitude normalization"]

    SEG["✂️ Breath Cycle Segmentation\nHilbert envelope detection\nFind peaks → extract windows\nMin duration: 1.0 sec"]

    FEAT["📊 Feature Extraction (per segment)\n• Mel-Spectrogram: 64 mels, n_fft=512, hop=128, fmax=2500Hz\n• MFCC: 13 coefficients + Δ + ΔΔ = 39 total\n• Shannon Entropy + Log-Energy Entropy + Spectral Entropy\n• Statistical: RMS, ZCR, Kurtosis, Skewness"]

    RESIZE["🖼️ Spectrogram → 64×128 image\nNormalize: (x - mean) / std\nAdd batch + channel dims → float32"]

    INFER["🤖 TFLite CNN Inference (per window)\nBlock 1: Conv2D 32 → BN → Pool → Dropout(0.25)\nBlock 2: Conv2D 64 → BN → Pool → Dropout(0.25)\nBlock 3: Conv2D 128 → BN → GlobalAvgPool\nDense 256 → Dropout(0.5) → Dense 128 → Softmax(4)"]

    VOTE["📈 Aggregate Predictions\nMajority vote across all windows\nMean confidence per class"]

    CONF{"Confidence\n≥ 85%?"}
    LOWCONF["⚠️ Inconclusive\nDisplay: Repeat Recording"]

    CLASSIFY{"Classification\nResult?"}

    NORM["✅ NORMAL\n🟢 Green LED\nDisplay: Normal Lung Sounds"]
    WHEEZE["⚠️ WHEEZES DETECTED\n🟡 Yellow LED\nPossible: Asthma / COPD\nBLE → Mobile Alert"]
    CRACKLE["⚠️ CRACKLES DETECTED\n🟡 Yellow LED\nPossible: Pneumonia / Fibrosis\nBLE → Mobile Alert"]
    BOTH["🚨 WHEEZES + CRACKLES\n🔴 Red LED\nUrgent — Seek Medical Attention\nBLE → Priority Alert"]

    LOG["💾 Log Result to SQLite\nTimestamp · Patient ID\nClass · Confidence\nSpectrogram snapshot"]

    REPORT["📲 BLE Transmit to Mobile App\nJSON: {class, confidence, probabilities,\nwaveform_preview, timestamp}"]

    AGAIN{"New\nRecording?"}
    SHUT(["🔴 Power Off\nClose audio · Release GPIO\nSave DB · Disconnect BLE"])

    START --> INIT --> WAIT
    WAIT -->|"No"| WAIT
    WAIT -->|"Yes"| RECORD --> SNR
    SNR -->|"No"| BAD_SIG --> WAIT
    SNR -->|"Yes"| PREPROC --> SEG --> FEAT --> RESIZE --> INFER --> VOTE --> CONF
    CONF -->|"No"| LOWCONF --> WAIT
    CONF -->|"Yes"| CLASSIFY
    CLASSIFY -->|"Normal"| NORM
    CLASSIFY -->|"Wheeze"| WHEEZE
    CLASSIFY -->|"Crackle"| CRACKLE
    CLASSIFY -->|"Both"| BOTH
    NORM & WHEEZE & CRACKLE & BOTH --> LOG --> REPORT --> AGAIN
    AGAIN -->|"Yes"| WAIT
    AGAIN -->|"No"| SHUT
```

---

## 5. ML Training Pipeline

```mermaid
flowchart LR
    subgraph OFFLINE["🏋️ Offline Training (PC/Cloud)"]
        DS["Datasets\n• ICBHI 2017: 6898 cycles, 4 classes\n• RSD (Karolinska): 72 recordings\n• SPRSound: 2683 recordings"]
        PARSE["Parse Annotations\n.txt → start/end/crackles/wheezes\n→ label: 0=Normal 1=Wheeze\n  2=Crackle 3=Both"]
        SEG2["Segment → 5-sec windows\n(pad or truncate to fixed length)"]
        AUG["Data Augmentation\n• Gaussian noise (+5dB to -5dB)\n• Time stretch (0.9×–1.1×)\n• Pitch shift (-2 to +2 semitones)\n• SpecAugment on spectrogram\n→ 3× original dataset size"]
        MEL["Mel-Spectrogram Extraction\nsr=8000, n_fft=512, hop=128\nn_mels=64, fmax=2500\n→ shape: (64, 128)"]
        SPLIT["Stratified Split\n60% Train / 20% Val / 20% Test\n(patient-level: no leakage)"]
        TRAIN["CNN Training\nAdam lr=0.001 · Batch=32\nEpochs=100 · EarlyStopping(p=15)\nReduceLR on Plateau"]
        EVAL["Evaluation\nAccuracy >90% target\nF1, AUC, Confusion Matrix\nTensorBoard logging"]
        QUANT["TFLite Conversion\nINT8 Quantization\nPruning 30% weights\nTarget: <2MB model file"]
    end

    subgraph DEPLOY["⚡ On-Device Inference (RPi Zero 2W)"]
        TFLITE["TFLite Interpreter\nallocate_tensors()\nset_tensor → invoke()\nget_tensor → softmax output"]
        RESULT["Class + Confidence\n→ LED + BLE + SQLite"]
    end

    DS --> PARSE --> SEG2 --> AUG --> MEL --> SPLIT --> TRAIN --> EVAL --> QUANT
    QUANT -->|"Deploy .tflite"| TFLITE --> RESULT
```

---

## 6. 20-Week Development Timeline

```mermaid
gantt
    title Smart Stethoscope — 20-Week Implementation Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1 — Setup & Data
    Environment Setup            :p1a, 2026-02-23, 7d
    Hardware Procurement         :p1b, 2026-02-23, 14d
    Dataset Download & Explore   :p1c, 2026-03-02, 14d

    section Phase 2 — Preprocessing
    Audio Pipeline               :p2a, 2026-03-16, 7d
    Feature Extraction           :p2b, 2026-03-23, 7d
    Data Augmentation            :p2c, 2026-03-30, 7d

    section Phase 3 — ML Development
    CNN Architecture             :p3a, 2026-04-06, 7d
    Model Training & Tuning      :p3b, 2026-04-13, 14d
    TFLite Quantization          :p3c, 2026-04-27, 7d

    section Phase 4 — Hardware
    Component Testing            :p4a, 2026-05-04, 7d
    Circuit Assembly (breadboard):p4b, 2026-05-11, 7d
    PCB Design & Fabrication     :p4c, 2026-05-18, 14d
    System Integration           :p4d, 2026-06-01, 7d

    section Phase 5 — Software
    Embedded Software Port       :p5a, 2026-06-08, 7d
    Mobile App (BLE)             :p5b, 2026-06-15, 7d
    System Testing               :p5c, 2026-06-22, 7d

    section Phase 6 — Validation
    Clinical Validation          :p6a, 2026-06-29, 7d
    Field Testing                :p6b, 2026-07-06, 7d

    section Phase 7 — Final
    Documentation & Presentation :p7a, 2026-07-13, 7d
```

---

## 7. Budget Summary

| Category | Component | KWD |
|---|---|---|
| **Processing** | RPi Zero 2 W + 32GB MicroSD | 18.000 |
| **Audio** | MEMS INMP441 + I2S ADC PCM1808 + LM358 Op-Amp | 6.500 |
| **Acoustic** | Stethoscope Chest Piece | 8.000 |
| **Power** | LiPo 2000mAh + TP4056 + Voltage Regulator | 6.500 |
| **Enclosure** | 3D Printed Case + Screws | 6.000 |
| **PCB & Passives** | Custom PCB + Resistors + Capacitors + LEDs + Buttons | 12.600 |
| **Cables & Tools** | JST + Jumpers + USB Cable + Heat Sinks | 4.000 |
| **Contingency** | Reserve for replacements/extras | 20.000 |
| **TOTAL** | | **~81.6 KWD** ✅ (< 120 KWD) |

---

## 8. Success Criteria Checklist

| Metric | Target | Method |
|---|---|---|
| Classification Accuracy | > 90% | Test set on ICBHI 2017 |
| Inference Latency | < 500 ms | `benchmark_inference.py` on RPi Zero 2 W |
| Total Cost | < 120 KWD | BOM tracking |
| Battery Life | > 4 hours | Continuous operation test |
| BLE Connectivity | < 1 sec pairing | Phone test |
| SNR Noise Threshold | > 20 dB | Signal quality checker pre-inference |

---

*Document version 2.0 — Updated with full Implementation Plan + Final Report data*
*Review by: Antigravity AI (Technical Mentor Role) — February 2026*
