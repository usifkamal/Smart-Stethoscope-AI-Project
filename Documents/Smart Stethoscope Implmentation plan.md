# Smart Stethoscope for Automated Pulmonary

# Disease Detection

## Complete Implementation Plan & Architecture

## Ta b l e o f C o n t e n t s

#### 1. Executive Summary

#### 2. System Architecture Overview

#### 3. Hardware Implementation

#### 4. Software Architecture

#### 5. Machine Learning Pipeline

#### 6. Dataset Requirements & Acquisition

#### 7. Development Roadmap

#### 8. Te s t i n g & Va l i d a t i o n S t r a t e g y

#### 9. Budget & Cost Analysis

#### 10. Risk Mitigation

## Executive Summary

## Project Goals

#### Develop a portable, AI-powered smart stethoscope that:

#### Automatically detects abnormal lung sounds (wheezes, crackles)

#### Provides real-time or near real-time diagnosis

#### Operates on low-cost embedded hardware (< 120 KWD)


#### Functions reliably in noisy environments

#### Supports continuous monitoring via wearable form factor

### Selected Hybrid Approach

#### Combining Solution 3 (Wearable Architecture) + Solution 5 (ML Classification)

#### Hardware: MEMS microphone + Raspberry Pi + BLE module

#### Software: CNN-based classification with entropy-based feature extraction

#### Form Factor: Wearable patch for continuous monitoring

## System Architecture Overview

##### ┌─────────────────────────────────────────────────────────────────┐

##### │ SMART STETHOSCOPE SYSTEM │

##### ├─────────────────────────────────────────────────────────────────┤

##### │ │

##### │ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ │

```
│ │ Hardware │──────│ Embedded │──────│ Mobile │ │
│ │ Layer │ │ Processing │ │ Application │ │
│ │ │ │ Layer │ │ │ │
│ │ - MEMS Mic │ │ - Signal │ │ - Results │ │
│ │ - Amplifier │ │ Processing │ │ - History │ │
│ │ - ADC │ │ - ML Model │ │ - Alerts │ │
│ │ - BLE Module │ │ - Features │ │ - Viz │ │
│ └──────────────┘ └──────────────┘ └──────────────┘ │
│ │
└─────────────────────────────────────────────────────────────────┘
```
### Key System Components

#### 1. Audio Acquisition Layer

#### MEMS microphone for lung sound capture

#### Pre-amplification and analog filtering

#### Analog-to-Digital Conversion (ADC)

#### 2. Signal Processing Layer


#### Noise reduction (heartbeat, ambient noise)

#### Bandpass filtering (50-2500 Hz for respiratory sounds)

#### Signal segmentation into breathing cycles

#### Feature extraction (time, frequency, entropy-based)

#### 3. Machine Learning Layer

#### Spectrogram generation (STFT, Mel-spectrogram)

#### CNN-based classification

#### Post-processing and decision making

#### 4. Communication Layer

#### Bluetooth Low Energy (BLE) for wireless transmission

#### Mobile app for visualization and storage

## Hardware Implementation

### Hardware Architecture Diagram

```
Patient Chest
↓
┌─────────────────────────────────────────────────────┐
│ STETHOSCOPE CHEST PIECE │
│ │
│ ┌────────────────────────────────────────────┐ │
│ │ MEMS Microphone (INMP441 or SPH0645) │ │
│ │ - Frequency Range: 20Hz - 20kHz │ │
│ │ - SNR: 61-65 dB │ │
│ │ - Digital I2S Output │ │
│ └────────────────────────────────────────────┘ │
│ ↓ │
│ ┌────────────────────────────────────────────┐ │
│ │ Pre-amplification & Filtering │ │
│ │ - Gain: 40-60 dB │ │
│ │ - Bandpass: 50-2500 Hz │ │
│ └────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

##### ↓

##### ┌─────────────────────────────────────────────────────┐

##### │ RASPBERRY PI ZERO 2 W │

##### │ │

##### │ ┌────────────────────────────────────────────┐ │

```
│ │ ADC Interface (if needed) │ │
│ │ - Sample Rate: 8-16 kHz │ │
│ │ - Bit Depth: 16-bit │ │
│ └────────────────────────────────────────────┘ │
│ ↓ │
│ ┌────────────────────────────────────────────┐ │
│ │ Signal Processing Unit │ │
│ │ - Python/C++ processing │ │
│ │ - Real-time filtering │ │
│ └────────────────────────────────────────────┘ │
│ ↓ │
│ ┌────────────────────────────────────────────┐ │
│ │ ML Inference Engine │ │
│ │ - TensorFlow Lite / ONNX Runtime │ │
│ │ - Optimized CNN model │ │
│ └────────────────────────────────────────────┘ │
│ ↓ │
│ ┌────────────────────────────────────────────┐ │
│ │ Bluetooth Module (Built-in BLE) │ │
│ └────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────┐
│ MOBILE APPLICATION │
│ - Android/iOS App │
│ - Real-time visualization │
│ - Classification results │
│ - Historical data storage │
└─────────────────────────────────────────────────────┘
```
### Bill of Materials (BOM)

```
Component Model/Specification Quantity
```
```
Est.
Cost
(KWD)
```
```
Purpose
```
```
Core Processing
```
```
Raspberry Pi Zero 2
W
```
```
1GHz quad-core,
512MB RAM, BLE
```
```
1 15.000 Main processing unit
```

MicroSD Card 32GB Class 10 1 3.000 OS and storage

Audio Components

MEMS Microphone

```
INMP441 or
SPH0645LM4H
```
```
1 2.500 Sound capture
```
I2S Audio ADC

```
PCM1808 or
ADS
```
```
1 3.000 Audio digitization
```
Op-Amp Circuit LM358 or TL072 1 1.000 Pre-amplification

Power System

LiPo Battery 3.7V 2000mAh 1 4.000 Portable power

Charging Module TP4056 1 1.000 Battery management

Voltage Regulator 3.3V step-down 1 1.500 Power regulation

Enclosure & Misc

3D Printed Case PLA/ABS material 1 5.000 Housing

Stethoscope Chest
Piece

```
Standard diaphragm 1 8.000 Acoustic coupling
```
Cables &
Connectors

```
Various JST,
headers
```
```
1 set 3.000 Connections
```
PCB (Custom) 2-layer FR4 1 10.000 Component mounting

Additional
Components

Resistors/Capacitors Various values 1 kit 2.000 Circuit components

LED Indicators RGB LEDs 3 0.500 Status indication

Push Buttons Ta c t i l e s w i t c h e s 2 0.500 User interface

Development Tools

USB Cable &
Adapter

```
Micro USB 1 2.000 Programming/charging
```
Heat Sinks Aluminum 2 1.000 Thermal management


```
Contingency
```
```
Reserve Budget 20.000 Replacements/extras
```
##### TOTAL

##### 83.

##### KWD

```
Well under 120 KWD
limit
```
### Hardware Assembly Steps

#### Phase 1: Component Testing (Week 1-2)

#### 1. Te s t R a s p b e r r y P i Ze ro 2 W b a s i c f u n c t i o n a l i t y

#### 2. Verify MEMS microphone operation

#### 3. Te s t a u d i o A D C w i t h s a m p l e s i g n a l s

#### 4. Validate power supply stability

#### Phase 2: Audio Circuit Assembly (Week 3-4)

#### 1. Build pre-amplification circuit on breadboard

#### 2. Implement bandpass filter (50-2500 Hz)

#### 3. Connect MEMS mic to Raspberry Pi via I2S

#### 4. Te s t a u d i o c a p t u re a n d ve r i f y q u a l i t y

#### Phase 3: Power Management (Week 5)

#### 1. Integrate LiPo battery with charging circuit

#### 2. Add voltage regulation for stable 3.3V

#### 3. Implement power monitoring

#### 4. Te s t b a t t e r y l i fe u n d e r n o r m a l o p e r a t i o n

#### Phase 4: PCB Design & Fabrication (Week 6-7)

#### 1. Design custom PCB in KiCad/Eagle

#### 2. Order PCB fabrication (online service)

#### 3. Solder components to PCB


#### 4. Te s t a l l c o n n e c t i o n s a n d f u n c t i o n a l i t y

#### Phase 5: Enclosure (Week 8)

#### 1. Design 3D printable case in Fusion 360/Tinkercad

#### 2. Print prototype enclosure

#### 3. Ensure proper ventilation and access

#### 4. Mount all components

#### Phase 6: System Integration (Week 9)

#### 1. Connect all subsystems

#### 2. Te s t e n d -t o - e n d f u n c t i o n a l i t y

#### 3. Calibrate microphone sensitivity

#### 4. Optimize for minimal noise

## Software Architecture

### Software Stack

##### ┌────────────────────────────────────────────────────────┐

##### │ APPLICATION LAYER │

```
│ - Mobile App (Flutter/React Native) │
│ - Web Dashboard (Optional) │
└────────────────────────────────────────────────────────┘
↕ (BLE)
┌────────────────────────────────────────────────────────┐
│ EMBEDDED SOFTWARE LAYER │
│ │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Audio Acquisition Module │ │
│ │ - I2S audio driver │ │
│ │ - Ring buffer management │ │
│ │ - Sample rate: 8 kHz │ │
│ └─────────────────────────────────────────────────┘ │
│ ↓ │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Signal Processing Pipeline │ │
```

```
│ │ - Noise reduction (scipy/librosa) │ │
│ │ - Heartbeat removal │ │
│ │ - Bandpass filtering │ │
│ │ - Breath cycle segmentation │ │
│ └─────────────────────────────────────────────────┘ │
│ ↓ │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Feature Extraction Module │ │
│ │ - STFT / Mel-Spectrogram │ │
│ │ - Entropy features (Shannon, Log Energy) │ │
│ │ - MFCC extraction │ │
│ └─────────────────────────────────────────────────┘ │
│ ↓ │
│ ┌─────────────────────────────────────────────────┐ │
│ │ ML Inference Engine │ │
│ │ - TensorFlow Lite runtime │ │
│ │ - Quantized CNN model (INT8) │ │
│ │ - Post-processing & thresholding │ │
│ └─────────────────────────────────────────────────┘ │
│ ↓ │
│ ┌─────────────────────────────────────────────────┐ │
│ │ Communication Module │ │
│ │ - BLE GATT server │ │
│ │ - Data formatting (JSON) │ │
│ │ - Result transmission │ │
│ └─────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────┘
```
### Core Software Components

#### 1. Audio Acquisition Module ( audio_capture.py )

##### """

```
Audio Capture Module
Handles I2S microphone interface and circular buffer
"""
```
```
import pyaudio
import numpy as np
from collections import deque
import threading
```
```
class AudioCapture:
def __init__(self, sample_rate=8000, chunk_size=1024):
self.sample_rate = sample_rate
```

```
self.chunk_size = chunk_size
self.buffer = deque(maxlen=sample_rate * 10) # 10 seconds buffer
self.is_recording = False
```
```
def start_capture(self):
"""Initialize I2S audio stream"""
self.audio = pyaudio.PyAudio()
self.stream = self.audio.open(
format=pyaudio.paInt16,
channels=1,
rate=self.sample_rate,
input=True,
frames_per_buffer=self.chunk_size,
stream_callback=self._audio_callback
)
self.is_recording = True
self.stream.start_stream()
```
```
def _audio_callback(self, in_data, frame_count, time_info, status):
"""Callback for audio stream"""
audio_data = np.frombuffer(in_data, dtype=np.int16)
self.buffer.extend(audio_data)
return (in_data, pyaudio.paContinue)
```
```
def get_buffer(self, duration=5):
"""Get last N seconds of audio"""
samples = int(duration * self.sample_rate)
return np.array(list(self.buffer)[-samples:])
```
```
def stop_capture(self):
"""Stop audio capture"""
self.is_recording = False
if self.stream:
self.stream.stop_stream()
self.stream.close()
self.audio.terminate()
```
#### 2. Signal Processing Pipeline ( signal_processor.py )

##### """

```
Signal Processing Module
Handles filtering, denoising, and segmentation
"""
```
```
import numpy as np
```

from scipy import signal
from scipy.signal import butter, filtfilt
import librosa

class SignalProcessor:
def __init__(self, sample_rate=8000):
self.sample_rate = sample_rate
self.lowcut = 50 # Hz
self.highcut = 2500 # Hz

def bandpass_filter(self, audio_data):
"""Apply bandpass filter for respiratory sounds"""
nyquist = 0.5 * self.sample_rate
low = self.lowcut / nyquist
high = self.highcut / nyquist

b, a = butter(4, [low, high], btype='band')
filtered = filtfilt(b, a, audio_data)
return filtered

def remove_heartbeat(self, audio_data):
"""Remove heart sounds using adaptive filtering"""
# Heart sounds are typically 20-200 Hz
nyquist = 0.5 * self.sample_rate
heart_high = 200 / nyquist

# Create notch filter for heart sounds
b, a = butter(4, heart_high, btype='high')
cleaned = filtfilt(b, a, audio_data)
return cleaned

def denoise(self, audio_data):
"""Spectral subtraction for noise reduction"""
# Estimate noise from first 0.5 seconds
noise_profile = audio_data[:int(0.5 * self.sample_rate)]

# Perform STFT
f, t, Zxx = signal.stft(audio_data, self.sample_rate, nperseg=256)

# Estimate noise spectrum
noise_spectrum = np.mean(np.abs(signal.stft(noise_profile,
self.sample_rate, nperseg=256)[2]), axis=1)

# Spectral subtraction
magnitude = np.abs(Zxx)
phase = np.angle(Zxx)


# Subtract noise (with floor to avoid negative values)
cleaned_magnitude = np.maximum(magnitude.T - noise_spectrum, 0.1 * magnitude.T).T

# Reconstruct signal
cleaned_Zxx = cleaned_magnitude * np.exp(1j * phase)
_, cleaned_audio = signal.istft(cleaned_Zxx, self.sample_rate)

return cleaned_audio

def segment_breath_cycles(self, audio_data, min_duration=1.0):
"""Segment audio into individual breath cycles"""
# Calculate envelope
analytic_signal = signal.hilbert(audio_data)
envelope = np.abs(analytic_signal)

# Smooth envelope
window = signal.windows.hann(int(0.1 * self.sample_rate))
envelope_smooth = signal.convolve(envelope, window, mode='same') / sum(window)

# Find peaks (breath starts)
peaks, _ = signal.find_peaks(envelope_smooth,
distance=int(min_duration * self.sample_rate),
prominence=np.std(envelope_smooth))

# Extract segments
segments = []
for i in range(len(peaks) - 1):
start = peaks[i]
end = peaks[i + 1]
segments.append(audio_data[start:end])

return segments

def process_pipeline(self, audio_data):
"""Complete processing pipeline"""
# Step 1: Bandpass filter
filtered = self.bandpass_filter(audio_data)

# Step 2: Remove heartbeat
no_heart = self.remove_heartbeat(filtered)

# Step 3: Denoise
denoised = self.denoise(no_heart)

# Step 4: Segment
segments = self.segment_breath_cycles(denoised)


#### 3. Feature Extraction Module ( feature_extractor.py )

```
return segments
```
##### """

```
Feature Extraction Module
Extracts time-frequency features for ML model
"""
```
```
import numpy as np
import librosa
from scipy.stats import entropy
from scipy import signal as sp_signal
```
```
class FeatureExtractor:
def __init__(self, sample_rate=8000, n_mels=64, n_fft=512):
self.sample_rate = sample_rate
self.n_mels = n_mels
self.n_fft = n_fft
```
```
def extract_mel_spectrogram(self, audio_segment):
"""Generate Mel-spectrogram"""
mel_spec = librosa.feature.melspectrogram(
y=audio_segment,
sr=self.sample_rate,
n_fft=self.n_fft,
hop_length=self.n_fft // 4,
n_mels=self.n_mels
)
```
```
# Convert to dB scale
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
```
```
return mel_spec_db
```
```
def extract_mfcc(self, audio_segment, n_mfcc=13):
"""Extract MFCC features"""
mfcc = librosa.feature.mfcc(
y=audio_segment,
sr=self.sample_rate,
n_mfcc=n_mfcc,
n_fft=self.n_fft
)
```
```
# Calculate delta and delta-delta
```

mfcc_delta = librosa.feature.delta(mfcc)
mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

return np.vstack([mfcc, mfcc_delta, mfcc_delta2])

def extract_entropy_features(self, audio_segment):
"""Extract entropy-based features"""
# Shannon Entropy
shannon_ent = entropy(np.abs(audio_segment) + 1e-10)

# Log Energy Entropy
energy = audio_segment ** 2
log_energy = np.log(energy + 1e-10)
log_energy_ent = entropy(log_energy - np.min(log_energy) + 1e-10)

# Spectral Entropy
f, psd = sp_signal.periodogram(audio_segment, self.sample_rate)
psd_norm = psd / np.sum(psd)
spectral_ent = entropy(psd_norm)

return {
'shannon_entropy': shannon_ent,
'log_energy_entropy': log_energy_ent,
'spectral_entropy': spectral_ent
}

def extract_statistical_features(self, audio_segment):
"""Extract statistical time-domain features"""
features = {
'mean': np.mean(audio_segment),
'std': np.std(audio_segment),
'max': np.max(np.abs(audio_segment)),
'rms': np.sqrt(np.mean(audio_segment ** 2)),
'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(audio_segment)),
'kurtosis': sp_signal.kurtosis(audio_segment),
'skewness': sp_signal.skew(audio_segment)
}

return features

def extract_all_features(self, audio_segment):
"""Extract complete feature set"""
features = {}

# Spectrogram features
features['mel_spectrogram'] = self.extract_mel_spectrogram(audio_segment)
features['mfcc'] = self.extract_mfcc(audio_segment)


## Machine Learning Pipeline

### ML Architecture

##### ┌─────────────────────────────────────────────────────────────┐

##### │ TRAINING PIPELINE │

##### └─────────────────────────────────────────────────────────────┘

##### 1. DATA COLLECTION & PREPROCESSING

```
├── Raw Audio Files (.wav)
├── Data Augmentation
│ ├── Time stretching
│ ├── Pitch shifting
│ ├── Adding background noise
│ └── Mixing samples
└── Labeling (Normal, Wheezes, Crackles, Both)
```
2. FEATURE EXTRACTION
├── Mel-Spectrogram (64 x Time)
├── MFCC (39 coefficients)
└── Entropy Features (3 values)
3. MODEL ARCHITECTURE (2D CNN)
├── Input Layer: [batch, height, width, channels]
├── Conv2D Block 1: 32 filters, 3x3, ReLU
├── MaxPooling2D: 2x
├── Conv2D Block 2: 64 filters, 3x3, ReLU
├── MaxPooling2D: 2x
├── Conv2D Block 3: 128 filters, 3x3, ReLU
├── GlobalAveragePooling2D
├── Dense: 256 units, ReLU, Dropout(0.5)
├── Dense: 128 units, ReLU, Dropout(0.3)
└── Output: 4 units, Softmax (Normal, Wheeze, Crackle, Both)

```
# Entropy features
features['entropy'] = self.extract_entropy_features(audio_segment)
```
```
# Statistical features
features['statistics'] = self.extract_statistical_features(audio_segment)
```
```
return features
```

##### 4. TRAINING

```
├── Optimizer: Adam (lr=0.001)
├── Loss: Categorical Crossentropy
├── Metrics: Accuracy, Precision, Recall, F1-Score
├── Epochs: 100 (with early stopping)
└── Validation Split: 20%
```
5. MODEL OPTIMIZATION
├── Quantization (FP32 → INT8)
├── Pruning (remove 30% weights)
└── TensorFlow Lite Conversion
6. DEPLOYMENT
└── Transfer to Raspberry Pi

### CNN Model Implementation

#### Model Definition ( model_cnn.py )

##### """

```
CNN Model for Respiratory Sound Classification
"""
```
```
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
```
```
class RespiratoryClassifier:
def __init__(self, input_shape=(64, 128, 1), num_classes=4):
"""
Initialize classifier
input_shape: (n_mels, time_steps, channels)
num_classes: Normal, Wheeze, Crackle, Both
"""
self.input_shape = input_shape
self.num_classes = num_classes
self.model = self._build_model()
```
```
def _build_model(self):
"""Build CNN architecture"""
inputs = keras.Input(shape=self.input_shape)
```
```
# Block 1
x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
```

x = layers.BatchNormalization()(x)
x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.25)(x)

# Block 2
x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = layers.BatchNormalization()(x)
x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.25)(x)

# Block 3
x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = layers.BatchNormalization()(x)
x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = layers.BatchNormalization()(x)
x = layers.GlobalAveragePooling2D()(x)

# Fully connected layers
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)

# Output layer
outputs = layers.Dense(self.num_classes, activation='softmax')(x)

model = models.Model(inputs=inputs, outputs=outputs)

return model

def compile_model(self, learning_rate=0.001):
"""Compile model with optimizer and loss"""
self.model.compile(
optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
loss='categorical_crossentropy',
metrics=[
'accuracy',
keras.metrics.Precision(name='precision'),
keras.metrics.Recall(name='recall'),
keras.metrics.AUC(name='auc')
]
)


def train(self, train_data, val_data, epochs=100, batch_size=32):
"""Train the model"""
callbacks = [
keras.callbacks.EarlyStopping(
monitor='val_loss',
patience=15,
restore_best_weights=True
),
keras.callbacks.ReduceLROnPlateau(
monitor='val_loss',
factor=0.5,
patience=5,
min_lr=1e-
),
keras.callbacks.ModelCheckpoint(
'best_model.h5',
monitor='val_accuracy',
save_best_only=True
)
]

history = self.model.fit(
train_data,
validation_data=val_data,
epochs=epochs,
batch_size=batch_size,
callbacks=callbacks
)

return history

def convert_to_tflite(self, model_path='model.tflite'):
"""Convert model to TensorFlow Lite with quantization"""
converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

# Apply optimizations
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.int8]

tflite_model = converter.convert()

# Save model
with open(model_path, 'wb') as f:
f.write(tflite_model)

print(f"TFLite model saved to {model_path}")
print(f"Model size: {len(tflite_model) / 1024:.2f} KB")


#### Model Training Script ( train_model.py )

##### """

```
Training script for respiratory classifier
"""
```
```
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from model_cnn import RespiratoryClassifier
import matplotlib.pyplot as plt
```
```
def load_dataset(data_path):
"""
Load preprocessed dataset
Returns: X (features), y (labels)
"""
# This should load your prepared dataset
# Format: numpy arrays or TFRecords
data = np.load(data_path, allow_pickle=True)
```
```
X = data['features'] # Shape: (samples, 64, 128, 1)
y = data['labels'] # Shape: (samples, 4)
```
```
return X, y
```
```
def create_data_augmentation():
"""Create data augmentation pipeline"""
return tf.keras.Sequential([
# Add slight time shifts
layers.experimental.preprocessing.RandomTranslation(
height_factor=0.0,
width_factor=0.
),
# Add frequency shifts
layers.experimental.preprocessing.RandomTranslation(
height_factor=0.1,
width_factor=0.
)
])
```
```
def plot_training_history(history):
"""Plot training metrics"""
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
```

# Accuracy
axes[0, 0].plot(history.history['accuracy'], label='Train')
axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
axes[0, 0].set_title('Model Accuracy')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].legend()

# Loss
axes[0, 1].plot(history.history['loss'], label='Train')
axes[0, 1].plot(history.history['val_loss'], label='Validation')
axes[0, 1].set_title('Model Loss')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].legend()

# Precision
axes[1, 0].plot(history.history['precision'], label='Train')
axes[1, 0].plot(history.history['val_precision'], label='Validation')
axes[1, 0].set_title('Precision')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].legend()

# Recall
axes[1, 1].plot(history.history['recall'], label='Train')
axes[1, 1].plot(history.history['val_recall'], label='Validation')
axes[1, 1].set_title('Recall')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Recall')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

def main():
# Load data
print("Loading dataset...")
X, y = load_dataset('processed_data.npz')

# Split data
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
)

X_train, X_val, y_train, y_val = train_test_split(


```
X_train, y_train, test_size=0.2, random_state=42,
stratify=np.argmax(y_train, axis=1)
)
```
```
print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
```
```
# Create model
print("Building model...")
classifier = RespiratoryClassifier(input_shape=(64, 128, 1), num_classes=4)
classifier.compile_model(learning_rate=0.001)
```
```
# Print model summary
classifier.model.summary()
```
```
# Train model
print("Training model...")
history = classifier.train(
(X_train, y_train),
(X_val, y_val),
epochs=100,
batch_size=
)
```
```
# Plot results
plot_training_history(history)
```
```
# Evaluate on test set
print("Evaluating on test set...")
test_results = classifier.model.evaluate(X_test, y_test)
print(f"Test Loss: {test_results[0]:.4f}")
print(f"Test Accuracy: {test_results[1]:.4f}")
```
```
# Convert to TFLite
print("Converting to TensorFlow Lite...")
classifier.convert_to_tflite('respiratory_model.tflite')
```
```
print("Training complete!")
```
```
if __name__ == "__main__":
main()
```
### Te n s o r F l ow L i t e I n fe r e n c e o n R a s p b e r r y P i

#### Inference Engine ( inference_engine.py )


##### """

TensorFlow Lite Inference Engine for Raspberry Pi
"""

import numpy as np
import tflite_runtime.interpreter as tflite

class RespiratoryInference:
def __init__(self, model_path='respiratory_model.tflite'):
"""Initialize TFLite interpreter"""
self.interpreter = tflite.Interpreter(model_path=model_path)
self.interpreter.allocate_tensors()

# Get input and output details
self.input_details = self.interpreter.get_input_details()
self.output_details = self.interpreter.get_output_details()

# Class names
self.class_names = ['Normal', 'Wheeze', 'Crackle', 'Both']

def preprocess(self, mel_spectrogram):
"""Preprocess spectrogram for model input"""
# Ensure correct shape
if mel_spectrogram.shape != (64, 128):
# Resize if needed
from scipy.ndimage import zoom
zoom_factors = (64 / mel_spectrogram.shape[0],
128 / mel_spectrogram.shape[1])
mel_spectrogram = zoom(mel_spectrogram, zoom_factors)

# Add batch and channel dimensions
input_data = np.expand_dims(mel_spectrogram, axis=(0, -1))

# Convert to float32
input_data = input_data.astype(np.float32)

# Normalize
input_data = (input_data - np.mean(input_data)) / (np.std(input_data) + 1e-8)

return input_data

def predict(self, mel_spectrogram):
"""Run inference on mel-spectrogram"""
# Preprocess
input_data = self.preprocess(mel_spectrogram)


## Dataset Requirements & Acquisition

### Dataset Specifications

#### Primary Datasets

#### 1. ICBHI 2017 Respiratory Sound Database

#### Source: International Conference on Biomedical Health Informatics

#### URL: https://bhichallenge.med.auth.gr/

```
# Set input tensor
self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
```
```
# Run inference
self.interpreter.invoke()
```
```
# Get output
output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
predictions = output_data[0]
```
```
# Get predicted class and confidence
predicted_class_idx = np.argmax(predictions)
confidence = predictions[predicted_class_idx]
predicted_class = self.class_names[predicted_class_idx]
```
```
result = {
'predicted_class': predicted_class,
'confidence': float(confidence),
'probabilities': {
self.class_names[i]: float(predictions[i])
for i in range(len(self.class_names))
}
}
```
```
return result
```
```
def predict_batch(self, spectrograms):
"""Run inference on multiple spectrograms"""
results = []
for spec in spectrograms:
results.append(self.predict(spec))
return results
```

#### Content:

#### 920 annotated recordings

#### 126 subjects (adults and children)

#### Duration: 10-90 seconds each

#### 6,898 respiratory cycles

#### Labels: Normal, Crackles, Wheezes, Both

#### Format: .wav (16-bit, various sample rates)

#### Size: ~5 GB

#### 2. Respiratory Sound Database (RSD)

#### Source: Karolinska University Hospital

#### Content:

#### 72 recordings from 36 patients

#### Multiple auscultation points

#### Includes COPD, pneumonia, asthma cases

#### Format: .wav

#### Annotations: Detailed clinical metadata

#### 3. SPRSound Database

#### Content: 2,683 recordings

#### Subjects: 55 patients

#### Conditions: Healthy, COPD, URTI, Bronchitis, Pneumonia

#### Data Distribution Target

```
Class Training Samples Validation Te s t To t a l
```
```
Normal 2,000 400 400 2,800
```
```
Wheezes 1,500 300 300 2,100
```
```
Crackles 1,500 300 300 2,100
```

```
Both 1,000 200 200 1,400
```
```
To t a l 6,000 1,200 1,200 8,400
```
### Data Acquisition Process

#### Step 1: Download Public Datasets

#### Step 2: Data Preprocessing Script

```
# Download ICBHI dataset
wget https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database.zip
unzip ICBHI_final_database.zip
```
```
# Organize files
mkdir -p datasets/icbhi/{audio,annotations}
mv ICBHI_final_database/*.wav datasets/icbhi/audio/
mv ICBHI_final_database/*.txt datasets/icbhi/annotations/
```
##### """

```
Data preprocessing and augmentation
"""
```
```
import os
import numpy as np
import librosa
import pandas as pd
from sklearn.model_selection import train_test_split
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift
```
```
class DataPreprocessor:
def __init__(self, dataset_path, sample_rate=8000):
self.dataset_path = dataset_path
self.sample_rate = sample_rate
```
```
# Audio augmentation pipeline
self.augment = Compose([
AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
TimeStretch(min_rate=0.9, max_rate=1.1, p=0.5),
PitchShift(min_semitones=-2, max_semitones=2, p=0.5)
])
```
```
def load_audio(self, file_path):
"""Load and resample audio file"""
```

audio, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
return audio

def parse_annotations(self, annotation_file):
"""Parse ICBHI annotation format"""
annotations = []
with open(annotation_file, 'r') as f:
for line in f:
parts = line.strip().split('\t')
if len(parts) == 4:
start, end, crackles, wheezes = parts
annotations.append({
'start': float(start),
'end': float(end),
'crackles': int(crackles),
'wheezes': int(wheezes)
})
return annotations

def segment_audio(self, audio, annotations, segment_duration=5.0):
"""Segment audio based on annotations"""
segment_length = int(segment_duration * self.sample_rate)
segments = []
labels = []

for ann in annotations:
start_sample = int(ann['start'] * self.sample_rate)
end_sample = int(ann['end'] * self.sample_rate)

# Extract segment
segment = audio[start_sample:end_sample]

# Pad or truncate to fixed length
if len(segment) < segment_length:
segment = np.pad(segment, (0, segment_length - len(segment)))
else:
segment = segment[:segment_length]

segments.append(segment)

# Determine label
if ann['crackles'] == 1 and ann['wheezes'] == 1:
label = 3 # Both
elif ann['crackles'] == 1:
label = 2 # Crackles
elif ann['wheezes'] == 1:
label = 1 # Wheezes


else:
label = 0 # Normal

labels.append(label)

return segments, labels

def process_dataset(self, output_path='processed_data.npz',
augment_factor=3):
"""Process entire dataset"""
all_features = []
all_labels = []

audio_dir = os.path.join(self.dataset_path, 'audio')
ann_dir = os.path.join(self.dataset_path, 'annotations')

for audio_file in os.listdir(audio_dir):
if not audio_file.endswith('.wav'):
continue

print(f"Processing {audio_file}...")

# Load audio
audio_path = os.path.join(audio_dir, audio_file)
audio = self.load_audio(audio_path)

# Load annotations
ann_file = audio_file.replace('.wav', '.txt')
ann_path = os.path.join(ann_dir, ann_file)

if not os.path.exists(ann_path):
continue

annotations = self.parse_annotations(ann_path)

# Segment audio
segments, labels = self.segment_audio(audio, annotations)

# Extract features from segments
for segment, label in zip(segments, labels):
# Original segment
mel_spec = self.extract_mel_spectrogram(segment)
all_features.append(mel_spec)
all_labels.append(label)

# Augmented versions
for _ in range(augment_factor):


aug_segment = self.augment(samples=segment, sample_rate=self.sample_rate)
mel_spec_aug = self.extract_mel_spectrogram(aug_segment)
all_features.append(mel_spec_aug)
all_labels.append(label)

# Convert to numpy arrays
X = np.array(all_features)
y = np.array(all_labels)

# One-hot encode labels
y_onehot = tf.keras.utils.to_categorical(y, num_classes=4)

# Add channel dimension
X = np.expand_dims(X, axis=-1)

# Save processed data
np.savez_compressed(output_path, features=X, labels=y_onehot)

print(f"Processed {len(X)} samples")
print(f"Saved to {output_path}")

return X, y_onehot

def extract_mel_spectrogram(self, audio):
"""Extract mel-spectrogram"""
mel_spec = librosa.feature.melspectrogram(
y=audio,
sr=self.sample_rate,
n_fft=512,
hop_length=128,
n_mels=64,
fmax=2500
)

mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

# Resize to fixed time dimension
if mel_spec_db.shape[1] != 128:
from scipy.ndimage import zoom
zoom_factor = 128 / mel_spec_db.shape[1]
mel_spec_db = zoom(mel_spec_db, (1, zoom_factor))

return mel_spec_db

# Usage
if __name__ == "__main__":
preprocessor = DataPreprocessor('datasets/icbhi')


### Data Quality Assurance

#### 1. Audio Quality Checks

#### Remove recordings with excessive noise (SNR < 10 dB)

#### Filter out clipped or saturated signals

#### Verify sample rate consistency

#### 2. Label Validation

#### Cross-check annotations with clinical records

#### Remove ambiguous cases

#### Balance class distribution through augmentation

#### 3. Train/Val/Test Split

#### Stratified split to maintain class balance

#### Patient-level split (no patient in multiple sets)

#### Final ratio: 60% train / 20% validation / 20% test

## Development Roadmap

### Phase-by-Phase Implementation Plan

```
Timeline: 20 Weeks (5 Months)
Start Date: Week 1
Target Completion: Week 20
```
### Phase 1: Setup & Data Collection (Weeks 1-3)

#### Week 1: Environment Setup

#### Set up development environment

#### Install Python 3.9+

#### Install TensorFlow 2.x

```
X, y = preprocessor.process_dataset('processed_data.npz', augment_factor=3)
```

#### Install librosa, scipy, numpy

#### Set up Raspberry Pi OS

#### Acquire hardware components

#### Order all BOM items

#### Verify component compatibility

#### Literature review finalization

#### Document key findings

#### Identify best practices

#### Deliverables:

#### Development environment configured

#### Hardware procurement initiated

#### Project repository created (GitHub/GitLab)

#### Week 2-3: Dataset Acquisition

#### Download public datasets

#### ICBHI database

#### RSD database

#### SPRSound database

#### Organize data structure

#### Create folder hierarchy

#### Standardize file naming

#### Initial data exploration

#### Analyze audio characteristics

#### Review label distribution

#### Identify data quality issues

#### Deliverables:

#### Complete dataset downloaded (~8GB)


#### Data organization documented

#### Initial data analysis report

### Phase 2: Data Preprocessing & Feature Engineering (Weeks 4-6)

#### Week 4: Audio Preprocessing

#### Implement audio loading pipeline

#### Apply resampling to 8kHz

#### Implement noise reduction

#### Te s t b a n d p a s s f i l t e r i n g

#### Code Tasks:

```
# Implement:
```
- audio_loader.py
- noise_reducer.py
- signal_filter.py

#### Week 5: Feature Extraction

#### Implement Mel-spectrogram extraction

#### Implement MFCC calculation

#### Implement entropy features

#### Validate feature quality

#### Code Tasks:

```
# Implement:
```
- feature_extractor.py
- feature_validator.py

#### Week 6: Data Augmentation

#### Implement time stretching

#### Implement pitch shifting


#### Implement noise injection

#### Generate augmented dataset

#### Deliverables:

#### Preprocessed dataset (8,400 samples)

#### Feature extraction pipeline

#### Data augmentation pipeline

#### Features saved in .npz format

### Phase 3: Model Development (Weeks 7-10)

#### Week 7: Model Architecture

#### Design CNN architecture

#### Implement model in TensorFlow/Keras

#### Set up training pipeline

#### Configure loss functions and metrics

#### Code Tasks:

```
# Implement:
```
- model_cnn.py
- training_pipeline.py
- metrics.py

#### Week 8-9: Model Training

#### Train baseline model

#### Perform hyperparameter tuning

#### Learning rate

#### Batch size

#### Dropout rates

#### Number of filters


#### Implement cross-validation

#### Track experiments (TensorBoard/Weights & Biases)

#### Training Configuration:

```
Batch Size: 32
Learning Rate: 0.001
Epochs: 100
Optimizer: Adam
Early Stopping: Patience 15
```
#### Week 10: Model Optimization

#### Apply model pruning

#### Quantize to INT8

#### Convert to TensorFlow Lite

#### Benchmark inference speed

#### Deliverables:

#### Trained model (accuracy > 90%)

#### TFLite model (< 2 MB)

#### Training logs and plots

#### Model performance report

### Phase 4: Hardware Integration (Weeks 11-14)

#### Week 11: Component Testing

#### Te s t M E M S m i c ro p h o n e

#### Te s t R a s p b e r r y P i a u d i o c a p t u re

#### Te s t p owe r m a n a g e m e n t

#### Verify all component functionality

#### Week 12: Circuit Assembly


#### Build pre-amplification circuit

#### Assemble bandpass filter

#### Connect MEMS to Raspberry Pi

#### Te s t a u d i o p i p e l i n e e n d -t o - e n d

#### Week 13: PCB Design

#### Design PCB schematic

#### Layout PCB in CAD software

#### Order PCB fabrication

#### Solder components on PCB

#### Week 14: System Integration

#### Integrate all hardware modules

#### Install embedded software

#### Te s t M L i n fe re n c e o n d e v i c e

#### Measure power consumption

#### Deliverables:

#### Functional hardware prototype

#### PCB design files

#### System integration test report

#### Power consumption analysis

### Phase 5: Software Integration (Weeks 15-17)

#### Week 15: Embedded Software

#### Port code to Raspberry Pi

#### Optimize for low latency

#### Implement real-time processing


#### Te s t i n fe re n c e s p e e d

#### Performance Targets:

#### Inference time: < 500 ms

#### CPU usage: < 70%

#### Memory usage: < 300 MB

#### Week 16: Mobile Application

#### Design UI/UX mockups

#### Develop BLE connectivity

#### Implement result visualization

#### Add data logging features

#### Mobile App Features:

#### Real-time waveform display

#### Classification results

#### Historical data viewing

#### Export to PDF

#### Week 17: System Testing

#### End-to-end integration testing

#### BLE communication testing

#### Battery life testing

#### Stress testing

#### Deliverables:

#### Embedded software deployed

#### Mobile app (Android/iOS)

#### Integration test results

#### User manual draft


### Phase 6: Validation & Testing (Weeks 18-19)

#### Week 18: Clinical Validation

#### Collect test recordings

#### Compare with doctor’s diagnosis

#### Calculate accuracy metrics

#### Identify failure cases

#### Validation Metrics:

#### Sensitivity (Recall)

#### Specificity

#### Precision

#### F1-Score

#### Confusion Matrix

#### Week 19: Field Testing

#### Te s t i n n o i sy e nv i ro n m e n t s

#### Te s t w i t h d i f fe re n t p a t i e n t t y p e s

#### Measure user satisfaction

#### Gather feedback

#### Te s t S c e n a r i o s :

#### Clinic environment

#### Home use

#### Emergency room simulation

#### Outdoor conditions

#### Deliverables:

#### Validation report

#### Performance benchmarks


#### User feedback summary

### Phase 7: Documentation & Presentation (Week 20)

#### Week 20: Final Deliverables

#### Complete final report

#### Prepare presentation slides

#### Create demonstration video

#### Compile all documentation

#### Final Deliverables:

#### 1. Hardware:

#### Functional prototype

#### PCB design files

#### 3D-printed enclosure

#### 2. Software:

#### Source code (GitHub repository)

#### Trained ML model

#### Mobile application

#### 3. Documentation:

#### Final project report

#### User manual

#### Te c h n i c a l d o c u m e n t a t i o n

#### Presentation slides

#### 4. Demonstration:

#### Live demo

#### Video demonstration

#### Performance metrics


## Te s t i n g & Va l i d a t i o n S t r a t e g y

### Te s t i n g P y r a m i d

##### ┌─────────────────┐

```
│ System Tests │ (10%)
│ - End-to-End │
└─────────────────┘
┌───────────────────────┐
│ Integration Tests │ (30%)
│ - Module Interaction │
└───────────────────────┘
┌─────────────────────────────────┐
│ Unit Tests │ (60%)
│ - Individual Functions │
└─────────────────────────────────┘
```
### Unit Tests

#### Audio Processing Tests

```
# test_audio_processing.py
```
```
import unittest
import numpy as np
from signal_processor import SignalProcessor
```
```
class TestAudioProcessing(unittest.TestCase):
def setUp(self):
self.processor = SignalProcessor(sample_rate=8000)
# Generate test signal
t = np.linspace(0, 1, 8000)
self.test_audio = np.sin(2 * np.pi * 440 * t) # 440 Hz sine wave
```
```
def test_bandpass_filter(self):
"""Test bandpass filter preserves desired frequencies"""
filtered = self.processor.bandpass_filter(self.test_audio)
```
```
# Check output shape
self.assertEqual(len(filtered), len(self.test_audio))
```
```
# Check frequency content
```

```
fft = np.fft.fft(filtered)
freqs = np.fft.fftfreq(len(filtered), 1/8000)
peak_freq = abs(freqs[np.argmax(np.abs(fft))])
```
```
# 440 Hz should be preserved
self.assertAlmostEqual(peak_freq, 440, delta=10)
```
```
def test_heartbeat_removal(self):
"""Test heart sound removal"""
# Add low-frequency component (heart sound simulation)
heart_sound = np.sin(2 * np.pi * 60 * np.linspace(0, 1, 8000))
mixed = self.test_audio + heart_sound
```
```
cleaned = self.processor.remove_heartbeat(mixed)
```
```
# Low frequencies should be attenuated
fft_original = np.fft.fft(mixed)
fft_cleaned = np.fft.fft(cleaned)
```
```
# Energy at 60 Hz should be reduced
self.assertLess(np.abs(fft_cleaned[60]), np.abs(fft_original[60]))
```
```
if __name__ == '__main__':
unittest.main()
```
#### Feature Extraction Tests

```
# test_features.py
```
```
import unittest
import numpy as np
from feature_extractor import FeatureExtractor
```
```
class TestFeatureExtraction(unittest.TestCase):
def setUp(self):
self.extractor = FeatureExtractor(sample_rate=8000)
# Generate test audio
self.test_audio = np.random.randn(8000)
```
```
def test_mel_spectrogram_shape(self):
"""Test mel-spectrogram output shape"""
mel_spec = self.extractor.extract_mel_spectrogram(self.test_audio)
```
```
# Should be (n_mels, time_steps)
self.assertEqual(mel_spec.shape[0], 64)
```

### Integration Tests

#### End-to-End Pipeline Test

```
# test_integration.py
```
```
import unittest
from audio_capture import AudioCapture
from signal_processor import SignalProcessor
from feature_extractor import FeatureExtractor
from inference_engine import RespiratoryInference
```
```
class TestIntegration(unittest.TestCase):
def setUp(self):
self.capture = AudioCapture(sample_rate=8000)
self.processor = SignalProcessor(sample_rate=8000)
self.extractor = FeatureExtractor(sample_rate=8000)
self.inference = RespiratoryInference('test_model.tflite')
```
```
def test_full_pipeline(self):
"""Test complete processing pipeline"""
# Simulate audio capture
test_audio = np.random.randn(40000) # 5 seconds
```
```
# Process
segments = self.processor.process_pipeline(test_audio)
self.assertGreater(len(segments), 0)
```
```
def test_entropy_features(self):
"""Test entropy feature extraction"""
entropy_feats = self.extractor.extract_entropy_features(self.test_audio)
```
```
# Check all entropy values are present
self.assertIn('shannon_entropy', entropy_feats)
self.assertIn('log_energy_entropy', entropy_feats)
self.assertIn('spectral_entropy', entropy_feats)
```
```
# Entropy should be positive
for key, value in entropy_feats.items():
self.assertGreaterEqual(value, 0)
```
```
if __name__ == '__main__':
unittest.main()
```

```
# Extract features
features = self.extractor.extract_all_features(segments[0])
self.assertIn('mel_spectrogram', features)
```
```
# Run inference
result = self.inference.predict(features['mel_spectrogram'])
```
```
# Validate result structure
self.assertIn('predicted_class', result)
self.assertIn('confidence', result)
self.assertGreater(result['confidence'], 0)
self.assertLessEqual(result['confidence'], 1)
```
```
if __name__ == '__main__':
unittest.main()
```
### Performance Benchmarks

#### Inference Speed Test

```
# benchmark_inference.py
```
```
import time
import numpy as np
from inference_engine import RespiratoryInference
```
```
def benchmark_inference(model_path, num_iterations=100):
"""Benchmark model inference speed"""
inference = RespiratoryInference(model_path)
```
```
# Generate random spectrograms
test_specs = [np.random.randn(64, 128) for _ in range(num_iterations)]
```
```
# Warm-up
for _ in range(10):
inference.predict(test_specs[0])
```
```
# Benchmark
start_time = time.time()
for spec in test_specs:
result = inference.predict(spec)
end_time = time.time()
```
```
avg_time = (end_time - start_time) / num_iterations
```

```
print(f"Average inference time: {avg_time*1000:.2f} ms")
print(f"Throughput: {1/avg_time:.2f} inferences/second")
```
```
return avg_time
```
```
if __name__ == "__main__":
avg_time = benchmark_inference('respiratory_model.tflite')
```
```
# Target: < 500 ms per inference
assert avg_time < 0.5, "Inference too slow!"
```
### Validation Metrics

#### Classification Metrics

```
# calculate_metrics.py
```
```
from sklearn.metrics import (
accuracy_score, precision_score, recall_score,
f1_score, confusion_matrix, classification_report
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```
```
def calculate_metrics(y_true, y_pred, class_names):
"""Calculate and display classification metrics"""
```
```
# Overall metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')
```
```
print("Overall Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
```
```
# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
```

```
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
```
```
return {
'accuracy': accuracy,
'precision': precision,
'recall': recall,
'f1': f1,
'confusion_matrix': cm
}
```
## Budget & Cost Analysis

### Detailed Cost Breakdown

```
Category Item Qty
```
```
Unit
Price
(KWD)
```
```
To t a l
(KWD)
```
```
Notes
```
```
Processing
```
```
Raspberry Pi Zero 2 W 1 15.000 15.000 Main compute
```
```
MicroSD Card 32GB 1 3.000 3.000 Storage
```
```
Audio
System
```
```
MEMS Microphone
(INMP441)
```
```
1 2.500 2.500 Sound capture
```
```
I2S ADC (PCM1808) 1 3.000 3.000 Audio conversion
```
```
Op-Amp IC (LM358) 2 0.500 1.000 Amplification
```
```
Stethoscope Chest
Piece
```
```
1 8.000 8.000 Acoustic coupling
```

Power

```
LiPo Battery 2000mAh 1 4.000 4.000 Portable power
```
```
TP4056 Charger 1 1.000 1.000 Battery charging
```
```
Voltage Regulator 1 1.500 1.500 Power regulation
```
Enclosure

```
3D Printing (PLA) 100g 0.050 5.000 Custom case
```
```
Screws/Standoffs 1 set 1.000 1.000 Assembly
```
PCB &
Components

```
Custom PCB (2-layer) 1 10.000 10.000 Circuit board
```
```
Resistors Kit 1 1.000 1.000 Passive components
```
```
Capacitors Kit 1 1.000 1.000 Passive components
```
```
LEDs (RGB) 3 0.200 0.600 Status indicators
```
```
Push Buttons 2 0.250 0.500 User input
```
Cables &
Connectors

```
JST Connectors 5 0.200 1.000 Wire connections
```
```
Jumper Wires
```
##### 1

```
pack
```
```
1.000 1.000 Breadboard testing
```
```
USB Cable 1 2.000 2.000 Programming/charge
```
```
Heat Sinks 2 0.500 1.000
```
```
Thermal
management
```
Development
To o l s

```
Breadboard 1 2.000 2.000 Prototyping
```
```
Multimeter 1 8.000 8.000 Te s t i n g ( re u s a b l e )
```
```
Soldering Iron 1 12.000 12.000 Assembly (reusable)
```

```
Contingency
```
```
Reserve/Replacements - - 20.000 Buffer for issues
```
##### TOTAL

##### 104.100

##### KWD

```
Under budget!
```
### Cost Optimization Strategies

#### 1. Use University Resources

#### 3D printing lab (save 5 KWD)

#### Electronics lab equipment (save 20 KWD on tools)

#### PCB fabrication facilities

#### 2. Bulk Ordering

#### Order components in small bulk for discounts

#### Share shipping costs with other students

#### 3. Open-Source Alternatives

#### Use free CAD software (KiCad, FreeCAD)

#### Leverage open-source datasets

#### Use free cloud services for initial testing

### Return on Investment (ROI)

#### Cost Comparison with Commercial Solutions:

#### Commercial smart stethoscopes: 300-800 KWD

#### Our solution: 104 KWD

#### Savings: ~75% cost reduction

#### Value Proposition:

#### Affordable for clinics in low-resource settings

#### Open-source and customizable

#### Educational value for students

#### Potential for commercial development


## Risk Mitigation

### Risk Assessment Matrix

```
Risk Probability Impact Severity Mitigation Strategy
```
```
Te c h n i c a l R i s ks
```
```
Model accuracy <
90%
```
```
Medium High Critical
```
- Use ensemble
methods<br>- Increase
dataset size<br>- Try
different architectures

```
Hardware failure Low Medium Moderate
```
- Order backup
components<br>- Test
thoroughly before integration

```
Power
consumption too
high
```
```
Medium Medium Moderate
```
- Optimize code<br>- Use
sleep modes<br>- Consider
larger battery

```
Inference too slow Low High High
```
- Quantize model more
aggressively<br>- Optimize
preprocessing<br>- Use
C++ implementation

```
Data Risks
```
```
Insufficient training
data
```
```
Low High High
```
- Use data
augmentation<br>- Combine
multiple datasets<br>-
Synthetic data generation

```
Data quality issues Medium Medium Moderate
```
- Implement quality
checks<br>- Manual
validation<br>- Outlier
detection

```
Class imbalance High Medium Moderate
```
- Oversample minority
classes<br>- Use weighted
loss function<br>- SMOTE
technique

```
Project
```

```
Management
```
```
Timeline delays Medium Medium Moderate
```
- Weekly progress
meetings<br>- Buffer time in
schedule<br>- Parallel
workstreams

```
Te a m m e m b e r
unavailability
```
```
Low Medium Moderate
```
- Cross-training<br>-
Documentation<br>- Regular
backups

```
Budget overrun Low Medium Moderate
```
- 20 KWD contingency<br>-
Track expenses weekly<br>-
Prioritize critical components

```
Regulatory/Ethical
```
```
Privacy concerns Low High High
```
- Encrypt data
transmission<br>- Local
processing<br>- Clear
consent forms

```
Medical liability Low Critical Critical
```
- Disclaimer: “Assistant tool
only”<br>- Require clinical
validation<br>- Insurance
(future)

```
Integration Risks
```
```
BLE connectivity
issues
```
```
Medium Medium Moderate
```
- Test multiple BLE
libraries<br>- Fallback to
WiFi<br>- Buffer data locally

```
Mobile app
compatibility
```
```
Low Low Low
```
- Test on multiple
devices<br>- Use cross-
platform framework<br>-
Progressive Web App option

### Contingency Plans

#### Plan A: Primary Approach (Current)

#### Hardware: Raspberry Pi Zero 2 W

#### ML: CNN with TensorFlow Lite


#### Dataset: ICBHI + augmentation

#### Plan B: Performance Fallback

#### If inference is too slow:

#### Switch to simpler model (Random Forest on entropy features)

#### Use Raspberry Pi 4 (more powerful, but higher cost)

#### Offload inference to mobile device

#### Plan C: Accuracy Fallback

#### If accuracy < 85%:

#### Ensemble multiple models

#### Add more feature types (wavelet, LPC)

#### Increase training data through more aggressive augmentation

#### Consider transfer learning from ImageNet

#### Plan D: Hardware Fallback

#### If hardware issues occur:

#### Alternative microphone: MAX9814

#### Alternative processor: Arduino Nano 33 BLE Sense

#### USB connection instead of wireless

## Conclusion

#### This comprehensive implementation plan provides a complete roadmap for developing the

#### Smart Stethoscope for Automated Pulmonary Disease Detection. The plan covers:

#### Complete System Architecture - Hardware, software, and ML components

#### Detailed Hardware Design - BOM, circuit diagrams, assembly steps

#### ML Pipeline - Data processing, model training, optimization

#### Dataset Strategy - Public datasets, preprocessing, augmentation

#### 20-Week Development Timeline - Phase-by-phase execution plan

#### Te s t i n g & Va l i d a t i o n - Unit tests, integration tests, benchmarks


#### Budget Analysis - Detailed costs, well under 120 KWD limit

#### Risk Mitigation - Comprehensive risk assessment and contingencies

### Next Steps

#### 1. Week 1-2: Set up development environment and order components

#### 2. Week 3-6: Download datasets and implement preprocessing pipeline

#### 3. Week 7-10: Train and optimize ML model

#### 4. Week 11-14: Build hardware prototype

#### 5. Week 15-17: Integrate software and develop mobile app

#### 6. Week 18-19: Validate and test system

#### 7. Week 20: Final documentation and presentation

### Success Criteria

#### The project will be considered successful if:

#### Classification accuracy > 90% on test set

#### Inference time < 500 ms per recording

#### Total cost < 120 KWD

#### Battery life > 4 hours continuous use

#### Functional mobile application

#### Positive user feedback from testing

#### Document Version: 1.0

#### Last Updated: February 2026

#### Authors: Smart Stethoscope Team

#### Supervisor: Ilyes Boulkabeit

## Appendix

### A. Useful Resources


#### Datasets:

#### ICBHI 2017: https://bhichallenge.med.auth.gr/

#### SPRSound: https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database

#### GitHub Lung Sound Repository: https://github.com/karolpiczak/ESC-50

#### Libraries:

#### Te n s o r F l ow : h t t p s : / / w w w.t e n s o r f l ow.o rg /

#### Librosa: https://librosa.org/

#### SciPy: https://scipy.org/

#### PyAudio: https://people.csail.mit.edu/hubert/pyaudio/

#### Hardware Documentation:

#### Raspberry Pi: https://www.raspberrypi.org/documentation/

#### INMP441: https://www.invensense.com/products/digital/inmp441/

#### Te n s o r F l ow L i t e : h t t p s : / / w w w.t e n s o r f l ow.o rg / l i t e

### B. Code Repository Structure

```
smart-stethoscope/
├── README.md
├── requirements.txt
├── LICENSE
├── docs/
│ ├── hardware_design.md
│ ├── software_architecture.md
│ └── user_manual.md
├── data/
│ ├── raw/
│ ├── processed/
│ └── models/
├── src/
│ ├── embedded/
│ │ ├── audio_capture.py
│ │ ├── signal_processor.py
│ │ ├── feature_extractor.py
│ │ ├── inference_engine.py
│ │ └── main.py
│ ├── training/
```

```
│ │ ├── data_preprocessing.py
│ │ ├── model_cnn.py
│ │ ├── train_model.py
│ │ └── evaluate_model.py
│ └── mobile_app/
│ ├── android/
│ └── ios/
├── tests/
│ ├── test_audio_processing.py
│ ├── test_features.py
│ └── test_integration.py
├── hardware/
│ ├── pcb_design/
│ ├── schematics/
│ └── 3d_models/
└── notebooks/
├── data_exploration.ipynb
├── model_experiments.ipynb
└── results_visualization.ipynb
```
### C. Contact Information

#### Project Team:

#### Te a m Le a d : [ N a m e ]

#### Hardware Engineer: [Name]

#### ML Engineer: [Name]

#### Software Developer: [Name]

#### Supervisor:

#### Dr. Ilyes Boulkabeit

#### Email: [supervisor email]

#### Institution:

#### American University of the Middle East

#### College of Engineering and Technology

#### Department: Computer Engineering


