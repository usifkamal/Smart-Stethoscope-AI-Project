"""
Smart Stethoscope — Model Training Script (v3)
================================================
Trains a well-regularized CNN on ICBHI 2017 dataset.

Key design decisions:
  - Patient-level train/test split (prevents data leakage)
  - Small model (~50K params) to match small dataset (~4K train samples)
  - Gentle SpecAugment only (no audio augmentation / mixup to avoid noise)
  - Categorical crossentropy with class weights (simple, proven)
  - ReduceLROnPlateau (stable LR scheduling)
  - Strong dropout + L2 regularization
  - Per-class metrics, confusion matrix
  - Auto TFLite conversion on completion

Usage:
    python scripts/train_model.py --data-dir data/icbhi
    python scripts/train_model.py --data-dir data/icbhi --epochs 100 --resume
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from tqdm import tqdm


# ─── Data Loading ───────────────────────────────────────────────

def validate_audio_file(audio_file):
    """Quick check that a WAV file is readable and not corrupted."""
    import soundfile as sf
    try:
        info = sf.info(str(audio_file))
        if info.frames < 100:
            return False, "Too short"
        return True, None
    except Exception as e:
        return False, str(e)


def parse_icbhi_annotations(data_dir, config, return_audio=False):
    """
    Parse ICBHI 2017 dataset annotations with robust whitespace handling.
    
    Each .txt annotation file has rows:
    start_time  end_time  crackles  wheezes
    (separated by tabs OR multiple spaces)
    
    Labels:
    0 = Normal (no crackle, no wheeze)
    1 = Crackle (crackle=1, wheeze=0)
    2 = Wheeze (crackle=0, wheeze=1)
    3 = Both (crackle=1, wheeze=1)
    
    ICBHI filename format: {patient_id}_{recording_id}_{location}_{mode}_{device}.wav
    Patient ID is the first numeric part before the first underscore.
    
    Returns:
        If return_audio=False: (features, labels)
        If return_audio=True: (features, labels, audio_segments, patient_ids)
    """
    import soundfile as sf
    import librosa

    data_dir = Path(data_dir)
    audio_files = sorted(data_dir.glob("*.wav"))
    
    if not audio_files:
        print(f"  [ERROR] No .wav files found in {data_dir}")
        print("  Download ICBHI 2017 from: https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge")
        if return_audio:
            return [], [], [], []
        return [], []
    
    from feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(config)
    
    all_features = []
    all_labels = []
    all_audio_segments = []  # raw audio for audio-level augmentation
    all_patient_ids = []     # patient ID for patient-level splitting
    sample_rate = config['audio']['sample_rate']
    skipped_files = []
    skipped_segments = 0
    
    print(f"  Found {len(audio_files)} audio files")
    print(f"  Target sample rate: {sample_rate} Hz")
    print()
    
    for audio_file in tqdm(audio_files, desc="  Loading audio", unit="file"):
        ann_file = audio_file.with_suffix('.txt')
        if not ann_file.exists():
            skipped_files.append((audio_file.name, "No annotation file"))
            continue
        
        # Extract patient ID from ICBHI filename format
        # e.g., "101_1b1_Al_sc_Meditron.wav" -> patient_id = "101"
        patient_id = audio_file.stem.split("_")[0]
        
        # Load audio with error handling
        try:
            audio, sr = sf.read(str(audio_file))
            if sr != sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
            if audio.ndim > 1:
                audio = audio[:, 0]  # Convert to mono
            audio = audio.astype(np.float32)
        except Exception as e:
            skipped_files.append((audio_file.name, str(e)))
            continue
        
        # Parse annotations — handle both tab and space separators
        try:
            with open(ann_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Split by any whitespace (handles tabs, spaces, or mixed)
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    
                    try:
                        start = float(parts[0])
                        end = float(parts[1])
                        crackle = int(parts[2])
                        wheeze = int(parts[3])
                    except (ValueError, IndexError):
                        continue
                    
                    # Extract segment
                    start_sample = int(start * sample_rate)
                    end_sample = int(end * sample_rate)
                    
                    if end_sample > len(audio):
                        end_sample = len(audio)
                    
                    segment = audio[start_sample:end_sample]
                    
                    # Skip very short segments (< 0.5s)
                    if len(segment) < int(sample_rate * 0.5):
                        skipped_segments += 1
                        continue
                    
                    # Determine label
                    if crackle == 0 and wheeze == 0:
                        label = 0  # Normal
                    elif crackle == 1 and wheeze == 0:
                        label = 1  # Crackle
                    elif crackle == 0 and wheeze == 1:
                        label = 2  # Wheeze
                    else:
                        label = 3  # Both
                    
                    # Extract mel-spectrogram
                    try:
                        mel_spec = extractor.extract_mel_spectrogram(segment)
                        all_features.append(mel_spec)
                        all_labels.append(label)
                        all_patient_ids.append(patient_id)
                        if return_audio:
                            all_audio_segments.append(segment)
                    except Exception as e:
                        skipped_segments += 1
                        continue
        except Exception as e:
            skipped_files.append((audio_file.name, f"Annotation parse error: {e}"))
            continue
    
    # Report results
    print()
    print(f"  [OK] Extracted {len(all_features)} segments from "
          f"{len(audio_files) - len(skipped_files)} files")
    
    unique_patients = set(all_patient_ids)
    print(f"  [OK] {len(unique_patients)} unique patients")
    
    if skipped_files:
        print(f"  [!] Skipped {len(skipped_files)} files:")
        for name, reason in skipped_files[:10]:
            print(f"      {name}: {reason}")
        if len(skipped_files) > 10:
            print(f"      ... and {len(skipped_files) - 10} more")
    
    if skipped_segments:
        print(f"  [!] Skipped {skipped_segments} segments (too short or extraction error)")
    
    if all_labels:
        print()
        class_names = ["Normal", "Crackle", "Wheeze", "Both"]
        for i, name in enumerate(class_names):
            count = all_labels.count(i)
            pct = count / len(all_labels) * 100
            bar = "#" * int(pct / 2)
            print(f"    {name:<8}: {count:>5} ({pct:>5.1f}%) {bar}")
    
    if return_audio:
        return all_features, all_labels, all_audio_segments, all_patient_ids
    return all_features, all_labels


# ─── Data Augmentation ──────────────────────────────────────────

def augment_audio(audio, sample_rate=16000):
    """
    Apply audio-level augmentations BEFORE feature extraction.
    These create genuinely diverse training samples.
    """
    augmented = audio.copy()
    
    # 1. Time shift (random roll up to 20% of length)
    if np.random.random() < 0.5:
        shift = int(len(augmented) * np.random.uniform(-0.2, 0.2))
        augmented = np.roll(augmented, shift)
    
    # 2. Speed perturbation (0.85x to 1.15x) via resampling
    if np.random.random() < 0.5:
        speed_factor = np.random.uniform(0.85, 1.15)
        new_len = int(len(augmented) / speed_factor)
        indices = np.linspace(0, len(augmented) - 1, new_len).astype(int)
        augmented = augmented[indices]
    
    # 3. Add background noise
    if np.random.random() < 0.5:
        noise_level = np.random.uniform(0.001, 0.015)
        noise = np.random.randn(len(augmented)).astype(np.float32) * noise_level
        augmented = augmented + noise
    
    # 4. Random gain (volume change)
    if np.random.random() < 0.5:
        gain = np.random.uniform(0.7, 1.3)
        augmented = augmented * gain
    
    # 5. Random pitch shift via frequency domain
    if np.random.random() < 0.3:
        # Simple pitch shift: resample then truncate/pad
        pitch_factor = np.random.uniform(0.9, 1.1)
        new_len = int(len(augmented) * pitch_factor)
        indices = np.linspace(0, len(augmented) - 1, new_len).astype(int)
        augmented = augmented[indices]
    
    return augmented.astype(np.float32)


def augment_spectrogram(mel_spec):
    """
    Apply STRONG SpecAugment-style augmentation to a mel-spectrogram.
    Stronger than v1: more masks, wider masks, + noise.
    """
    augmented = mel_spec.copy()
    h, w = augmented.shape
    
    # Frequency masking (2-3 masks of 2-12 bands) — wider than before
    n_freq_masks = np.random.randint(2, 4)
    for _ in range(n_freq_masks):
        f = np.random.randint(2, min(12, h // 3) + 1)
        f0 = np.random.randint(0, h - f)
        augmented[f0:f0 + f, :] = 0
    
    # Time masking (2-3 masks of 2-20 steps) — wider than before
    n_time_masks = np.random.randint(2, 4)
    for _ in range(n_time_masks):
        t = np.random.randint(2, min(20, w // 3) + 1)
        t0 = np.random.randint(0, w - t)
        augmented[:, t0:t0 + t] = 0
    
    # Gaussian noise
    if np.random.random() < 0.6:
        noise = np.random.randn(*augmented.shape).astype(np.float32) * np.random.uniform(0.01, 0.05)
        augmented = augmented + noise
    
    # Random erasing (small rectangular patches)
    if np.random.random() < 0.3:
        eh = np.random.randint(2, max(3, h // 6))
        ew = np.random.randint(2, max(3, w // 6))
        ey = np.random.randint(0, h - eh)
        ex = np.random.randint(0, w - ew)
        augmented[ey:ey+eh, ex:ex+ew] = 0
    
    return np.clip(augmented, 0, 1).astype(np.float32)


def mixup(X, y, alpha=0.2):
    """
    Mixup augmentation: blend pairs of samples and their labels.
    Proven to improve generalization significantly.
    """
    n = len(X)
    indices = np.random.permutation(n)
    lam = np.random.beta(alpha, alpha, size=n).astype(np.float32)
    
    X_mixed = np.empty_like(X)
    y_mixed = np.empty_like(y)
    
    for i in range(n):
        X_mixed[i] = lam[i] * X[i] + (1 - lam[i]) * X[indices[i]]
        y_mixed[i] = lam[i] * y[i] + (1 - lam[i]) * y[indices[i]]
    
    return X_mixed, y_mixed


def balance_and_augment(X, y, audio_segments=None, sample_rate=16000,
                        extractor=None, target_per_class=None):
    """
    Balance dataset by augmenting minority classes.
    Uses BOTH audio-level and spectrogram-level augmentation for diversity.
    
    Args:
        X: features array (N, H, W)
        y: labels array (N,) — integer labels
        audio_segments: optional list of raw audio for audio-level augmentation
        sample_rate: audio sample rate
        extractor: FeatureExtractor instance for re-extracting features from augmented audio
        target_per_class: target count per class (default: 1.2x majority class)
    
    Returns:
        Balanced X, y arrays
    """
    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    unique, counts = np.unique(y, return_counts=True)
    
    if target_per_class is None:
        # Oversample minority classes to 1.2x the majority
        target_per_class = int(max(counts) * 1.2)
    
    use_audio_aug = audio_segments is not None and extractor is not None
    aug_mode = "audio+spectrogram" if use_audio_aug else "spectrogram-only"
    
    print(f"\n  Balancing dataset (target: {target_per_class} per class, mode: {aug_mode})...")
    
    X_balanced = []
    y_balanced = []
    
    for cls_id in range(4):
        mask = y == cls_id
        X_cls = X[mask]
        n_current = len(X_cls)
        
        if n_current == 0:
            print(f"    [!] No samples for class {class_names[cls_id]}")
            continue
        
        # Keep all original samples
        X_balanced.append(X_cls)
        y_balanced.append(np.full(n_current, cls_id))
        
        # Augment to reach target
        n_augment = target_per_class - n_current
        if n_augment > 0:
            aug_features = []
            if use_audio_aug:
                # Get raw audio for this class
                audio_cls = [audio_segments[i] for i in range(len(y)) if y[i] == cls_id]
            
            for j in range(n_augment):
                idx = np.random.randint(0, n_current)
                
                # 50% chance: audio-level aug (if available), 50% spectrogram-level
                if use_audio_aug and np.random.random() < 0.5:
                    audio_idx = np.random.randint(0, len(audio_cls))
                    aug_audio = augment_audio(audio_cls[audio_idx], sample_rate)
                    try:
                        aug = extractor.extract_mel_spectrogram(aug_audio)
                    except Exception:
                        aug = augment_spectrogram(X_cls[idx])
                else:
                    aug = augment_spectrogram(X_cls[idx])
                aug_features.append(aug)
            
            X_balanced.append(np.array(aug_features))
            y_balanced.append(np.full(n_augment, cls_id))
            print(f"    {class_names[cls_id]}: {n_current} -> {n_current + n_augment} "
                  f"(+{n_augment} augmented)")
        else:
            # Still augment the majority class slightly for regularization
            extra = int(n_current * 0.1)
            if extra > 0:
                aug_features = []
                for _ in range(extra):
                    idx = np.random.randint(0, n_current)
                    aug = augment_spectrogram(X_cls[idx])
                    aug_features.append(aug)
                X_balanced.append(np.array(aug_features))
                y_balanced.append(np.full(extra, cls_id))
                print(f"    {class_names[cls_id]}: {n_current} -> {n_current + extra} "
                      f"(+{extra} regularization augmentation)")
            else:
                print(f"    {class_names[cls_id]}: {n_current} (no augmentation needed)")
    
    X_out = np.concatenate(X_balanced, axis=0)
    y_out = np.concatenate(y_balanced, axis=0)
    
    # Shuffle
    perm = np.random.permutation(len(X_out))
    return X_out[perm], y_out[perm]


# ─── Model Architecture ────────────────────────────────────────

def focal_loss(gamma=2.0, alpha=None):
    """
    Focal Loss — drastically improves learning on imbalanced classes.
    Reduces loss for well-classified examples, focusing on hard ones.
    
    L_FL = -alpha * (1 - p_t)^gamma * log(p_t)
    
    gamma=2.0 is the standard choice from the original paper.
    """
    import tensorflow as tf
    
    def focal_loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        
        # Cross entropy per sample
        ce = -y_true * tf.math.log(y_pred)
        
        # Focal weight: (1 - p_t)^gamma
        weight = tf.pow(1.0 - y_pred, gamma)
        
        # Apply per-class alpha if provided
        if alpha is not None:
            alpha_tensor = tf.constant(alpha, dtype=tf.float32)
            alpha_weight = tf.reduce_sum(alpha_tensor * y_true, axis=-1, keepdims=True)
            focal = alpha_weight * weight * ce
        else:
            focal = weight * ce
        
        return tf.reduce_mean(tf.reduce_sum(focal, axis=-1))
    
    return focal_loss_fn


def build_model():
    """
    Build an improved CNN with residual connections for respiratory sounds.
    Larger capacity than v1 but still small enough for RPi 4 (~200K params).
    
    Key improvements:
    - 4 conv blocks (16->32->64->128) instead of 3
    - Residual/skip connections in deeper blocks
    - Spatial Dropout for better regularization
    - Deeper classifier head
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    
    inputs = keras.Input(shape=(64, 128, 1))
    
    # Block 1 — low-level features (no residual needed)
    x = layers.Conv2D(16, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(16, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.15)(x)
    
    # Block 2 — mid-level features with residual
    residual = layers.Conv2D(32, (1, 1), padding='same')(x)  # project to match
    x = layers.Conv2D(32, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(32, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, residual])  # skip connection
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)
    
    # Block 3 — high-level features with residual
    residual = layers.Conv2D(64, (1, 1), padding='same')(x)
    x = layers.Conv2D(64, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(64, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, residual])  # skip connection
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 4 — abstract features with residual
    residual = layers.Conv2D(128, (1, 1), padding='same')(x)
    x = layers.Conv2D(128, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(128, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, residual])  # skip connection
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Classifier head — deeper with gradual narrowing
    x = layers.Dense(256, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(4, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name='respiratory_cnn_v2')
    
    # Per-class alpha weights for focal loss (inverse frequency-based)
    # Higher alpha for minority classes (Wheeze=2, Both=3)
    alpha_weights = [0.25, 0.35, 0.55, 0.75]  # Normal, Crackle, Wheeze, Both
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=focal_loss(gamma=2.0, alpha=alpha_weights),
        metrics=['accuracy']
    )
    
    return model


# ─── Training ──────────────────────────────────────────────────

def train(data_dir, epochs=100, batch_size=32, resume=False, augment=True):
    """Train the CNN model with full robustness features."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight
    
    print("=" * 60)
    print("  Smart Stethoscope — Model Training")
    print("=" * 60)
    
    # Load config
    with open(PROJECT_ROOT / "config" / "config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Checkpoint paths
    checkpoint_dir = PROJECT_ROOT / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_model.keras"
    data_cache_path = checkpoint_dir / "training_data_cache.npz"
    
    # ── Step 1: Load Data ──
    print("\n[1/5] Loading and processing ICBHI dataset...")
    
    # We always re-extract to ensure audio segments are available
    # for audio-level augmentation
    features, labels, audio_segments, patient_ids = parse_icbhi_annotations(
        data_dir, config, return_audio=True)
    
    if not features:
        print("  [ERROR] No data loaded. Ensure ICBHI dataset is in the data directory.")
        print("  Run: python scripts/validate_data.py --data-dir data/icbhi")
        return
    
    # ── Step 2: Prepare Arrays ──
    print("\n[2/5] Preparing training data...")
    
    X = np.array(features)
    y_int = np.array(labels)
    
    # Add channel dimension: (N, 64, 128) → (N, 64, 128, 1)
    X = X[:, :, :, np.newaxis]
    
    # IMPORTANT: Split FIRST, then augment only training data
    # Use PATIENT-LEVEL split to prevent data leakage
    y_cat = keras.utils.to_categorical(y_int, num_classes=4)
    
    # Patient-level split: ensures no patient appears in both train and test
    unique_patients = np.array(list(set(patient_ids)))
    np.random.seed(42)
    np.random.shuffle(unique_patients)
    
    n_patients = len(unique_patients)
    n_train_p = int(n_patients * 0.6)
    n_val_p = int(n_patients * 0.2)
    
    train_patients = set(unique_patients[:n_train_p])
    val_patients = set(unique_patients[n_train_p:n_train_p + n_val_p])
    test_patients = set(unique_patients[n_train_p + n_val_p:])
    
    patient_arr = np.array(patient_ids)
    train_mask = np.array([p in train_patients for p in patient_arr])
    val_mask = np.array([p in val_patients for p in patient_arr])
    test_mask = np.array([p in test_patients for p in patient_arr])
    
    X_train, y_train, yi_train = X[train_mask], y_cat[train_mask], y_int[train_mask]
    X_val, y_val, yi_val = X[val_mask], y_cat[val_mask], y_int[val_mask]
    X_test, y_test, yi_test = X[test_mask], y_cat[test_mask], y_int[test_mask]
    
    # Get audio segments for training data augmentation
    train_audio = [audio_segments[i] for i in range(len(audio_segments)) if train_mask[i]]
    
    print(f"\n  Patient-level split: {len(train_patients)} train / "
          f"{len(val_patients)} val / {len(test_patients)} test patients")
    
    print(f"\n  Before augmentation:")
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # Balance and augment ONLY the training set (no leakage)
    # Uses both audio-level and spectrogram-level augmentation
    from feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(config)
    
    if augment:
        X_train_2d = X_train[:, :, :, 0]  # Remove channel dim for augmentation
        X_train_2d, yi_train = balance_and_augment(
            X_train_2d, yi_train,
            audio_segments=train_audio,
            sample_rate=config['audio']['sample_rate'],
            extractor=extractor
        )
        X_train = X_train_2d[:, :, :, np.newaxis]
        y_train = keras.utils.to_categorical(yi_train, num_classes=4)
        
        # Apply mixup on 30% of training data for additional regularization
        n_mixup = int(len(X_train) * 0.3)
        if n_mixup > 10:
            mix_idx = np.random.choice(len(X_train), n_mixup, replace=False)
            X_mix, y_mix = mixup(X_train[mix_idx], y_train[mix_idx], alpha=0.3)
            X_train = np.concatenate([X_train, X_mix], axis=0)
            y_train = np.concatenate([y_train, y_mix], axis=0)
            # yi_train not updated for mixup samples since class weights are already set
            yi_train_extended = np.concatenate([yi_train, np.argmax(y_mix, axis=1)])
            print(f"  Mixup: added {n_mixup} blended samples")
    
    print(f"\n  After augmentation:")
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"  Input shape: {X_train.shape[1:]}")
    
    # Compute class weights from the (pre-augmentation) original training labels
    class_weights_arr = compute_class_weight(
        'balanced', classes=np.arange(4), y=yi_train)
    class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
    print(f"\n  Class weights: {[f'{w:.2f}' for w in class_weights_arr]}")
    
    # ── Step 3: Build Model ──
    print("\n[3/5] Building CNN model...")
    
    if resume and best_model_path.exists():
        try:
            print(f"  Loading checkpoint: {best_model_path}")
            old_model = keras.models.load_model(str(best_model_path))
            # Check if architecture matches (param count)
            new_model = build_model()
            if old_model.count_params() == new_model.count_params():
                print(f"  [OK] Resuming from checkpoint (same architecture)")
                model = old_model
            else:
                print(f"  [!] Architecture changed ({old_model.count_params()} -> {new_model.count_params()} params)")
                print(f"  Building fresh model with new architecture...")
                model = new_model
        except Exception as e:
            print(f"  [!] Could not load checkpoint ({e}), building fresh model...")
            model = build_model()
    else:
        model = build_model()
    
    model.summary()
    
    # ── Step 4: Train ──
    print(f"\n[4/5] Training for up to {epochs} epochs...")
    
    # Cosine annealing schedule — better than ReduceLROnPlateau for CNNs
    import math
    
    class CosineAnnealingSchedule(keras.callbacks.Callback):
        """Cosine annealing with warm restarts."""
        def __init__(self, initial_lr=0.001, min_lr=1e-6, cycle_length=30):
            super().__init__()
            self.initial_lr = initial_lr
            self.min_lr = min_lr
            self.cycle_length = cycle_length
        
        def on_epoch_begin(self, epoch, logs=None):
            cycle_pos = epoch % self.cycle_length
            lr = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * (
                1 + math.cos(math.pi * cycle_pos / self.cycle_length))
            self.model.optimizer.learning_rate.assign(lr)
            if cycle_pos == 0 and epoch > 0:
                print(f"  [LR] Warm restart at epoch {epoch}, lr={lr:.6f}")
    
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=25, restore_best_weights=True,
            monitor='val_loss', verbose=1
        ),
        CosineAnnealingSchedule(
            initial_lr=0.001, min_lr=1e-6, cycle_length=30
        ),
        keras.callbacks.ModelCheckpoint(
            str(best_model_path),
            save_best_only=True, monitor='val_loss', verbose=1
        ),
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # ── Step 5: Evaluate ──
    print("\n[5/5] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test accuracy: {test_acc:.1%}")
    print(f"  Test loss: {test_loss:.4f}")
    
    # Per-class metrics
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    
    print("\n  Per-class Results:")
    print(f"  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*50}")
    
    for i, name in enumerate(class_names):
        tp = np.sum((y_pred_classes == i) & (y_true_classes == i))
        fp = np.sum((y_pred_classes == i) & (y_true_classes != i))
        fn = np.sum((y_pred_classes != i) & (y_true_classes == i))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = int(np.sum(y_true_classes == i))
        
        print(f"  {name:<10} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f} {support:>10}")
    
    # Confusion matrix
    print("\n  Confusion Matrix:")
    print(f"  {'':>10}", end="")
    for name in class_names:
        print(f" {name:>8}", end="")
    print()
    
    for i, true_name in enumerate(class_names):
        print(f"  {true_name:<10}", end="")
        for j in range(4):
            count = np.sum((y_true_classes == i) & (y_pred_classes == j))
            print(f" {count:>8}", end="")
        print()
    
    # ── Convert to TFLite ──
    print("\n  Converting to TFLite...")
    
    try:
        # Keras 3+: use direct from_keras_model conversion
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
    except Exception as e:
        print(f"  [!] Direct conversion failed ({e}), trying via SavedModel...")
        # Fallback: export SavedModel then convert
        saved_model_path = str(checkpoint_dir / "respiratory_cnn_savedmodel")
        model.export(saved_model_path)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
    
    tflite_path = checkpoint_dir / "respiratory_model.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / (1024 * 1024)
    
    print()
    print("=" * 60)
    print(f"  [OK] Training Complete!")
    print(f"  [OK] Test accuracy: {test_acc:.1%}")
    print(f"  [OK] TFLite model saved: {tflite_path} ({size_mb:.2f} MB)")
    print(f"  [OK] Best Keras model: {best_model_path}")
    print()
    print(f"  Model is ready for deployment on Raspberry Pi 4!")
    print()
    print(f"  Next steps:")
    print(f"    1. Test: python scripts/test_inference.py")
    print(f"    2. Demo: python tests/simulate_stethoscope.py")
    print(f"    3. Deploy: Copy models/respiratory_model.tflite to RPi 4")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train respiratory sound classifier on ICBHI 2017 data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train_model.py --data-dir data/icbhi
  python scripts/train_model.py --data-dir data/icbhi --epochs 50
  python scripts/train_model.py --data-dir data/icbhi --resume
  python scripts/train_model.py --data-dir data/icbhi --no-augment
        """
    )
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to ICBHI 2017 dataset directory')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs (default: 100)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size (default: 32)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from cached data and best checkpoint')
    parser.add_argument('--no-augment', action='store_true',
                        help='Disable data augmentation and balancing')
    args = parser.parse_args()
    
    train(args.data_dir, args.epochs, args.batch_size,
          resume=args.resume, augment=not args.no_augment)
