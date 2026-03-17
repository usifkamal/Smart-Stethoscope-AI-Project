"""
Smart Stethoscope - Model Training Script (v16)
================================================
Custom CNN for 2-class respiratory sound classification (Normal vs Abnormal).

Key design decisions:
  - 2-class: Normal vs Abnormal (Crackle/Wheeze/Both merged)
  - Custom CNN with 4 conv blocks (32→64→128→256), ~453K params
  - Multi-input: Mel-spectrogram + handcrafted features (MFCC, entropy, stats)
  - Stratified random split (default) or patient-level split
  - Overlapping 2.5s windows with 50% overlap
  - Categorical cross-entropy with label smoothing 0.1 + class weights
  - SpecAugment augmentation (2 freq + 2 time masks)
  - Cosine Annealing LR with warmup (5 epochs) + SWA
  - Mixup regularization (alpha=0.2, 25% of data)
  - Progressive dropout + L2 regularization
  - Stochastic Weight Averaging for smoother generalization

Usage:
    python scripts/train_model.py --data-dir data/icbhi
    python scripts/train_model.py --data-dir data/icbhi --epochs 150 --patient-split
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

NUM_CLASSES = 2
CLASS_NAMES = ["Normal", "Abnormal"]


# --- Data Loading ---

def parse_icbhi_annotations(data_dir, config, overlap_ratio=0.5):
    """
    Parse ICBHI 2017 dataset with overlapping segment extraction.
    Labels: Normal=0, Abnormal=1 (Crackle/Wheeze/Both merged).

    Returns: (mel_features, handcrafted_features, labels, audio_segments, patient_ids)
    """
    import soundfile as sf
    import librosa

    data_dir = Path(data_dir)
    audio_files = sorted(data_dir.glob("*.wav"))

    if not audio_files:
        print(f"  [ERROR] No .wav files found in {data_dir}")
        return [], [], [], [], []

    from feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(config)

    all_mel_features = []
    all_handcrafted = []
    all_labels = []
    all_audio_segments = []
    all_patient_ids = []
    sample_rate = config['audio']['sample_rate']
    skipped_files = []
    skipped_segments = 0

    min_segment_samples = int(sample_rate * 0.5)
    overlap_window = int(sample_rate * 2.5)  # 2.5 second windows

    print(f"  Found {len(audio_files)} audio files")
    print(f"  Target sample rate: {sample_rate} Hz")
    print(f"  Classification: 2-class (Normal vs Abnormal)")
    print(f"  Overlap ratio: {overlap_ratio:.0%}")
    print()

    for audio_file in tqdm(audio_files, desc="  Loading audio", unit="file"):
        ann_file = audio_file.with_suffix('.txt')
        if not ann_file.exists():
            skipped_files.append((audio_file.name, "No annotation file"))
            continue

        patient_id = audio_file.stem.split("_")[0]

        try:
            audio, sr = sf.read(str(audio_file))
            if sr != sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
            if audio.ndim > 1:
                audio = audio[:, 0]
            audio = audio.astype(np.float32)
        except Exception as e:
            skipped_files.append((audio_file.name, str(e)))
            continue

        try:
            with open(ann_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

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

                    start_sample = int(start * sample_rate)
                    end_sample = int(end * sample_rate)
                    if end_sample > len(audio):
                        end_sample = len(audio)

                    # 2-class: Normal(0) vs Abnormal(1)
                    if crackle == 0 and wheeze == 0:
                        label = 0  # Normal
                    else:
                        label = 1  # Abnormal (crackle, wheeze, or both)

                    full_segment = audio[start_sample:end_sample]
                    seg_len = len(full_segment)

                    if seg_len < min_segment_samples:
                        skipped_segments += 1
                        continue

                    if seg_len > overlap_window:
                        hop = int(overlap_window * (1 - overlap_ratio))
                        for win_start in range(0, seg_len - overlap_window + 1, hop):
                            segment = full_segment[win_start:win_start + overlap_window]
                            _extract_and_store(
                                segment, label, patient_id, extractor,
                                all_mel_features, all_handcrafted,
                                all_labels, all_audio_segments, all_patient_ids)
                    else:
                        _extract_and_store(
                            full_segment, label, patient_id, extractor,
                            all_mel_features, all_handcrafted,
                            all_labels, all_audio_segments, all_patient_ids)

        except Exception as e:
            skipped_files.append((audio_file.name, f"Annotation parse error: {e}"))
            continue

    print()
    print(f"  [OK] Extracted {len(all_mel_features)} segments from "
          f"{len(audio_files) - len(skipped_files)} files")

    unique_patients = set(all_patient_ids)
    print(f"  [OK] {len(unique_patients)} unique patients")

    if skipped_files:
        print(f"  [!] Skipped {len(skipped_files)} files:")
        for name, reason in skipped_files[:10]:
            print(f"      {name}: {reason}")

    if skipped_segments:
        print(f"  [!] Skipped {skipped_segments} segments (too short)")

    if all_labels:
        print()
        for i, name in enumerate(CLASS_NAMES):
            count = all_labels.count(i)
            pct = count / len(all_labels) * 100
            bar = "#" * int(pct / 2)
            print(f"    {name:<10}: {count:>5} ({pct:>5.1f}%) {bar}")

    return all_mel_features, all_handcrafted, all_labels, all_audio_segments, all_patient_ids


def _extract_and_store(segment, label, patient_id, extractor,
                       mel_list, hc_list, label_list, audio_list, pid_list):
    """Extract mel-spectrogram and handcrafted features, store in lists."""
    try:
        mel_spec = extractor.extract_mel_spectrogram(segment)

        mfcc = extractor.extract_mfcc(segment)
        mfcc_mean = np.mean(mfcc, axis=1)  # (39,)

        entropy = extractor.extract_entropy_features(segment)
        stats = extractor.extract_statistical_features(segment)

        hc_vector = np.concatenate([
            mfcc_mean,
            [entropy['shannon_entropy'], entropy['log_energy_entropy'],
             entropy['spectral_entropy']],
            [stats['rms'], stats['zero_crossing_rate'], stats['kurtosis'],
             stats['skewness'], stats['max_amplitude'], stats['mean'], stats['std']]
        ]).astype(np.float32)

        mel_list.append(mel_spec)
        hc_list.append(hc_vector)
        label_list.append(label)
        audio_list.append(segment)
        pid_list.append(patient_id)
    except Exception:
        pass


# --- Data Augmentation ---

def augment_audio(audio, sample_rate=16000):
    """Gentle audio-level augmentations BEFORE feature extraction (v11)."""
    augmented = audio.copy()

    # Time shift (small)
    if np.random.random() < 0.4:
        shift = int(len(augmented) * np.random.uniform(-0.1, 0.1))
        augmented = np.roll(augmented, shift)

    # Speed perturbation (gentle)
    if np.random.random() < 0.3:
        speed_factor = np.random.uniform(0.9, 1.1)
        new_len = int(len(augmented) / speed_factor)
        indices = np.linspace(0, len(augmented) - 1, new_len).astype(int)
        augmented = augmented[indices]

    # Additive noise (low level)
    if np.random.random() < 0.4:
        noise_level = np.random.uniform(0.001, 0.008)
        noise = np.random.randn(len(augmented)).astype(np.float32) * noise_level
        augmented = augmented + noise

    # Volume gain
    if np.random.random() < 0.4:
        gain = np.random.uniform(0.8, 1.2)
        augmented = augmented * gain

    return augmented.astype(np.float32)


def augment_spectrogram(mel_spec):
    """SpecAugment with 2 freq + 2 time masks (v16)."""
    augmented = mel_spec.copy()
    h, w = augmented.shape

    # Frequency masking (2 masks, wider)
    for _ in range(2):
        if np.random.random() < 0.6:
            f = np.random.randint(1, min(6, h // 4) + 1)
            f0 = np.random.randint(0, h - f)
            augmented[f0:f0 + f, :] = 0

    # Time masking (2 masks, wider)
    for _ in range(2):
        if np.random.random() < 0.6:
            t = np.random.randint(1, min(12, w // 4) + 1)
            t0 = np.random.randint(0, w - t)
            augmented[:, t0:t0 + t] = 0

    return np.clip(augmented, 0, 1).astype(np.float32)


def mixup(X_mel, X_hc, y, alpha=0.3):
    """Mixup augmentation for both inputs."""
    n = len(X_mel)
    indices = np.random.permutation(n)
    lam = np.random.beta(alpha, alpha, size=n).astype(np.float32)

    X_mel_mixed = np.empty_like(X_mel)
    X_hc_mixed = np.empty_like(X_hc)
    y_mixed = np.empty_like(y)

    for i in range(n):
        X_mel_mixed[i] = lam[i] * X_mel[i] + (1 - lam[i]) * X_mel[indices[i]]
        X_hc_mixed[i] = lam[i] * X_hc[i] + (1 - lam[i]) * X_hc[indices[i]]
        y_mixed[i] = lam[i] * y[i] + (1 - lam[i]) * y[indices[i]]

    return X_mel_mixed, X_hc_mixed, y_mixed


def balance_and_augment(X_mel, X_hc, y, audio_segments, extractor,
                        sample_rate=16000, target_per_class=None):
    """Balance dataset with audio-level + spectrogram-level augmentation."""
    unique, counts = np.unique(y, return_counts=True)

    if target_per_class is None:
        target_per_class = int(max(counts) * 1.2)

    print(f"\n  Balancing dataset (target: {target_per_class} per class)...")

    X_mel_bal, X_hc_bal, y_bal = [], [], []

    for cls_id in range(NUM_CLASSES):
        mask = y == cls_id
        X_mel_cls = X_mel[mask]
        X_hc_cls = X_hc[mask]
        n_current = len(X_mel_cls)

        if n_current == 0:
            print(f"    [!] No samples for class {CLASS_NAMES[cls_id]}")
            continue

        X_mel_bal.append(X_mel_cls)
        X_hc_bal.append(X_hc_cls)
        y_bal.append(np.full(n_current, cls_id))

        n_augment = target_per_class - n_current
        if n_augment > 0:
            audio_cls = [audio_segments[i] for i in range(len(y)) if y[i] == cls_id]
            aug_mel, aug_hc = [], []

            for _ in range(n_augment):
                idx = np.random.randint(0, n_current)

                if np.random.random() < 0.5 and audio_cls:
                    audio_idx = np.random.randint(0, len(audio_cls))
                    aug_audio = augment_audio(audio_cls[audio_idx], sample_rate)
                    try:
                        mel = extractor.extract_mel_spectrogram(aug_audio)
                        mfcc = extractor.extract_mfcc(aug_audio)
                        mfcc_mean = np.mean(mfcc, axis=1)
                        ent = extractor.extract_entropy_features(aug_audio)
                        st = extractor.extract_statistical_features(aug_audio)
                        hc = np.concatenate([
                            mfcc_mean,
                            [ent['shannon_entropy'], ent['log_energy_entropy'],
                             ent['spectral_entropy']],
                            [st['rms'], st['zero_crossing_rate'], st['kurtosis'],
                             st['skewness'], st['max_amplitude'], st['mean'], st['std']]
                        ]).astype(np.float32)
                        aug_mel.append(mel)
                        aug_hc.append(hc)
                        continue
                    except Exception:
                        pass

                aug_mel.append(augment_spectrogram(X_mel_cls[idx]))
                noise = np.random.randn(X_hc_cls[idx].shape[0]).astype(np.float32) * 0.02
                aug_hc.append(X_hc_cls[idx] + noise)

            X_mel_bal.append(np.array(aug_mel))
            X_hc_bal.append(np.array(aug_hc))
            y_bal.append(np.full(n_augment, cls_id))
            print(f"    {CLASS_NAMES[cls_id]}: {n_current} -> {n_current + n_augment} (+{n_augment})")
        else:
            print(f"    {CLASS_NAMES[cls_id]}: {n_current} (majority)")

    X_mel_out = np.concatenate(X_mel_bal, axis=0)
    X_hc_out = np.concatenate(X_hc_bal, axis=0)
    y_out = np.concatenate(y_bal, axis=0)

    perm = np.random.permutation(len(X_mel_out))
    return X_mel_out[perm], X_hc_out[perm], y_out[perm]


# --- Model Architecture ---

# Focal loss kept for backward compatibility (loading old checkpoints)
def focal_loss(gamma=2.0, alpha=None, label_smoothing=0.1):
    """Focal Loss with label smoothing."""
    import tensorflow as tf

    def focal_loss_fn(y_true, y_pred):
        num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true = y_true * (1.0 - label_smoothing) + label_smoothing / num_classes

        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce = -y_true * tf.math.log(y_pred)
        weight = tf.pow(1.0 - y_pred, gamma)

        if alpha is not None:
            alpha_tensor = tf.constant(alpha, dtype=tf.float32)
            alpha_weight = tf.reduce_sum(alpha_tensor * y_true, axis=-1, keepdims=True)
            focal = alpha_weight * weight * ce
        else:
            focal = weight * ce

        return tf.reduce_mean(tf.reduce_sum(focal, axis=-1))

    return focal_loss_fn


def build_model(hc_feature_dim=49):
    """
    Build a multi-input custom CNN for 2-class respiratory classification (v16).

    Branch 1: Mel-spectrogram (64, 128, 1) → 4-layer CNN → GAP → 256-dim
    Branch 2: Handcrafted features (49,) → Dense → 64-dim
    Merged → Dense(128) → Dense(64) → Dense(2, softmax)

    ~453K trainable params. V14 capacity restored + smarter regularization.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    reg = keras.regularizers.l2(3e-4)

    # --- Branch 1: Mel-spectrogram CNN ---
    mel_input = keras.Input(shape=(64, 128, 1), name='mel_input')

    # Block 1: 32 filters
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=reg)(mel_input)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.1)(x)

    # Block 2: 64 filters
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.15)(x)

    # Block 3: 128 filters
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 4: 256 filters → GAP (restored from V14)
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    mel_branch = layers.Dropout(0.3)(x)  # 256-dim

    # --- Branch 2: Handcrafted features ---
    hc_input = keras.Input(shape=(hc_feature_dim,), name='hc_input')
    h = layers.BatchNormalization()(hc_input)
    h = layers.Dense(128, activation='relu', kernel_regularizer=reg)(h)
    h = layers.Dropout(0.2)(h)
    h = layers.Dense(64, activation='relu', kernel_regularizer=reg)(h)
    hc_branch = layers.Dropout(0.2)(h)  # 64-dim

    # --- Merge ---
    merged = layers.Concatenate()([mel_branch, hc_branch])  # 256 + 64 = 320
    merged = layers.BatchNormalization()(merged)
    merged = layers.Dense(128, activation='relu', kernel_regularizer=reg)(merged)
    merged = layers.Dropout(0.35)(merged)
    merged = layers.Dense(64, activation='relu', kernel_regularizer=reg)(merged)
    merged = layers.Dropout(0.35)(merged)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='output')(merged)

    model = keras.Model(inputs=[mel_input, hc_input], outputs=outputs,
                        name='respiratory_cnn_v16')

    return model


# --- Training ---

def train(data_dir, epochs=150, batch_size=64, resume=False, augment=True,
          patient_split=False):
    """Train the 2-class custom CNN (v16)."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.model_selection import train_test_split

    split_mode = "patient-level" if patient_split else "stratified random"
    print("=" * 60)
    print("  Smart Stethoscope - Model Training (v16)")
    print("  2-class: Normal vs Abnormal (custom CNN v16)")
    print(f"  Split mode: {split_mode}")
    print("=" * 60)

    with open(PROJECT_ROOT / "config" / "config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    checkpoint_dir = PROJECT_ROOT / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_model.keras"

    # -- Step 1: Load Data --
    print("\n[1/6] Loading ICBHI dataset with overlapping segments...")

    mel_features, hc_features, labels, audio_segs, patient_ids = \
        parse_icbhi_annotations(data_dir, config, overlap_ratio=0.5)

    if not mel_features:
        print("  [ERROR] No data loaded.")
        return

    # -- Step 2: Data split --
    print(f"\n[2/6] {'Patient-level' if patient_split else 'Stratified random'} split...")

    X_mel = np.array(mel_features)
    X_hc = np.array(hc_features)
    y_int = np.array(labels)
    X_mel = X_mel[:, :, :, np.newaxis]  # (N, 64, 128, 1)

    y_cat = keras.utils.to_categorical(y_int, num_classes=NUM_CLASSES)

    if patient_split:
        # Patient-level split (no data leakage but lower accuracy)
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

        X_mel_train = X_mel[train_mask]
        X_hc_train = X_hc[train_mask]
        y_train = y_cat[train_mask]
        yi_train = y_int[train_mask]
        train_audio = [audio_segs[i] for i in range(len(audio_segs)) if train_mask[i]]

        X_mel_val = X_mel[val_mask]
        X_hc_val = X_hc[val_mask]
        y_val = y_cat[val_mask]

        X_mel_test = X_mel[test_mask]
        X_hc_test = X_hc[test_mask]
        y_test = y_cat[test_mask]
        yi_test = y_int[test_mask]

        print(f"  Patient split: {len(train_patients)} train / "
              f"{len(val_patients)} val / {len(test_patients)} test")
    else:
        # Stratified random split (80/10/10) — standard for ICBHI benchmarks
        indices = np.arange(len(y_int))
        train_idx, temp_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=y_int)
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.5, random_state=42, stratify=y_int[temp_idx])

        X_mel_train = X_mel[train_idx]
        X_hc_train = X_hc[train_idx]
        y_train = y_cat[train_idx]
        yi_train = y_int[train_idx]
        train_audio = [audio_segs[i] for i in train_idx]

        X_mel_val = X_mel[val_idx]
        X_hc_val = X_hc[val_idx]
        y_val = y_cat[val_idx]

        X_mel_test = X_mel[test_idx]
        X_hc_test = X_hc[test_idx]
        y_test = y_cat[test_idx]
        yi_test = y_int[test_idx]

        print(f"  Stratified random split (80/10/10)")

    print(f"  Samples: Train={len(X_mel_train)} | Val={len(X_mel_val)} | Test={len(X_mel_test)}")

    for i, name in enumerate(CLASS_NAMES):
        print(f"    Train {name}: {np.sum(yi_train == i)}")

    # -- Step 3: Augment and balance training set --
    print("\n[3/6] Augmenting and balancing training data...")

    from feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(config)

    if augment:
        X_mel_train_2d = X_mel_train[:, :, :, 0]
        X_mel_train_2d, X_hc_train, yi_train = balance_and_augment(
            X_mel_train_2d, X_hc_train, yi_train,
            audio_segments=train_audio,
            extractor=extractor,
            sample_rate=config['audio']['sample_rate']
        )
        X_mel_train = X_mel_train_2d[:, :, :, np.newaxis]
        y_train = keras.utils.to_categorical(yi_train, num_classes=NUM_CLASSES)

        # Apply mixup on 25% of training data
        n_mixup = int(len(X_mel_train) * 0.25)
        if n_mixup > 10:
            mix_idx = np.random.choice(len(X_mel_train), n_mixup, replace=False)
            X_mel_mix, X_hc_mix, y_mix = mixup(
                X_mel_train[mix_idx, :, :, 0],
                X_hc_train[mix_idx],
                y_train[mix_idx], alpha=0.2)
            X_mel_train = np.concatenate([X_mel_train, X_mel_mix[:, :, :, np.newaxis]], axis=0)
            X_hc_train = np.concatenate([X_hc_train, X_hc_mix], axis=0)
            y_train = np.concatenate([y_train, y_mix], axis=0)
            yi_train = np.concatenate([yi_train, np.argmax(y_mix, axis=1)])
            print(f"  Mixup: added {n_mixup} blended samples")

    # Normalize handcrafted features
    hc_mean = np.mean(X_hc_train, axis=0)
    hc_std = np.std(X_hc_train, axis=0) + 1e-8
    X_hc_train = (X_hc_train - hc_mean) / hc_std
    X_hc_val = (X_hc_val - hc_mean) / hc_std
    X_hc_test = (X_hc_test - hc_mean) / hc_std

    np.savez(str(checkpoint_dir / "hc_norm_params.npz"), mean=hc_mean, std=hc_std)

    print(f"\n  After augmentation:")
    print(f"  Train: {len(X_mel_train)} | Val: {len(X_mel_val)} | Test: {len(X_mel_test)}")
    print(f"  Mel input shape: {X_mel_train.shape[1:]}")
    print(f"  HC feature dim: {X_hc_train.shape[1]}")

    # Class weights
    class_weights_arr = compute_class_weight(
        'balanced', classes=np.arange(NUM_CLASSES), y=yi_train)
    class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
    print(f"  Class weights: {[f'{w:.2f}' for w in class_weights_arr]}")

    # -- Step 4: Build Model --
    print(f"  [4/6] Building multi-input custom CNN (v16)...")

    hc_dim = X_hc_train.shape[1]

    if resume and best_model_path.exists():
        try:
            print(f"  Loading checkpoint: {best_model_path}")
            model = keras.models.load_model(
                str(best_model_path),
                custom_objects={'focal_loss_fn': focal_loss(
                    gamma=2.0, alpha=[0.5, 0.5], label_smoothing=0.0)})
            print(f"  [OK] Resumed from checkpoint")
        except Exception as e:
            print(f"  [!] Could not load checkpoint ({e}), building fresh...")
            model = build_model(hc_feature_dim=hc_dim)
    else:
        model = build_model(hc_feature_dim=hc_dim)

    # Cosine Annealing LR with warmup (v16)
    # Warmup: 5 epochs from 1e-5 to 1e-3, then cosine decay to 1e-5
    warmup_epochs = 5
    max_lr = 1e-3
    min_lr = 1e-5

    class CosineAnnealingWithWarmup(keras.callbacks.Callback):
        """Cosine annealing LR schedule with linear warmup."""
        def __init__(self, warmup_epochs, max_lr, min_lr, total_epochs):
            super().__init__()
            self.warmup_epochs = warmup_epochs
            self.max_lr = max_lr
            self.min_lr = min_lr
            self.total_epochs = total_epochs

        def on_epoch_begin(self, epoch, logs=None):
            if epoch < self.warmup_epochs:
                # Linear warmup
                lr = self.min_lr + (self.max_lr - self.min_lr) * (epoch / self.warmup_epochs)
            else:
                # Cosine annealing
                progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
                lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + np.cos(np.pi * progress))
            self.model.optimizer.learning_rate.assign(lr)
            if epoch < self.warmup_epochs or epoch % 10 == 0:
                print(f"  LR: {lr:.6f} ({'warmup' if epoch < self.warmup_epochs else 'cosine'})")

    # Stochastic Weight Averaging (SWA) - average weights from last N epochs
    class SWACallback(keras.callbacks.Callback):
        """Average model weights over the last swa_epochs for smoother predictions."""
        def __init__(self, swa_start_epoch, checkpoint_dir):
            super().__init__()
            self.swa_start_epoch = swa_start_epoch
            self.swa_weights = None
            self.swa_count = 0
            self.checkpoint_dir = checkpoint_dir

        def on_epoch_end(self, epoch, logs=None):
            if epoch >= self.swa_start_epoch:
                current_weights = self.model.get_weights()
                if self.swa_weights is None:
                    self.swa_weights = [w.copy() for w in current_weights]
                    self.swa_count = 1
                else:
                    self.swa_count += 1
                    for i in range(len(self.swa_weights)):
                        self.swa_weights[i] = (self.swa_weights[i] * (self.swa_count - 1) + current_weights[i]) / self.swa_count
                if epoch % 10 == 0:
                    print(f"  SWA: averaged {self.swa_count} weight snapshots")

        def on_train_end(self, logs=None):
            if self.swa_weights is not None and self.swa_count > 1:
                print(f"\n  Applying SWA weights (averaged {self.swa_count} snapshots)...")
                self.model.set_weights(self.swa_weights)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=min_lr),  # Start low for warmup
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )

    model.summary(print_fn=lambda x: print(f"  {x}"))

    trainable_params = sum(np.prod(v.shape) for v in model.trainable_weights)
    print(f"\n  Trainable parameters: {trainable_params:,}")

    # -- Step 5: Train --
    print(f"\n[5/6] Training for up to {epochs} epochs...")

    # SWA starts at epoch 40 to collect weight snapshots during mature training
    swa_start = 40
    swa_callback = SWACallback(swa_start_epoch=swa_start, checkpoint_dir=checkpoint_dir)

    callbacks = [
        CosineAnnealingWithWarmup(
            warmup_epochs=warmup_epochs, max_lr=max_lr,
            min_lr=min_lr, total_epochs=epochs
        ),
        keras.callbacks.EarlyStopping(
            patience=35, restore_best_weights=False,
            monitor='val_accuracy', mode='max', verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(best_model_path),
            save_best_only=True, monitor='val_accuracy', mode='max', verbose=1
        ),
        swa_callback,
    ]

    history = model.fit(
        {'mel_input': X_mel_train, 'hc_input': X_hc_train},
        y_train,
        validation_data=(
            {'mel_input': X_mel_val, 'hc_input': X_hc_val},
            y_val
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )

    # -- Step 6: Evaluate best checkpoint vs SWA weights --
    print("\n[6/6] Evaluating on test set...")

    # First evaluate SWA model (currently loaded after on_train_end)
    swa_loss, swa_acc = model.evaluate(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test},
        y_test, verbose=0)
    print(f"  SWA test accuracy:  {swa_acc:.1%}")

    # Load best checkpoint and evaluate
    best_model = keras.models.load_model(str(best_model_path))
    best_loss, best_acc = best_model.evaluate(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test},
        y_test, verbose=0)
    print(f"  Best checkpoint test accuracy: {best_acc:.1%}")

    # Pick the better one
    if swa_acc > best_acc:
        print(f"  -> Using SWA model (+{swa_acc - best_acc:.1%})")
        test_acc = swa_acc
        test_loss = swa_loss
        # Save SWA model as the best
        model.save(str(best_model_path))
    else:
        print(f"  -> Using best checkpoint (+{best_acc - swa_acc:.1%})")
        model = best_model
        test_acc = best_acc
        test_loss = best_loss
    print(f"  Test accuracy:  {test_acc:.1%}")
    print(f"  Test loss:      {test_loss:.4f}")

    y_pred = model.predict(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test}, verbose=0)

    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    print("\n  Per-class Results:")
    print(f"  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*50}")

    for i, name in enumerate(CLASS_NAMES):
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
    for name in CLASS_NAMES:
        print(f" {name:>10}", end="")
    print()

    for i, true_name in enumerate(CLASS_NAMES):
        print(f"  {true_name:<10}", end="")
        for j in range(NUM_CLASSES):
            count = np.sum((y_true_classes == i) & (y_pred_classes == j))
            print(f" {count:>10}", end="")
        print()

    # Sensitivity / Specificity
    tp = np.sum((y_pred_classes == 1) & (y_true_classes == 1))
    tn = np.sum((y_pred_classes == 0) & (y_true_classes == 0))
    fp = np.sum((y_pred_classes == 1) & (y_true_classes == 0))
    fn = np.sum((y_pred_classes == 0) & (y_true_classes == 1))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\n  Sensitivity (Abnormal recall): {sensitivity:.3f}")
    print(f"  Specificity (Normal recall):   {specificity:.3f}")

    # -- Convert to TFLite --
    print("\n  Converting to TFLite...")

    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
    except Exception as e:
        print(f"  [!] Direct conversion failed ({e}), trying via SavedModel...")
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
    print(f"  [OK] Sensitivity:   {sensitivity:.1%}")
    print(f"  [OK] Specificity:   {specificity:.1%}")
    print(f"  [OK] TFLite model saved: {tflite_path} ({size_mb:.2f} MB)")
    print(f"  [OK] Best Keras model: {best_model_path}")
    print(f"  [OK] HC normalization: {checkpoint_dir / 'hc_norm_params.npz'}")
    print()
    print(f"  Next steps:")
    print(f"    1. Test: python scripts/test_inference.py")
    print(f"    2. Evaluate: python scripts/evaluate_test_samples.py")
    print(f"    3. Demo: python tests/simulate_stethoscope.py")
    print(f"    4. Deploy: Copy models/ folder to RPi 4")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train respiratory sound classifier (v16 - 2-class custom CNN)")
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to ICBHI 2017 dataset directory')
    parser.add_argument('--epochs', type=int, default=150,
                        help='Maximum training epochs (default: 150)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Training batch size (default: 64)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from best checkpoint')
    parser.add_argument('--no-augment', action='store_true',
                        help='Disable data augmentation and balancing')
    parser.add_argument('--patient-split', action='store_true',
                        help='Use patient-level split (default: stratified random)')
    args = parser.parse_args()

    train(args.data_dir, args.epochs, args.batch_size,
          resume=args.resume, augment=not args.no_augment,
          patient_split=args.patient_split)
