"""
Smart Stethoscope - Model Training Script (v4)
================================================
High-accuracy CNN trained on ICBHI 2017 dataset.

Key techniques for >80% accuracy:
  - Transfer learning: MobileNetV2 pretrained backbone
  - Multi-input: Mel-spectrogram + handcrafted features (MFCC, entropy, stats)
  - Patient-level split (prevents data leakage)
  - Overlapping segments (2-3x more training data)
  - Focal loss with per-class alpha weights
  - Audio-level + spectrogram-level augmentation + mixup
  - Cosine annealing with warm restarts
  - Label smoothing (0.1)
  - Strong regularization (dropout, L2, spatial dropout)

Usage:
    python scripts/train_model.py --data-dir data/icbhi
    python scripts/train_model.py --data-dir data/icbhi --epochs 120 --resume
"""

import sys
import os
import argparse
import math
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from tqdm import tqdm


# --- Data Loading ---

def parse_icbhi_annotations(data_dir, config, overlap_ratio=0.5):
    """
    Parse ICBHI 2017 dataset with overlapping segment extraction.

    Each .txt annotation file has rows:
    start_time  end_time  crackles  wheezes

    Segments are extracted with sliding windows and overlap for more data.
    Also returns raw audio segments for audio-level augmentation and
    handcrafted features for the multi-input model.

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

    # Minimum segment length for feature extraction
    min_segment_samples = int(sample_rate * 0.5)
    # Window size for overlapping extraction
    overlap_window = int(sample_rate * 2.5)  # 2.5 second windows

    print(f"  Found {len(audio_files)} audio files")
    print(f"  Target sample rate: {sample_rate} Hz")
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

                    # Determine label
                    if crackle == 0 and wheeze == 0:
                        label = 0  # Normal
                    elif crackle == 1 and wheeze == 0:
                        label = 1  # Crackle
                    elif crackle == 0 and wheeze == 1:
                        label = 2  # Wheeze
                    else:
                        label = 3  # Both

                    full_segment = audio[start_sample:end_sample]
                    seg_len = len(full_segment)

                    if seg_len < min_segment_samples:
                        skipped_segments += 1
                        continue

                    # Extract with overlapping windows for more data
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
        class_names = ["Normal", "Crackle", "Wheeze", "Both"]
        for i, name in enumerate(class_names):
            count = all_labels.count(i)
            pct = count / len(all_labels) * 100
            bar = "#" * int(pct / 2)
            print(f"    {name:<8}: {count:>5} ({pct:>5.1f}%) {bar}")

    return all_mel_features, all_handcrafted, all_labels, all_audio_segments, all_patient_ids


def _extract_and_store(segment, label, patient_id, extractor,
                       mel_list, hc_list, label_list, audio_list, pid_list):
    """Extract mel-spectrogram and handcrafted features, store in lists."""
    try:
        mel_spec = extractor.extract_mel_spectrogram(segment)

        # Handcrafted features: MFCC means + entropy + statistics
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
    """Audio-level augmentations BEFORE feature extraction."""
    augmented = audio.copy()

    # Time shift
    if np.random.random() < 0.5:
        shift = int(len(augmented) * np.random.uniform(-0.2, 0.2))
        augmented = np.roll(augmented, shift)

    # Speed perturbation
    if np.random.random() < 0.5:
        speed_factor = np.random.uniform(0.85, 1.15)
        new_len = int(len(augmented) / speed_factor)
        indices = np.linspace(0, len(augmented) - 1, new_len).astype(int)
        augmented = augmented[indices]

    # Background noise
    if np.random.random() < 0.5:
        noise_level = np.random.uniform(0.001, 0.015)
        noise = np.random.randn(len(augmented)).astype(np.float32) * noise_level
        augmented = augmented + noise

    # Random gain
    if np.random.random() < 0.5:
        gain = np.random.uniform(0.7, 1.3)
        augmented = augmented * gain

    # Pitch shift via resampling
    if np.random.random() < 0.3:
        pitch_factor = np.random.uniform(0.9, 1.1)
        new_len = int(len(augmented) * pitch_factor)
        indices = np.linspace(0, len(augmented) - 1, new_len).astype(int)
        augmented = augmented[indices]

    return augmented.astype(np.float32)


def augment_spectrogram(mel_spec):
    """Strong SpecAugment-style augmentation."""
    augmented = mel_spec.copy()
    h, w = augmented.shape

    # Frequency masking (2-3 masks)
    for _ in range(np.random.randint(2, 4)):
        f = np.random.randint(2, min(12, h // 3) + 1)
        f0 = np.random.randint(0, h - f)
        augmented[f0:f0 + f, :] = 0

    # Time masking (2-3 masks)
    for _ in range(np.random.randint(2, 4)):
        t = np.random.randint(2, min(20, w // 3) + 1)
        t0 = np.random.randint(0, w - t)
        augmented[:, t0:t0 + t] = 0

    # Gaussian noise
    if np.random.random() < 0.6:
        noise = np.random.randn(*augmented.shape).astype(np.float32) * np.random.uniform(0.01, 0.05)
        augmented = augmented + noise

    # Random erasing
    if np.random.random() < 0.3:
        eh = np.random.randint(2, max(3, h // 6))
        ew = np.random.randint(2, max(3, w // 6))
        ey = np.random.randint(0, h - eh)
        ex = np.random.randint(0, w - ew)
        augmented[ey:ey+eh, ex:ex+ew] = 0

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
    """
    Balance dataset with audio-level + spectrogram-level augmentation.
    Returns augmented (X_mel, X_hc, y).
    """
    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    unique, counts = np.unique(y, return_counts=True)

    if target_per_class is None:
        target_per_class = int(max(counts) * 1.2)

    print(f"\n  Balancing dataset (target: {target_per_class} per class)...")

    X_mel_bal, X_hc_bal, y_bal = [], [], []

    for cls_id in range(4):
        mask = y == cls_id
        X_mel_cls = X_mel[mask]
        X_hc_cls = X_hc[mask]
        n_current = len(X_mel_cls)

        if n_current == 0:
            print(f"    [!] No samples for class {class_names[cls_id]}")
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

                # 50% audio-level, 50% spectrogram-level augmentation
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

                # Spectrogram-only augmentation fallback
                aug_mel.append(augment_spectrogram(X_mel_cls[idx]))
                # Add small noise to handcrafted features
                noise = np.random.randn(X_hc_cls[idx].shape[0]).astype(np.float32) * 0.02
                aug_hc.append(X_hc_cls[idx] + noise)

            X_mel_bal.append(np.array(aug_mel))
            X_hc_bal.append(np.array(aug_hc))
            y_bal.append(np.full(n_augment, cls_id))
            print(f"    {class_names[cls_id]}: {n_current} -> {n_current + n_augment} (+{n_augment})")
        else:
            print(f"    {class_names[cls_id]}: {n_current} (majority)")

    X_mel_out = np.concatenate(X_mel_bal, axis=0)
    X_hc_out = np.concatenate(X_hc_bal, axis=0)
    y_out = np.concatenate(y_bal, axis=0)

    perm = np.random.permutation(len(X_mel_out))
    return X_mel_out[perm], X_hc_out[perm], y_out[perm]


# --- Model Architecture ---

def focal_loss(gamma=2.0, alpha=None, label_smoothing=0.1):
    """
    Focal Loss with label smoothing.
    L_FL = -alpha * (1 - p_t)^gamma * log(p_t)
    """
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
    Build a multi-input CNN with MobileNetV2 backbone.

    Input 1: Mel-spectrogram (64, 128, 1) -> MobileNetV2 feature extractor
    Input 2: Handcrafted features (49,) -> Dense branch

    The two branches are concatenated and fed to a classifier head.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    # --- Branch 1: Mel-spectrogram with MobileNetV2 ---
    mel_input = keras.Input(shape=(64, 128, 1), name='mel_input')

    # Convert 1-channel to 3-channel for MobileNetV2
    x = layers.Conv2D(3, (1, 1), padding='same', name='channel_expand')(mel_input)

    # MobileNetV2 backbone (pretrained on ImageNet)
    backbone = keras.applications.MobileNetV2(
        input_shape=(64, 128, 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35  # Smallest variant for RPi4 efficiency
    )
    # Freeze ALL backbone layers (use as pure feature extractor)
    # This prevents overfitting on small datasets (~4500 samples)
    for layer in backbone.layers:
        layer.trainable = False

    x = backbone(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    mel_branch = layers.Dense(128, activation='relu',
                              kernel_regularizer=keras.regularizers.l2(1e-3),
                              name='mel_dense')(x)

    # --- Branch 2: Handcrafted features ---
    hc_input = keras.Input(shape=(hc_feature_dim,), name='hc_input')
    h = layers.BatchNormalization()(hc_input)
    h = layers.Dense(128, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-3))(h)
    h = layers.Dropout(0.4)(h)
    h = layers.Dense(64, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-3))(h)
    hc_branch = layers.Dropout(0.3)(h)

    # --- Merge ---
    merged = layers.Concatenate()([mel_branch, hc_branch])
    merged = layers.BatchNormalization()(merged)
    merged = layers.Dense(128, activation='relu',
                          kernel_regularizer=keras.regularizers.l2(1e-3))(merged)
    merged = layers.Dropout(0.5)(merged)
    merged = layers.Dense(64, activation='relu',
                          kernel_regularizer=keras.regularizers.l2(1e-3))(merged)
    merged = layers.Dropout(0.4)(merged)
    outputs = layers.Dense(4, activation='softmax', name='output')(merged)

    model = keras.Model(inputs=[mel_input, hc_input], outputs=outputs,
                        name='respiratory_cnn_v4')

    # Focal loss with per-class alpha (higher for minority classes)
    alpha_weights = [0.25, 0.35, 0.55, 0.75]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=focal_loss(gamma=2.0, alpha=alpha_weights, label_smoothing=0.1),
        metrics=['accuracy']
    )

    return model


# --- Training ---

def train(data_dir, epochs=120, batch_size=32, resume=False, augment=True):
    """Train the multi-input CNN with all accuracy-boosting techniques."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight

    print("=" * 60)
    print("  Smart Stethoscope - Model Training (v4)")
    print("  Target: >80% accuracy with patient-level split")
    print("=" * 60)

    # Load config
    with open(PROJECT_ROOT / "config" / "config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    checkpoint_dir = PROJECT_ROOT / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_model.keras"

    # -- Step 1: Load Data with overlapping segments --
    print("\n[1/6] Loading ICBHI dataset with overlapping segments...")

    mel_features, hc_features, labels, audio_segs, patient_ids = \
        parse_icbhi_annotations(data_dir, config, overlap_ratio=0.5)

    if not mel_features:
        print("  [ERROR] No data loaded.")
        return

    # -- Step 2: Patient-level split --
    print("\n[2/6] Patient-level train/val/test split...")

    X_mel = np.array(mel_features)
    X_hc = np.array(hc_features)
    y_int = np.array(labels)
    X_mel = X_mel[:, :, :, np.newaxis]  # (N, 64, 128, 1)

    y_cat = keras.utils.to_categorical(y_int, num_classes=4)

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
    print(f"  Samples: Train={len(X_mel_train)} | Val={len(X_mel_val)} | Test={len(X_mel_test)}")

    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    for i, name in enumerate(class_names):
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
        y_train = keras.utils.to_categorical(yi_train, num_classes=4)

        # Apply mixup on 25% of training data
        n_mixup = int(len(X_mel_train) * 0.25)
        if n_mixup > 10:
            mix_idx = np.random.choice(len(X_mel_train), n_mixup, replace=False)
            X_mel_mix, X_hc_mix, y_mix = mixup(
                X_mel_train[mix_idx, :, :, 0],
                X_hc_train[mix_idx],
                y_train[mix_idx], alpha=0.3)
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

    # Save normalization params for inference
    np.savez(str(checkpoint_dir / "hc_norm_params.npz"), mean=hc_mean, std=hc_std)

    print(f"\n  After augmentation:")
    print(f"  Train: {len(X_mel_train)} | Val: {len(X_mel_val)} | Test: {len(X_mel_test)}")
    print(f"  Mel input shape: {X_mel_train.shape[1:]}")
    print(f"  HC feature dim: {X_hc_train.shape[1]}")

    # Class weights
    class_weights_arr = compute_class_weight(
        'balanced', classes=np.arange(4), y=yi_train)
    class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
    print(f"  Class weights: {[f'{w:.2f}' for w in class_weights_arr]}")

    # -- Step 4: Build Model --
    print("\n[4/6] Building multi-input CNN with MobileNetV2 backbone...")

    hc_dim = X_hc_train.shape[1]

    if resume and best_model_path.exists():
        try:
            print(f"  Loading checkpoint: {best_model_path}")
            model = keras.models.load_model(
                str(best_model_path),
                custom_objects={'focal_loss_fn': focal_loss(
                    gamma=2.0, alpha=[0.25, 0.35, 0.55, 0.75])})
            print(f"  [OK] Resumed from checkpoint")
        except Exception as e:
            print(f"  [!] Could not load checkpoint ({e}), building fresh...")
            model = build_model(hc_feature_dim=hc_dim)
    else:
        model = build_model(hc_feature_dim=hc_dim)

    model.summary(print_fn=lambda x: print(f"  {x}"))

    # -- Step 5: Train --
    print(f"\n[5/6] Training for up to {epochs} epochs...")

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
            patience=20, restore_best_weights=True,
            monitor='val_loss', verbose=1
        ),
        CosineAnnealingSchedule(
            initial_lr=5e-4, min_lr=1e-6, cycle_length=20
        ),
        keras.callbacks.ModelCheckpoint(
            str(best_model_path),
            save_best_only=True, monitor='val_loss', verbose=1
        ),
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

    # -- Step 6: Evaluate --
    print("\n[6/6] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test},
        y_test, verbose=0)
    print(f"  Test accuracy: {test_acc:.1%}")
    print(f"  Test loss: {test_loss:.4f}")

    y_pred = model.predict(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test}, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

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
        description="Train respiratory sound classifier (v4 - high accuracy)")
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to ICBHI 2017 dataset directory')
    parser.add_argument('--epochs', type=int, default=120,
                        help='Maximum training epochs (default: 120)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size (default: 32)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from best checkpoint')
    parser.add_argument('--no-augment', action='store_true',
                        help='Disable data augmentation and balancing')
    args = parser.parse_args()

    train(args.data_dir, args.epochs, args.batch_size,
          resume=args.resume, augment=not args.no_augment)
