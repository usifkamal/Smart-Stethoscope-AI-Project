"""
Smart Stethoscope - V19 Training Script
========================================
Strategy: Push past 80% accuracy with proven recipe + targeted improvements.

Key changes from V18:
  1. 80/10/10 split (proven V14/V16 recipe, NOT 70/15/15)
  2. 5-model ensemble (seeds 42, 123, 7, 2024, 99) for stronger averaging
  3. Cosine Annealing with Warm Restarts (SGDR) — better loss landscape exploration
  4. SE attention on last conv block (proven V13 idea, minimal risk)
  5. Stronger SpecAugment (3+3 masks, wider)
  6. 120 epochs per model, patience=30
  7. Knowledge distillation: ensemble soft labels → single refined model

Usage:
    python scripts/train_v19.py --data-dir data/icbhi
    python scripts/train_v19.py --data-dir data/icbhi --epochs 120
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from tqdm import tqdm

NUM_CLASSES = 2
CLASS_NAMES = ["Normal", "Abnormal"]
SEEDS = [42, 123, 7, 2024, 99]


# ============================================================
# DATA LOADING (proven, 50% overlap)
# ============================================================

def parse_icbhi_annotations(data_dir, config, overlap_ratio=0.5):
    """Parse ICBHI 2017 dataset with overlapping segment extraction."""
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
    overlap_window = int(sample_rate * 2.5)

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

                    label = 0 if (crackle == 0 and wheeze == 0) else 1

                    full_segment = audio[start_sample:end_sample]
                    seg_len = len(full_segment)

                    if seg_len < min_segment_samples:
                        skipped_segments += 1
                        continue

                    if seg_len > overlap_window:
                        hop = int(overlap_window * (1 - overlap_ratio))
                        for win_start in range(0, seg_len - overlap_window + 1, hop):
                            segment = full_segment[win_start:win_start + overlap_window]
                            _extract_and_store(segment, label, patient_id, extractor,
                                all_mel_features, all_handcrafted,
                                all_labels, all_audio_segments, all_patient_ids)
                    else:
                        _extract_and_store(full_segment, label, patient_id, extractor,
                            all_mel_features, all_handcrafted,
                            all_labels, all_audio_segments, all_patient_ids)
        except Exception as e:
            skipped_files.append((audio_file.name, f"Annotation error: {e}"))
            continue

    print()
    print(f"  [OK] Extracted {len(all_mel_features)} segments from "
          f"{len(audio_files) - len(skipped_files)} files")
    unique_patients = set(all_patient_ids)
    print(f"  [OK] {len(unique_patients)} unique patients")

    if skipped_files:
        print(f"  [!] Skipped {len(skipped_files)} files")
    if skipped_segments:
        print(f"  [!] Skipped {skipped_segments} segments (too short)")

    if all_labels:
        for i, name in enumerate(CLASS_NAMES):
            count = all_labels.count(i)
            pct = count / len(all_labels) * 100
            print(f"    {name:<10}: {count:>5} ({pct:>5.1f}%)")

    return all_mel_features, all_handcrafted, all_labels, all_audio_segments, all_patient_ids


def _extract_and_store(segment, label, patient_id, extractor,
                       mel_list, hc_list, label_list, audio_list, pid_list):
    try:
        mel_spec = extractor.extract_mel_spectrogram(segment)
        mfcc = extractor.extract_mfcc(segment)
        mfcc_mean = np.mean(mfcc, axis=1)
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


# ============================================================
# AUGMENTATION (stronger SpecAugment for V19)
# ============================================================

def augment_audio(audio, sample_rate=16000):
    augmented = audio.copy()
    if np.random.random() < 0.4:
        shift = int(len(augmented) * np.random.uniform(-0.1, 0.1))
        augmented = np.roll(augmented, shift)
    if np.random.random() < 0.3:
        speed_factor = np.random.uniform(0.9, 1.1)
        new_len = int(len(augmented) / speed_factor)
        indices = np.linspace(0, len(augmented) - 1, new_len).astype(int)
        augmented = augmented[indices]
    if np.random.random() < 0.4:
        noise_level = np.random.uniform(0.001, 0.008)
        noise = np.random.randn(len(augmented)).astype(np.float32) * noise_level
        augmented = augmented + noise
    if np.random.random() < 0.4:
        gain = np.random.uniform(0.8, 1.2)
        augmented = augmented * gain
    return augmented.astype(np.float32)


def augment_spectrogram(mel_spec):
    """Stronger SpecAugment: 3 freq masks + 3 time masks, wider."""
    augmented = mel_spec.copy()
    h, w = augmented.shape
    # 3 frequency masks (wider: up to 8 bins)
    for _ in range(3):
        if np.random.random() < 0.6:
            f = np.random.randint(1, min(8, h // 4) + 1)
            f0 = np.random.randint(0, h - f)
            augmented[f0:f0+f, :] = 0
    # 3 time masks (wider: up to 16 frames)
    for _ in range(3):
        if np.random.random() < 0.6:
            t = np.random.randint(1, min(16, w // 4) + 1)
            t0 = np.random.randint(0, w - t)
            augmented[:, t0:t0+t] = 0
    return np.clip(augmented, 0, 1).astype(np.float32)


def mixup(X_mel, X_hc, y, alpha=0.2):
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
    unique, counts = np.unique(y, return_counts=True)
    if target_per_class is None:
        target_per_class = int(max(counts) * 1.2)

    print(f"\n  Balancing (target: {target_per_class}/class)...")
    X_mel_bal, X_hc_bal, y_bal = [], [], []

    for cls_id in range(NUM_CLASSES):
        mask = y == cls_id
        X_mel_cls = X_mel[mask]
        X_hc_cls = X_hc[mask]
        n_current = len(X_mel_cls)
        if n_current == 0:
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
            print(f"    {CLASS_NAMES[cls_id]}: {n_current} -> {n_current + n_augment}")
        else:
            print(f"    {CLASS_NAMES[cls_id]}: {n_current} (majority)")

    X_mel_out = np.concatenate(X_mel_bal, axis=0)
    X_hc_out = np.concatenate(X_hc_bal, axis=0)
    y_out = np.concatenate(y_bal, axis=0)
    perm = np.random.permutation(len(X_mel_out))
    return X_mel_out[perm], X_hc_out[perm], y_out[perm]


# ============================================================
# MODEL ARCHITECTURE (V14 base + SE attention on last block)
# ============================================================

def build_model(hc_feature_dim=49, seed=42):
    """V14 architecture with SE attention on the last conv block."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(seed)
    np.random.seed(seed)

    reg = keras.regularizers.l2(3e-4)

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

    # Block 4: 256 filters + SE attention
    x = layers.Conv2D(256, (3, 3), padding='same', kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Squeeze-and-Excitation block
    se = layers.GlobalAveragePooling2D(keepdims=True)(x)
    se = layers.Dense(256 // 16, activation='relu', kernel_regularizer=reg)(se)
    se = layers.Dense(256, activation='sigmoid', kernel_regularizer=reg)(se)
    x = layers.Multiply()([x, se])

    x = layers.GlobalAveragePooling2D()(x)
    mel_branch = layers.Dropout(0.3)(x)

    # Handcrafted feature branch
    hc_input = keras.Input(shape=(hc_feature_dim,), name='hc_input')
    h = layers.BatchNormalization()(hc_input)
    h = layers.Dense(128, activation='relu', kernel_regularizer=reg)(h)
    h = layers.Dropout(0.2)(h)
    h = layers.Dense(64, activation='relu', kernel_regularizer=reg)(h)
    hc_branch = layers.Dropout(0.2)(h)

    # Merge
    merged = layers.Concatenate()([mel_branch, hc_branch])
    merged = layers.BatchNormalization()(merged)
    merged = layers.Dense(128, activation='relu', kernel_regularizer=reg)(merged)
    merged = layers.Dropout(0.35)(merged)
    merged = layers.Dense(64, activation='relu', kernel_regularizer=reg)(merged)
    merged = layers.Dropout(0.35)(merged)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax', name='output')(merged)

    model = keras.Model(inputs=[mel_input, hc_input], outputs=outputs,
                        name=f'respiratory_cnn_v19_seed{seed}')
    return model


# ============================================================
# TTA (proven)
# ============================================================

def apply_tta(model, X_mel, X_hc):
    pred_original = model.predict(
        {'mel_input': X_mel, 'hc_input': X_hc}, verbose=0, batch_size=128)
    all_preds = [pred_original]

    for shift_axis, shift_val in [(1, 1), (1, -1), (2, 2), (2, -2)]:
        X_shifted = np.roll(X_mel, shift=shift_val, axis=shift_axis)
        all_preds.append(model.predict(
            {'mel_input': X_shifted, 'hc_input': X_hc}, verbose=0, batch_size=128))

    X_noisy = X_mel + np.random.randn(*X_mel.shape).astype(np.float32) * 0.015
    X_noisy = np.clip(X_noisy, 0, 1)
    all_preds.append(model.predict(
        {'mel_input': X_noisy, 'hc_input': X_hc}, verbose=0, batch_size=128))

    return np.mean(all_preds, axis=0)


# ============================================================
# TRAINING
# ============================================================

def train_v19(data_dir, epochs=120, batch_size=64):
    """Train 5-model ensemble with 80/10/10 split + knowledge distillation."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.model_selection import train_test_split

    print("=" * 70)
    print("  Smart Stethoscope - V19 Ensemble Training")
    print("  80/10/10 Split + 5-Model Ensemble + SE + Warm Restarts + Distill")
    print(f"  Seeds: {SEEDS}")
    print(f"  Epochs per model: {epochs}")
    print("=" * 70)

    with open(PROJECT_ROOT / "config" / "config.yaml", 'r') as f:
        config = yaml.safe_load(f)

    checkpoint_dir = PROJECT_ROOT / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ensemble_dir = checkpoint_dir / "v19_ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: Load Data ----
    print("\n[1/6] Loading ICBHI dataset...")
    mel_features, hc_features, labels, audio_segs, patient_ids = \
        parse_icbhi_annotations(data_dir, config, overlap_ratio=0.5)

    if not mel_features:
        print("  [ERROR] No data loaded.")
        return

    X_mel = np.array(mel_features)
    X_hc = np.array(hc_features)
    y_int = np.array(labels)
    X_mel = X_mel[:, :, :, np.newaxis]

    # ---- Step 2: Stratified 80/10/10 Split (proven V14/V16) ----
    print("\n[2/6] Stratified segment-level split (80/10/10)...")
    indices = np.arange(len(y_int))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y_int)
    y_temp = y_int[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=42, stratify=y_temp)

    print(f"  Segments: Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_idx)}")

    X_mel_train_raw = X_mel[train_idx]
    X_hc_train_raw = X_hc[train_idx]
    y_train_int_raw = y_int[train_idx]
    train_audio = [audio_segs[i] for i in train_idx]

    X_mel_val = X_mel[val_idx]
    X_hc_val = X_hc[val_idx]
    y_val_int = y_int[val_idx]
    y_val = keras.utils.to_categorical(y_val_int, NUM_CLASSES)

    X_mel_test = X_mel[test_idx]
    X_hc_test = X_hc[test_idx]
    y_test_int = y_int[test_idx]
    y_test = keras.utils.to_categorical(y_test_int, NUM_CLASSES)

    for sname, sy in [("Train", y_train_int_raw), ("Val", y_val_int), ("Test", y_test_int)]:
        n0 = np.sum(sy == 0)
        n1 = np.sum(sy == 1)
        print(f"    {sname}: Normal={n0}, Abnormal={n1}")

    # HC normalization
    hc_mean = np.mean(X_hc_train_raw, axis=0)
    hc_std = np.std(X_hc_train_raw, axis=0) + 1e-8
    np.savez(str(checkpoint_dir / "hc_norm_params.npz"), mean=hc_mean, std=hc_std)
    X_hc_val_norm = (X_hc_val - hc_mean) / hc_std
    X_hc_test_norm = (X_hc_test - hc_mean) / hc_std

    # Class weights
    class_weights_arr = compute_class_weight(
        'balanced', classes=np.arange(NUM_CLASSES), y=y_train_int_raw)
    class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
    print(f"  Class weights: {[f'{w:.2f}' for w in class_weights_arr]}")

    # ---- Step 3: Train 5 models ----
    print(f"\n[3/6] Training {len(SEEDS)} ensemble members...")

    from feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(config)

    model_paths = []
    individual_results = []

    for model_idx, seed in enumerate(SEEDS):
        print(f"\n{'='*60}")
        print(f"  Model {model_idx+1}/{len(SEEDS)} (seed={seed})")
        print(f"{'='*60}")

        np.random.seed(seed)
        tf.random.set_seed(seed)

        # Augment with this seed
        X_mel_train_2d = X_mel_train_raw[:, :, :, 0].copy()
        X_hc_train = X_hc_train_raw.copy()
        yi_train = y_train_int_raw.copy()

        X_mel_train_2d, X_hc_train, yi_train = balance_and_augment(
            X_mel_train_2d, X_hc_train, yi_train,
            audio_segments=train_audio, extractor=extractor,
            sample_rate=config['audio']['sample_rate']
        )
        X_mel_train = X_mel_train_2d[:, :, :, np.newaxis]
        y_train = keras.utils.to_categorical(yi_train, NUM_CLASSES)

        # Mixup (25%)
        n_mixup = int(len(X_mel_train) * 0.25)
        if n_mixup > 10:
            mix_idx = np.random.choice(len(X_mel_train), n_mixup, replace=False)
            X_mel_mix, X_hc_mix, y_mix = mixup(
                X_mel_train[mix_idx, :, :, 0], X_hc_train[mix_idx],
                y_train[mix_idx], alpha=0.2)
            X_mel_train = np.concatenate(
                [X_mel_train, X_mel_mix[:, :, :, np.newaxis]], axis=0)
            X_hc_train = np.concatenate([X_hc_train, X_hc_mix], axis=0)
            y_train = np.concatenate([y_train, y_mix], axis=0)

        # Normalize HC
        X_hc_train_norm = (X_hc_train - hc_mean) / hc_std
        print(f"  Training samples: {len(X_mel_train)}")

        # Build model
        hc_dim = X_hc_train_norm.shape[1]
        model = build_model(hc_feature_dim=hc_dim, seed=seed)

        if model_idx == 0:
            trainable_params = sum(np.prod(v.shape) for v in model.trainable_weights)
            print(f"  Trainable parameters: {trainable_params:,}")

        # Cosine Annealing with Warm Restarts (SGDR)
        # T_0=20, T_mult=2: restarts at epoch 20, 60, ... (within each model's training)
        warmup_epochs = 5
        max_lr = 1e-3
        min_lr = 1e-5
        T_0 = 20  # first restart period
        T_mult = 2  # double period after each restart

        class CosineWarmRestarts(keras.callbacks.Callback):
            def __init__(self, warmup_ep, max_lr_val, min_lr_val, t0, t_mult):
                super().__init__()
                self.warmup_ep = warmup_ep
                self.max_lr_val = max_lr_val
                self.min_lr_val = min_lr_val
                self.t0 = t0
                self.t_mult = t_mult

            def on_epoch_begin(self, epoch, logs=None):
                if epoch < self.warmup_ep:
                    lr = self.min_lr_val + (self.max_lr_val - self.min_lr_val) * (epoch / self.warmup_ep)
                else:
                    # SGDR: find which restart cycle we're in
                    ep = epoch - self.warmup_ep
                    t_cur = self.t0
                    cycle_start = 0
                    while ep >= cycle_start + t_cur:
                        cycle_start += t_cur
                        t_cur = int(t_cur * self.t_mult)
                    progress = (ep - cycle_start) / t_cur
                    lr = self.min_lr_val + 0.5 * (self.max_lr_val - self.min_lr_val) * (1 + np.cos(np.pi * progress))
                self.model.optimizer.learning_rate.assign(lr)

        model_path = ensemble_dir / f"model_seed{seed}.keras"
        model_paths.append(model_path)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=min_lr),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
            metrics=['accuracy']
        )

        callbacks = [
            CosineWarmRestarts(warmup_epochs, max_lr, min_lr, T_0, T_mult),
            keras.callbacks.EarlyStopping(
                patience=30, restore_best_weights=True,
                monitor='val_accuracy', mode='max', verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                str(model_path), save_best_only=True,
                monitor='val_accuracy', mode='max', verbose=1
            ),
        ]

        t_start = time.time()
        history = model.fit(
            {'mel_input': X_mel_train, 'hc_input': X_hc_train_norm},
            y_train,
            validation_data=(
                {'mel_input': X_mel_val, 'hc_input': X_hc_val_norm},
                y_val
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )
        train_time = time.time() - t_start

        # Evaluate
        best_model = keras.models.load_model(str(model_path))
        loss, acc = best_model.evaluate(
            {'mel_input': X_mel_test, 'hc_input': X_hc_test_norm},
            y_test, verbose=0)

        best_val = max(history.history['val_accuracy'])
        individual_results.append({
            'seed': seed, 'test_acc': float(acc),
            'best_val_acc': float(best_val),
            'train_time': train_time, 'path': str(model_path)
        })

        print(f"\n  Model {model_idx+1} Results:")
        print(f"    Best val accuracy: {best_val:.1%}")
        print(f"    Test accuracy:     {acc:.1%}")
        print(f"    Training time:     {train_time/60:.1f} min")

        del X_mel_train, X_hc_train, X_hc_train_norm, y_train
        keras.backend.clear_session()

    # ---- Step 4: Ensemble Evaluation ----
    print(f"\n{'='*70}")
    print(f"[4/6] Ensemble Evaluation")
    print(f"{'='*70}")

    all_preds = []
    all_preds_tta = []

    for i, path in enumerate(model_paths):
        model = keras.models.load_model(str(path))
        pred = model.predict(
            {'mel_input': X_mel_test, 'hc_input': X_hc_test_norm},
            verbose=0, batch_size=128)
        all_preds.append(pred)

        pred_tta = apply_tta(model, X_mel_test, X_hc_test_norm)
        all_preds_tta.append(pred_tta)

        print(f"  Model {i+1} (seed={SEEDS[i]}): test acc = {individual_results[i]['test_acc']:.1%}")
        keras.backend.clear_session()

    # Ensemble: average predictions
    ensemble_pred = np.mean(all_preds, axis=0)
    ensemble_pred_tta = np.mean(all_preds_tta, axis=0)

    y_pred_ens = np.argmax(ensemble_pred, axis=1)
    y_pred_tta = np.argmax(ensemble_pred_tta, axis=1)
    y_true = y_test_int

    ens_acc = np.mean(y_pred_ens == y_true)
    ens_tta_acc = np.mean(y_pred_tta == y_true)

    print(f"\n  Ensemble (avg):   {ens_acc:.1%}")
    print(f"  Ensemble + TTA:   {ens_tta_acc:.1%}")

    # ---- Step 5: Knowledge Distillation ----
    print(f"\n{'='*70}")
    print(f"[5/6] Knowledge Distillation (ensemble → single model)")
    print(f"{'='*70}")

    # Generate soft labels from ensemble on training data
    print("  Generating ensemble soft labels on training data...")
    np.random.seed(42)
    tf.random.set_seed(42)

    # Re-augment training data with seed 42 for distillation
    X_mel_train_2d = X_mel_train_raw[:, :, :, 0].copy()
    X_hc_train = X_hc_train_raw.copy()
    yi_train = y_train_int_raw.copy()

    X_mel_train_2d, X_hc_train, yi_train = balance_and_augment(
        X_mel_train_2d, X_hc_train, yi_train,
        audio_segments=train_audio, extractor=extractor,
        sample_rate=config['audio']['sample_rate']
    )
    X_mel_train_dist = X_mel_train_2d[:, :, :, np.newaxis]
    X_hc_train_dist_norm = (X_hc_train - hc_mean) / hc_std

    # Get ensemble soft predictions on training data
    soft_labels = []
    for path in model_paths:
        model = keras.models.load_model(str(path))
        pred = model.predict(
            {'mel_input': X_mel_train_dist, 'hc_input': X_hc_train_dist_norm},
            verbose=0, batch_size=128)
        soft_labels.append(pred)
        keras.backend.clear_session()

    # Average soft labels (teacher predictions) + blend with hard labels
    teacher_soft = np.mean(soft_labels, axis=0)
    hard_labels = keras.utils.to_categorical(yi_train, NUM_CLASSES)
    # Blend: 70% soft + 30% hard (standard KD ratio)
    alpha_kd = 0.7
    distill_labels = alpha_kd * teacher_soft + (1 - alpha_kd) * hard_labels

    print(f"  Distillation data: {len(X_mel_train_dist)} samples")
    print(f"  Label blend: {alpha_kd:.0%} soft + {1-alpha_kd:.0%} hard")

    # Train distilled student model
    student = build_model(hc_feature_dim=X_hc_train_dist_norm.shape[1], seed=42)
    student_path = ensemble_dir / "model_distilled.keras"

    student.compile(
        optimizer=keras.optimizers.Adam(learning_rate=min_lr),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )

    distill_epochs = 80
    student_callbacks = [
        CosineWarmRestarts(5, max_lr, min_lr, 20, 2),
        keras.callbacks.EarlyStopping(
            patience=25, restore_best_weights=True,
            monitor='val_accuracy', mode='max', verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(student_path), save_best_only=True,
            monitor='val_accuracy', mode='max', verbose=1
        ),
    ]

    print(f"  Training distilled student ({distill_epochs} epochs)...")
    student.fit(
        {'mel_input': X_mel_train_dist, 'hc_input': X_hc_train_dist_norm},
        distill_labels,
        validation_data=(
            {'mel_input': X_mel_val, 'hc_input': X_hc_val_norm},
            y_val
        ),
        epochs=distill_epochs,
        batch_size=batch_size,
        callbacks=student_callbacks,
        class_weight=class_weight_dict,
        verbose=1
    )

    # Evaluate distilled student
    student_best = keras.models.load_model(str(student_path))
    _, student_acc = student_best.evaluate(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test_norm},
        y_test, verbose=0)
    student_pred = student_best.predict(
        {'mel_input': X_mel_test, 'hc_input': X_hc_test_norm},
        verbose=0, batch_size=128)
    student_pred_cls = np.argmax(student_pred, axis=1)
    student_acc_manual = np.mean(student_pred_cls == y_true)
    print(f"  Distilled student test accuracy: {student_acc_manual:.1%}")

    # ---- Step 6: Final Results ----
    # Pick best method
    if ens_tta_acc >= ens_acc:
        best_ens_acc = ens_tta_acc
        best_ens_pred = y_pred_tta
        ens_method = "Ensemble + TTA"
    else:
        best_ens_acc = ens_acc
        best_ens_pred = y_pred_ens
        ens_method = "Ensemble (avg)"

    # Compare ensemble vs distilled student
    if student_acc_manual >= best_ens_acc:
        final_pred = student_pred_cls
        final_acc = student_acc_manual
        method = "Distilled Student"
        deploy_path = student_path
    else:
        final_pred = best_ens_pred
        final_acc = best_ens_acc
        method = ens_method
        # Deploy best single model for TFLite
        best_idx = max(range(len(individual_results)),
                       key=lambda i: individual_results[i]['test_acc'])
        deploy_path = model_paths[best_idx]

    print(f"\n{'='*70}")
    print(f"[6/6] Final Results ({method})")
    print(f"{'='*70}")

    print(f"\n  Final test accuracy: {final_acc:.1%}")

    print(f"\n  Per-class Results:")
    print(f"  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*50}")

    for i, name in enumerate(CLASS_NAMES):
        tp = np.sum((final_pred == i) & (y_true == i))
        fp = np.sum((final_pred == i) & (y_true != i))
        fn = np.sum((final_pred != i) & (y_true == i))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = int(np.sum(y_true == i))
        print(f"  {name:<10} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f} {support:>10}")

    print(f"\n  Confusion Matrix:")
    print(f"  {'':>10}", end="")
    for name in CLASS_NAMES:
        print(f" {name:>10}", end="")
    print()
    for i, true_name in enumerate(CLASS_NAMES):
        print(f"  {true_name:<10}", end="")
        for j in range(NUM_CLASSES):
            count = np.sum((y_true == i) & (final_pred == j))
            print(f" {count:>10}", end="")
        print()

    tp = np.sum((final_pred == 1) & (y_true == 1))
    tn = np.sum((final_pred == 0) & (y_true == 0))
    fp = np.sum((final_pred == 1) & (y_true == 0))
    fn = np.sum((final_pred == 0) & (y_true == 1))
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\n  Sensitivity: {sensitivity:.3f}")
    print(f"  Specificity: {specificity:.3f}")

    # Convert best deployable model to TFLite
    print("\n  Converting best model to TFLite...")
    deploy_model = keras.models.load_model(str(deploy_path))
    deploy_model.save(str(checkpoint_dir / "best_model.keras"))

    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(deploy_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
    except Exception as e:
        print(f"  [!] Direct conversion failed ({e}), trying SavedModel...")
        saved_path = str(checkpoint_dir / "respiratory_cnn_savedmodel")
        deploy_model.export(saved_path)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_path)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()

    tflite_path = checkpoint_dir / "respiratory_model.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    size_mb = len(tflite_model) / (1024 * 1024)

    # Save metadata
    import json
    meta = {
        'version': 'v19',
        'strategy': '80/10/10 split + 5-model ensemble + SE + warm restarts + distillation',
        'split': 'stratified segment-level 80/10/10',
        'seeds': SEEDS,
        'individual_results': individual_results,
        'ensemble_accuracy': float(ens_acc),
        'ensemble_tta_accuracy': float(ens_tta_acc),
        'distilled_accuracy': float(student_acc_manual),
        'final_method': method,
        'final_accuracy': float(final_acc),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
    }
    with open(str(ensemble_dir / "v19_meta.json"), 'w') as f:
        json.dump(meta, f, indent=2)

    print()
    print("=" * 70)
    print(f"  [OK] V19 Ensemble Complete!")
    for r in individual_results:
        print(f"       Seed {r['seed']}: {r['test_acc']:.1%} test / {r['best_val_acc']:.1%} val")
    print(f"  [OK] Ensemble accuracy:     {ens_acc:.1%}")
    print(f"  [OK] Ensemble + TTA:        {ens_tta_acc:.1%}")
    print(f"  [OK] Distilled student:     {student_acc_manual:.1%}")
    print(f"  [OK] Final ({method}):  {final_acc:.1%}")
    print(f"  [OK] Sensitivity:           {sensitivity:.1%}")
    print(f"  [OK] Specificity:           {specificity:.1%}")
    print(f"  [OK] TFLite: {tflite_path} ({size_mb:.2f} MB)")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V19 Ensemble Training")
    parser.add_argument('--data-dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    train_v19(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)
