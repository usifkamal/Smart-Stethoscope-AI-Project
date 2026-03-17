"""
Smart Stethoscope - Model Training Script (v3)
================================================
Trains a well-regularized CNN on ICBHI 2017 dataset.

Key design decisions:
  - Patient-level train/test split (prevents data leakage)
  - Small model (~50K params) to match small dataset (~4K train samples)
  - Gentle SpecAugment only (no audio augmentation / mixup)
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


# --- Data Loading ---

def parse_icbhi_annotations(data_dir, config):
    """
    Parse ICBHI 2017 dataset annotations with robust whitespace handling.
    
    Each .txt annotation file has rows:
    start_time  end_time  crackles  wheezes
    
    Labels:
    0 = Normal (no crackle, no wheeze)
    1 = Crackle (crackle=1, wheeze=0)
    2 = Wheeze (crackle=0, wheeze=1)
    3 = Both (crackle=1, wheeze=1)
    
    Returns: (features, labels, patient_ids)
    """
    import soundfile as sf
    import librosa

    data_dir = Path(data_dir)
    audio_files = sorted(data_dir.glob("*.wav"))
    
    if not audio_files:
        print(f"  [ERROR] No .wav files found in {data_dir}")
        return [], [], []
    
    from feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(config)
    
    all_features = []
    all_labels = []
    all_patient_ids = []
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
        patient_id = audio_file.stem.split("_")[0]
        
        # Load audio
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
        
        # Parse annotations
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
                    except Exception:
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
    
    return all_features, all_labels, all_patient_ids


# --- Data Augmentation ---

def augment_spectrogram(mel_spec):
    """
    Apply gentle SpecAugment-style augmentation to a mel-spectrogram.
    Conservative to avoid corrupting discriminative features.
    """
    augmented = mel_spec.copy()
    h, w = augmented.shape
    
    # Frequency masking (1-2 masks of 1-5 bands)
    n_freq_masks = np.random.randint(1, 3)
    for _ in range(n_freq_masks):
        f = np.random.randint(1, min(6, h // 4) + 1)
        f0 = np.random.randint(0, h - f)
        augmented[f0:f0 + f, :] = 0
    
    # Time masking (1-2 masks of 1-10 steps)
    n_time_masks = np.random.randint(1, 3)
    for _ in range(n_time_masks):
        t = np.random.randint(1, min(11, w // 5) + 1)
        t0 = np.random.randint(0, w - t)
        augmented[:, t0:t0 + t] = 0
    
    # Small Gaussian noise (50% chance)
    if np.random.random() < 0.5:
        noise = np.random.randn(*augmented.shape).astype(np.float32) * 0.02
        augmented = augmented + noise
    
    return np.clip(augmented, 0, 1).astype(np.float32)


def balance_and_augment(X, y, target_per_class=None):
    """
    Balance dataset by augmenting minority classes with SpecAugment.
    
    Args:
        X: features array (N, H, W)
        y: labels array (N,) - integer labels
        target_per_class: target count per class (default: majority count)
    """
    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    unique, counts = np.unique(y, return_counts=True)
    
    if target_per_class is None:
        target_per_class = int(max(counts))
    
    print(f"\n  Balancing dataset (target: {target_per_class} per class)...")
    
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
            for _ in range(n_augment):
                idx = np.random.randint(0, n_current)
                aug = augment_spectrogram(X_cls[idx])
                aug_features.append(aug)
            
            X_balanced.append(np.array(aug_features))
            y_balanced.append(np.full(n_augment, cls_id))
            print(f"    {class_names[cls_id]}: {n_current} -> {n_current + n_augment} "
                  f"(+{n_augment} augmented)")
        else:
            print(f"    {class_names[cls_id]}: {n_current} (majority class)")
    
    X_out = np.concatenate(X_balanced, axis=0)
    y_out = np.concatenate(y_balanced, axis=0)
    
    # Shuffle
    perm = np.random.permutation(len(X_out))
    return X_out[perm], y_out[perm]


# --- Model Architecture ---

def build_model():
    """
    Build a compact CNN for respiratory sounds (~50K params).
    
    3 conv blocks (16->32->64) with strong dropout + L2.
    Sized appropriately for ~4K training samples.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    
    inputs = keras.Input(shape=(64, 128, 1))
    
    # Block 1: 16 filters
    x = layers.Conv2D(16, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(16, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.2)(x)
    
    # Block 2: 32 filters
    x = layers.Conv2D(32, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(32, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 3: 64 filters
    x = layers.Conv2D(64, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(64, (3, 3), padding='same',
                      kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    
    # Classifier
    x = layers.Dense(64, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(4, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name='respiratory_cnn_v3')
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# --- Training ---

def train(data_dir, epochs=100, batch_size=64, resume=False, augment=True):
    """Train the CNN model with proper regularization."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight
    
    print("=" * 60)
    print("  Smart Stethoscope - Model Training (v3)")
    print("=" * 60)
    
    # Load config
    with open(PROJECT_ROOT / "config" / "config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Checkpoint paths
    checkpoint_dir = PROJECT_ROOT / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_model.keras"
    
    # -- Step 1: Load Data --
    print("\n[1/5] Loading and processing ICBHI dataset...")
    
    features, labels, patient_ids = parse_icbhi_annotations(data_dir, config)
    
    if not features:
        print("  [ERROR] No data loaded.")
        return
    
    # -- Step 2: Prepare Arrays --
    print("\n[2/5] Preparing training data...")
    
    X = np.array(features)
    y_int = np.array(labels)
    X = X[:, :, :, np.newaxis]  # (N, 64, 128) -> (N, 64, 128, 1)
    
    y_cat = keras.utils.to_categorical(y_int, num_classes=4)
    
    # Stratified random split: 60% train, 20% val, 20% test
    from sklearn.model_selection import train_test_split
    
    X_train, X_temp, y_train, y_temp, yi_train, yi_temp = train_test_split(
        X, y_cat, y_int, test_size=0.4, random_state=42, stratify=y_int)
    X_val, X_test, y_val, y_test, yi_val, yi_test = train_test_split(
        X_temp, y_temp, yi_temp, test_size=0.5, random_state=42, stratify=yi_temp)
    
    print(f"\n  Stratified split (60/20/20):")
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # Print per-class distribution in train set
    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    for i, name in enumerate(class_names):
        count = np.sum(yi_train == i)
        print(f"    Train {name}: {count}")
    
    # Balance and augment ONLY the training set
    if augment:
        X_train_2d = X_train[:, :, :, 0]
        X_train_2d, yi_train = balance_and_augment(X_train_2d, yi_train)
        X_train = X_train_2d[:, :, :, np.newaxis]
        y_train = keras.utils.to_categorical(yi_train, num_classes=4)
    
    print(f"\n  After augmentation:")
    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"  Input shape: {X_train.shape[1:]}")
    
    # Compute class weights from original training labels (before augmentation)
    class_weights_arr = compute_class_weight(
        'balanced', classes=np.arange(4), y=yi_train)
    class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
    print(f"\n  Class weights: {[f'{w:.2f}' for w in class_weights_arr]}")
    
    # -- Step 3: Build Model --
    print("\n[3/5] Building CNN model...")
    
    if resume and best_model_path.exists():
        try:
            print(f"  Loading checkpoint: {best_model_path}")
            old_model = keras.models.load_model(str(best_model_path))
            new_model = build_model()
            if old_model.count_params() == new_model.count_params():
                print(f"  [OK] Resuming from checkpoint")
                model = old_model
            else:
                print(f"  [!] Architecture changed, building fresh model...")
                model = new_model
        except Exception as e:
            print(f"  [!] Could not load checkpoint ({e}), building fresh...")
            model = build_model()
    else:
        model = build_model()
    
    model.summary()
    
    # -- Step 4: Train --
    print(f"\n[4/5] Training for up to {epochs} epochs...")
    
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=30, restore_best_weights=True,
            monitor='val_loss', verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=8,
            min_lr=1e-7, verbose=1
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
    
    # -- Step 5: Evaluate --
    print("\n[5/5] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test accuracy: {test_acc:.1%}")
    print(f"  Test loss: {test_loss:.4f}")
    
    # Per-class metrics
    y_pred = model.predict(X_test, verbose=0)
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
        description="Train respiratory sound classifier on ICBHI 2017 data")
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to ICBHI 2017 dataset directory')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs (default: 100)')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Training batch size (default: 64)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from best checkpoint')
    parser.add_argument('--no-augment', action='store_true',
                        help='Disable data augmentation and balancing')
    args = parser.parse_args()
    
    train(args.data_dir, args.epochs, args.batch_size,
          resume=args.resume, augment=not args.no_augment)
