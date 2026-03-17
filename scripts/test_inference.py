"""
Smart Stethoscope — Test Inference Script
===========================================
Tests the TFLite model with sample audio to verify the pipeline works.

Usage:
    python scripts/test_inference.py
    python scripts/test_inference.py --audio-file path/to/audio.wav
"""

import sys, os
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import sys
import time
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from signal_processor import SignalProcessor
from feature_extractor import FeatureExtractor
from model_inference import ModelInference


def generate_test_audio(sample_rate=16000, duration=8):
    """Generate synthetic respiratory audio for testing."""
    t = np.linspace(0, duration, int(sample_rate * duration))
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 0.25 * t))

    signals = {}

    # Normal breathing
    normal = 0.3 * np.sin(2 * np.pi * 300 * t) * envelope
    normal += 0.05 * np.random.randn(len(t))
    signals['Normal'] = normal.astype(np.float32)

    # Wheeze (continuous high-pitched)
    wheeze = 0.4 * np.sin(2 * np.pi * 800 * t) * envelope
    wheeze += 0.2 * np.sin(2 * np.pi * 1200 * t) * envelope
    wheeze += 0.05 * np.random.randn(len(t))
    signals['Wheeze'] = wheeze.astype(np.float32)

    # Crackle (discontinuous bursts)
    crackle = 0.2 * np.sin(2 * np.pi * 300 * t) * envelope
    for _ in range(40):
        pos = np.random.randint(0, len(t) - 100)
        burst = np.random.randn(100) * 0.5 * np.exp(-np.linspace(0, 10, 100))
        crackle[pos:pos+100] += burst
    signals['Crackle'] = crackle.astype(np.float32)

    return signals


def test_pipeline(config):
    """Test the full signal processing → feature extraction → inference pipeline."""
    print("=" * 60)
    print("  Smart Stethoscope — Pipeline Test")
    print("=" * 60)

    # Initialize modules
    print("\n[1/4] Initializing modules...")
    signal_proc = SignalProcessor(config)
    feature_ext = FeatureExtractor(config)
    model = ModelInference(config)

    # Load model
    print("\n[2/4] Loading TFLite model...")
    try:
        model.load_model()
        info = model.get_model_info()
        print(f"  Model: {info['model_path']}")
        print(f"  Size: {info['model_size_mb']:.2f} MB")
        print(f"  Input: {info['input_shape']} ({info['input_dtype']})")
    except FileNotFoundError:
        print("  ❌ Model file not found!")
        print("  Run: python scripts/download_model.py --fallback")
        return False

    # Generate test signals
    print("\n[3/4] Generating test audio signals...")
    signals = generate_test_audio(config['audio']['sample_rate'])

    # Test each signal type
    print("\n[4/4] Running inference pipeline...")
    print("-" * 60)

    results = []
    for signal_type, audio in signals.items():
        print(f"\n  Testing '{signal_type}' signal ({len(audio)} samples):")

        # Process
        t0 = time.time()
        segments = signal_proc.process(audio)
        proc_time = (time.time() - t0) * 1000

        # Extract features for each segment
        t0 = time.time()
        cnn_inputs = []
        hc_inputs = []
        for seg in segments:
            cnn_inputs.append(feature_ext.prepare_cnn_input(seg))
            mfcc = feature_ext.extract_mfcc(seg)  # (39, T)
            mfcc_mean = np.mean(mfcc, axis=1)
            entropy = feature_ext.extract_entropy_features(seg)
            stats = feature_ext.extract_statistical_features(seg)
            hc_vec = np.concatenate([
                mfcc_mean,
                [entropy['shannon_entropy'], entropy['log_energy_entropy'],
                 entropy['spectral_entropy']],
                [stats['rms'], stats['zero_crossing_rate'], stats['kurtosis'],
                 stats['skewness'], stats['max_amplitude'], stats['mean'], stats['std']]
            ]).astype(np.float32)
            hc_inputs.append(hc_vec[np.newaxis, :])
        feat_time = (time.time() - t0) * 1000

        # Classify with voting
        t0 = time.time()
        if len(cnn_inputs) > 1:
            result = model.predict_with_voting(cnn_inputs, segments_hc_features=hc_inputs)
        else:
            result = model.predict_single(cnn_inputs[0], hc_features=hc_inputs[0])
        infer_time = (time.time() - t0) * 1000

        total_time = proc_time + feat_time + infer_time
        print(f"    Segments: {len(segments)}")
        print(f"    Predicted: {result['class_name']} "
              f"({result['confidence']:.1%})")
        print(f"    Timing: process={proc_time:.0f}ms, "
              f"features={feat_time:.0f}ms, "
              f"inference={infer_time:.0f}ms, "
              f"total={total_time:.0f}ms")

        # Print probabilities
        for cls, prob in result['probabilities'].items():
            bar = "█" * int(prob * 20)
            print(f"      {cls:<8}: {bar} {prob:.1%}")

        results.append({
            'signal_type': signal_type,
            'predicted': result['class_name'],
            'confidence': result['confidence'],
            'total_time_ms': total_time
        })

    # Summary
    print("\n" + "=" * 60)
    print("  Test Summary")
    print("=" * 60)
    print(f"  {'Signal':<12} {'Predicted':<12} {'Confidence':<12} {'Time':<10}")
    print(f"  {'-'*12} {'-'*12} {'-'*12} {'-'*10}")
    for r in results:
        print(f"  {r['signal_type']:<12} {r['predicted']:<12} "
              f"{r['confidence']:<12.1%} {r['total_time_ms']:<10.0f}ms")

    avg_time = np.mean([r['total_time_ms'] for r in results])
    print(f"\n  Average pipeline time: {avg_time:.0f}ms")
    print(f"  Target: <500ms on RPi 4")

    if avg_time < 2000:
        print("  ✅ Pipeline timing is within acceptable range")
    else:
        print("  ⚠️  Pipeline may be slow on RPi 4")

    print("\n  ⚠️  Note: Predictions are based on model weights.")
    print("  If using the fallback (untrained) model, predictions")
    print("  will be random. This test validates the PIPELINE, not")
    print("  the model accuracy.")
    print("=" * 60)

    return True


def test_with_audio_file(config, audio_path):
    """Test pipeline with a real audio file."""
    import soundfile as sf
    import librosa

    print(f"Loading audio file: {audio_path}")
    audio, sr = sf.read(audio_path)
    if sr != config['audio']['sample_rate']:
        audio = librosa.resample(audio, orig_sr=sr,
                                 target_sr=config['audio']['sample_rate'])
    if audio.ndim > 1:
        audio = audio[:, 0]

    signal_proc = SignalProcessor(config)
    feature_ext = FeatureExtractor(config)
    model = ModelInference(config)
    model.load_model()

    segments = signal_proc.process(audio.astype(np.float32))
    cnn_inputs = []
    hc_inputs = []
    for seg in segments:
        cnn_inputs.append(feature_ext.prepare_cnn_input(seg))
        mfcc = feature_ext.extract_mfcc(seg)  # (39, T)
        mfcc_mean = np.mean(mfcc, axis=1)
        entropy = feature_ext.extract_entropy_features(seg)
        stats = feature_ext.extract_statistical_features(seg)
        hc_vec = np.concatenate([
            mfcc_mean,
            [entropy['shannon_entropy'], entropy['log_energy_entropy'],
             entropy['spectral_entropy']],
            [stats['rms'], stats['zero_crossing_rate'], stats['kurtosis'],
             stats['skewness'], stats['max_amplitude'], stats['mean'], stats['std']]
        ]).astype(np.float32)
        hc_inputs.append(hc_vec[np.newaxis, :])

    if len(cnn_inputs) > 1:
        result = model.predict_with_voting(cnn_inputs, segments_hc_features=hc_inputs)
    else:
        result = model.predict_single(cnn_inputs[0], hc_features=hc_inputs[0])

    print(f"\nResult: {result['class_name']} ({result['confidence']:.1%})")
    for cls, prob in result['probabilities'].items():
        print(f"  {cls}: {prob:.1%}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio-file', type=str, help='Path to .wav file')
    parser.add_argument('--config', type=str,
                        default=str(PROJECT_ROOT / 'config' / 'config.yaml'))
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    if args.audio_file:
        test_with_audio_file(config, args.audio_file)
    else:
        test_pipeline(config)
