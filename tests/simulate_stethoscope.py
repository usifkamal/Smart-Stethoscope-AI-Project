"""
Smart Stethoscope — End-to-End Simulation Demo
================================================
Runs a complete demonstration of the stethoscope system without
any hardware. Simulates multiple patient recordings and displays
results with formatted output.

Usage:
    python tests/simulate_stethoscope.py
    python tests/simulate_stethoscope.py --recordings 5
"""

import sys
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import time
import argparse
from pathlib import Path

# Setup
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
import numpy as np
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s │ %(name)-18s │ %(levelname)-5s │ %(message)s',
    datefmt='%H:%M:%S'
)


def run_demo(num_recordings=4):
    """Run a complete simulation demo."""
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║     🩺 Smart Stethoscope — Simulation Demo             ║")
    print("║     No hardware required — fully simulated              ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # Load config
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Force simulation mode
    config.setdefault('simulation', {})['enabled'] = True

    # Import modules
    from audio_capture import AudioCapture
    from signal_processor import SignalProcessor
    from feature_extractor import FeatureExtractor
    from model_inference import ModelInference
    from led_controller import LEDController
    from ble_server import BLEServer
    from results_db import ResultsDB

    # Initialize
    print("━━━ Initializing System ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    audio = AudioCapture(config)
    processor = SignalProcessor(config)
    features = FeatureExtractor(config)
    leds = LEDController(config)
    ble = BLEServer(config)

    # Check for model
    model_path = Path(config['model']['model_path'])
    if not model_path.exists():
        print()
        print("  ⚠️  No TFLite model found!")
        print("  Creating a demo model (untrained — random predictions)...")
        print("  Run 'python scripts/download_model.py --fallback' for a proper model.")
        print()
        _create_minimal_model(model_path)

    model = ModelInference(config)
    model.load_model()

    # Use temp DB
    import tempfile
    config['logging']['db_path'] = str(Path(tempfile.mkdtemp()) / 'demo.db')
    db = ResultsDB(config)

    audio.start_capture()
    ble.start()
    ble.set_status("READY")
    leds.show_ready()

    print(f"\n━━━ Running {num_recordings} Simulated Recordings ━━━━━━━━━━━━━━━")

    all_results = []

    for i in range(num_recordings):
        print(f"\n╭─── Recording {i+1}/{num_recordings} ─────────────────────────────╮")

        # Record
        leds.show_recording()
        ble.set_status("RECORDING")
        audio_data = audio.record(duration=config['audio']['record_duration'])
        duration = len(audio_data) / config['audio']['sample_rate']
        print(f"│  📊 Recorded: {duration:.1f}s ({len(audio_data)} samples)")

        # SNR — use low threshold for pre-recorded files (no silence preamble)
        snr_pass, snr_db = audio.check_snr(audio_data, threshold_db=-10)
        print(f"│  📶 SNR: {snr_db:.1f} dB ({'✅ PASS' if snr_pass else '❌ FAIL'})")

        if not snr_pass:
            leds.show_poor_signal()
            print(f"│  ⚠️  Poor signal — skipping")
            print(f"╰─────────────────────────────────────────────────────────╯")
            continue

        # Process
        leds.show_processing()
        ble.set_status("PROCESSING")
        t0 = time.time()
        segments = processor.process(audio_data)
        proc_time = (time.time() - t0) * 1000
        print(f"│  ✂️  Segments: {len(segments)} ({proc_time:.0f}ms)")

        # Features
        t0 = time.time()
        cnn_inputs = []
        hc_inputs = []
        for seg in segments:
            cnn_inputs.append(features.prepare_cnn_input(seg))
            mfcc = features.extract_mfcc(seg)  # (39, T)
            mfcc_mean = np.mean(mfcc, axis=1)
            entropy = features.extract_entropy_features(seg)
            stats = features.extract_statistical_features(seg)
            hc_vec = np.concatenate([
                mfcc_mean,
                [entropy['shannon_entropy'], entropy['log_energy_entropy'],
                 entropy['spectral_entropy']],
                [stats['rms'], stats['zero_crossing_rate'], stats['kurtosis'],
                 stats['skewness'], stats['max_amplitude'], stats['mean'], stats['std']]
            ]).astype(np.float32)
            hc_inputs.append(hc_vec[np.newaxis, :])
        feat_time = (time.time() - t0) * 1000
        print(f"│  📊 Features extracted ({feat_time:.0f}ms)")

        # Classify
        t0 = time.time()
        if len(cnn_inputs) > 1:
            result = model.predict_with_voting(cnn_inputs, segments_hc_features=hc_inputs)
        else:
            result = model.predict_single(cnn_inputs[0], hc_features=hc_inputs[0])
            result['total_segments'] = 1
            result['is_confident'] = result['confidence'] >= \
                config['model']['confidence_threshold']
        infer_time = (time.time() - t0) * 1000

        # Display result
        total_ms = proc_time + feat_time + infer_time
        emoji = {'Normal': '🟢', 'Abnormal': '🔴'}
        cls = result['class_name']

        print(f"│")
        print(f"│  {emoji.get(cls, '⚪')} Result: {cls} "
              f"({result['confidence']:.1%} confidence)")
        print(f"│  ⏱️  Total time: {total_ms:.0f}ms "
              f"(proc={proc_time:.0f}, feat={feat_time:.0f}, "
              f"infer={infer_time:.0f})")

        # Probabilities bar chart
        print(f"│")
        for name, prob in result['probabilities'].items():
            bar_len = int(prob * 25)
            bar = "█" * bar_len + "░" * (25 - bar_len)
            marker = " ◄" if name == cls else ""
            print(f"│  {name:<8} {bar} {prob:>6.1%}{marker}")

        # LED + BLE
        leds.show_result(cls, result['confidence'])
        ble.send_result(result)
        db.log_result(result, snr_db=snr_db, recording_duration=duration)

        confident = result.get('is_confident', True)
        if not confident:
            print(f"│  ⚠️  Low confidence — recommend repeat recording")

        print(f"╰─────────────────────────────────────────────────────────╯")
        all_results.append(result)
        time.sleep(0.5)

    # Summary
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║                    📊 SESSION SUMMARY                  ║")
    print("╠══════════════════════════════════════════════════════════╣")

    stats = db.get_statistics()
    print(f"║  Total recordings: {stats['total_recordings']:<30}     ║")

    for cls_name, cls_stats in stats.get('by_class', {}).items():
        print(f"║    {cls_name:<10}: {cls_stats['count']} "
              f"(avg conf: {cls_stats['avg_confidence']:.1%})           ║")

    if all_results:
        avg_conf = np.mean([r['confidence'] for r in all_results])
        print(f"║  Average confidence: {avg_conf:.1%}                          ║")

    print("╠══════════════════════════════════════════════════════════╣")
    print("║  ⚠️  Note: Using untrained model = random predictions  ║")
    print("║  Train with ICBHI data for real diagnostic accuracy     ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # Cleanup
    audio.stop_capture()
    ble.stop()
    leds.cleanup()
    db.close()


def _create_minimal_model(model_path):
    """Create a tiny TFLite model for demo purposes."""
    try:
        import tensorflow as tf
        model = tf.keras.Sequential([
            tf.keras.Input(shape=(64, 128, 1)),
            tf.keras.layers.Conv2D(8, (3, 3), activation='relu', padding='same'),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(2, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy')
        model_path.parent.mkdir(parents=True, exist_ok=True)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        with open(model_path, 'wb') as f:
            f.write(tflite_model)
        print(f"  ✅ Demo model created: {model_path}")
    except ImportError:
        print("  ❌ TensorFlow needed: pip install tensorflow")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Stethoscope Simulation Demo")
    parser.add_argument('--recordings', '-n', type=int, default=4,
                        help='Number of simulated recordings (default: 4)')
    args = parser.parse_args()

    run_demo(num_recordings=args.recordings)
