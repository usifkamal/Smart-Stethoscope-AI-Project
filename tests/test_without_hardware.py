"""
Smart Stethoscope — Hardware-Free Test Suite
==============================================
Comprehensive tests that validate all modules work WITHOUT any
Raspberry Pi hardware. Run this on your PC to verify everything
before deploying to the RPi 4.

Usage:
    python tests/test_without_hardware.py
    python tests/test_without_hardware.py -v  (verbose)
"""

import sys
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import os
import unittest
import numpy as np
import tempfile
import shutil
from pathlib import Path

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml

# Load config with simulation enabled
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
with open(CONFIG_PATH, 'r') as f:
    CONFIG = yaml.safe_load(f)
CONFIG.setdefault('simulation', {})['enabled'] = True


class TestAudioCapture(unittest.TestCase):
    """Test AudioCapture module in simulation mode."""

    def setUp(self):
        from audio_capture import AudioCapture
        self.capture = AudioCapture(CONFIG)

    def test_initialization(self):
        """Test AudioCapture initializes in simulation mode."""
        self.assertTrue(self.capture.simulation)
        self.assertEqual(self.capture.sample_rate, CONFIG['audio']['sample_rate'])

    def test_start_capture(self):
        """Test starting audio capture."""
        self.capture.start_capture()
        self.assertTrue(self.capture.is_recording)
        self.capture.stop_capture()

    def test_record_returns_audio(self):
        """Test that recording returns valid audio data."""
        self.capture.start_capture()
        audio = self.capture.record(duration=2)
        self.assertIsInstance(audio, np.ndarray)
        self.assertGreater(len(audio), 0)
        expected_samples = 2 * CONFIG['audio']['sample_rate']
        self.assertEqual(len(audio), expected_samples)
        self.capture.stop_capture()

    def test_synthetic_signals(self):
        """Verify synthetic signals are generated."""
        signals = self.capture._generate_synthetic_signals()
        self.assertEqual(len(signals), 4)  # Normal, Wheeze, Crackle, Both
        for name, audio in signals:
            self.assertIsInstance(audio, np.ndarray)
            self.assertEqual(audio.dtype, np.float32)

    def test_snr_check(self):
        """Test SNR checking."""
        audio = np.random.randn(CONFIG['audio']['sample_rate'] * 3).astype(np.float32)
        passes, snr = self.capture.check_snr(audio, threshold_db=0)
        self.assertIsInstance(passes, (bool, np.bool_))
        self.assertIsInstance(snr, float)

    def tearDown(self):
        self.capture.stop_capture()


class TestSignalProcessor(unittest.TestCase):
    """Test SignalProcessor module."""

    def setUp(self):
        from signal_processor import SignalProcessor
        self.processor = SignalProcessor(CONFIG)
        sr = CONFIG['audio']['sample_rate']
        t = np.linspace(0, 2, sr * 2)
        self.test_audio = (0.5 * np.sin(2 * np.pi * 500 * t) +
                           0.1 * np.random.randn(len(t))).astype(np.float32)

    def test_bandpass_filter(self):
        """Test bandpass filter produces valid output."""
        filtered = self.processor.bandpass_filter(self.test_audio)
        self.assertEqual(len(filtered), len(self.test_audio))
        self.assertEqual(filtered.dtype, np.float32)

    def test_remove_heartbeat(self):
        """Test heart sound removal."""
        cleaned = self.processor.remove_heartbeat(self.test_audio)
        self.assertEqual(len(cleaned), len(self.test_audio))

    def test_denoise(self):
        """Test spectral subtraction denoising."""
        denoised = self.processor.denoise(self.test_audio)
        self.assertEqual(denoised.dtype, np.float32)

    def test_normalize(self):
        """Test normalization to [-1, 1]."""
        normalized = self.processor.normalize(self.test_audio)
        self.assertLessEqual(np.max(np.abs(normalized)), 1.0 + 1e-6)

    def test_segment_breath_cycles(self):
        """Test breath cycle segmentation."""
        segments = self.processor.segment_breath_cycles(self.test_audio)
        self.assertIsInstance(segments, list)
        self.assertGreater(len(segments), 0)
        for seg in segments:
            self.assertIsInstance(seg, np.ndarray)

    def test_full_pipeline(self):
        """Test complete processing pipeline."""
        segments = self.processor.process(self.test_audio)
        self.assertIsInstance(segments, list)
        self.assertGreater(len(segments), 0)


class TestFeatureExtractor(unittest.TestCase):
    """Test FeatureExtractor module."""

    def setUp(self):
        from feature_extractor import FeatureExtractor
        self.extractor = FeatureExtractor(CONFIG)
        sr = CONFIG['audio']['sample_rate']
        self.test_segment = np.random.randn(sr * 2).astype(np.float32) * 0.5

    def test_mel_spectrogram(self):
        """Test Mel-spectrogram extraction."""
        mel = self.extractor.extract_mel_spectrogram(self.test_segment)
        target = tuple(CONFIG['features']['target_shape'])
        self.assertEqual(mel.shape, target)
        self.assertEqual(mel.dtype, np.float32)

    def test_mfcc(self):
        """Test MFCC extraction."""
        mfcc = self.extractor.extract_mfcc(self.test_segment)
        expected_rows = CONFIG['features']['n_mfcc'] * 3  # mfcc + delta + delta2
        self.assertEqual(mfcc.shape[0], expected_rows)

    def test_entropy_features(self):
        """Test entropy feature extraction."""
        entropy = self.extractor.extract_entropy_features(self.test_segment)
        self.assertIn('shannon_entropy', entropy)
        self.assertIn('log_energy_entropy', entropy)
        self.assertIn('spectral_entropy', entropy)
        for val in entropy.values():
            self.assertIsInstance(val, float)
            self.assertFalse(np.isnan(val))

    def test_statistical_features(self):
        """Test statistical feature extraction."""
        stats = self.extractor.extract_statistical_features(self.test_segment)
        self.assertIn('rms', stats)
        self.assertIn('zero_crossing_rate', stats)
        self.assertIn('kurtosis', stats)
        self.assertIn('skewness', stats)

    def test_cnn_input_shape(self):
        """Test CNN input preparation matches expected shape."""
        cnn_input = self.extractor.prepare_cnn_input(self.test_segment)
        expected = (1, 64, 128, 1)
        self.assertEqual(cnn_input.shape, expected)
        self.assertEqual(cnn_input.dtype, np.float32)

    def test_all_features(self):
        """Test complete feature extraction."""
        features = self.extractor.extract_all_features(self.test_segment)
        self.assertIn('mel_spectrogram', features)
        self.assertIn('mfcc', features)
        self.assertIn('entropy', features)
        self.assertIn('statistics', features)
        self.assertIn('cnn_input', features)


class TestModelInference(unittest.TestCase):
    """Test ModelInference module (with fallback model)."""

    @classmethod
    def setUpClass(cls):
        """Create a test TFLite model if none exists."""
        cls.model_path = PROJECT_ROOT / "models" / "respiratory_model.tflite"
        if not cls.model_path.exists():
            print("\n  Creating test TFLite model for unit tests...")
            cls._create_test_model()

    @classmethod
    def _create_test_model(cls):
        """Create a minimal multi-input TFLite model for testing."""
        try:
            import tensorflow as tf
            mel_input = tf.keras.Input(shape=(64, 128, 1), name='mel_input')
            hc_input = tf.keras.Input(shape=(49,), name='hc_input')

            x = tf.keras.layers.Conv2D(8, (3, 3), activation='relu', padding='same')(mel_input)
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            merged = tf.keras.layers.Concatenate()([x, hc_input])
            output = tf.keras.layers.Dense(4, activation='softmax')(merged)

            model = tf.keras.Model(inputs=[mel_input, hc_input], outputs=output)
            model.compile(optimizer='adam', loss='categorical_crossentropy')

            cls.model_path.parent.mkdir(parents=True, exist_ok=True)
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
            with open(cls.model_path, 'wb') as f:
                f.write(tflite_model)

            # Save dummy HC norm params
            norm_path = cls.model_path.parent / "hc_norm_params.npz"
            np.savez(str(norm_path),
                     mean=np.zeros(49, dtype=np.float32),
                     std=np.ones(49, dtype=np.float32))

            print(f"  Test model created: {cls.model_path}")
        except ImportError:
            print("  TensorFlow not available, skipping model tests")

    def setUp(self):
        from model_inference import ModelInference
        self.model = ModelInference(CONFIG)

    def test_load_model(self):
        """Test model loading."""
        if not self.model_path.exists():
            self.skipTest("No TFLite model available")
        self.model.load_model()
        self.assertTrue(self.model._loaded)

    def test_predict_single(self):
        """Test single prediction."""
        if not self.model_path.exists():
            self.skipTest("No TFLite model available")
        self.model.load_model()

        test_input = np.random.randn(1, 64, 128, 1).astype(np.float32)
        hc_input = np.random.randn(1, 49).astype(np.float32)
        result = self.model.predict_single(test_input, hc_features=hc_input)

        self.assertIn('class_id', result)
        self.assertIn('class_name', result)
        self.assertIn('confidence', result)
        self.assertIn('probabilities', result)
        self.assertIn('inference_time_ms', result)

        self.assertIn(result['class_id'], [0, 1, 2, 3])
        self.assertTrue(0 <= result['confidence'] <= 1)
        self.assertEqual(len(result['probabilities']), 4)

    def test_predict_with_voting(self):
        """Test majority voting."""
        if not self.model_path.exists():
            self.skipTest("No TFLite model available")
        self.model.load_model()

        inputs = [np.random.randn(1, 64, 128, 1).astype(np.float32)
                  for _ in range(5)]
        hc_inputs = [np.random.randn(1, 49).astype(np.float32)
                     for _ in range(5)]
        result = self.model.predict_with_voting(inputs, segments_hc_features=hc_inputs)

        self.assertIn('class_name', result)
        self.assertIn('vote_counts', result)
        self.assertIn('total_segments', result)
        self.assertEqual(result['total_segments'], 5)

    def test_model_info(self):
        """Test model info retrieval."""
        if not self.model_path.exists():
            self.skipTest("No TFLite model available")
        self.model.load_model()
        info = self.model.get_model_info()
        self.assertTrue(info['loaded'])
        self.assertEqual(info['num_classes'], 4)


class TestLEDController(unittest.TestCase):
    """Test LEDController in simulation mode."""

    def setUp(self):
        from led_controller import LEDController
        self.leds = LEDController(CONFIG)

    def test_initialization(self):
        """Test LED controller initializes in simulation mode."""
        self.assertTrue(self.leds.simulation)

    def test_all_states(self):
        """Test all LED states don't crash."""
        self.leds.show_ready()
        self.leds.show_recording()
        self.leds.show_processing()
        self.leds.show_result("Normal", 0.95)
        self.leds.show_result("Crackle", 0.88)
        self.leds.show_result("Wheeze", 0.85)
        self.leds.show_result("Both", 0.80)
        self.leds.show_error()
        self.leds.show_poor_signal()
        self.leds.show_low_confidence()
        self.leds.all_off()

    def tearDown(self):
        self.leds.cleanup()


class TestBLEServer(unittest.TestCase):
    """Test BLEServer in simulation mode."""

    def setUp(self):
        from ble_server import BLEServer
        self.ble = BLEServer(CONFIG)

    def test_initialization(self):
        """Test BLE server initializes in simulation mode."""
        self.assertTrue(self.ble.simulation)

    def test_start_stop(self):
        """Test starting and stopping BLE server."""
        self.ble.start()
        self.assertTrue(self.ble.is_running)
        self.ble.stop()
        self.assertFalse(self.ble.is_running)

    def test_send_result(self):
        """Test sending a result."""
        self.ble.start()
        result = {
            'class_name': 'Normal',
            'class_id': 0,
            'confidence': 0.85,
            'probabilities': {'Normal': 0.85, 'Crackle': 0.05, 'Wheeze': 0.05, 'Both': 0.05}
        }
        payload = self.ble.send_result(result)
        self.assertIn('class', payload)
        self.assertIn('confidence', payload)
        self.ble.stop()

    def test_status_updates(self):
        """Test status updates."""
        self.ble.start()
        for status in ['IDLE', 'RECORDING', 'PROCESSING', 'RESULT_READY']:
            self.ble.set_status(status)
        self.ble.stop()


class TestResultsDB(unittest.TestCase):
    """Test ResultsDB module."""

    def setUp(self):
        from results_db import ResultsDB
        # Use temp directory for test DB
        self.temp_dir = tempfile.mkdtemp()
        test_config = CONFIG.copy()
        test_config['logging'] = {'db_path': os.path.join(self.temp_dir, 'test.db'),
                                  'level': 'INFO',
                                  'log_file': 'logs/test.log'}
        self.db = ResultsDB(test_config)

    def test_log_result(self):
        """Test logging a result."""
        result = {
            'class_name': 'Abnormal',
            'class_id': 1,
            'confidence': 0.92,
            'probabilities': {'Normal': 0.08, 'Abnormal': 0.92},
            'total_segments': 3,
            'total_inference_time_ms': 150.5,
            'is_confident': True
        }
        self.db.log_result(result, snr_db=25.3, recording_duration=8.0)

    def test_get_history(self):
        """Test retrieving history."""
        # Log a few results
        for cls_id, cls_name in enumerate(['Normal', 'Crackle', 'Wheeze', 'Both']):
            self.db.log_result({
                'class_name': cls_name,
                'class_id': cls_id,
                'confidence': 0.9,
                'probabilities': {}
            })

        history = self.db.get_history(limit=10)
        self.assertEqual(len(history), 4)

    def test_get_statistics(self):
        """Test statistics calculation."""
        for _ in range(3):
            self.db.log_result({
                'class_name': 'Normal', 'class_id': 0,
                'confidence': 0.95, 'probabilities': {}
            })
        stats = self.db.get_statistics()
        self.assertEqual(stats['total_recordings'], 3)
        self.assertIn('Normal', stats['by_class'])

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)


class TestEndToEnd(unittest.TestCase):
    """End-to-end integration test in simulation mode."""

    def test_full_pipeline(self):
        """Test the complete pipeline without hardware."""
        from audio_capture import AudioCapture
        from signal_processor import SignalProcessor
        from feature_extractor import FeatureExtractor
        from model_inference import ModelInference

        model_path = PROJECT_ROOT / "models" / "respiratory_model.tflite"
        if not model_path.exists():
            self.skipTest("No TFLite model available")

        # 1. Capture audio (simulated)
        capture = AudioCapture(CONFIG)
        capture.start_capture()
        audio = capture.record(duration=4)
        capture.stop_capture()
        self.assertIsInstance(audio, np.ndarray)
        self.assertGreater(len(audio), 0)

        # 2. Process signal
        processor = SignalProcessor(CONFIG)
        segments = processor.process(audio)
        self.assertGreater(len(segments), 0)

        # 3. Extract features
        extractor = FeatureExtractor(CONFIG)
        cnn_inputs = []
        hc_inputs = []
        for seg in segments:
            cnn_inputs.append(extractor.prepare_cnn_input(seg))
            mfcc = extractor.extract_mfcc(seg)  # (39, T)
            mfcc_mean = np.mean(mfcc, axis=1)   # (39,)
            entropy = extractor.extract_entropy_features(seg)
            stats = extractor.extract_statistical_features(seg)
            hc_vec = np.concatenate([
                mfcc_mean,
                [entropy['shannon_entropy'], entropy['log_energy_entropy'],
                 entropy['spectral_entropy']],
                [stats['rms'], stats['zero_crossing_rate'], stats['kurtosis'],
                 stats['skewness'], stats['max_amplitude'], stats['mean'], stats['std']]
            ]).astype(np.float32)
            hc_inputs.append(hc_vec[np.newaxis, :])
        self.assertGreater(len(cnn_inputs), 0)
        self.assertEqual(cnn_inputs[0].shape, (1, 64, 128, 1))

        # 4. Classify
        model = ModelInference(CONFIG)
        model.load_model()
        if len(cnn_inputs) > 1:
            result = model.predict_with_voting(cnn_inputs, segments_hc_features=hc_inputs)
        else:
            result = model.predict_single(cnn_inputs[0], hc_features=hc_inputs[0])

        # 5. Verify result structure
        self.assertIn('class_name', result)
        self.assertIn('confidence', result)
        self.assertIn(result['class_name'],
                      ['Normal', 'Crackle', 'Wheeze', 'Both'])
        self.assertTrue(0 <= result['confidence'] <= 1)

        print(f"\n  ✅ End-to-end result: {result['class_name']} "
              f"({result['confidence']:.1%})")


if __name__ == "__main__":
    print("=" * 60)
    print("  Smart Stethoscope — Hardware-Free Test Suite")
    print("  All tests run in SIMULATION mode (no RPi needed)")
    print("=" * 60)
    print()

    # Configure logging to reduce noise during tests
    import logging
    logging.basicConfig(level=logging.WARNING)

    unittest.main(verbosity=2)
