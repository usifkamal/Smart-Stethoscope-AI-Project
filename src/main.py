"""
Smart Stethoscope — Main Application
======================================
Entry point for the Smart Stethoscope system.
Orchestrates all modules: audio capture, signal processing,
feature extraction, ML inference, BLE communication, and LED output.

Usage:
    # On Raspberry Pi (hardware mode):
    python src/main.py

    # On PC (simulation mode for testing):
    python src/main.py --simulate

    # Single recording mode:
    python src/main.py --simulate --single
"""

import sys
import os
import time
import json
import signal
import logging
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
import numpy as np

from audio_capture import AudioCapture
from signal_processor import SignalProcessor
from feature_extractor import FeatureExtractor
from model_inference import ModelInference
from led_controller import LEDController
from ble_server import BLEServer
from results_db import ResultsDB


# ─── Logging Setup ─────────────────────────────────────────────
def setup_logging(config):
    """Configure logging with file and console handlers."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    log_level = getattr(logging, config['logging']['level'].upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s | %(name)-18s | %(levelname)-5s | %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(log_dir / "stethoscope.log"), mode='a', encoding='utf-8')
        ]
    )


# ─── Main Application ──────────────────────────────────────────
class SmartStethoscope:
    """
    Main orchestrator for the Smart Stethoscope system.

    Lifecycle:
    1. Initialize all modules
    2. Load TFLite model
    3. Wait for button press (or auto-record in simulation)
    4. Record audio → Process → Extract features → Classify
    5. Display result (LED + BLE + DB)
    6. Repeat
    """

    def __init__(self, config):
        self.config = config
        self.running = False
        self.logger = logging.getLogger("SmartStethoscope")

        # Initialize all modules
        self.logger.info("=" * 50)
        self.logger.info("  Smart Stethoscope System v1.0")
        self.logger.info("=" * 50)

        self.audio = AudioCapture(config)
        self.signal_proc = SignalProcessor(config)
        self.features = FeatureExtractor(config)
        self.model = ModelInference(config)
        self.leds = LEDController(config)
        self.ble = BLEServer(config)
        self.db = ResultsDB(config)

        self.button_gpio = config['gpio']['record_button']
        self.simulation = config.get('simulation', {}).get('enabled', False)

        # Button handler
        self._button_pressed = False
        if not self.simulation:
            self._setup_button()

    def _setup_button(self):
        """Setup GPIO button interrupt."""
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.button_gpio, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            GPIO.add_event_detect(
                self.button_gpio, GPIO.FALLING,
                callback=self._button_callback,
                bouncetime=300
            )
            self.logger.info(f"Record button configured: GPIO{self.button_gpio}")
        except (ImportError, RuntimeError):
            self.logger.warning("GPIO button not available in simulation mode")

    def _button_callback(self, channel):
        """Button press interrupt handler."""
        self._button_pressed = True
        self.logger.info("[*] Record button pressed!")

    def start(self):
        """Start the stethoscope system."""
        self.logger.info("Starting system...")

        # Load model
        try:
            self.model.load_model()
        except FileNotFoundError:
            self.logger.error("Model file not found!")
            self.logger.info("Run: python scripts/download_model.py --fallback")
            self.leds.show_error()
            return False

        # Start audio capture
        self.audio.start_capture()

        # Start BLE server
        self.ble.start()
        self.ble.set_status("READY")

        # Show ready
        self.leds.show_ready()
        self.running = True

        self.logger.info("[OK] System ready! Waiting for recording...")
        return True

    def process_recording(self):
        """
        Execute one complete classification cycle:
        Record → Process → Feature Extract → Classify → Display Result
        """
        self.logger.info("-" * 50)
        self.logger.info("Starting new recording cycle...")

        # ── Step 1: Record ──
        self.leds.show_recording()
        self.ble.set_status("RECORDING")

        audio_data = self.audio.record()
        recording_duration = len(audio_data) / self.config['audio']['sample_rate']

        self.logger.info(f"Recorded {recording_duration:.1f}s "
                         f"({len(audio_data)} samples)")

        # ── Step 2: SNR Check ──
        snr_threshold = -10 if self.simulation else 20
        snr_pass, snr_db = self.audio.check_snr(audio_data, threshold_db=snr_threshold)
        if not snr_pass:
            self.leds.show_poor_signal()
            self.ble.set_status("POOR_SIGNAL")
            self.logger.warning(f"Poor signal quality: SNR={snr_db:.1f}dB")
            return {
                'status': 'poor_signal',
                'snr_db': snr_db,
                'message': 'Reposition device and try again'
            }

        # ── Step 3: Signal Processing ──
        self.leds.show_processing()
        self.ble.set_status("PROCESSING")

        segments = self.signal_proc.process(audio_data)
        self.logger.info(f"Extracted {len(segments)} breath cycle segments")

        # ── Step 4: Feature Extraction ──
        cnn_inputs = []
        hc_inputs = []
        sample_rate = self.config['audio']['sample_rate']
        for i, segment in enumerate(segments):
            cnn_input = self.features.prepare_cnn_input(segment)
            cnn_inputs.append(cnn_input)

            # Handcrafted features for multi-input model
            mfcc = self.features.extract_mfcc(segment)  # (39, T) with deltas
            mfcc_mean = np.mean(mfcc, axis=1)  # (39,)

            entropy = self.features.extract_entropy_features(segment)
            stats = self.features.extract_statistical_features(segment)

            hc_vec = np.concatenate([
                mfcc_mean,
                [entropy['shannon_entropy'], entropy['log_energy_entropy'],
                 entropy['spectral_entropy']],
                [stats['rms'], stats['zero_crossing_rate'], stats['kurtosis'],
                 stats['skewness'], stats['max_amplitude'], stats['mean'], stats['std']]
            ]).astype(np.float32)
            hc_inputs.append(hc_vec[np.newaxis, :])

        self.logger.info(f"Prepared {len(cnn_inputs)} spectrogram + HC feature inputs")

        # ── Step 5: Classification ──
        if len(cnn_inputs) > 1:
            result = self.model.predict_with_voting(cnn_inputs, segments_hc_features=hc_inputs)
        elif len(cnn_inputs) == 1:
            result = self.model.predict_single(cnn_inputs[0], hc_features=hc_inputs[0])
            result['total_segments'] = 1
            result['is_confident'] = result['confidence'] >= \
                self.config['model']['confidence_threshold']
        else:
            self.leds.show_error()
            return {'status': 'error', 'message': 'No valid segments found'}

        # ── Step 6: Display Result ──
        if not result.get('is_confident', True):
            self.leds.show_low_confidence()
            self.ble.set_status("INCONCLUSIVE")
            self.logger.warning(f"Low confidence: {result['confidence']:.1%}")
        else:
            self.leds.show_result(result['class_name'], result['confidence'])
            self.ble.set_status("RESULT_READY")

        # ── Step 7: Send via BLE ──
        ble_payload = self.ble.send_result(result)

        # ── Step 8: Log to Database ──
        self.db.log_result(result, snr_db=snr_db,
                           recording_duration=recording_duration)

        # ── Summary ──
        self.logger.info("+======================================+")
        self.logger.info(f"|  Result: {result['class_name']:<15}           |")
        self.logger.info(f"|  Confidence: {result['confidence']:.1%}                  |")
        self.logger.info(f"|  Segments: {result.get('total_segments', 1):<3}                       |")
        self.logger.info("+======================================+")

        # Print probabilities
        for cls, prob in result['probabilities'].items():
            bar = "#" * int(prob * 20) + "." * (20 - int(prob * 20))
            self.logger.info(f"  {cls:<8}: {bar} {prob:.1%}")

        return result

    def run_loop(self):
        """Main event loop — wait for button press, then classify."""
        if not self.start():
            return

        self.logger.info("Entering main loop (Ctrl+C to exit)...")
        self.logger.info("Press the record button to start a recording")

        try:
            while self.running:
                if self.simulation:
                    # In simulation mode, auto-record
                    self.logger.info("\n[...] Auto-recording in simulation mode...")
                    self.process_recording()
                    time.sleep(2)  # Pause between recordings
                else:
                    # Wait for button press
                    if self._button_pressed:
                        self._button_pressed = False
                        self.process_recording()
                        time.sleep(1)  # Debounce
                    else:
                        time.sleep(0.1)  # Poll interval

        except KeyboardInterrupt:
            self.logger.info("\n[!] Interrupted by user")

        self.shutdown()

    def run_single(self):
        """Run a single classification and exit (for testing)."""
        if not self.start():
            return None

        result = self.process_recording()
        self.shutdown()
        return result

    def shutdown(self):
        """Graceful shutdown — release all resources."""
        self.logger.info("Shutting down...")
        self.running = False

        self.leds.all_off()
        self.audio.stop_capture()
        self.ble.stop()
        self.db.close()
        self.leds.cleanup()

        self.logger.info("System shut down cleanly. Goodbye!")


# ─── Entry Point ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Smart Stethoscope for Automated Pulmonary Disease Detection"
    )
    parser.add_argument('--simulate', '-s', action='store_true',
                        help='Run in simulation mode (no hardware needed)')
    parser.add_argument('--single', action='store_true',
                        help='Run single recording and exit')
    parser.add_argument('--config', type=str,
                        default=str(PROJECT_ROOT / 'config' / 'config.yaml'),
                        help='Path to config file')
    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Force simulation mode if requested
    if args.simulate:
        config.setdefault('simulation', {})['enabled'] = True

    # Setup logging
    setup_logging(config)

    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        print("\n[!] Shutting down...")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    # Run
    stethoscope = SmartStethoscope(config)

    if args.single:
        result = stethoscope.run_single()
        if result:
            print(f"\n📋 Result: {json.dumps(result, indent=2, default=str)}")
    else:
        stethoscope.run_loop()


if __name__ == "__main__":
    main()
