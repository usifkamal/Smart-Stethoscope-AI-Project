"""
Smart Stethoscope — Audio Capture Module
==========================================
Handles I2S microphone interface with ring buffer management.
Supports both real hardware (RPi 4) and simulation mode for PC testing.
"""

import numpy as np
import time
import threading
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class AudioCapture:
    """
    Audio capture from I2S MEMS microphone (INMP441) or simulated input.

    In simulation mode, it loads audio files from a directory or generates
    synthetic test signals for development without hardware.
    """

    def __init__(self, config):
        self.sample_rate = config['audio']['sample_rate']
        self.channels = config['audio']['channels']
        self.chunk_size = config['audio']['chunk_size']
        self.record_duration = config['audio']['record_duration']
        self.bit_depth = config['audio']['bit_depth']
        self.simulation = config.get('simulation', {}).get('enabled', False)

        # Ring buffer (stores last N seconds of audio)
        buffer_size = self.sample_rate * self.record_duration * 2
        self.buffer = np.zeros(int(buffer_size), dtype=np.float32)
        self.buffer_pos = 0
        self.buffer_lock = threading.Lock()

        self.is_recording = False
        self.stream = None
        self.audio_interface = None

        # Simulation data
        self._sim_files = []
        self._sim_index = 0
        if self.simulation:
            self._load_simulation_data(config)

        logger.info(f"AudioCapture initialized: {self.sample_rate}Hz, "
                    f"{'SIMULATION' if self.simulation else 'HARDWARE'} mode")

    def _load_simulation_data(self, config):
        """Load test audio files for simulation mode."""
        sample_dir = Path(config.get('simulation', {}).get(
            'sample_audio_dir', 'data/test_samples'))

        if sample_dir.exists():
            import soundfile as sf
            for f in sorted(sample_dir.glob("*.wav")):
                try:
                    audio, sr = sf.read(str(f))
                    if sr != self.sample_rate:
                        import librosa
                        audio = librosa.resample(audio, orig_sr=sr,
                                                 target_sr=self.sample_rate)
                    if audio.ndim > 1:
                        audio = audio[:, 0]  # Mono
                    self._sim_files.append((f.name, audio.astype(np.float32)))
                    logger.info(f"  Loaded simulation file: {f.name}")
                except Exception as e:
                    logger.warning(f"  Could not load {f.name}: {e}")

        if not self._sim_files:
            logger.info("  No simulation files found, generating synthetic signals")
            self._sim_files = self._generate_synthetic_signals()

    def _generate_synthetic_signals(self):
        """Generate synthetic respiratory-like test signals."""
        duration = self.record_duration
        sr = self.sample_rate
        t = np.linspace(0, duration, int(sr * duration))
        signals = []

        # 1. Normal breathing — low frequency, smooth
        normal = 0.3 * np.sin(2 * np.pi * 0.3 * t)  # Breathing rhythm
        normal += 0.1 * np.sin(2 * np.pi * 300 * t)  # Vesicular sound
        normal += 0.05 * np.random.randn(len(t))  # Noise
        envelope = 0.5 * (1 + np.sin(2 * np.pi * 0.25 * t))
        normal *= envelope
        signals.append(("synthetic_normal.wav", normal.astype(np.float32)))

        # 2. Wheeze — continuous high-pitched sound (400-1600 Hz)
        wheeze = 0.3 * np.sin(2 * np.pi * 0.3 * t)
        wheeze += 0.4 * np.sin(2 * np.pi * 800 * t)  # Main wheeze freq
        wheeze += 0.2 * np.sin(2 * np.pi * 1200 * t)  # Harmonic
        wheeze += 0.05 * np.random.randn(len(t))
        wheeze *= envelope
        signals.append(("synthetic_wheeze.wav", wheeze.astype(np.float32)))

        # 3. Crackle — short, explosive, discontinuous sounds
        crackle = 0.3 * np.sin(2 * np.pi * 0.3 * t)
        # Add random crackle bursts
        for _ in range(50):
            pos = np.random.randint(0, len(t) - 100)
            burst = np.random.randn(100) * 0.5
            burst *= np.exp(-np.linspace(0, 10, 100))  # Rapid decay
            crackle[pos:pos+100] += burst
        crackle += 0.05 * np.random.randn(len(t))
        crackle *= envelope
        signals.append(("synthetic_crackle.wav", crackle.astype(np.float32)))

        # 4. Both — wheeze + crackle
        both = wheeze.copy()
        for _ in range(30):
            pos = np.random.randint(0, len(t) - 100)
            burst = np.random.randn(100) * 0.4
            burst *= np.exp(-np.linspace(0, 10, 100))
            both[pos:pos+100] += burst
        signals.append(("synthetic_both.wav", both.astype(np.float32)))

        return signals

    def start_capture(self):
        """Start audio capture (hardware or simulation)."""
        if self.simulation:
            self.is_recording = True
            logger.info("Audio capture started (SIMULATION mode)")
            return

        try:
            import pyaudio
            self.audio_interface = pyaudio.PyAudio()
            self.stream = self.audio_interface.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            self.is_recording = True
            self.stream.start_stream()
            logger.info("Audio capture started (HARDWARE mode)")
        except Exception as e:
            logger.error(f"Failed to start audio capture: {e}")
            logger.info("Falling back to simulation mode")
            self.simulation = True
            self.is_recording = True
            if not self._sim_files:
                self._sim_files = self._generate_synthetic_signals()

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback for real-time audio capture."""
        import pyaudio
        audio_data = np.frombuffer(in_data, dtype=np.int16).astype(np.float32)
        audio_data /= 32768.0  # Normalize to [-1, 1]

        with self.buffer_lock:
            end_pos = self.buffer_pos + len(audio_data)
            if end_pos <= len(self.buffer):
                self.buffer[self.buffer_pos:end_pos] = audio_data
            else:
                # Wrap around
                overflow = end_pos - len(self.buffer)
                self.buffer[self.buffer_pos:] = audio_data[:len(self.buffer) - self.buffer_pos]
                self.buffer[:overflow] = audio_data[len(self.buffer) - self.buffer_pos:]
            self.buffer_pos = end_pos % len(self.buffer)

        return (in_data, pyaudio.paContinue)

    def record(self, duration=None):
        """
        Record audio for given duration.

        Args:
            duration: Recording duration in seconds (default: from config)

        Returns:
            numpy array of audio samples, normalized to [-1, 1]
        """
        if duration is None:
            duration = self.record_duration

        if self.simulation:
            return self._simulate_recording(duration)

        # For real hardware, capture from the ring buffer
        logger.info(f"Recording {duration}s of audio...")
        time.sleep(duration)  # Wait for buffer to fill

        samples = int(duration * self.sample_rate)
        with self.buffer_lock:
            if self.buffer_pos >= samples:
                audio = self.buffer[self.buffer_pos - samples:self.buffer_pos].copy()
            else:
                # Buffer wrapped around
                tail = self.buffer[:self.buffer_pos].copy()
                head_len = samples - len(tail)
                head = self.buffer[-head_len:].copy()
                audio = np.concatenate([head, tail])

        logger.info(f"Recorded {len(audio)} samples ({len(audio)/self.sample_rate:.1f}s)")
        return audio

    def _simulate_recording(self, duration):
        """Simulate a recording using test audio files."""
        if not self._sim_files:
            # Generate white noise as fallback
            samples = int(duration * self.sample_rate)
            return np.random.randn(samples).astype(np.float32) * 0.1

        name, audio = self._sim_files[self._sim_index % len(self._sim_files)]
        self._sim_index += 1

        # Trim or pad to requested duration
        samples = int(duration * self.sample_rate)
        if len(audio) >= samples:
            audio = audio[:samples]
        else:
            # Repeat and trim
            repeats = (samples // len(audio)) + 1
            audio = np.tile(audio, repeats)[:samples]

        logger.info(f"Simulated recording: {name} ({len(audio)/self.sample_rate:.1f}s)")
        return audio

    def check_snr(self, audio, threshold_db=20):
        """
        Check Signal-to-Noise Ratio.

        Args:
            audio: Audio signal array
            threshold_db: Minimum SNR in dB

        Returns:
            (passes, snr_db) tuple
        """
        # Estimate noise from first 0.5s (assuming silence/low activity)
        noise_samples = int(0.5 * self.sample_rate)
        if len(audio) <= noise_samples:
            return True, 30.0  # Too short to estimate, assume OK

        noise = audio[:noise_samples]
        signal = audio[noise_samples:]

        noise_power = np.mean(noise ** 2) + 1e-10
        signal_power = np.mean(signal ** 2) + 1e-10
        snr_db = float(10 * np.log10(signal_power / noise_power))

        passes = bool(snr_db >= threshold_db)
        logger.info(f"SNR check: {snr_db:.1f} dB "
                    f"({'PASS' if passes else 'FAIL'}, threshold: {threshold_db} dB)")
        return passes, snr_db

    def stop_capture(self):
        """Stop audio capture and release resources."""
        self.is_recording = False
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
        if self.audio_interface:
            try:
                self.audio_interface.terminate()
            except Exception:
                pass
        logger.info("Audio capture stopped")

    def __del__(self):
        self.stop_capture()
