"""
Smart Stethoscope — Signal Processing Module
==============================================
Handles bandpass filtering, heart sound removal, denoising,
and breath cycle segmentation.
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt, hilbert
import logging

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    Signal processing pipeline for respiratory sound analysis.

    Pipeline: Raw audio → Bandpass filter → Heart sound removal →
              Spectral denoising → Breath cycle segmentation
    """

    def __init__(self, config):
        sp = config['signal_processing']
        self.sample_rate = config['audio']['sample_rate']
        self.lowcut = sp['bandpass_low']
        self.highcut = sp['bandpass_high']
        self.filter_order = sp['filter_order']
        self.heart_cutoff = sp['heart_removal_cutoff']
        self.noise_duration = sp['noise_estimate_duration']
        self.min_breath_duration = sp['min_breath_duration']

        logger.info(f"SignalProcessor initialized: BP {self.lowcut}-{self.highcut}Hz, "
                    f"SR={self.sample_rate}Hz")

    def bandpass_filter(self, audio_data):
        """
        Apply Butterworth bandpass filter for respiratory sounds (50-2500 Hz).

        This isolates the frequency range containing clinically relevant
        lung sounds while rejecting low-frequency motion artifacts and
        high-frequency noise.
        """
        nyquist = 0.5 * self.sample_rate
        low = self.lowcut / nyquist
        high = min(self.highcut / nyquist, 0.99)  # Prevent exceeding Nyquist

        b, a = butter(self.filter_order, [low, high], btype='band')
        filtered = filtfilt(b, a, audio_data)

        logger.debug(f"Bandpass filter applied: {self.lowcut}-{self.highcut} Hz")
        return filtered.astype(np.float32)

    def remove_heartbeat(self, audio_data):
        """
        Remove heart sounds using high-pass filter.

        Heart sounds are typically 20-200 Hz. By applying a high-pass filter
        at 200 Hz, we preserve respiratory sounds while removing the dominant
        heart sound interference.
        """
        nyquist = 0.5 * self.sample_rate
        heart_high = min(self.heart_cutoff / nyquist, 0.99)

        b, a = butter(self.filter_order, heart_high, btype='high')
        cleaned = filtfilt(b, a, audio_data)

        logger.debug("Heart sound removal applied")
        return cleaned.astype(np.float32)

    def denoise(self, audio_data):
        """
        Spectral subtraction for noise reduction.

        Estimates noise profile from the first 0.5s of the recording
        (assumed to be mostly ambient noise), then subtracts it from
        the full signal in the frequency domain.
        """
        noise_samples = int(self.noise_duration * self.sample_rate)

        if len(audio_data) <= noise_samples:
            return audio_data

        noise_profile = audio_data[:noise_samples]

        # Perform STFT
        nperseg = 256
        f, t_stft, Zxx = signal.stft(audio_data, self.sample_rate, nperseg=nperseg)

        # Estimate noise spectrum
        _, _, noise_Zxx = signal.stft(noise_profile, self.sample_rate, nperseg=nperseg)
        noise_spectrum = np.mean(np.abs(noise_Zxx), axis=1, keepdims=True)

        # Spectral subtraction with floor to avoid musical noise
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        cleaned_magnitude = np.maximum(magnitude - noise_spectrum, 0.1 * magnitude)

        # Reconstruct signal
        cleaned_Zxx = cleaned_magnitude * np.exp(1j * phase)
        _, cleaned_audio = signal.istft(cleaned_Zxx, self.sample_rate)

        # Match length
        if len(cleaned_audio) > len(audio_data):
            cleaned_audio = cleaned_audio[:len(audio_data)]
        elif len(cleaned_audio) < len(audio_data):
            cleaned_audio = np.pad(cleaned_audio,
                                   (0, len(audio_data) - len(cleaned_audio)))

        logger.debug("Spectral subtraction denoising applied")
        return cleaned_audio.astype(np.float32)

    def normalize(self, audio_data):
        """Amplitude normalization to [-1, 1]."""
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            return (audio_data / max_val).astype(np.float32)
        return audio_data

    def segment_breath_cycles(self, audio_data):
        """
        Segment audio into individual breath cycles using Hilbert envelope.

        Uses the analytic signal (Hilbert transform) to detect the envelope
        of the breathing pattern, then finds peaks to identify breath start
        points. Each segment between peaks represents one breath cycle.

        Returns:
            List of numpy arrays, each containing one breath cycle
        """
        # Calculate envelope using Hilbert transform
        analytic_signal = hilbert(audio_data)
        envelope = np.abs(analytic_signal)

        # Smooth envelope
        window_len = int(0.1 * self.sample_rate)
        if window_len < 3:
            window_len = 3
        window = signal.windows.hann(window_len)
        envelope_smooth = signal.convolve(envelope, window, mode='same') / sum(window)

        # Find peaks (breath cycle boundaries)
        min_distance = int(self.min_breath_duration * self.sample_rate)
        peaks, properties = signal.find_peaks(
            envelope_smooth,
            distance=min_distance,
            prominence=np.std(envelope_smooth) * 0.5
        )

        # Extract segments between peaks
        segments = []
        for i in range(len(peaks) - 1):
            start = peaks[i]
            end = peaks[i + 1]
            segment = audio_data[start:end]

            # Only keep segments with minimum duration
            if len(segment) >= int(self.min_breath_duration * self.sample_rate):
                segments.append(segment)

        # If no segments found, use the whole audio as one segment
        if not segments:
            segments = [audio_data]

        logger.info(f"Segmented into {len(segments)} breath cycles")
        return segments

    def process(self, audio_data):
        """
        Run the complete signal processing pipeline.

        Pipeline order:
        1. Bandpass filter (50-2500 Hz)
        2. Heart sound removal (HP filter at 200 Hz)
        3. Spectral subtraction denoising
        4. Amplitude normalization
        5. Breath cycle segmentation

        Args:
            audio_data: Raw audio numpy array

        Returns:
            List of processed breath cycle segments
        """
        logger.info(f"Processing {len(audio_data)} samples "
                    f"({len(audio_data)/self.sample_rate:.1f}s)")

        # Step 1: Bandpass filter
        filtered = self.bandpass_filter(audio_data)

        # Step 2: Remove heartbeat
        no_heart = self.remove_heartbeat(filtered)

        # Step 3: Denoise
        denoised = self.denoise(no_heart)

        # Step 4: Normalize
        normalized = self.normalize(denoised)

        # Step 5: Segment into breath cycles
        segments = self.segment_breath_cycles(normalized)

        logger.info(f"Pipeline complete: {len(segments)} segments extracted")
        return segments
