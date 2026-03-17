"""
Smart Stethoscope — Feature Extraction Module
===============================================
Extracts Mel-spectrogram, MFCC, entropy, and statistical features
from processed audio segments for CNN classification.
"""

import numpy as np
import librosa
from scipy.stats import entropy as scipy_entropy
from scipy import signal as sp_signal
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Multi-feature extraction pipeline for respiratory sound classification.

    Extracts:
    - Mel-spectrogram (primary input for CNN)
    - MFCC with deltas (39 coefficients)
    - Entropy features (Shannon, Log-Energy, Spectral)
    - Statistical features (RMS, ZCR, Kurtosis, etc.)
    """

    def __init__(self, config):
        feat = config['features']
        self.sample_rate = config['audio']['sample_rate']
        self.n_mels = feat['n_mels']
        self.n_fft = feat['n_fft']
        self.hop_length = feat['hop_length']
        self.n_mfcc = feat['n_mfcc']
        self.fmax = feat['fmax']
        self.target_shape = tuple(feat['target_shape'])

        logger.info(f"FeatureExtractor initialized: {self.n_mels} mels, "
                    f"FFT={self.n_fft}, hop={self.hop_length}")

    def extract_mel_spectrogram(self, audio_segment):
        """
        Generate Mel-spectrogram optimized for respiratory sounds.

        Returns a (n_mels, time_steps) spectrogram in dB scale,
        resized to target_shape (64x128) for CNN input.
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio_segment.astype(np.float32),
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmax=self.fmax
        )

        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Resize to target shape (64 x 128)
        mel_spec_resized = self._resize_spectrogram(mel_spec_db, self.target_shape)

        # Normalize to [0, 1]
        mel_spec_norm = (mel_spec_resized - mel_spec_resized.min())
        max_val = mel_spec_resized.max() - mel_spec_resized.min()
        if max_val > 0:
            mel_spec_norm /= max_val

        return mel_spec_norm.astype(np.float32)

    def _resize_spectrogram(self, spec, target_shape):
        """Resize spectrogram to fixed dimensions using interpolation."""
        from scipy.ndimage import zoom

        h_ratio = target_shape[0] / spec.shape[0]
        w_ratio = target_shape[1] / spec.shape[1]

        resized = zoom(spec, (h_ratio, w_ratio), order=1)

        # Ensure exact shape
        resized = resized[:target_shape[0], :target_shape[1]]

        # Pad if needed
        if resized.shape != target_shape:
            padded = np.zeros(target_shape, dtype=spec.dtype)
            h = min(resized.shape[0], target_shape[0])
            w = min(resized.shape[1], target_shape[1])
            padded[:h, :w] = resized[:h, :w]
            return padded

        return resized

    def extract_mfcc(self, audio_segment, include_deltas=True):
        """
        Extract MFCC features with optional delta and delta-delta.

        Returns:
            (n_mfcc * 3, time_steps) array if include_deltas=True
            (n_mfcc, time_steps) array otherwise
        """
        mfcc = librosa.feature.mfcc(
            y=audio_segment.astype(np.float32),
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )

        if include_deltas:
            mfcc_delta = librosa.feature.delta(mfcc)
            mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
            return np.vstack([mfcc, mfcc_delta, mfcc_delta2]).astype(np.float32)

        return mfcc.astype(np.float32)

    def extract_entropy_features(self, audio_segment):
        """
        Extract entropy-based features (key differentiators for lung sounds).

        - Shannon Entropy: measures signal complexity
        - Log-Energy Entropy: energy distribution entropy
        - Spectral Entropy: frequency domain disorder
        """
        # Shannon Entropy
        abs_signal = np.abs(audio_segment) + 1e-10
        prob = abs_signal / np.sum(abs_signal)
        shannon_ent = scipy_entropy(prob)

        # Log Energy Entropy
        energy = audio_segment ** 2 + 1e-10
        log_energy = np.log(energy)
        shifted = log_energy - np.min(log_energy) + 1e-10
        prob_le = shifted / np.sum(shifted)
        log_energy_ent = scipy_entropy(prob_le)

        # Spectral Entropy
        f, psd = sp_signal.periodogram(audio_segment, self.sample_rate)
        psd_norm = psd / (np.sum(psd) + 1e-10)
        spectral_ent = scipy_entropy(psd_norm + 1e-10)

        return {
            'shannon_entropy': float(shannon_ent),
            'log_energy_entropy': float(log_energy_ent),
            'spectral_entropy': float(spectral_ent)
        }

    def extract_statistical_features(self, audio_segment):
        """
        Extract time-domain statistical features.
        """
        rms = float(np.sqrt(np.mean(audio_segment ** 2)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(
            audio_segment, frame_length=self.n_fft, hop_length=self.hop_length)))

        # Kurtosis and skewness
        mean_val = np.mean(audio_segment)
        std_val = np.std(audio_segment) + 1e-10
        centered = audio_segment - mean_val
        kurtosis = float(np.mean(centered ** 4) / (std_val ** 4) - 3)
        skewness = float(np.mean(centered ** 3) / (std_val ** 3))

        return {
            'rms': rms,
            'zero_crossing_rate': zcr,
            'kurtosis': kurtosis,
            'skewness': skewness,
            'max_amplitude': float(np.max(np.abs(audio_segment))),
            'mean': float(mean_val),
            'std': float(std_val)
        }

    def prepare_cnn_input(self, audio_segment):
        """
        Prepare a single audio segment for CNN inference.

        Takes raw audio and produces a (1, 64, 128, 1) tensor
        suitable for the TFLite model input.

        Args:
            audio_segment: Processed audio numpy array

        Returns:
            numpy array of shape (1, 64, 128, 1) — float32
        """
        mel_spec = self.extract_mel_spectrogram(audio_segment)

        # Add batch and channel dimensions: (64, 128) → (1, 64, 128, 1)
        cnn_input = mel_spec[np.newaxis, :, :, np.newaxis]

        logger.debug(f"CNN input prepared: shape={cnn_input.shape}, "
                     f"dtype={cnn_input.dtype}")
        return cnn_input.astype(np.float32)

    def extract_all_features(self, audio_segment):
        """
        Extract the complete feature set from one audio segment.

        Returns:
            Dictionary with all feature types
        """
        features = {
            'mel_spectrogram': self.extract_mel_spectrogram(audio_segment),
            'mfcc': self.extract_mfcc(audio_segment),
            'entropy': self.extract_entropy_features(audio_segment),
            'statistics': self.extract_statistical_features(audio_segment),
            'cnn_input': self.prepare_cnn_input(audio_segment)
        }

        logger.debug(f"All features extracted: mel_spec={features['mel_spectrogram'].shape}, "
                     f"mfcc={features['mfcc'].shape}")
        return features
