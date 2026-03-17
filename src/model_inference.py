"""
Smart Stethoscope — TFLite Model Inference Engine
===================================================
Handles loading and running the TFLite respiratory sound classifier.
Supports both single-input (mel-spectrogram only) and multi-input
(mel-spectrogram + handcrafted features) models.
Supports majority voting across multiple breath cycle segments.
"""

import numpy as np
import logging
import time
from pathlib import Path
from collections import Counter

logger = logging.getLogger(__name__)


class ModelInference:
    """
    TFLite inference engine for respiratory sound classification.

    Supports two model types:
    - Single-input: mel-spectrogram (1, 64, 128, 1)
    - Multi-input: mel-spectrogram + handcrafted features (v4 model)

    Provides 4-class classification: Normal, Crackle, Wheeze, Both.
    Supports majority voting across multiple segments.
    """

    CLASS_NAMES = ["Normal", "Crackle", "Wheeze", "Both"]

    def __init__(self, config):
        model_cfg = config['model']
        self._config = config
        self.model_path = model_cfg['model_path']
        self.num_classes = model_cfg['num_classes']
        self.class_names = model_cfg.get('class_names', self.CLASS_NAMES)
        self.confidence_threshold = model_cfg['confidence_threshold']
        self.input_shape = tuple(model_cfg['input_shape'])

        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self._loaded = False
        self._multi_input = False  # True if model has 2+ inputs
        self._hc_norm = None      # Handcrafted feature normalization params

        logger.info(f"ModelInference initialized: {self.num_classes} classes, "
                    f"threshold={self.confidence_threshold}")

    def load_model(self):
        """Load the TFLite model and allocate tensors."""
        model_file = Path(self.model_path)
        if not model_file.exists():
            project_root = Path(__file__).parent.parent
            model_file = project_root / self.model_path
        if not model_file.exists():
            logger.error(f"Model file not found: {model_file}")
            logger.info("Run 'python scripts/download_model.py --fallback' to create one")
            raise FileNotFoundError(f"Model not found: {model_file}")

        num_threads = self._config.get('deployment', {}).get('num_threads', 4)

        try:
            import tensorflow as tf
            self.interpreter = tf.lite.Interpreter(
                model_path=str(model_file), num_threads=num_threads)
            logger.info(f"Using TensorFlow Lite interpreter ({num_threads} threads)")
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
                self.interpreter = tflite.Interpreter(
                    model_path=str(model_file), num_threads=num_threads)
                logger.info(f"Using tflite_runtime interpreter ({num_threads} threads)")
            except ImportError:
                raise ImportError(
                    "Neither tensorflow nor tflite-runtime is installed.\n"
                    "Install one: pip install tensorflow OR pip install tflite-runtime"
                )

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # Detect multi-input model (v4 has 2 inputs: mel + handcrafted)
        self._multi_input = len(self.input_details) > 1
        if self._multi_input:
            logger.info("Multi-input model detected (mel-spectrogram + handcrafted features)")
            # Identify which input is which by shape
            self._mel_input_idx = None
            self._hc_input_idx = None
            for i, inp in enumerate(self.input_details):
                if len(inp['shape']) == 4:  # (1, 64, 128, 1)
                    self._mel_input_idx = i
                elif len(inp['shape']) == 2:  # (1, N)
                    self._hc_input_idx = i
            if self._mel_input_idx is None or self._hc_input_idx is None:
                logger.warning("Could not identify input tensors, falling back to single-input")
                self._multi_input = False

            # Load HC normalization params
            norm_path = model_file.parent / "hc_norm_params.npz"
            if norm_path.exists():
                self._hc_norm = np.load(str(norm_path))
                logger.info(f"Loaded HC normalization params: {norm_path.name}")
            else:
                logger.warning("HC normalization params not found, features will not be normalized")

        size_mb = model_file.stat().st_size / (1024 * 1024)
        logger.info(f"Model loaded: {model_file.name} ({size_mb:.2f} MB)")
        for i, inp in enumerate(self.input_details):
            logger.info(f"  Input {i}: {inp['shape']} ({inp['dtype']})")
        logger.info(f"  Output: {self.output_details[0]['shape']}")

        self._loaded = True

    def _prepare_input(self, tensor, detail):
        """Prepare an input tensor to match expected dtype."""
        expected_dtype = detail['dtype']
        if expected_dtype == np.uint8:
            quant = detail.get('quantization', (0, 0))
            if quant[0] > 0:
                return (tensor / quant[0] + quant[1]).astype(np.uint8)
            return (tensor * 255).astype(np.uint8)
        return tensor.astype(expected_dtype)

    def predict_single(self, cnn_input, hc_features=None):
        """
        Run inference on a single input.

        Args:
            cnn_input: numpy array of shape (1, 64, 128, 1) — mel-spectrogram
            hc_features: numpy array of shape (1, N) — handcrafted features
                         (optional, only needed for multi-input model)

        Returns:
            dict with class_id, class_name, confidence, probabilities, inference_time_ms
        """
        if not self._loaded:
            self.load_model()

        start_time = time.time()

        if self._multi_input:
            # Multi-input model (v4)
            mel_detail = self.input_details[self._mel_input_idx]
            hc_detail = self.input_details[self._hc_input_idx]

            mel_tensor = self._prepare_input(cnn_input, mel_detail)
            expected_mel = tuple(mel_detail['shape'])
            if mel_tensor.shape != expected_mel:
                mel_tensor = np.resize(mel_tensor, expected_mel)

            # Prepare handcrafted features
            if hc_features is None:
                # Generate zero features if not provided (graceful fallback)
                hc_dim = hc_detail['shape'][-1]
                hc_features = np.zeros((1, hc_dim), dtype=np.float32)
                logger.debug("No HC features provided, using zeros")
            else:
                if hc_features.ndim == 1:
                    hc_features = hc_features[np.newaxis, :]
                # Apply normalization
                if self._hc_norm is not None:
                    hc_features = (hc_features - self._hc_norm['mean']) / (self._hc_norm['std'] + 1e-8)

            hc_tensor = self._prepare_input(hc_features, hc_detail)
            expected_hc = tuple(hc_detail['shape'])
            if hc_tensor.shape != expected_hc:
                hc_tensor = np.resize(hc_tensor, expected_hc)

            self.interpreter.set_tensor(mel_detail['index'], mel_tensor)
            self.interpreter.set_tensor(hc_detail['index'], hc_tensor)
        else:
            # Single-input model (legacy)
            input_detail = self.input_details[0]
            tensor = self._prepare_input(cnn_input, input_detail)
            expected_shape = tuple(input_detail['shape'])
            if tensor.shape != expected_shape:
                logger.warning(f"Input shape mismatch: {tensor.shape} vs {expected_shape}")
                tensor = np.resize(tensor, expected_shape)
            self.interpreter.set_tensor(input_detail['index'], tensor)

        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        inference_time = (time.time() - start_time) * 1000

        # Handle quantized output
        output_dtype = self.output_details[0]['dtype']
        if output_dtype == np.uint8:
            quant = self.output_details[0].get('quantization', (0, 0))
            if quant[0] > 0:
                output = (output.astype(np.float32) - quant[1]) * quant[0]

        # Apply softmax if not already applied
        logits = output[0].astype(np.float32)
        if np.any(logits < 0) or np.sum(logits) > 1.5:
            exp_logits = np.exp(logits - np.max(logits))
            probabilities = exp_logits / np.sum(exp_logits)
        else:
            probabilities = logits

        class_id = int(np.argmax(probabilities))
        confidence = float(probabilities[class_id])
        class_name = self.class_names[class_id]

        result = {
            'class_id': class_id,
            'class_name': class_name,
            'confidence': confidence,
            'probabilities': {
                name: float(prob)
                for name, prob in zip(self.class_names, probabilities)
            },
            'inference_time_ms': round(inference_time, 2)
        }

        logger.info(f"Prediction: {class_name} ({confidence:.1%}) "
                    f"in {inference_time:.1f}ms")
        return result

    def predict_with_voting(self, segments_inputs, segments_hc_features=None):
        """
        Classify using CONFIDENCE-WEIGHTED voting across breath cycle segments.

        Each segment's vote is weighted by its confidence squared, so
        high-confidence abnormal predictions outweigh many low-confidence
        Normal predictions.

        Args:
            segments_inputs: list of CNN inputs (each shape (1, 64, 128, 1))
            segments_hc_features: optional list of HC feature arrays,
                                  one per segment (each shape (1, N))

        Returns:
            dict with aggregated result
        """
        if not segments_inputs:
            return {
                'class_id': 0,
                'class_name': self.class_names[0],
                'confidence': 0.0,
                'probabilities': {n: 0.0 for n in self.class_names},
                'segment_predictions': [],
                'vote_counts': {},
                'total_segments': 0
            }

        predictions = []
        all_probs = []
        all_confidences = []

        for i, cnn_input in enumerate(segments_inputs):
            hc = None
            if segments_hc_features is not None and i < len(segments_hc_features):
                hc = segments_hc_features[i]
            pred = self.predict_single(cnn_input, hc_features=hc)
            predictions.append(pred)
            all_probs.append(list(pred['probabilities'].values()))
            all_confidences.append(pred['confidence'])

        # Confidence-weighted probability averaging
        # Each segment's probabilities are weighted by its max confidence
        weights = np.array(all_confidences, dtype=np.float32)
        # Square the weights to emphasize high-confidence predictions more
        weights = weights ** 2
        weight_sum = np.sum(weights)
        
        if weight_sum > 0:
            probs_array = np.array(all_probs, dtype=np.float32)
            weighted_probs = np.average(probs_array, axis=0, weights=weights)
        else:
            weighted_probs = np.mean(all_probs, axis=0)

        # Winner is the class with highest weighted probability
        winning_class = int(np.argmax(weighted_probs))
        mean_confidence = float(weighted_probs[winning_class])

        # Also count raw votes for reporting
        votes = [p['class_id'] for p in predictions]
        vote_counter = Counter(votes)

        # Total inference time
        total_time = sum(p['inference_time_ms'] for p in predictions)

        result = {
            'class_id': winning_class,
            'class_name': self.class_names[winning_class],
            'confidence': mean_confidence,
            'probabilities': {
                name: float(prob)
                for name, prob in zip(self.class_names, weighted_probs)
            },
            'segment_predictions': predictions,
            'vote_counts': {
                self.class_names[k]: v for k, v in vote_counter.items()
            },
            'total_segments': len(predictions),
            'total_inference_time_ms': round(total_time, 2),
            'is_confident': mean_confidence >= self.confidence_threshold
        }

        logger.info(f"Voting result: {result['class_name']} "
                    f"({mean_confidence:.1%}, {len(predictions)} segments, "
                    f"{total_time:.0f}ms total)")
        return result

    def get_model_info(self):
        """Get model metadata."""
        if not self._loaded:
            return {'loaded': False}

        model_file = Path(self.model_path)
        info = {
            'loaded': True,
            'model_path': str(model_file),
            'model_size_mb': model_file.stat().st_size / (1024 * 1024),
            'input_shape': list(self.input_details[0]['shape']),
            'input_dtype': str(self.input_details[0]['dtype']),
            'output_shape': list(self.output_details[0]['shape']),
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'confidence_threshold': self.confidence_threshold,
            'multi_input': self._multi_input,
        }
        if self._multi_input:
            info['hc_input_shape'] = list(self.input_details[self._hc_input_idx]['shape'])
        return info
