"""
Evaluate TFLite model on labeled test samples.
Tests the full pipeline: audio loading -> signal processing -> feature extraction -> inference.
"""
import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import yaml

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def load_config():
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_audio(wav_path, target_sr=16000):
    """Load a WAV file and return audio array."""
    from scipy.io import wavfile
    sr, audio = wavfile.read(wav_path)
    
    # Convert to float32
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128) / 128.0
    
    # Handle stereo
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    # Resample if needed
    if sr != target_sr:
        from scipy.signal import resample
        num_samples = int(len(audio) * target_sr / sr)
        audio = resample(audio, num_samples).astype(np.float32)
    
    return audio


def main():
    config = load_config()
    sample_rate = config['audio']['sample_rate']
    
    # Import pipeline modules
    from signal_processor import SignalProcessor
    from feature_extractor import FeatureExtractor
    from model_inference import ModelInference
    
    # Initialize
    signal_proc = SignalProcessor(config)
    features = FeatureExtractor(config)
    model = ModelInference(config)
    model.load_model()
    
    test_dir = PROJECT_ROOT / "data" / "test_samples"
    wav_files = sorted(test_dir.glob("*.wav"))
    
    print(f"\n{'='*70}")
    print(f"  Smart Stethoscope - Test Sample Evaluation")
    print(f"  Model: {config['model']['model_path']}")
    print(f"  Test samples: {len(wav_files)}")
    print(f"{'='*70}\n")
    
    results = []
    correct = 0
    total = 0
    
    class_names = config['model']['class_names']  # Normal, Abnormal
    
    for wav_path in wav_files:
        # Extract ground truth from filename (e.g., "normal_120_1b1_Lr_sc_Meditron.wav")
        name = wav_path.stem
        raw_label = name.split("_")[0].lower()
        # Map 4-class labels to 2-class
        if raw_label in ("crackle", "wheeze", "both"):
            true_label = "Abnormal"
        else:
            true_label = "Normal"
        
        # Load audio
        audio = load_audio(str(wav_path), target_sr=sample_rate)
        duration = len(audio) / sample_rate
        
        # Process signal
        t0 = time.time()
        segments = signal_proc.process(audio)
        
        if len(segments) == 0:
            print(f"  [SKIP] {name}: No valid segments extracted")
            continue
        
        # Extract features
        cnn_inputs = []
        hc_inputs = []
        for seg in segments:
            cnn_input = features.prepare_cnn_input(seg)
            cnn_inputs.append(cnn_input)

            # Handcrafted features (must match training script)
            mfcc = features.extract_mfcc(seg)  # (39, T)
            mfcc_mean = np.mean(mfcc, axis=1)  # (39,)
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
        
        # Classify
        if len(cnn_inputs) > 1:
            result = model.predict_with_voting(cnn_inputs, segments_hc_features=hc_inputs)
        else:
            result = model.predict_single(cnn_inputs[0], hc_features=hc_inputs[0])
        
        elapsed = (time.time() - t0) * 1000
        
        predicted = result['class_name']
        confidence = result['confidence']
        is_correct = predicted.lower() == true_label.lower()
        
        if is_correct:
            correct += 1
        total += 1
        
        status = "OK" if is_correct else "MISS"
        
        # Probability distribution
        probs = result['probabilities']
        prob_str = " | ".join([f"{c[:3]}:{probs[c]:.0%}" for c in class_names])
        
        print(f"  [{status:4s}] {name}")
        print(f"         True: {true_label:<8s}  Pred: {predicted:<8s}  "
              f"Conf: {confidence:.1%}  Segments: {len(segments)}  "
              f"Time: {elapsed:.0f}ms")
        print(f"         Probs: {prob_str}")
        print()
        
        results.append({
            'name': name,
            'true_label': true_label,
            'predicted': predicted,
            'confidence': confidence,
            'correct': is_correct,
            'n_segments': len(segments),
            'time_ms': elapsed,
            'probabilities': probs
        })
    
    # Summary
    accuracy = correct / total * 100 if total > 0 else 0
    print(f"{'='*70}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  Accuracy: {correct}/{total} = {accuracy:.1f}%")
    print()
    
    # Per-class breakdown
    for cls in class_names:
        cls_results = [r for r in results if r['true_label'].lower() == cls.lower()]
        if cls_results:
            cls_correct = sum(1 for r in cls_results if r['correct'])
            cls_total = len(cls_results)
            avg_conf = np.mean([r['confidence'] for r in cls_results])
            print(f"  {cls:<8s}: {cls_correct}/{cls_total} correct "
                  f"(avg conf: {avg_conf:.1%})")
    
    print(f"\n  Avg pipeline time: {np.mean([r['time_ms'] for r in results]):.0f}ms")
    print(f"{'='*70}\n")
    
    return results


if __name__ == "__main__":
    main()
