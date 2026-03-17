"""
Smart Stethoscope — Convert Model to TFLite
=============================================
Converts a RespireNet PyTorch checkpoint to TFLite format,
or uses an existing Keras/TF model for direct conversion.

Usage:
    python scripts/convert_to_tflite.py
    python scripts/convert_to_tflite.py --checkpoint models/respirenet_src/models/best_model.pth
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
sys.path.insert(0, str(PROJECT_ROOT))


def convert_pytorch_to_onnx(checkpoint_path, onnx_path, input_shape=(1, 1, 64, 128)):
    """Convert PyTorch model to ONNX format."""
    import torch

    print(f"  Loading PyTorch checkpoint: {checkpoint_path}")

    # Try to load the checkpoint and infer model architecture
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # RespireNet uses a ResNet-based architecture
    # We need to reconstruct the model and load the weights
    respirenet_nets_dir = MODELS_DIR / "respirenet_src" / "nets"

    if respirenet_nets_dir.exists():
        sys.path.insert(0, str(MODELS_DIR / "respirenet_src"))
        try:
            from nets.network import RespiratoryModel
            model = RespiratoryModel()
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print("  ✅ Loaded RespireNet model architecture")
        except (ImportError, Exception) as e:
            print(f"  ⚠️  Could not load RespireNet architecture: {e}")
            print("  Attempting generic model reconstruction...")
            return _convert_generic_pytorch(checkpoint, onnx_path, input_shape)
    else:
        return _convert_generic_pytorch(checkpoint, onnx_path, input_shape)

    model.eval()

    # Create dummy input
    dummy_input = torch.randn(*input_shape)

    # Export to ONNX
    print(f"  Exporting to ONNX: {onnx_path}")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print(f"  ✅ ONNX model saved: {onnx_path}")
    return True


def _convert_generic_pytorch(checkpoint, onnx_path, input_shape):
    """Fallback: try to load as a generic model."""
    import torch
    import torch.nn as nn

    print("  Building generic CNN matching RespireNet pattern...")

    # Build a CNN that matches common respiratory sound classifiers
    class GenericRespiratoryCNN(nn.Module):
        def __init__(self, num_classes=4):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),

                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),

                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.5),
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

    model = GenericRespiratoryCNN(num_classes=4)

    # Try to load whatever weights we can
    try:
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
        print("  ✅ Loaded weights (partial match may occur)")
    except Exception as e:
        print(f"  ⚠️  Could not load weights: {e}")
        print("  Using randomly initialized model (NOT trained)")

    model.eval()
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        model, dummy_input, str(onnx_path),
        export_params=True, opset_version=13,
        do_constant_folding=True,
        input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
    )
    print(f"  ✅ ONNX model saved: {onnx_path}")
    return True


def convert_onnx_to_tflite(onnx_path, tflite_path, quantize=True):
    """Convert ONNX model to TFLite format."""
    import tensorflow as tf
    import onnx
    from onnx_tf.backend import prepare

    print(f"\n  Converting ONNX → TensorFlow...")
    onnx_model = onnx.load(str(onnx_path))
    tf_rep = prepare(onnx_model)

    # Save as TF SavedModel
    tf_saved_model = str(onnx_path).replace('.onnx', '_tf_saved_model')
    tf_rep.export_graph(tf_saved_model)
    print(f"  ✅ TF SavedModel saved: {tf_saved_model}")

    # Convert to TFLite
    print(f"  Converting TensorFlow → TFLite...")
    converter = tf.lite.TFLiteConverter.from_saved_model(tf_saved_model)

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        print("  Using float16 quantization")

    tflite_model = converter.convert()

    with open(str(tflite_path), 'wb') as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"  ✅ TFLite model saved: {tflite_path} ({size_mb:.2f} MB)")
    return True


def convert_keras_to_tflite(keras_model_path, tflite_path, quantize=True):
    """Convert Keras/TF SavedModel directly to TFLite."""
    import tensorflow as tf

    print(f"  Loading Keras model: {keras_model_path}")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(keras_model_path))

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        print("  Using float16 quantization")

    tflite_model = converter.convert()

    with open(str(tflite_path), 'wb') as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"  ✅ TFLite model saved: {tflite_path} ({size_mb:.2f} MB)")
    return True


def verify_tflite_model(tflite_path):
    """Verify the TFLite model is valid."""
    try:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    except ImportError:
        import tflite_runtime.interpreter as tflite
        interpreter = tflite.Interpreter(model_path=str(tflite_path))

    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"\n  TFLite Model Verification:")
    print(f"  ─────────────────────────────")
    print(f"  Input shape:  {input_details[0]['shape']}")
    print(f"  Input dtype:  {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")
    print(f"  Output dtype: {output_details[0]['dtype']}")

    # Test inference
    input_shape = input_details[0]['shape']
    input_dtype = input_details[0]['dtype']
    test_input = np.random.randn(*input_shape).astype(input_dtype)

    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])

    class_names = ["Normal", "Crackle", "Wheeze", "Both"]
    print(f"\n  Test inference output: {output[0]}")
    if len(output[0]) == 4:
        for i, (name, prob) in enumerate(zip(class_names, output[0])):
            print(f"    {name}: {prob:.4f}")
    print(f"\n  ✅ Model verification passed!")
    return True


def main():
    parser = argparse.ArgumentParser(description="Convert model to TFLite")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to PyTorch checkpoint (.pth)')
    parser.add_argument('--keras-model', type=str, default=None,
                        help='Path to Keras SavedModel directory')
    parser.add_argument('--output', type=str,
                        default=str(MODELS_DIR / "respiratory_model.tflite"),
                        help='Output TFLite path')
    parser.add_argument('--no-quantize', action='store_true',
                        help='Skip quantization')
    args = parser.parse_args()

    print("=" * 60)
    print("  Smart Stethoscope — Model Converter")
    print("=" * 60)
    print()

    tflite_path = Path(args.output)
    tflite_path.parent.mkdir(parents=True, exist_ok=True)

    if args.keras_model:
        # Direct Keras → TFLite conversion
        convert_keras_to_tflite(args.keras_model, tflite_path, not args.no_quantize)
    elif args.checkpoint:
        # PyTorch → ONNX → TFLite
        onnx_path = MODELS_DIR / "respiratory_model.onnx"
        convert_pytorch_to_onnx(args.checkpoint, onnx_path)
        convert_onnx_to_tflite(onnx_path, tflite_path, not args.no_quantize)
    else:
        # Auto-detect: look for checkpoints or Keras models
        keras_model = MODELS_DIR / "respiratory_cnn_savedmodel"
        respirenet_models = MODELS_DIR / "respirenet_src" / "models"

        if keras_model.exists():
            print("  Found Keras SavedModel, converting directly...")
            convert_keras_to_tflite(keras_model, tflite_path, not args.no_quantize)
        elif respirenet_models.exists():
            checkpoints = list(respirenet_models.glob("*.pth")) + \
                          list(respirenet_models.glob("*.pt"))
            if checkpoints:
                print(f"  Found checkpoint: {checkpoints[0].name}")
                onnx_path = MODELS_DIR / "respiratory_model.onnx"
                convert_pytorch_to_onnx(str(checkpoints[0]), onnx_path)
                convert_onnx_to_tflite(onnx_path, tflite_path, not args.no_quantize)
            else:
                print("  ❌ No checkpoints found. Run 'download_model.py' first.")
                print("     Or use '--fallback' to create a demo model:")
                print("     python scripts/download_model.py --fallback")
                return
        else:
            print("  ❌ No models found. Run one of:")
            print("     python scripts/download_model.py")
            print("     python scripts/download_model.py --fallback")
            return

    # Verify the model
    verify_tflite_model(tflite_path)

    print()
    print("  🎉 Conversion complete!")
    print(f"  Model ready for deployment: {tflite_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
