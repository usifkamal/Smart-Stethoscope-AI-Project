"""Quick test to verify the TFLite model doesn't have class collapse."""
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

interp = tf.lite.Interpreter(model_path='models/respiratory_model.tflite')
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
labels = ['Normal', 'Crackle', 'Wheeze', 'Both']

print(f"Input shape: {inp['shape']}, dtype: {inp['dtype']}")
print(f"Output shape: {out['shape']}, dtype: {out['dtype']}")
print()

pred_classes = []
for i in range(20):
    np.random.seed(i)
    x = np.random.randn(*inp['shape']).astype(np.float32)
    interp.set_tensor(inp['index'], x)
    interp.invoke()
    y = interp.get_tensor(out['index'])[0]
    cls = np.argmax(y)
    pred_classes.append(cls)
    probs = [round(float(v), 3) for v in y]
    print(f"  Random #{i:2d}: {labels[cls]:8s} ({y[cls]:.3f}) probs={probs}")

unique = set(pred_classes)
print(f"\nPredicted {len(unique)} unique classes: {[labels[c] for c in sorted(unique)]}")
print("Class collapse: " + ("YES - PROBLEM!" if len(unique) <= 1 else "NO - Model is good!"))
