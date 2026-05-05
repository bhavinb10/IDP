"""
Step 3A: Convert trained CLME model to TensorFlow Lite for ESP32 deployment.
Applies post-training quantization (INT8) to reduce model size for edge devices.

RUN: python Step3_edge_inference/convert_tflite.py
"""
import os, numpy as np
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

def representative_dataset_gen():
    """Yields representative samples for INT8 calibration."""
    data = np.load(DATA_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
    X = data["X_train"][:200].astype(np.float32)
    stats = np.load(MODEL_DIR / "normalization_stats.npz")
    X = (X - stats["mean"]) / (stats["std"] + 1e-8)
    for i in range(len(X)):
        yield [X[i:i+1]]

def main():
    print("="*60)
    print("  ECHO-GAIT Step 3A: Convert to TFLite (ESP32 target)")
    print("="*60)

    # Load Keras model
    model_path = MODEL_DIR / "clme_best.keras"
    if not model_path.exists():
        model_path = MODEL_DIR / "clme_final.keras"
    model = tf.keras.models.load_model(model_path)
    print(f"  Loaded model: {model_path}")
    print(f"  Params: {model.count_params():,}")

    # --- Float32 conversion ---
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32 = converter.convert()
    fp32_path = MODEL_DIR / "clme_fp32.tflite"
    fp32_path.write_bytes(tflite_fp32)
    print(f"\n  [FP32] Size: {len(tflite_fp32) / 1024:.1f} KB → {fp32_path}")

    # --- INT8 quantization (for ESP32) ---
    converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_int8.representative_dataset = representative_dataset_gen
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_int8.inference_input_type = tf.int8
    converter_int8.inference_output_type = tf.int8
    try:
        tflite_int8 = converter_int8.convert()
        int8_path = MODEL_DIR / "clme_int8.tflite"
        int8_path.write_bytes(tflite_int8)
        print(f"  [INT8] Size: {len(tflite_int8) / 1024:.1f} KB → {int8_path}")
        ratio = len(tflite_fp32) / len(tflite_int8)
        print(f"  Compression: {ratio:.1f}x smaller")
    except Exception as e:
        print(f"  [WARN] INT8 conversion failed ({e}), using dynamic range instead")
        converter_dyn = tf.lite.TFLiteConverter.from_keras_model(model)
        converter_dyn.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_dyn = converter_dyn.convert()
        dyn_path = MODEL_DIR / "clme_dynamic.tflite"
        dyn_path.write_bytes(tflite_dyn)
        print(f"  [Dynamic] Size: {len(tflite_dyn) / 1024:.1f} KB → {dyn_path}")

    # Generate C header for ESP32 embedding
    print("\n  Generating C header for ESP32...")
    tflite_data = fp32_path.read_bytes()
    c_header = MODEL_DIR / "clme_model_data.h"
    with open(c_header, "w") as f:
        f.write("// Auto-generated CLME model for ESP32\n")
        f.write(f"// Model size: {len(tflite_data)} bytes\n\n")
        f.write("#ifndef CLME_MODEL_DATA_H\n#define CLME_MODEL_DATA_H\n\n")
        f.write(f"const unsigned int clme_model_len = {len(tflite_data)};\n")
        f.write("alignas(8) const unsigned char clme_model_data[] = {\n  ")
        for i, b in enumerate(tflite_data):
            f.write(f"0x{b:02x},")
            if (i + 1) % 16 == 0:
                f.write("\n  ")
        f.write("\n};\n\n#endif\n")
    print(f"  C header: {c_header}")
    print("NEXT: python Step3_edge_inference/simulate_edge.py")

if __name__ == "__main__":
    main()
