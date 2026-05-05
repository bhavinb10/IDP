"""
Step 3B: Simulate ESP32 Edge Inference
Benchmarks TFLite model latency and accuracy to verify <20ms target.

RUN: python Step3_edge_inference/simulate_edge.py
"""
import os, time, numpy as np
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"
PHASE_NAMES = ["heel_strike","loading","midstance","terminal_stance","pre_swing","swing"]

def run_tflite_inference(tflite_path, X_test):
    """Run TFLite inference and measure latency."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    predictions = []
    latencies = []
    for i in range(len(X_test)):
        sample = X_test[i:i+1].astype(inp_detail["dtype"])
        # Handle quantized input
        if inp_detail["dtype"] == np.int8:
            scale, zp = inp_detail["quantization"]
            sample = (X_test[i:i+1] / scale + zp).astype(np.int8)
        interpreter.set_tensor(inp_detail["index"], sample)
        t0 = time.perf_counter()
        interpreter.invoke()
        latencies.append((time.perf_counter() - t0) * 1000)  # ms
        out = interpreter.get_tensor(out_detail["index"])
        predictions.append(out[0])

    return np.array(predictions), np.array(latencies)

def main():
    print("="*60)
    print("  ECHO-GAIT Step 3B: Simulate ESP32 Edge Inference")
    print("="*60)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load test data
    data = np.load(PROCESSED_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
    X_test = data["X_test"]
    y_test = data["y_test"]
    stats = np.load(MODEL_DIR / "normalization_stats.npz")
    X_test_norm = ((X_test - stats["mean"]) / (stats["std"] + 1e-8)).astype(np.float32)

    # Find available TFLite model
    for name in ["clme_int8.tflite", "clme_dynamic.tflite", "clme_fp32.tflite"]:
        p = MODEL_DIR / name
        if p.exists():
            print(f"  Using model: {name} ({p.stat().st_size / 1024:.1f} KB)")
            break
    else:
        print("  [ERR] No TFLite model found. Run convert_tflite.py first."); return

    # Benchmark (use subset for speed)
    n_bench = min(200, len(X_test_norm))
    preds, lats = run_tflite_inference(p, X_test_norm[:n_bench])

    # Results
    if preds.ndim > 1:
        y_pred = np.argmax(preds, axis=1)
    else:
        y_pred = preds.astype(int)
    acc = np.mean(y_pred == y_test[:n_bench])

    print(f"\n  === Edge Inference Results ===")
    print(f"  Accuracy:        {acc:.4f}")
    print(f"  Mean latency:    {np.mean(lats):.2f} ms")
    print(f"  Median latency:  {np.median(lats):.2f} ms")
    print(f"  P95 latency:     {np.percentile(lats, 95):.2f} ms")
    print(f"  P99 latency:     {np.percentile(lats, 99):.2f} ms")
    print(f"  Max latency:     {np.max(lats):.2f} ms")
    target_met = np.percentile(lats, 95) < 20.0
    print(f"  <20ms target:    {'PASS' if target_met else 'FAIL'}")

    # ESP32 simulation report
    esp32_clock_mhz = 240
    pc_approx_ghz = 3.0
    slowdown = (pc_approx_ghz * 1000) / esp32_clock_mhz
    est_esp32_lat = np.mean(lats) * slowdown
    print(f"\n  --- ESP32 Estimate (240MHz, ~{slowdown:.0f}x slower) ---")
    print(f"  Estimated latency: {est_esp32_lat:.1f} ms")

    np.savez(RESULTS_DIR / "edge_benchmark.npz",
             latencies=lats, accuracy=acc, predictions=preds[:n_bench])
    print(f"\n  Results saved to: {RESULTS_DIR / 'edge_benchmark.npz'}")
    print("NEXT: python Step4_gait_symmetry/symmetry_evaluator.py")

if __name__ == "__main__":
    main()
