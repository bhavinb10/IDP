"""
Echo-Gait Master Pipeline Runner
Executes all 6 phases sequentially. Can also run individual steps.

USAGE:
  python run_pipeline.py              # Run all steps (1-4, offline)
  python run_pipeline.py --step 1     # Run only Step 1
  python run_pipeline.py --step 2     # Run only Step 2
  python run_pipeline.py --step 3     # Run only Step 3
  python run_pipeline.py --step 4     # Run only Step 4

Steps 5 & 6 are servers — run them manually:
  python Step5_cloud_api/app.py                  # Terminal 1
  streamlit run Step6_digital_twin/dashboard.py  # Terminal 2
"""
import subprocess, sys, argparse, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = {
    "1a": ("Step 1A: Download UCI HAR Dataset",
           [sys.executable, str(ROOT / "Step1_data_generation" / "download_uci_har.py")]),
    "1b": ("Step 1B: Generate Fused Sensor Dataset",
           [sys.executable, str(ROOT / "Step1_data_generation" / "generate_sensor_dataset.py")]),
    "1c": ("Step 1C: Visualize Sensor Data",
           [sys.executable, str(ROOT / "Step1_data_generation" / "visualize_sensors.py")]),
    "2a": ("Step 2A: Train CNN-LSTM CLME Model",
           [sys.executable, str(ROOT / "Step2_clme_model" / "train.py")]),
    "2b": ("Step 2B: Evaluate CLME Model",
           [sys.executable, str(ROOT / "Step2_clme_model" / "evaluate.py")]),
    "3a": ("Step 3A: Convert to TFLite",
           [sys.executable, str(ROOT / "Step3_edge_inference" / "convert_tflite.py")]),
    "3b": ("Step 3B: Simulate Edge Inference",
           [sys.executable, str(ROOT / "Step3_edge_inference" / "simulate_edge.py")]),
    "4":  ("Step 4: Gait Symmetry Evaluation",
           [sys.executable, str(ROOT / "Step4_gait_symmetry" / "symmetry_evaluator.py")]),
}

STEP_GROUPS = {
    1: ["1a", "1b", "1c"],
    2: ["2a", "2b"],
    3: ["3a", "3b"],
    4: ["4"],
}

def run_step(key, name, cmd):
    print("\n" + "="*70)
    print(f"  >>> {name}")
    print("="*70)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"\n  [OK] {name} completed in {elapsed:.1f}s")
    else:
        print(f"\n  [FAIL] {name} failed (exit code {result.returncode})")
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="Echo-Gait Pipeline Runner")
    parser.add_argument("--step", type=int, choices=[1,2,3,4],
                        help="Run only a specific step (1-4)")
    args = parser.parse_args()

    print("╔" + "═"*68 + "╗")
    print("║" + "  ECHO-GAIT: Smart Prosthetic Sensor Fusion Pipeline".center(68) + "║")
    print("║" + "  CNN-LSTM CLME · Edge Inference · Gait Symmetry".center(68) + "║")
    print("╚" + "═"*68 + "╝")

    if args.step:
        keys = STEP_GROUPS[args.step]
    else:
        keys = []
        for s in [1, 2, 3, 4]:
            keys.extend(STEP_GROUPS[s])

    t_total = time.time()
    for key in keys:
        name, cmd = STEPS[key]
        ok = run_step(key, name, cmd)
        if not ok:
            print(f"\n  Pipeline stopped at {name}.")
            sys.exit(1)

    elapsed_total = time.time() - t_total
    print("\n" + "╔" + "═"*68 + "╗")
    print("║" + f"  Pipeline complete! Total time: {elapsed_total:.1f}s".center(68) + "║")
    print("╚" + "═"*68 + "╝")
    print("\n  To run the cloud API + dashboard:")
    print("    Terminal 1: python Step5_cloud_api/app.py")
    print("    Terminal 2: streamlit run Step6_digital_twin/dashboard.py")

if __name__ == "__main__":
    main()
