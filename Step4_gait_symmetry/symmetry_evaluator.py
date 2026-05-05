"""
Step 4A: Gait Symmetry Evaluator
Compares healthy-limb vs prosthetic-limb gait metrics.
Implements the feedback loop: if asymmetric, retune damping parameters.

RUN: python Step4_gait_symmetry/symmetry_evaluator.py
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"
OUTPUT_DIR = DATA_DIR / "figures"

SYMMETRY_THRESHOLD = 0.90  # 90% symmetry required

def compute_gait_metrics(sensor_window):
    """Extract gait metrics from a 12-channel sensor window."""
    acc = sensor_window[:, 0:3]
    gyro = sensor_window[:, 3:6]
    fsr = sensor_window[:, 6:10]
    hall = sensor_window[:, 10:12]
    metrics = {
        "stride_power": np.sqrt(np.mean(acc**2)),
        "angular_range": np.ptp(gyro, axis=0).mean(),
        "peak_pressure": np.max(fsr),
        "pressure_symmetry": np.std(fsr.max(axis=0)) / (np.mean(fsr.max(axis=0)) + 1e-8),
        "knee_rom": np.ptp(hall[:, 0]) * 90,  # degrees
        "ankle_rom": np.ptp(hall[:, 1]) * 30,
        "stance_ratio": np.mean(fsr.sum(axis=1) > 0.1),
        "cadence_proxy": np.sum(np.diff(np.sign(acc[:, 0])) != 0) / 2,
    }
    return metrics

def simulate_healthy_vs_prosthetic(X_data):
    """Simulate healthy-side and prosthetic-side metrics."""
    n = len(X_data)
    healthy_metrics = []
    prosthetic_metrics = []
    for i in range(min(n, 500)):
        base = compute_gait_metrics(X_data[i])
        healthy_metrics.append(base)
        # Prosthetic side: add realistic asymmetry
        prosth = X_data[i].copy()
        prosth[:, 6:10] *= np.random.uniform(0.7, 1.1)  # FSR variance
        prosth[:, 10:12] += np.random.normal(0, 0.05, prosth[:, 10:12].shape)
        prosthetic_metrics.append(compute_gait_metrics(prosth))
    return healthy_metrics, prosthetic_metrics

def compute_symmetry_index(healthy, prosthetic):
    """Compute symmetry index (SI) for each metric. SI=1 means perfect symmetry."""
    keys = healthy[0].keys()
    si = {}
    for k in keys:
        h_vals = np.array([m[k] for m in healthy])
        p_vals = np.array([m[k] for m in prosthetic])
        denom = (np.abs(h_vals) + np.abs(p_vals)) / 2 + 1e-8
        si[k] = 1.0 - np.mean(np.abs(h_vals - p_vals) / denom)
    return si

def active_damping_feedback(symmetry_index, current_stiffness=0.5, current_damping=0.5):
    """MR damper / NEMA motor stiffness adjustment based on symmetry gap."""
    overall_si = np.mean(list(symmetry_index.values()))
    gap = SYMMETRY_THRESHOLD - overall_si
    if gap > 0:
        # Need more adjustment: increase stiffness and damping
        delta_stiff = np.clip(gap * 2.0, -0.1, 0.1)
        delta_damp = np.clip(gap * 1.5, -0.1, 0.1)
        new_stiff = np.clip(current_stiffness + delta_stiff, 0.0, 1.0)
        new_damp = np.clip(current_damping + delta_damp, 0.0, 1.0)
        return new_stiff, new_damp, False  # not symmetric
    return current_stiffness, current_damping, True  # symmetric

def main():
    print("="*60)
    print("  ECHO-GAIT Step 4: Gait Symmetry Evaluation & Feedback")
    print("="*60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    data = np.load(PROCESSED_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
    X_test = data["X_test"]
    print(f"  Test samples: {X_test.shape[0]}")

    healthy, prosthetic = simulate_healthy_vs_prosthetic(X_test)
    si = compute_symmetry_index(healthy, prosthetic)

    print("\n  === Symmetry Index (SI) per Metric ===")
    for k, v in si.items():
        status = "PASS" if v >= SYMMETRY_THRESHOLD else "FAIL"
        print(f"    {k:20s}: {v:.4f}  [{status}]")

    overall = np.mean(list(si.values()))
    print(f"\n    Overall SI: {overall:.4f}  (threshold: {SYMMETRY_THRESHOLD})")

    # Feedback loop simulation
    print("\n  === Active Damping Feedback Loop ===")
    stiff, damp = 0.5, 0.5
    for iteration in range(10):
        stiff, damp, symmetric = active_damping_feedback(si, stiff, damp)
        print(f"    Iter {iteration+1}: stiffness={stiff:.3f}, damping={damp:.3f}, "
              f"symmetric={symmetric}")
        if symmetric:
            print("    >> Symmetry achieved! Actuation locked.")
            break
        # Simulate improvement
        si = {k: min(v + 0.01, 1.0) for k, v in si.items()}

    # Plot symmetry radar chart
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True}, facecolor="#0a0a0a")
    ax.set_facecolor("#111111")
    labels = list(si.keys())
    values = list(si.values())
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]; angles += angles[:1]
    ax.plot(angles, values, "o-", color="#4ae0a0", linewidth=2)
    ax.fill(angles, values, alpha=0.2, color="#4ae0a0")
    ax.plot(angles, [SYMMETRY_THRESHOLD]*len(angles), "--", color="#e74c3c", alpha=0.6)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color="#e0e0e0", fontsize=8)
    ax.set_title("Gait Symmetry Index", color="#4ae0a0", fontsize=14, pad=20)
    fig.savefig(OUTPUT_DIR / "symmetry_radar.png", dpi=200, bbox_inches="tight")
    print(f"\n  Saved: symmetry_radar.png")

    np.savez(RESULTS_DIR / "symmetry_results.npz", **si, overall=overall)
    print("NEXT: python Step5_cloud_api/app.py")

if __name__ == "__main__":
    main()
