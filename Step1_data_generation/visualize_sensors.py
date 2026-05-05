"""
Step 1C: Visualize Raw Sensor Data
Generates publication-quality plots of all 12 sensor channels.

RUN: python Step1_data_generation/visualize_sensors.py
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "figures"

CHANNEL_NAMES = ["acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z",
                 "fsr_heel","fsr_mid","fsr_meta","fsr_toe","hall_knee","hall_ankle"]
PHASE_NAMES = ["heel_strike","loading","midstance","terminal_stance","pre_swing","swing"]
COLORS = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c"]

def main():
    print("="*60)
    print("  ECHO-GAIT Step 1C: Visualize Sensor Data")
    print("="*60)
    import os; os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    data = np.load(PROCESSED_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
    X_train = data["X_train"]
    y_train = data["y_train"]
    print(f"  Loaded: X={X_train.shape}, y={y_train.shape}")

    # Plot 1: Sample window with all 12 channels
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), facecolor="#0a0a0a")
    fig.suptitle("Echo-Gait: 12-Channel Sensor Fusion — Sample Window",
                 fontsize=16, color="#4ae0a0", fontweight="bold")
    sample_idx = 0
    for ch in range(12):
        ax = axes[ch // 3, ch % 3]
        ax.set_facecolor("#111111")
        ax.plot(X_train[sample_idx, :, ch], color=COLORS[ch % 6], linewidth=1.2)
        ax.set_title(CHANNEL_NAMES[ch], color="#e0e0e0", fontsize=11)
        ax.tick_params(colors="#888888")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")
        ax.grid(True, alpha=0.2, color="#444444")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUTPUT_DIR / "sensor_channels_overview.png", dpi=200, bbox_inches="tight")
    print(f"  Saved: sensor_channels_overview.png")

    # Plot 2: Class distribution
    fig2, ax2 = plt.subplots(figsize=(10, 5), facecolor="#0a0a0a")
    ax2.set_facecolor("#111111")
    unique, counts = np.unique(y_train, return_counts=True)
    bars = ax2.bar([PHASE_NAMES[u] for u in unique], counts, color=COLORS[:len(unique)])
    ax2.set_title("Gait Phase Distribution (Training Set)", color="#4ae0a0", fontsize=14)
    ax2.set_ylabel("Count", color="#e0e0e0")
    ax2.tick_params(colors="#888888", rotation=30)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333333")
    fig2.savefig(OUTPUT_DIR / "gait_phase_distribution.png", dpi=200, bbox_inches="tight")
    print(f"  Saved: gait_phase_distribution.png")

    # Plot 3: Sensor correlation heatmap
    fig3, ax3 = plt.subplots(figsize=(10, 8), facecolor="#0a0a0a")
    ax3.set_facecolor("#111111")
    mean_signals = X_train.mean(axis=1)  # average over time
    corr = np.corrcoef(mean_signals.T)
    im = ax3.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax3.set_xticks(range(12)); ax3.set_yticks(range(12))
    ax3.set_xticklabels(CHANNEL_NAMES, rotation=45, ha="right", color="#e0e0e0", fontsize=9)
    ax3.set_yticklabels(CHANNEL_NAMES, color="#e0e0e0", fontsize=9)
    ax3.set_title("Inter-Sensor Correlation Matrix", color="#4ae0a0", fontsize=14)
    plt.colorbar(im, ax=ax3, label="Pearson r")
    fig3.savefig(OUTPUT_DIR / "sensor_correlation.png", dpi=200, bbox_inches="tight")
    print(f"  Saved: sensor_correlation.png")

    plt.close("all")
    print(f"\n  All figures saved to: {OUTPUT_DIR}")
    print("NEXT: python Step2_clme_model/train.py")

if __name__ == "__main__":
    main()
