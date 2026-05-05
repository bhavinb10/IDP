"""
Step 2B: Evaluate CLME Model — confusion matrix, per-class metrics, training curves.

RUN: python Step2_clme_model/evaluate.py
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = DATA_DIR / "results"
OUTPUT_DIR = DATA_DIR / "figures"
PHASE_NAMES = ["heel_strike","loading","midstance","terminal_stance","pre_swing","swing"]

def main():
    print("="*60)
    print("  ECHO-GAIT Step 2B: Evaluate CLME Model")
    print("="*60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    y_pred_prob = np.load(RESULTS_DIR / "test_predictions.npy")
    y_test = np.load(RESULTS_DIR / "test_labels.npy")
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Classification report
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=PHASE_NAMES))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7), facecolor="#0a0a0a")
    ax.set_facecolor("#111111")
    im = ax.imshow(cm, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(PHASE_NAMES)))
    ax.set_yticks(range(len(PHASE_NAMES)))
    ax.set_xticklabels(PHASE_NAMES, rotation=45, ha="right", color="#e0e0e0", fontsize=9)
    ax.set_yticklabels(PHASE_NAMES, color="#e0e0e0", fontsize=9)
    ax.set_xlabel("Predicted", color="#e0e0e0", fontsize=12)
    ax.set_ylabel("True", color="#e0e0e0", fontsize=12)
    ax.set_title("CLME Confusion Matrix", color="#4ae0a0", fontsize=14, fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=10)
    plt.colorbar(im, ax=ax)
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    print(f"  Saved: confusion_matrix.png")

    # Training curves
    hist = np.load(RESULTS_DIR / "training_history.npz")
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0a0a0a")
    for ax in [ax1, ax2]:
        ax.set_facecolor("#111111")
        ax.tick_params(colors="#888888")
        for s in ax.spines.values(): s.set_edgecolor("#333333")
        ax.grid(True, alpha=0.2, color="#444444")
    ax1.plot(hist["loss"], color="#e74c3c", linewidth=2, label="Train Loss")
    ax1.plot(hist["val_loss"], color="#3498db", linewidth=2, label="Val Loss")
    ax1.set_title("Loss Curves", color="#4ae0a0", fontsize=13)
    ax1.set_xlabel("Epoch", color="#e0e0e0"); ax1.legend()
    ax2.plot(hist["accuracy"], color="#e74c3c", linewidth=2, label="Train Acc")
    ax2.plot(hist["val_accuracy"], color="#3498db", linewidth=2, label="Val Acc")
    ax2.set_title("Accuracy Curves", color="#4ae0a0", fontsize=13)
    ax2.set_xlabel("Epoch", color="#e0e0e0"); ax2.legend()
    fig2.savefig(OUTPUT_DIR / "training_curves.png", dpi=200, bbox_inches="tight")
    print(f"  Saved: training_curves.png")

    plt.close("all")
    print("NEXT: python Step3_edge_inference/convert_tflite.py")

if __name__ == "__main__":
    main()
