"""
Step 1A: Download UCI HAR (Human Activity Recognition) Dataset
Open-Source: https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones
Provides 6-axis IMU data (accelerometer + gyroscope) from 30 subjects.

RUN: python Step1_data_generation/download_uci_har.py
"""
import os, sys, zipfile, urllib.request
import numpy as np
from pathlib import Path

UCI_HAR_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw" / "uci_har"
PROCESSED_DIR = DATA_DIR / "processed"
GAIT_ACTIVITIES = {1, 2, 3}  # walking, upstairs, downstairs

def download_dataset():
    os.makedirs(RAW_DIR, exist_ok=True)
    zip_path = RAW_DIR / "UCI_HAR_Dataset.zip"
    if (RAW_DIR / "UCI HAR Dataset").exists():
        print("[OK] UCI HAR already downloaded."); return True
    print(f"[DL] Downloading UCI HAR Dataset...")
    try:
        urllib.request.urlretrieve(UCI_HAR_URL, zip_path)
        print("[OK] Download complete.")
    except Exception as e:
        print(f"[ERR] Download failed: {e}"); return False
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
    os.remove(zip_path)
    return True

def load_inertial_signals(dataset_path, split="train"):
    split_dir = dataset_path / split
    inertial_dir = split_dir / "Inertial Signals"
    sig_names = ["body_acc_x","body_acc_y","body_acc_z",
                 "body_gyro_x","body_gyro_y","body_gyro_z",
                 "total_acc_x","total_acc_y","total_acc_z"]
    signals = {}
    for s in sig_names:
        fp = inertial_dir / f"{s}_{split}.txt"
        if fp.exists():
            signals[s] = np.loadtxt(fp)
            print(f"  Loaded {s}: {signals[s].shape}")
    labels = np.loadtxt(split_dir / f"y_{split}.txt", dtype=int)
    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=int)
    return signals, labels, subjects

def extract_imu_for_gait(signals, labels, subjects):
    mask = np.isin(labels, list(GAIT_ACTIVITIES))
    imu = np.stack([signals["body_acc_x"][mask], signals["body_acc_y"][mask],
                    signals["body_acc_z"][mask], signals["body_gyro_x"][mask],
                    signals["body_gyro_y"][mask], signals["body_gyro_z"][mask]], axis=-1)
    print(f"  IMU gait data: {imu.shape}")
    return imu, labels[mask], subjects[mask]

def main():
    print("="*60)
    print("  ECHO-GAIT Step 1A: Download UCI HAR IMU Dataset")
    print("="*60)
    ok = download_dataset()
    if ok:
        dpath = RAW_DIR / "UCI HAR Dataset"
        tr_s, tr_l, tr_sub = load_inertial_signals(dpath, "train")
        te_s, te_l, te_sub = load_inertial_signals(dpath, "test")
        all_s = {k: np.concatenate([tr_s[k], te_s[k]]) for k in tr_s}
        all_l = np.concatenate([tr_l, te_l])
        all_sub = np.concatenate([tr_sub, te_sub])
        imu, gl, gs = extract_imu_for_gait(all_s, all_l, all_sub)
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        np.save(PROCESSED_DIR / "imu_data.npy", imu)
        np.save(PROCESSED_DIR / "imu_labels.npy", gl)
        np.save(PROCESSED_DIR / "imu_subjects.npy", gs)
        print(f"  Saved to {PROCESSED_DIR}")
    print("NEXT: python Step1_data_generation/generate_sensor_dataset.py")

if __name__ == "__main__":
    main()
