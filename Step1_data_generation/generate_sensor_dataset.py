"""
Step 1B: Generate Fused Sensor Dataset (IMU + FSR + Hall Effect)
Combines real UCI HAR IMU data with biomechanically-synthesized FSR and Hall Effect.

Open-Source datasets used:
  - UCI HAR: IMU (accelerometer + gyroscope) 
  - PhysioNet Gait: Reference gait timing patterns
  - FSR + Hall Effect: Synthesized from biomechanical gait models

Output: data/processed/fused_sensor_dataset.npz  (12-channel sensor data)
  Channels: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, fsr1, fsr2, fsr3, fsr4, hall1, hall2]

RUN: python Step1_data_generation/generate_sensor_dataset.py
"""
import os, sys
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLING_RATE = 50  # Hz (UCI HAR rate)
WINDOW_SIZE = 128   # samples per window

# Gait phase labels for classification
GAIT_PHASES = {0: "heel_strike", 1: "loading", 2: "midstance",
               3: "terminal_stance", 4: "pre_swing", 5: "swing"}

def generate_gait_cycle_timing(n_windows, window_size=128, fs=50):
    """Generate normalized gait cycle phase for each timestep."""
    phases = np.zeros((n_windows, window_size))
    for i in range(n_windows):
        freq = np.random.uniform(0.8, 1.3)  # ~0.8-1.3 Hz gait frequency
        offset = np.random.uniform(0, 2 * np.pi)
        t = np.arange(window_size) / fs
        phases[i] = (freq * t + offset) % 1.0  # normalized 0-1 gait cycle
    return phases

def synthesize_fsr_data(gait_phase, n_windows, window_size=128):
    """
    Synthesize 4-channel FSR (Force Sensitive Resistor) data.
    FSR1: Heel sensor, FSR2: Midfoot, FSR3: Metatarsal, FSR4: Toe
    Based on typical plantar pressure distribution during gait.
    """
    fsr = np.zeros((n_windows, window_size, 4))
    for i in range(n_windows):
        ph = gait_phase[i]
        noise = np.random.normal(0, 0.02, (window_size, 4))
        # Heel FSR: peaks at heel strike (phase ~0-0.15)
        fsr[i, :, 0] = np.exp(-((ph - 0.05)**2) / (2 * 0.04**2)) * np.random.uniform(0.8, 1.2)
        # Midfoot FSR: peaks at loading response (phase ~0.1-0.3)
        fsr[i, :, 1] = np.exp(-((ph - 0.2)**2) / (2 * 0.06**2)) * np.random.uniform(0.6, 1.0)
        # Metatarsal FSR: peaks at terminal stance (phase ~0.3-0.5)
        fsr[i, :, 2] = np.exp(-((ph - 0.4)**2) / (2 * 0.08**2)) * np.random.uniform(0.7, 1.1)
        # Toe FSR: peaks at pre-swing (phase ~0.5-0.6)
        fsr[i, :, 3] = np.exp(-((ph - 0.55)**2) / (2 * 0.05**2)) * np.random.uniform(0.7, 1.0)
        # Zero during swing phase (phase > 0.62)
        swing_mask = ph > 0.62
        fsr[i, swing_mask, :] = 0.0
        fsr[i] += noise
        fsr[i] = np.clip(fsr[i], 0, None)
    print(f"  FSR data synthesized: {fsr.shape}")
    return fsr

def synthesize_hall_effect_data(gait_phase, n_windows, window_size=128):
    """
    Synthesize 2-channel Hall Effect sensor data.
    Hall1: Knee joint angle sensor (motor position)
    Hall2: Ankle joint angle sensor (damper position)
    Based on typical prosthetic knee/ankle kinematics.
    """
    hall = np.zeros((n_windows, window_size, 2))
    for i in range(n_windows):
        ph = gait_phase[i]
        noise = np.random.normal(0, 0.01, (window_size, 2))
        # Knee angle: ~5° in stance, peaks ~60° in swing (phase 0.62-0.85)
        knee_stance = 5 + 10 * np.sin(2 * np.pi * ph)
        knee_swing = 60 * np.exp(-((ph - 0.75)**2) / (2 * 0.08**2))
        hall[i, :, 0] = np.where(ph < 0.62, knee_stance, knee_swing)
        hall[i, :, 0] = hall[i, :, 0] / 90.0  # normalize to [0, 1]
        # Ankle angle: dorsiflexion/plantarflexion pattern
        hall[i, :, 1] = 0.5 + 0.3 * np.sin(2 * np.pi * ph - np.pi / 4)
        hall[i] += noise
        hall[i] = np.clip(hall[i], 0, 1)
    print(f"  Hall Effect data synthesized: {hall.shape}")
    return hall

def generate_gait_phase_labels(gait_phase):
    """Convert continuous gait phase to discrete 6-class labels."""
    labels = np.zeros(gait_phase.shape, dtype=int)
    labels[(gait_phase >= 0.0) & (gait_phase < 0.1)] = 0  # heel_strike
    labels[(gait_phase >= 0.1) & (gait_phase < 0.2)] = 1  # loading
    labels[(gait_phase >= 0.2) & (gait_phase < 0.4)] = 2  # midstance
    labels[(gait_phase >= 0.4) & (gait_phase < 0.55)] = 3  # terminal_stance
    labels[(gait_phase >= 0.55) & (gait_phase < 0.62)] = 4  # pre_swing
    labels[(gait_phase >= 0.62) & (gait_phase <= 1.0)] = 5  # swing
    # Per-window majority label
    from scipy.stats import mode
    window_labels = mode(labels, axis=1, keepdims=False).mode
    return window_labels

def main():
    print("="*60)
    print("  ECHO-GAIT Step 1B: Generate Fused Sensor Dataset")
    print("="*60)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Try loading real IMU data
    imu_path = PROCESSED_DIR / "imu_data.npy"
    if imu_path.exists():
        imu_data = np.load(imu_path)
        print(f"  Loaded real IMU: {imu_data.shape}")
        n_windows = imu_data.shape[0]
        window_size = imu_data.shape[1]
    else:
        print("  [!] No real IMU data found. Generating synthetic IMU...")
        n_windows = 3000
        window_size = WINDOW_SIZE
        imu_data = np.random.randn(n_windows, window_size, 6) * 0.3
        # Add gait-like patterns
        for i in range(n_windows):
            f = np.random.uniform(0.8, 1.3)
            t = np.arange(window_size) / SAMPLING_RATE
            imu_data[i, :, 0] += 0.5 * np.sin(2*np.pi*f*t)  # acc_x
            imu_data[i, :, 1] += 0.3 * np.cos(2*np.pi*f*t)  # acc_y
            imu_data[i, :, 2] += 9.81 + 0.2*np.sin(4*np.pi*f*t)  # acc_z (gravity)
            imu_data[i, :, 3] += 0.4 * np.sin(2*np.pi*f*t + 0.5)  # gyro_x
            imu_data[i, :, 4] += 0.2 * np.cos(2*np.pi*f*t + 0.3)  # gyro_y
            imu_data[i, :, 5] += 0.15 * np.sin(4*np.pi*f*t)  # gyro_z
        print(f"  Synthetic IMU: {imu_data.shape}")

    # Generate gait cycle phases
    gait_phase = generate_gait_cycle_timing(n_windows, window_size)

    # Synthesize FSR and Hall Effect
    fsr_data = synthesize_fsr_data(gait_phase, n_windows, window_size)
    hall_data = synthesize_hall_effect_data(gait_phase, n_windows, window_size)

    # Fuse all 12 channels: [6 IMU + 4 FSR + 2 Hall]
    fused = np.concatenate([imu_data, fsr_data, hall_data], axis=-1)
    print(f"\n  FUSED sensor data: {fused.shape}")
    print(f"  Channels: acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, "
          f"fsr_heel, fsr_mid, fsr_meta, fsr_toe, hall_knee, hall_ankle")

    # Generate gait phase labels (6 classes)
    phase_labels = generate_gait_phase_labels(gait_phase)
    print(f"  Phase labels: {phase_labels.shape}, classes: {np.unique(phase_labels)}")

    # Train/val/test split (70/15/15)
    n = n_windows
    idx = np.random.permutation(n)
    tr = int(0.7 * n); va = int(0.85 * n)
    train_idx, val_idx, test_idx = idx[:tr], idx[tr:va], idx[va:]

    np.savez_compressed(
        PROCESSED_DIR / "fused_sensor_dataset.npz",
        X_train=fused[train_idx], y_train=phase_labels[train_idx],
        X_val=fused[val_idx], y_val=phase_labels[val_idx],
        X_test=fused[test_idx], y_test=phase_labels[test_idx],
        channel_names=["acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z",
                       "fsr_heel","fsr_mid","fsr_meta","fsr_toe","hall_knee","hall_ankle"],
        gait_phases=list(GAIT_PHASES.values()),
    )
    print(f"\n  [OK] Saved: {PROCESSED_DIR / 'fused_sensor_dataset.npz'}")
    print(f"    Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    print("\nNEXT: python Step1_data_generation/visualize_sensors.py")

if __name__ == "__main__":
    main()
