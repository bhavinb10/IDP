# Echo-Gait: Smart Prosthetic Sensor Fusion Platform

Intelligent prosthetic limb system with CNN-LSTM motion estimation, edge inference, gait symmetry evaluation, and digital twin dashboard.

## Open-Source Datasets Used

| Dataset | Source | Sensor Type | URL |
|---------|--------|-------------|-----|
| UCI HAR | UCI ML Repository | 6-axis IMU (Acc+Gyro) | https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones |
| FSR Synthesis | Biomechanical gait model | 4-ch plantar pressure | Generated from Winter's gait cycle data |
| Hall Effect Synthesis | Prosthetic kinematics model | 2-ch joint angle | Generated from CGA knee/ankle norms |

## Quick Start

```bash
cd IDP
pip install -r requirements.txt
python run_pipeline.py          # Runs Steps 1-4 automatically
```

## Step-by-Step Execution Order

### Step 1A: Download IMU Dataset
```bash
python Step1_data_generation/download_uci_har.py
```

### Step 1B: Generate Fused 12-Channel Dataset
```bash
python Step1_data_generation/generate_sensor_dataset.py
```

### Step 1C: Visualize Sensor Data
```bash
python Step1_data_generation/visualize_sensors.py
```

### Step 2A: Train CNN-LSTM CLME Model
```bash
python Step2_clme_model/train.py
```

### Step 2B: Evaluate Model
```bash
python Step2_clme_model/evaluate.py
```

### Step 3A: Convert to TFLite (ESP32)
```bash
python Step3_edge_inference/convert_tflite.py
```

### Step 3B: Simulate Edge Inference
```bash
python Step3_edge_inference/simulate_edge.py
```

### Step 4: Gait Symmetry Evaluation
```bash
python Step4_gait_symmetry/symmetry_evaluator.py
```

### Step 5: Cloud API (Terminal 1)
```bash
python Step5_cloud_api/app.py
```

### Step 6: Digital Twin Dashboard (Terminal 2)
```bash
streamlit run Step6_digital_twin/dashboard.py
```

## Project Structure

```
IDP/
├── run_pipeline.py                          # Master runner
├── requirements.txt
├── Step1_data_generation/
│   ├── download_uci_har.py                 # Downloads UCI HAR dataset
│   ├── generate_sensor_dataset.py          # Fuses IMU+FSR+Hall → 12 channels
│   └── visualize_sensors.py                # Plots all sensor channels
├── Step2_clme_model/
│   ├── train.py                            # CNN-LSTM training
│   └── evaluate.py                         # Confusion matrix + metrics
├── Step3_edge_inference/
│   ├── convert_tflite.py                   # Keras → TFLite + INT8 quant
│   └── simulate_edge.py                    # Latency benchmark (<20ms)
├── Step4_gait_symmetry/
│   └── symmetry_evaluator.py               # SI computation + feedback loop
├── Step5_cloud_api/
│   └── app.py                              # Flask REST API
├── Step6_digital_twin/
│   └── dashboard.py                        # Streamlit dashboard
├── data/
│   ├── raw/uci_har/                        # Downloaded dataset
│   ├── processed/                          # Fused .npz files
│   ├── results/                            # Model outputs
│   └── figures/                            # Generated plots
└── models/                                 # Saved Keras + TFLite models
```

## CLME Model Architecture

```
Input (128, 12) → Conv1D(64,k5) → BN → ReLU → MaxPool
               → Conv1D(128,k3) → BN → ReLU → MaxPool
               → Conv1D(128,k3) → BN → ReLU → MaxPool
               → Bi-LSTM(64) → Dropout(0.3)
               → Dense(64) → ReLU → Dropout(0.2)
               → Dense(6, softmax) → Gait Phase
```

## 12-Channel Sensor Fusion

| Ch | Sensor | Signal |
|----|--------|--------|
| 0-2 | IMU Accelerometer | acc_x, acc_y, acc_z |
| 3-5 | IMU Gyroscope | gyro_x, gyro_y, gyro_z |
| 6-9 | FSR Pressure | heel, midfoot, metatarsal, toe |
| 10-11 | Hall Effect | knee_angle, ankle_angle |
