"""
Step 2: CNN-LSTM CLME (Continuous Limb Motion Estimation) Model
Architecture: 1D-CNN feature extractor → Bi-LSTM temporal encoder → Dense classifier
Input: (batch, 128, 12) — 12-channel sensor fusion windows
Output: 6-class gait phase prediction

RUN: python Step2_clme_model/train.py
"""
import os, sys
import numpy as np
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_DIR = DATA_DIR / "results"

NUM_CHANNELS = 12
WINDOW_SIZE = 128
NUM_CLASSES = 6
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3


def build_clme_model(window_size=128, n_channels=12, n_classes=6):
    """
    CNN-LSTM CLME model for gait phase classification.
    
    Architecture:
      Conv1D(64, k=5) → BN → ReLU → MaxPool
      Conv1D(128, k=3) → BN → ReLU → MaxPool
      Conv1D(128, k=3) → BN → ReLU → MaxPool
      Bi-LSTM(64) → Dropout(0.3)
      Dense(64) → ReLU → Dropout(0.2)
      Dense(n_classes) → Softmax
    """
    inp = layers.Input(shape=(window_size, n_channels), name="sensor_input")

    # CNN feature extraction
    x = layers.Conv1D(64, 5, padding="same", name="conv1")(inp)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling1D(2, name="pool1")(x)

    x = layers.Conv1D(128, 3, padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling1D(2, name="pool2")(x)

    x = layers.Conv1D(128, 3, padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling1D(2, name="pool3")(x)

    # LSTM temporal encoding
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False), name="bilstm")(x)
    x = layers.Dropout(0.3, name="drop1")(x)

    # Dense classifier
    x = layers.Dense(64, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.2, name="drop2")(x)
    out = layers.Dense(n_classes, activation="softmax", name="output")(x)

    model = Model(inputs=inp, outputs=out, name="CLME_CNN_LSTM")
    return model


def load_data():
    """Load the fused sensor dataset."""
    data = np.load(PROCESSED_DIR / "fused_sensor_dataset.npz", allow_pickle=True)
    return (data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            data["X_test"], data["y_test"])


def normalize_data(X_train, X_val, X_test):
    """Per-channel z-score normalization using training statistics."""
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std, mean, std


def main():
    print("=" * 60)
    print("  ECHO-GAIT Step 2: Train CNN-LSTM CLME Model")
    print("=" * 60)
    
    # Workaround for numpy/scipy dtype recursion issue
    import warnings
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Normalize
    X_train, X_val, X_test, mean, std = normalize_data(X_train, X_val, X_test)
    np.savez(MODEL_DIR / "normalization_stats.npz", mean=mean, std=std)

    # Build model
    model = build_clme_model(WINDOW_SIZE, NUM_CHANNELS, NUM_CLASSES)
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Callbacks
    cb = [
        callbacks.EarlyStopping(patience=8, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(
            str(MODEL_DIR / "clme_best.keras"),
            save_best_only=True, monitor="val_accuracy", verbose=1
        ),
    ]

    # Train
    print("\n  Training CNN-LSTM CLME model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=cb, verbose=1,
    )

    # Evaluate on test set
    print("\n  Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test Loss:     {test_loss:.4f}")

    # Save final model
    model.save(MODEL_DIR / "clme_final.keras")
    print(f"  Model saved to: {MODEL_DIR / 'clme_final.keras'}")

    # Save training history
    np.savez(RESULTS_DIR / "training_history.npz",
             loss=history.history["loss"],
             val_loss=history.history["val_loss"],
             accuracy=history.history["accuracy"],
             val_accuracy=history.history["val_accuracy"])

    # Generate predictions for downstream use
    y_pred = model.predict(X_test, verbose=0)
    np.save(RESULTS_DIR / "test_predictions.npy", y_pred)
    np.save(RESULTS_DIR / "test_labels.npy", y_test)

    print(f"\n  Results saved to: {RESULTS_DIR}")
    print("NEXT: python Step2_clme_model/evaluate.py")


if __name__ == "__main__":
    main()
