"""
Train Dynamic Emergency ISL Gesture Recognition Model using Temporal Landmarks.

Trains a lightweight BiGRU / Conv1D sequence classifier on 30-frame 2-hand
MediaPipe landmark sequences from the Mendeley Emergency ISL Video Dataset
(DOI: 10.17632/2vfdm42337.1, CC BY 4.0).

Includes temporal velocity deltas (frame[t] - frame[t-1]) so each timestep has
256 features (128 position + 128 velocity).

Saves:
  - models/dynamic_isl_model.keras
  - models/dynamic_scaler.joblib
  - models/dynamic_labels.json
  - updates models/model_metrics.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import (
    DYNAMIC_LABELS_PATH,
    DYNAMIC_MODEL_PATH,
    DYNAMIC_SCALER_PATH,
    DYNAMIC_SKLEARN_FALLBACK_PATH,
    METRICS_PATH,
    MODELS_DIR,
    PROCESSED_DIR,
)
from backend.hand_tracker import flip_landmarks_horizontal


def add_velocity_features(X_seq: np.ndarray) -> np.ndarray:
    """Concatenate temporal frame-to-frame velocity deltas to (N, T, 128) -> (N, T, 256)."""
    vel = np.zeros_like(X_seq, dtype=np.float32)
    vel[:, 1:, :] = X_seq[:, 1:, :] - X_seq[:, :-1, :]
    # Zero out delta on presence flags
    vel[:, :, 126:] = 0.0
    return np.concatenate([X_seq, vel], axis=-1).astype(np.float32)


def augment_sequences(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Augment training video sequences ONLY (flip, temporal shift, coordinate jitter)."""
    rng = np.random.default_rng(seed)
    X_list = [X_train]
    y_list = [y_train]

    # 1. Horizontal mirror
    X_flip = np.asarray(
        [[flip_landmarks_horizontal(frame) for frame in seq] for seq in X_train],
        dtype=np.float32,
    )
    X_list.append(X_flip)
    y_list.append(y_train)

    # 2. Temporal shift / speed perturbation + jitter (2 copies)
    for _ in range(2):
        aug_seqs = []
        for seq in X_train:
            T = seq.shape[0]
            # Random slight crop & resample (simulates faster/slower signing)
            start = int(rng.integers(0, 4))
            end = int(T - rng.integers(0, 4))
            sub = seq[start:max(start + 8, end)]
            idxs = np.linspace(0, len(sub) - 1, T, dtype=int)
            rs = sub[idxs].copy()
            noise = rng.normal(0.0, 0.012, size=rs.shape).astype(np.float32)
            noise[:, 126:] = 0.0
            aug_seqs.append(rs + noise)
        X_list.append(np.asarray(aug_seqs, dtype=np.float32))
        y_list.append(y_train)

    # 3. Mild noise on flipped copy
    noise_f = rng.normal(0.0, 0.012, size=X_flip.shape).astype(np.float32)
    noise_f[:, :, 126:] = 0.0
    X_list.append(X_flip + noise_f)
    y_list.append(y_train)

    X_aug = np.concatenate(X_list, axis=0)
    y_aug = np.concatenate(y_list, axis=0)
    perm = rng.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]


def main() -> int:
    npz_path = PROCESSED_DIR / "dynamic_landmarks.npz"
    if not npz_path.exists():
        print(f"[WARN] Dynamic landmark dataset not found at {npz_path}. Skipping dynamic model training.")
        return 0

    data = np.load(npz_path, allow_pickle=False)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int32)
    splits = data["splits"]
    classes = [str(c) for c in data["classes"]]
    num_classes = len(classes)

    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"

    X_train_raw, y_train_raw = X[train_mask], y[train_mask]
    X_val_raw, y_val = X[val_mask], y[val_mask]
    X_test_raw, y_test = X[test_mask], y[test_mask]

    print(f"[DYNAMIC TRAIN] Classes ({num_classes}): {classes}")
    print(f"[DYNAMIC TRAIN] Raw videos -> train: {len(X_train_raw)}, val: {len(X_val_raw)}, test: {len(X_test_raw)}")

    X_train_aug, y_train = augment_sequences(X_train_raw, y_train_raw, seed=42)
    X_train_v = add_velocity_features(X_train_aug)
    X_val_v = add_velocity_features(X_val_raw)
    X_test_v = add_velocity_features(X_test_raw)

    T, F = X_train_v.shape[1], X_train_v.shape[2]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_v.reshape(-1, F)).reshape(-1, T, F)
    X_val_s = scaler.transform(X_val_v.reshape(-1, F)).reshape(-1, T, F)
    X_test_s = scaler.transform(X_test_v.reshape(-1, F)).reshape(-1, T, F)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, DYNAMIC_SCALER_PATH)
    DYNAMIC_LABELS_PATH.write_text(json.dumps(classes, indent=2), encoding="utf-8")

    t0 = time.time()
    backend_used = "tensorflow_conv1d_bigru"

    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.random.set_seed(42)
        np.random.seed(42)

        model = keras.Sequential(
            [
                layers.Input(shape=(T, F)),
                layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.30),
                layers.Bidirectional(layers.GRU(64, return_sequences=True)),
                layers.Dropout(0.30),
                layers.Bidirectional(layers.GRU(48)),
                layers.BatchNormalization(),
                layers.Dropout(0.30),
                layers.Dense(64, activation="relu"),
                layers.Dropout(0.20),
                layers.Dense(num_classes, activation="softmax"),
            ],
            name="ISL_Dynamic_Sequence_GRU",
        )

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=18,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=7,
                min_lr=1e-5,
                verbose=1,
            ),
        ]

        history = model.fit(
            X_train_s,
            y_train,
            validation_data=(X_val_s, y_val),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=2,
        )

        val_pred = np.argmax(model.predict(X_val_s, verbose=0), axis=1)
        test_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
        model.save(DYNAMIC_MODEL_PATH)
        epochs_run = len(history.history.get("loss", []))
        print(f"[DYNAMIC OK] Saved sequence model -> {DYNAMIC_MODEL_PATH} ({epochs_run} epochs)")

    except Exception as exc:
        print(f"[WARN] TensorFlow dynamic training failed ({exc}); using sklearn fallback.")
        from sklearn.ensemble import RandomForestClassifier

        backend_used = "sklearn_rf_stats"
        def pool(arr):
            return np.concatenate([arr.mean(axis=1), arr.std(axis=1)], axis=1)
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(pool(X_train_s), y_train)
        val_pred = clf.predict(pool(X_val_s))
        test_pred = clf.predict(pool(X_test_s))
        joblib.dump(clf, DYNAMIC_SKLEARN_FALLBACK_PATH)
        epochs_run = 0

    elapsed = round(time.time() - t0, 1)
    val_acc = float(accuracy_score(y_val, val_pred))
    test_acc = float(accuracy_score(y_test, test_pred))
    test_f1 = float(f1_score(y_test, test_pred, average="macro"))
    report = classification_report(y_test, test_pred, target_names=classes, output_dict=True, zero_division=0)

    print(f"\n=== DYNAMIC EMERGENCY MODEL EVALUATION ({elapsed}s) ===")
    print(f"Backend:          {backend_used}")
    print(f"Validation Acc:   {val_acc * 100:.2f}%")
    print(f"Test Acc:         {test_acc * 100:.2f}%")
    print(f"Test Macro F1:    {test_f1 * 100:.2f}%")

    metrics = {}
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    per_class = {
        c: {
            "precision": round(float(report[c]["precision"]), 4),
            "recall": round(float(report[c]["recall"]), 4),
            "f1": round(float(report[c]["f1-score"]), 4),
            "support": int(report[c]["support"]),
        }
        for c in classes
        if c in report
    }

    metrics["dynamic"] = {
        "architecture": backend_used,
        "feature_type": f"Temporal 2-hand landmarks + velocity ({T} frames x {F}-dim)",
        "classes": classes,
        "num_classes": num_classes,
        "sequence_length": int(T),
        "train_samples_raw": int(len(X_train_raw)),
        "train_samples_augmented": int(len(X_train_aug)),
        "val_samples": int(len(X_val_raw)),
        "test_samples": int(len(X_test_raw)),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "epochs_run": epochs_run,
        "training_seconds": elapsed,
        "per_class": per_class,
        "dataset": "Emergency ISL Hand Gesture Video Dataset (DOI: 10.17632/2vfdm42337.1, CC BY 4.0)",
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[OK] Updated metrics -> {METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
