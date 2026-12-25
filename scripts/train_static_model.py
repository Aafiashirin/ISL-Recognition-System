"""
Train Static ISL Alphabet Recognition Model (A-Z) using MediaPipe 2-hand Landmarks.

Uses TensorFlow/Keras regularized MLP with:
  - StandardScaler fit on training split ONLY
  - Horizontal mirror augmentation (handles webcam mirroring gracefully)
  - Subtle landmark jitter + scale augmentation for robustness to distance/lighting
  - BatchNormalization, Dropout, Adam + ReduceLROnPlateau, EarlyStopping
  - Honest held-out test set evaluation (accuracy, macro F1, per-class metrics)

Saves:
  - models/static_isl_model.keras
  - models/static_scaler.joblib
  - models/static_labels.json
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
    METRICS_PATH,
    MODELS_DIR,
    PROCESSED_DIR,
    STATIC_LABELS_PATH,
    STATIC_MODEL_PATH,
    STATIC_SCALER_PATH,
    STATIC_SKLEARN_FALLBACK_PATH,
)
from backend.hand_tracker import flip_landmarks_horizontal


def rotate_landmarks_2d(features: np.ndarray, angle_rad: float) -> np.ndarray:
    """Apply an in-plane 2D rotation around origin to active hand coordinates."""
    out = features.copy()
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    for start, flag_idx in ((0, 126), (63, 127)):
        if out[flag_idx] > 0.5:
            pts = out[start : start + 63].reshape(21, 3)
            x_old = pts[:, 0].copy()
            y_old = pts[:, 1].copy()
            pts[:, 0] = c * x_old - s * y_old
            pts[:, 1] = s * x_old + c * y_old
            out[start : start + 63] = pts.reshape(-1)
    return out


def augment_static(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Augment training landmarks ONLY with horizontal mirror, rotation, and mild jitter."""
    rng = np.random.default_rng(seed)

    # 1. Original
    X_list = [X_train]
    y_list = [y_train]

    # 2. Horizontal mirror (crucial for mirrored webcams & left/right dominance)
    X_flip = np.asarray([flip_landmarks_horizontal(x) for x in X_train], dtype=np.float32)
    X_list.append(X_flip)
    y_list.append(y_train)

    # 3. Mild 2D rotation (+/- 14 deg) + jitter on original
    angles = rng.uniform(-0.24, 0.24, size=len(X_train))
    X_rot = np.asarray([rotate_landmarks_2d(x, a) for x, a in zip(X_train, angles)], dtype=np.float32)
    noise = rng.normal(0.0, 0.015, size=X_rot.shape).astype(np.float32)
    noise[:, 126:] = 0.0
    noise[:, 0:63] *= (X_rot[:, 126:127] > 0.5).astype(np.float32)
    noise[:, 63:126] *= (X_rot[:, 127:128] > 0.5).astype(np.float32)
    X_list.append(X_rot + noise)
    y_list.append(y_train)

    # 4. Mild 2D rotation (+/- 14 deg) + jitter on flipped copy
    angles_f = rng.uniform(-0.24, 0.24, size=len(X_flip))
    X_rot_f = np.asarray([rotate_landmarks_2d(x, a) for x, a in zip(X_flip, angles_f)], dtype=np.float32)
    noise2 = rng.normal(0.0, 0.015, size=X_rot_f.shape).astype(np.float32)
    noise2[:, 126:] = 0.0
    noise2[:, 0:63] *= (X_rot_f[:, 126:127] > 0.5).astype(np.float32)
    noise2[:, 63:126] *= (X_rot_f[:, 127:128] > 0.5).astype(np.float32)
    X_list.append(X_rot_f + noise2)
    y_list.append(y_train)

    X_aug = np.concatenate(X_list, axis=0)
    y_aug = np.concatenate(y_list, axis=0)
    perm = rng.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]


def main() -> int:
    npz_path = PROCESSED_DIR / "static_landmarks.npz"
    if not npz_path.exists():
        print(f"[ERROR] Processed static dataset not found at {npz_path}. Run scripts/prepare_data.py first.")
        return 1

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
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"[STATIC TRAIN] Classes: {num_classes} ({classes[0]}..{classes[-1]})")
    print(f"[STATIC TRAIN] Raw splits -> train: {len(X_train_raw)}, val: {len(X_val)}, test: {len(X_test)}")

    # Augment training set only
    X_train, y_train = augment_static(X_train_raw, y_train_raw, seed=42)
    print(f"[STATIC TRAIN] Augmented train size: {len(X_train)}")

    # Fit scaler strictly on training split
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, STATIC_SCALER_PATH)
    STATIC_LABELS_PATH.write_text(json.dumps(classes, indent=2), encoding="utf-8")

    t0 = time.time()
    backend_used = "tensorflow_keras_mlp"

    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers

        tf.random.set_seed(42)
        np.random.seed(42)

        reg = keras.regularizers.l2(1e-4)
        model = keras.Sequential(
            [
                layers.Input(shape=(X_train_s.shape[1],)),
                layers.Dense(384, activation="relu", kernel_regularizer=reg),
                layers.BatchNormalization(),
                layers.Dropout(0.35),
                layers.Dense(256, activation="relu", kernel_regularizer=reg),
                layers.BatchNormalization(),
                layers.Dropout(0.30),
                layers.Dense(128, activation="relu", kernel_regularizer=reg),
                layers.BatchNormalization(),
                layers.Dropout(0.20),
                layers.Dense(num_classes, activation="softmax"),
            ],
            name="ISL_Static_Landmark_MLP",
        )

        # Label smoothing prevents overconfident logits & improves webcam calibration
        y_train_oh = keras.utils.to_categorical(y_train, num_classes)
        y_val_oh = keras.utils.to_categorical(y_val, num_classes)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=14,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
                verbose=1,
            ),
        ]

        history = model.fit(
            X_train_s,
            y_train_oh,
            validation_data=(X_val_s, y_val_oh),
            epochs=80,
            batch_size=128,
            callbacks=callbacks,
            verbose=2,
        )

        val_probs = model.predict(X_val_s, verbose=0)
        test_probs = model.predict(X_test_s, verbose=0)
        val_pred = np.argmax(val_probs, axis=1)
        test_pred = np.argmax(test_probs, axis=1)

        model.save(STATIC_MODEL_PATH)
        epochs_run = len(history.history.get("loss", []))
        print(f"[STATIC OK] Saved TensorFlow/Keras model -> {STATIC_MODEL_PATH} ({epochs_run} epochs)")

    except Exception as exc:
        print(f"[WARN] TensorFlow training failed ({exc}); falling back to scikit-learn MLPClassifier.")
        from sklearn.neural_network import MLPClassifier

        backend_used = "sklearn_mlp"
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
        )
        clf.fit(X_train_s, y_train)
        val_pred = clf.predict(X_val_s)
        test_pred = clf.predict(X_test_s)
        joblib.dump(clf, STATIC_SKLEARN_FALLBACK_PATH)
        epochs_run = int(clf.n_iter_)

    elapsed = round(time.time() - t0, 1)
    val_acc = float(accuracy_score(y_val, val_pred))
    test_acc = float(accuracy_score(y_test, test_pred))
    test_f1 = float(f1_score(y_test, test_pred, average="macro"))
    report = classification_report(y_test, test_pred, target_names=classes, output_dict=True, zero_division=0)

    print(f"\n=== STATIC A-Z MODEL EVALUATION ({elapsed}s) ===")
    print(f"Backend:          {backend_used}")
    print(f"Validation Acc:   {val_acc * 100:.2f}%")
    print(f"Test Acc:         {test_acc * 100:.2f}%")
    print(f"Test Macro F1:    {test_f1 * 100:.2f}%")

    # Update combined model_metrics.json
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

    metrics["static"] = {
        "architecture": backend_used,
        "feature_type": "2-hand MediaPipe normalized landmarks (128-dim)",
        "classes": classes,
        "num_classes": num_classes,
        "train_samples_raw": int(len(X_train_raw)),
        "train_samples_augmented": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "epochs_run": epochs_run,
        "training_seconds": elapsed,
        "per_class": per_class,
        "dataset": "RealSign ISL Alphabet Dataset (CC0-1.0)",
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[OK] Updated metrics -> {METRICS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
