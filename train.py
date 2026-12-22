"""
TomatoCare AI — Deep Learning Training & Evaluation Pipeline
============================================================
Trains a DenseNet121 transfer-learning model on the prepared PlantVillage
Tomato dataset (`data/processed/{train,val,test}`) and saves:

  - model/tomato_disease_model.keras (best validation loss)
  - model/class_names.json           (exact class order)
  - model/training_metrics.json      (train/val/test metrics + precision/recall/F1)
  - model/training_curves.png        (accuracy & loss plots)
  - model/confusion_matrix.png       (test set confusion matrix)
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure the active venv's DLL directory (e.g., if `msvc-runtime` is installed)
# is discoverable before TensorFlow runs its Windows preload check.
if os.name == "nt":
    _venv_root = Path(sys.prefix)
    _dll_dirs = [str(_venv_root), str(_venv_root / "Scripts")]
    for _d in _dll_dirs:
        if os.path.isdir(_d) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_d)
    _current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(_dll_dirs + [_current_path])

try:
    import tensorflow as tf
except ImportError as exc:
    if "msvcp140" in str(exc).lower():
        raise SystemExit(
            "ERROR: Missing Microsoft Visual C++ runtime DLL (msvcp140_1.dll).\n"
            "Fix using one of these options:\n"
            "  1. Official (recommended): Install Microsoft Visual C++ Redistributable (x64)\n"
            "     https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist\n"
            "  2. Venv-only (no admin):   .venv\\Scripts\\pip.exe install msvc-runtime\n"
        ) from exc
    raise

import keras
from keras.applications import DenseNet121
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import (
    BatchNormalization,
    Dense,
    Dropout,
    RandomFlip,
    RandomRotation,
    RandomZoom,
)
from keras.models import Sequential
from keras.optimizers import Adam

IMAGE_SIZE = (256, 256)
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 15
DEFAULT_LR = 0.0001

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def build_augmentation_layer() -> Sequential:
    """Create training-only data augmentation pipeline."""
    return Sequential(
        [
            RandomFlip("horizontal_and_vertical"),
            RandomRotation(0.15),
            RandomZoom(0.1),
        ],
        name="data_augmentation",
    )


def build_model(num_classes: int, learning_rate: float = DEFAULT_LR) -> Sequential:
    """
    Build the DenseNet121 transfer-learning model.

    Augmentation is applied inside the training dataset pipeline so the saved
    inference model has a clean (None, 256, 256, 3) input graph that loads
    reliably in Streamlit across Keras versions.
    """
    conv_base = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        pooling="avg",
    )
    conv_base.trainable = False

    model = Sequential(
        [
            keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
            conv_base,
            BatchNormalization(),
            Dense(256, activation="relu"),
            Dropout(0.35),
            BatchNormalization(),
            Dense(120, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ],
        name="TomatoCare_DenseNet121",
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_split(split_dir: Path, batch_size: int, shuffle: bool, augment: bool = False):
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split folder not found: {split_dir}")

    ds = keras.utils.image_dataset_from_directory(
        str(split_dir),
        labels="inferred",
        label_mode="categorical",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42 if shuffle else None,
    )
    class_names = list(ds.class_names)

    # Match utils/image_utils.py preprocessing: float32 scaled to [0.0, 1.0]
    ds = ds.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if augment:
        aug_layer = build_augmentation_layer()
        ds = ds.map(
            lambda x, y: (aug_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, class_names


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]):
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    precisions, recalls, f1s, supports = [], [], [], []
    per_class = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }

    total_support = sum(supports) or 1
    weighted_prec = sum(p * s for p, s in zip(precisions, supports)) / total_support
    weighted_rec = sum(r * s for r, s in zip(recalls, supports)) / total_support
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / total_support
    accuracy = float(np.mean(y_true == y_pred))

    return {
        "test_accuracy": round(accuracy, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_training_curves(history, out_path: Path):
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(epochs_range, acc, label="Train Accuracy", marker="o")
    axes[0].plot(epochs_range, val_acc, label="Val Accuracy", marker="s")
    axes[0].set_title("Training & Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, loss, label="Train Loss", marker="o")
    axes[1].plot(epochs_range, val_loss, label="Val Loss", marker="s")
    axes[1].set_title("Training & Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path):
    short_names = [c.replace("Tomato___", "").replace("_", " ") for c in class_names]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(short_names)),
        yticks=np.arange(len(short_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        title="Test Set Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train TomatoCare AI DenseNet121 model")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "tomato_disease_model.keras"
    class_names_path = MODEL_DIR / "class_names.json"
    metrics_path = MODEL_DIR / "training_metrics.json"
    curves_path = MODEL_DIR / "training_curves.png"
    cm_path = MODEL_DIR / "confusion_matrix.png"

    train_ds, class_names = load_split(
        args.data_dir / "train", args.batch_size, shuffle=True, augment=True
    )
    val_ds, val_classes = load_split(
        args.data_dir / "val", args.batch_size, shuffle=False, augment=False
    )
    test_ds, test_classes = load_split(
        args.data_dir / "test", args.batch_size, shuffle=False, augment=False
    )

    if class_names != val_classes or class_names != test_classes:
        raise ValueError("Class names mismatch across train/val/test splits!")

    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"Loaded {len(class_names)} classes: {class_names}")

    model = build_model(num_classes=len(class_names), learning_rate=args.lr)
    callbacks = [
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    if not model_path.is_file():
        model.save(str(model_path))

    save_training_curves(history, curves_path)

    # Evaluate on test set using best restored weights
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    test_metrics = compute_classification_metrics(y_true, y_pred, class_names)
    save_confusion_matrix(np.array(test_metrics["confusion_matrix"]), class_names, cm_path)

    full_metrics = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "architecture": "DenseNet121",
        "image_size": list(IMAGE_SIZE),
        "epochs_trained": len(history.history["loss"]),
        "best_val_accuracy": round(float(max(history.history["val_accuracy"])), 4),
        "best_val_loss": round(float(min(history.history["val_loss"])), 4),
        **test_metrics,
    }
    metrics_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")

    print("\n=== Test Evaluation Results ===")
    print(f"Test Accuracy     : {full_metrics['test_accuracy']:.4f}")
    print(f"Weighted Precision: {full_metrics['weighted_precision']:.4f}")
    print(f"Weighted Recall   : {full_metrics['weighted_recall']:.4f}")
    print(f"Weighted F1-Score : {full_metrics['weighted_f1']:.4f}")
    print(f"Saved model to    : {model_path}")


if __name__ == "__main__":
    main()
