"""Optimized tf.data CNN training pipeline for dataset_clean/.

Features:
  - tf.data input pipeline with parallel decoding and prefetch(AUTOTUNE)
  - Batch size benchmarking (--benchmark) across [16, 32, 64, 128]
  - Balanced class weights computed from training counts
  - EarlyStopping, ModelCheckpoint (best val_loss), and ReduceLROnPlateau
  - Saves NEW model separately as App/model_v2.keras and App/model_v2.h5
    (NEVER overwrites the original App/model.h5)
  - Generates v2 training history, confusion matrix, ROC-AUC curves,
    classification report, and evaluation JSON on dataset_clean/test/
"""

import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "dataset_clean")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODEL_V2_KERAS = os.path.join(BASE_DIR, "App", "model_v2.keras")
MODEL_V2_H5 = os.path.join(BASE_DIR, "App", "model_v2.h5")

IMG_SIZE = (128, 128)
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

DISPLAY_LABELS = {
    "MildDemented": "Mild Demented",
    "ModerateDemented": "Moderate Demented",
    "NonDemented": "Non Demented",
    "VeryMildDemented": "Very Mild Demented",
}


def build_datasets(data_dir: str, batch_size: int):
    """Build optimized tf.data pipelines for train, val, and independent test."""
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=SEED,
        color_mode="rgb",
    )
    class_names = train_raw.class_names

    val_raw = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
        color_mode="rgb",
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
        color_mode="rgb",
    )

    norm = layers.Rescaling(1.0 / 255.0)
    train_ds = train_raw.map(lambda x, y: (norm(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_raw.map(lambda x, y: (norm(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    test_ds = test_raw.map(lambda x, y: (norm(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def compute_weights(train_dir: str, class_names: list[str]) -> dict[int, float]:
    y = []
    for idx, cls in enumerate(class_names):
        cdir = os.path.join(train_dir, cls)
        n = sum(1 for f in os.listdir(cdir) if os.path.isfile(os.path.join(cdir, f)))
        y.extend([idx] * n)
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=np.array(y))
    return {i: float(w) for i, w in enumerate(weights)}


def build_cnn(num_classes: int = 4, horizontal_flip: bool = False) -> tf.keras.Model:
    """Build optimized CNN architecture preserving the original 3-block design."""
    aug_layers = [
        layers.RandomRotation(0.03, name="aug_rotation"),   # ~10 degrees
        layers.RandomZoom(0.10, name="aug_zoom"),
    ]
    if horizontal_flip:
        aug_layers.append(layers.RandomFlip("horizontal", name="aug_hflip"))

    model = models.Sequential(
        [
            layers.Input(shape=(128, 128, 3)),
            *aug_layers,
            layers.Conv2D(32, (3, 3), activation="relu", name="conv2d"),
            layers.MaxPooling2D((2, 2), name="max_pooling2d"),
            layers.Conv2D(64, (3, 3), activation="relu", name="conv2d_1"),
            layers.MaxPooling2D((2, 2), name="max_pooling2d_1"),
            layers.Conv2D(128, (3, 3), activation="relu", name="conv2d_2"),
            layers.MaxPooling2D((2, 2), name="max_pooling2d_2"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense"),
            layers.Dropout(0.5, name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="dense_1"),
        ],
        name="alzheimer_cnn_v2",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def benchmark_batch_sizes(data_dir: str, candidates=(16, 32, 64, 128), steps: int = 20):
    """Measure tf.data + forward-pass throughput (images/sec) for candidate batch sizes."""
    print(f"Benchmarking batch sizes {list(candidates)} ({steps} batches each)...")
    model = build_cnn(num_classes=4, horizontal_flip=False)
    results = []
    for bs in candidates:
        train_ds, _, _, _ = build_datasets(data_dir, batch_size=bs)
        # Warm-up 2 batches
        for x_w, _ in train_ds.take(2):
            _ = model(x_w, training=False)
        t0 = time.perf_counter()
        n_imgs = 0
        for x_b, _ in train_ds.take(steps):
            _ = model(x_b, training=False)
            n_imgs += int(x_b.shape[0])
        elapsed = time.perf_counter() - t0
        ips = n_imgs / max(elapsed, 1e-6)
        results.append({"batch_size": bs, "images": n_imgs, "seconds": round(elapsed, 3), "img_per_sec": round(ips, 2)})
        print(f"  batch_size={bs:3d} -> {n_imgs:4d} imgs in {elapsed:6.2f}s ({ips:7.1f} img/s)")

    best = max(results, key=lambda r: r["img_per_sec"])
    os.makedirs(ASSETS_DIR, exist_ok=True)
    with open(os.path.join(ASSETS_DIR, "batch_size_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
                "results": results,
                "best_batch_size": best["batch_size"],
            },
            f,
            indent=2,
        )
    print(f"Fastest batch_size: {best['batch_size']} ({best['img_per_sec']} img/s)")
    return best["batch_size"], results


def plot_history(history_dict: dict, out_path: str):
    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].plot(epochs, history_dict["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    axes[0].set_title("Training & Validation Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[1].set_title("Training & Validation Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("CNN v2 Training History (dataset_clean/)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_save(model, test_ds, class_names):
    os.makedirs(ASSETS_DIR, exist_ok=True)
    pretty = [DISPLAY_LABELS.get(c, c) for c in class_names]
    loss, acc = model.evaluate(test_ds, verbose=0)

    y_true, y_prob = [], []
    for x_b, y_b in test_ds:
        preds = model.predict(x_b, verbose=0)
        y_prob.append(preds)
        y_true.append(np.argmax(y_b.numpy(), axis=1))
    y_prob = np.concatenate(y_prob, axis=0)
    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=pretty, yticklabels=pretty, ax=axes[0], cbar=False)
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=18)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="BuGn", xticklabels=pretty, yticklabels=pretty, ax=axes[1], vmin=0, vmax=1)
    axes[1].set_title("Confusion Matrix (Normalized Recall)", fontweight="bold")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=18)
    fig.suptitle(f"CNN v2 — Independent Cleaned Test Set (n={len(y_true)}, Acc={acc*100:.2f}%, Loss={loss:.4f})", fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "v2_confusion_matrix.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    y_bin = label_binarize(y_true, classes=list(range(len(pretty))))
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(len(pretty)):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_prob.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(pretty))]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(pretty)):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(pretty)
    roc_auc["macro"] = auc(all_fpr, mean_tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, c in enumerate(["#2563EB", "#DC2626", "#059669", "#D97706"]):
        ax.plot(fpr[i], tpr[i], color=c, lw=2, label=f"{pretty[i]} (AUC={roc_auc[i]:.4f})")
    ax.plot(fpr["micro"], tpr["micro"], ":", lw=2, color="#7C3AED", label=f"Micro-avg (AUC={roc_auc['micro']:.4f})")
    ax.plot(all_fpr, mean_tpr, "--", lw=2, color="#0F172A", label=f"Macro-avg (AUC={roc_auc['macro']:.4f})")
    ax.plot([0, 1], [0, 1], "-.", lw=1, color="#94A3B8")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("CNN v2 Multi-Class ROC-AUC (dataset_clean/test)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "v2_roc_curves.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    rep_dict = classification_report(y_true, y_pred, target_names=pretty, output_dict=True, digits=4)
    rep_txt = classification_report(y_true, y_pred, target_names=pretty, digits=4)
    with open(os.path.join(ASSETS_DIR, "v2_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"CNN v2 Evaluation on dataset_clean/test (n={len(y_true)})\n")
        f.write(f"Loss: {loss:.4f} | Accuracy: {acc*100:.2f}% | Macro AUC: {roc_auc['macro']:.4f} | Micro AUC: {roc_auc['micro']:.4f}\n\n")
        f.write(rep_txt + "\n")
    with open(os.path.join(ASSETS_DIR, "v2_evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_file": "App/model_v2.keras",
                "evaluation_dataset": "dataset_clean/test",
                "samples": int(len(y_true)),
                "correct": int(np.sum(y_pred == y_true)),
                "test_loss": round(float(loss), 6),
                "test_accuracy": round(float(acc), 6),
                "roc_auc_per_class": {pretty[i]: round(float(roc_auc[i]), 6) for i in range(len(pretty))},
                "roc_auc_macro": round(float(roc_auc["macro"]), 6),
                "roc_auc_micro": round(float(roc_auc["micro"]), 6),
                "confusion_matrix": cm.tolist(),
                "classification_report": rep_dict,
            },
            f,
            indent=2,
        )
    print(f"V2 Test Results -> Loss={loss:.4f} | Acc={acc*100:.2f}% | Macro AUC={roc_auc['macro']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--benchmark", action="store_true", help="Benchmark batch sizes only and exit")
    parser.add_argument("--horizontal-flip", action="store_true", help="Enable horizontal flip augmentation")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_batch_sizes(args.data_dir, candidates=(16, 32, 64, 128), steps=15)
        return

    train_ds, val_ds, test_ds, class_names = build_datasets(args.data_dir, args.batch_size)
    class_weights = compute_weights(os.path.join(args.data_dir, "train"), class_names)
    print("Classes:", class_names)
    print("Class weights:", {class_names[k]: round(v, 3) for k, v in class_weights.items()})

    model = build_cnn(num_classes=len(class_names), horizontal_flip=args.horizontal_flip)
    os.makedirs(os.path.dirname(MODEL_V2_KERAS), exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_V2_KERAS, monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    model.save(MODEL_V2_H5)
    print(f"Saved new models separately:\n  - {MODEL_V2_KERAS}\n  - {MODEL_V2_H5}")

    with open(os.path.join(ASSETS_DIR, "v2_training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)
    plot_history(history.history, os.path.join(ASSETS_DIR, "v2_training_history.png"))
    evaluate_and_save(model, test_ds, class_names)


if __name__ == "__main__":
    main()
