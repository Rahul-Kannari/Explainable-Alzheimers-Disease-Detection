"""Evaluate the actual trained Alzheimer's CNN model (App/model.h5) without retraining.

Generates reproducible metrics, overlap diagnostics, and publication-quality figures
inside assets/, using the exact preprocessing and Grad-CAM logic from App/streamlit_app.py.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "App" / "model.h5"
TRAIN_DIR = ROOT_DIR / "dataset" / "train"
TEST_DIR = ROOT_DIR / "dataset" / "test"
ASSETS_DIR = ROOT_DIR / "assets"

FOLDER_CLASSES = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
]
DISPLAY_CLASSES = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
]
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def preprocess_image_app(image: Image.Image) -> np.ndarray:
    """Exact inference preprocessing from App/streamlit_app.py."""
    image = image.convert("RGB")
    image = image.resize((128, 128))
    return np.array(image, dtype=np.float32) / 255.0


def apply_preprocessing_and_segmentation(image: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Exact OpenCV preprocessing and brain segmentation pipeline from App/streamlit_app.py."""
    img_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    preprocessed_gray = clahe.apply(blurred)
    preprocessed_rgb = cv2.cvtColor(preprocessed_gray, cv2.COLOR_GRAY2RGB)

    _, thresholded = cv2.threshold(preprocessed_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    segmented = cv2.bitwise_and(img_array, img_array, mask=mask)
    return Image.fromarray(gray), Image.fromarray(preprocessed_rgb), Image.fromarray(segmented)


def get_gradcam_heatmap(img_array: np.ndarray, model: tf.keras.Model, last_conv_layer_name: str, pred_index=None) -> np.ndarray:
    inputs = tf.keras.Input(shape=img_array.shape[1:])
    x = inputs
    last_conv_output = None
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            last_conv_output = x
    grad_model = tf.keras.Model(inputs, [last_conv_output, x])
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(last_conv_layer_output[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def draw_gradcam_overlay(img: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> Image.Image:
    img_array = np.array(img.convert("RGB"))
    heatmap_u8 = np.uint8(255 * heatmap)
    jet = matplotlib.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_u8]
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img_array.shape[1], img_array.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
    superimposed = np.clip(jet_heatmap * alpha + img_array * (1 - alpha), 0, 255).astype(np.uint8)
    _, thresholded = cv2.threshold(heatmap_u8, 150, 255, cv2.THRESH_BINARY)
    thresholded = cv2.resize(thresholded, (img_array.shape[1], img_array.shape[0]))
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(superimposed, contours, -1, (255, 0, 0), 2)
    return Image.fromarray(superimposed)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    p_cls, r_cls, f1_cls, support_cls = precision_recall_fscore_support(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)

    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    roc_macro = float(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))
    roc_weighted = float(roc_auc_score(y_bin, y_prob, average="weighted", multi_class="ovr"))
    roc_per_class = {
        DISPLAY_CLASSES[i]: round(float(roc_auc_score(y_bin[:, i], y_prob[:, i])), 6)
        for i in range(len(DISPLAY_CLASSES))
    }

    cm_raw = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    per_class = {}
    for i, name in enumerate(DISPLAY_CLASSES):
        per_class[name] = {
            "precision": round(float(p_cls[i]), 6),
            "recall": round(float(r_cls[i]), 6),
            "f1_score": round(float(f1_cls[i]), 6),
            "roc_auc_ovr": roc_per_class[name],
            "support": int(support_cls[i]),
        }

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "precision_macro": round(float(p_macro), 6),
        "recall_macro": round(float(r_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "precision_weighted": round(float(p_weighted), 6),
        "recall_weighted": round(float(r_weighted), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "roc_auc_ovr_macro": round(roc_macro, 6),
        "roc_auc_ovr_weighted": round(roc_weighted, 6),
        "per_class": per_class,
        "confusion_matrix": cm_raw.tolist(),
    }


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Test dataset not found at {TEST_DIR}")

    print(f"Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    last_conv_name = next(
        layer.name for layer in reversed(model.layers) if isinstance(layer, tf.keras.layers.Conv2D)
    )

    # Dataset counts & dimensions
    train_counts = {}
    train_hashes: dict[str, str] = {}
    if TRAIN_DIR.exists():
        for cls in FOLDER_CLASSES:
            cls_dir = TRAIN_DIR / cls
            files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
            train_counts[cls] = len(files)
            for p in files:
                train_hashes[md5_file(p)] = cls

    test_paths: list[Path] = []
    test_labels: list[int] = []
    test_counts = {}
    test_sizes = Counter()
    test_modes = Counter()
    overlap_flags: list[bool] = []
    overlap_same_class = Counter()
    overlap_cross_class = Counter()

    for idx, cls in enumerate(FOLDER_CLASSES):
        cls_dir = TEST_DIR / cls
        files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
        test_counts[cls] = len(files)
        for p in files:
            test_paths.append(p)
            test_labels.append(idx)
            with Image.open(p) as im:
                test_sizes[f"{im.size[0]}x{im.size[1]}"] += 1
                test_modes[im.mode] += 1
            if train_hashes:
                h = md5_file(p)
                matched_cls = train_hashes.get(h)
                if matched_cls is not None:
                    overlap_flags.append(True)
                    if matched_cls == cls:
                        overlap_same_class[cls] += 1
                    else:
                        overlap_cross_class[f"{matched_cls} -> {cls}"] += 1
                else:
                    overlap_flags.append(False)

    y_true = np.array(test_labels, dtype=np.int64)
    overlap_mask = np.array(overlap_flags, dtype=bool) if overlap_flags else np.zeros(len(y_true), dtype=bool)

    # 1. Exact Streamlit app preprocessing evaluation
    print(f"Evaluating {len(test_paths)} test images with Streamlit app preprocessing...")
    X_app = np.stack([preprocess_image_app(Image.open(p)) for p in test_paths], axis=0)
    y_prob_app = model.predict(X_app, batch_size=32, verbose=0)
    y_pred_app = np.argmax(y_prob_app, axis=1)
    metrics_app = compute_metrics(y_true, y_prob_app)

    # 2. Deduplicated test subset (excluding exact byte-identical train matches)
    metrics_dedup = None
    if overlap_mask.any():
        keep = ~overlap_mask
        metrics_dedup = compute_metrics(y_true[keep], y_prob_app[keep])

    # 3. Cross-check with train.py ImageDataGenerator(rescale=1./255) (nearest-neighbor resize)
    val_gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        str(TEST_DIR),
        target_size=(128, 128),
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
    )
    y_prob_gen = model.predict(val_gen, verbose=0)
    y_true_gen = val_gen.classes
    metrics_gen = compute_metrics(y_true_gen, y_prob_gen)

    # Save classification report text
    report_text = classification_report(
        y_true,
        y_pred_app,
        target_names=DISPLAY_CLASSES,
        digits=4,
    )
    header = (
        "Alzheimer's Disease Detection — Actual Model Evaluation Report\n"
        f"Model file: App/model.h5\n"
        f"Total params: {model.count_params():,}\n"
        f"Input shape: {model.input_shape}\n"
        f"Last Conv2D layer (Grad-CAM): {last_conv_name}\n"
        f"Test samples (full split): {len(y_true)} ({test_counts})\n"
        f"Preprocessing: Streamlit App (RGB -> PIL resize 128x128 -> /255.0)\n"
        + "-" * 68 + "\n"
    )
    dedup_note = ""
    if metrics_dedup is not None:
        dedup_note = (
            "\n" + "-" * 68 + "\n"
            f"Leakage Check (exact MD5 match with dataset/train): {int(overlap_mask.sum())} / {len(y_true)} test images\n"
            f"  Same-class exact matches: {dict(overlap_same_class)}\n"
            f"  Cross-class exact matches: {dict(overlap_cross_class)}\n"
            f"Deduplicated Test Subset ({metrics_dedup['n_samples']} images):\n"
            f"  Accuracy:  {metrics_dedup['accuracy']*100:.2f}%\n"
            f"  Precision (macro): {metrics_dedup['precision_macro']*100:.2f}%\n"
            f"  Recall (macro):    {metrics_dedup['recall_macro']*100:.2f}%\n"
            f"  F1-score (macro):  {metrics_dedup['f1_macro']*100:.2f}%\n"
            f"  ROC-AUC (macro OvR): {metrics_dedup['roc_auc_ovr_macro']:.4f}\n"
        )
    gen_note = (
        "\n" + "-" * 68 + "\n"
        "Cross-check (ImageDataGenerator flow_from_directory, nearest resize):\n"
        f"  Accuracy:  {metrics_gen['accuracy']*100:.2f}%\n"
        f"  F1-score (macro): {metrics_gen['f1_macro']*100:.2f}%\n"
        f"  ROC-AUC (macro OvR): {metrics_gen['roc_auc_ovr_macro']:.4f}\n"
    )
    (ASSETS_DIR / "classification_report.txt").write_text(
        header + report_text + f"\nROC-AUC (macro OvR): {metrics_app['roc_auc_ovr_macro']:.4f}\n"
        f"ROC-AUC (weighted OvR): {metrics_app['roc_auc_ovr_weighted']:.4f}\n"
        + dedup_note + gen_note,
        encoding="utf-8",
    )

    # Save structured JSON report
    payload = {
        "model": {
            "path": "App/model.h5",
            "architecture": "3-block Sequential CNN (Conv2D 32/64/128 + MaxPool + Dense 128 + Dropout 0.5 + Softmax 4)",
            "total_params": int(model.count_params()),
            "input_shape": list(model.input_shape[1:]),
            "output_shape": list(model.output_shape[1:]),
            "last_conv_layer": last_conv_name,
            "class_indices": val_gen.class_indices,
        },
        "dataset": {
            "train_counts": train_counts,
            "train_total": int(sum(train_counts.values())),
            "test_counts": test_counts,
            "test_total": int(sum(test_counts.values())),
            "combined_total": int(sum(train_counts.values()) + sum(test_counts.values())),
            "test_image_sizes": dict(test_sizes),
            "test_image_modes": dict(test_modes),
            "exact_md5_train_test_overlap": {
                "matched_test_images": int(overlap_mask.sum()),
                "same_class": dict(overlap_same_class),
                "cross_class": dict(overlap_cross_class),
            },
        },
        "evaluation_app_preprocessing": metrics_app,
        "evaluation_deduplicated_subset": metrics_dedup,
        "evaluation_imagedatagenerator_crosscheck": metrics_gen,
    }
    (ASSETS_DIR / "evaluation_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Plot 1: Confusion Matrix (counts + row-normalized %)
    sns.set_theme(style="white")
    cm_raw = np.array(metrics_app["confusion_matrix"])
    cm_norm = cm_raw.astype(float) / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(
        cm_raw, annot=True, fmt="d", cmap="Blues",
        xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES,
        ax=axes[0], cbar=False,
    )
    axes[0].set_title(f"Confusion Matrix — Counts (n={len(y_true)})", fontweight="bold")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        cm_norm * 100, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
        xticklabels=DISPLAY_CLASSES, yticklabels=DISPLAY_CLASSES,
        ax=axes[1], cbar_kws={"label": "Recall (%)"},
    )
    axes[1].set_title("Confusion Matrix — Row-Normalized (%)", fontweight="bold")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Class")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].tick_params(axis="y", rotation=0)

    plt.suptitle(
        f"Actual App/model.h5 Confusion Matrix | Test Accuracy: {metrics_app['accuracy']*100:.2f}%",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Multi-class ROC Curves
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    for i, (cls_name, color) in enumerate(zip(DISPLAY_CLASSES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob_app[:, i])
        roc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.2, color=color, label=f"{cls_name} (AUC = {roc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(
        f"Multi-Class ROC Curves (OvR) — Macro AUC: {metrics_app['roc_auc_ovr_macro']:.4f}",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Per-Class Precision, Recall, F1-Score
    x = np.arange(len(DISPLAY_CLASSES))
    width = 0.25
    prec_vals = [metrics_app["per_class"][c]["precision"] * 100 for c in DISPLAY_CLASSES]
    rec_vals = [metrics_app["per_class"][c]["recall"] * 100 for c in DISPLAY_CLASSES]
    f1_vals = [metrics_app["per_class"][c]["f1_score"] * 100 for c in DISPLAY_CLASSES]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - width, prec_vals, width, label="Precision", color="#2b6cb0")
    b2 = ax.bar(x, rec_vals, width, label="Recall", color="#2f855a")
    b3 = ax.bar(x + width, f1_vals, width, label="F1-Score", color="#dd6b20")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY_CLASSES, fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        f"Per-Class Evaluation Metrics — Actual App/model.h5 (n={len(y_true)}, Overall Acc: {metrics_app['accuracy']*100:.2f}%)",
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "classification_metrics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: Preprocessing, Segmentation, Grad-CAM & Contour Pipeline Samples (1 per class)
    fig, axes = plt.subplots(len(DISPLAY_CLASSES), 4, figsize=(12, 12))
    col_titles = [
        "1. Original MRI",
        "2. Preprocessed (Blur + CLAHE)",
        "3. Segmented Brain (Otsu + Morph)",
        "4. Grad-CAM + Red Contours",
    ]
    for row, (folder, display) in enumerate(zip(FOLDER_CLASSES, DISPLAY_CLASSES)):
        # Pick the first correctly predicted non-duplicate test image in this class
        chosen_idx = None
        for i, p in enumerate(test_paths):
            if test_labels[i] == row and y_pred_app[i] == row and not overlap_mask[i]:
                chosen_idx = i
                break
        if chosen_idx is None:
            chosen_idx = next(i for i in range(len(test_paths)) if test_labels[i] == row)

        img = Image.open(test_paths[chosen_idx])
        _, pre_img, seg_img = apply_preprocessing_and_segmentation(img)
        pred_arr = np.expand_dims(preprocess_image_app(img), axis=0)
        heatmap = get_gradcam_heatmap(pred_arr, model, last_conv_name, pred_index=int(y_pred_app[chosen_idx]))
        gradcam_img = draw_gradcam_overlay(img, heatmap)
        pred_label = DISPLAY_CLASSES[int(y_pred_app[chosen_idx])]
        conf = float(np.max(y_prob_app[chosen_idx]) * 100)

        imgs_row = [img.convert("RGB"), pre_img, seg_img, gradcam_img]
        for col, im_disp in enumerate(imgs_row):
            ax = axes[row, col]
            ax.imshow(im_disp)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=11, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(f"True: {display}", fontsize=10, fontweight="bold")
            if col == 3:
                ax.set_xlabel(f"Pred: {pred_label} ({conf:.1f}%)", fontsize=9)

    plt.suptitle(
        "End-to-End MRI Pipeline & Grad-CAM Explainability (Exact App/streamlit_app.py Logic)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "pipeline_and_gradcam.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== EVALUATION COMPLETE ===")
    print((ASSETS_DIR / "classification_report.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
