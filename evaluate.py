"""Evaluate App/model.h5 on dataset/test and generate portfolio figures in assets/.

Note: In train.py, dataset/test was used as validation_data during training,
so metrics reported here reflect validation/evaluation-set performance rather
than a strictly unseen independent hold-out test set.
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "App", "model.h5")
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "test")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

DISPLAY_LABELS = {
    "MildDemented": "Mild Demented",
    "ModerateDemented": "Moderate Demented",
    "NonDemented": "Non Demented",
    "VeryMildDemented": "Very Mild Demented",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "font.size": 10,
})


def make_gradcam_heatmap(img_array, model, last_conv_name="conv2d_2", pred_index=None):
    """Compute a normalized Grad-CAM heatmap for a Keras Sequential/Functional CNN."""
    conv_idx = None
    for idx, layer in enumerate(model.layers):
        if layer.name == last_conv_name:
            conv_idx = idx
            break
    if conv_idx is None:
        raise ValueError(f"Layer '{last_conv_name}' not found in model.")

    x = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        for layer in model.layers[: conv_idx + 1]:
            x = layer(x, training=False)
        conv_outputs = x
        tape.watch(conv_outputs)

        y = conv_outputs
        for layer in model.layers[conv_idx + 1 :]:
            y = layer(y, training=False)
        preds = y

        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return np.zeros(conv_outputs.shape[1:3], dtype=np.float32), preds.numpy()

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    heatmap = (heatmap / max_val) if max_val > 0 else tf.zeros_like(heatmap)
    return heatmap.numpy(), preds.numpy()


def overlay_gradcam(pil_img, heatmap, alpha=0.45):
    """Overlay a [0,1] Grad-CAM heatmap onto an RGB PIL image."""
    img_rgb = np.array(pil_img.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    hm_resized = np.array(
        Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(
            (128, 128), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    cmap = matplotlib.colormaps["jet"]
    hm_color = cmap(hm_resized)[..., :3]
    blended = np.clip((1.0 - alpha) * img_rgb + alpha * hm_color, 0.0, 1.0)
    return img_rgb, hm_color, blended


def main():
    print("Loading model:", MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)

    # 1. Dataset distribution plot
    splits = ["train", "test"]
    class_folders = sorted(
        d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))
    )
    train_counts = [len(os.listdir(os.path.join(TRAIN_DIR, c))) for c in class_folders]
    test_counts = [len(os.listdir(os.path.join(TEST_DIR, c))) for c in class_folders]
    pretty_names = [DISPLAY_LABELS.get(c, c) for c in class_folders]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#3B82F6", "#EF4444", "#10B981", "#F59E0B"]
    bars1 = axes[0].bar(pretty_names, train_counts, color=colors, edgecolor="#1E293B", linewidth=0.7)
    axes[0].set_title(f"Training Set Distribution (n = {sum(train_counts):,})", fontweight="bold")
    axes[0].set_ylabel("Number of MRI Images")
    axes[0].tick_params(axis="x", rotation=18)
    for bar, val in zip(bars1, train_counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 200, f"{val:,}", ha="center", va="bottom", fontsize=9)

    bars2 = axes[1].bar(pretty_names, test_counts, color=colors, edgecolor="#1E293B", linewidth=0.7)
    axes[1].set_title(f"Evaluation Set Distribution (n = {sum(test_counts):,})", fontweight="bold")
    axes[1].set_ylabel("Number of MRI Images")
    axes[1].set_ylim(0, max(test_counts) * 1.2)
    axes[1].tick_params(axis="x", rotation=18)
    for bar, val in zip(bars2, test_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 4, f"{val}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Dataset Class Distribution (44,000 Total MRI Images)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "dataset_distribution.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Evaluate model on dataset/test
    test_gen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_data = test_gen.flow_from_directory(
        TEST_DIR,
        target_size=(128, 128),
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
    )
    loss, acc = model.evaluate(test_data, verbose=0)
    test_data.reset()
    y_prob = model.predict(test_data, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_data.classes
    idx_to_name = {v: DISPLAY_LABELS.get(k, k) for k, v in test_data.class_indices.items()}
    ordered_names = [idx_to_name[i] for i in range(len(idx_to_name))]
    n_classes = len(ordered_names)

    # 3. Confusion Matrix (raw counts + row-normalized)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=ordered_names,
        yticklabels=ordered_names, ax=axes[0], cbar=False, linewidths=0.8, linecolor="#E2E8F0"
    )
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Teal" if "Teal" in plt.colormaps() else "BuGn",
        xticklabels=ordered_names, yticklabels=ordered_names,
        ax=axes[1], cbar=True, vmin=0, vmax=1, linewidths=0.8, linecolor="#E2E8F0"
    )
    axes[1].set_title("Confusion Matrix (Normalized Recall)", fontweight="bold")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Class")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        f"Evaluation on dataset/test (n = {len(y_true)}, Acc = {acc*100:.2f}%, Loss = {loss:.4f})*\n"
        "*Note: dataset/test was used as validation_data during training in train.py",
        fontsize=11.5, fontweight="bold", y=1.04,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "confusion_matrix.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Multi-class One-vs-Rest ROC-AUC curves
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_prob.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # Macro-average
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    palette = ["#2563EB", "#DC2626", "#059669", "#D97706"]
    for i, color in enumerate(palette):
        ax.plot(fpr[i], tpr[i], color=color, lw=2, label=f"{ordered_names[i]} (AUC = {roc_auc[i]:.4f})")
    ax.plot(fpr["micro"], tpr["micro"], color="#7C3AED", linestyle=":", lw=2.2,
            label=f"Micro-average (AUC = {roc_auc['micro']:.4f})")
    ax.plot(fpr["macro"], tpr["macro"], color="#0F172A", linestyle="--", lw=2.2,
            label=f"Macro-average (AUC = {roc_auc['macro']:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="-.", lw=1.1, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        "Multi-Class ROC-AUC Curves (One-vs-Rest)\n"
        "*Evaluated on dataset/test (used as validation_data in train.py)",
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "roc_curves.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 5. Per-class Precision / Recall / F1 chart
    report_dict = classification_report(y_true, y_pred, target_names=ordered_names, output_dict=True, digits=4)
    report_text = classification_report(y_true, y_pred, target_names=ordered_names, digits=4)

    x = np.arange(n_classes)
    w = 0.25
    prec = [report_dict[n]["precision"] for n in ordered_names]
    rec = [report_dict[n]["recall"] for n in ordered_names]
    f1 = [report_dict[n]["f1-score"] for n in ordered_names]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    b1 = ax.bar(x - w, prec, w, label="Precision", color="#2563EB", edgecolor="#1E293B", linewidth=0.5)
    b2 = ax.bar(x, rec, w, label="Recall", color="#10B981", edgecolor="#1E293B", linewidth=0.5)
    b3 = ax.bar(x + w, f1, w, label="F1-Score", color="#F59E0B", edgecolor="#1E293B", linewidth=0.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(ordered_names, rotation=12)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision, Recall, and F1-Score (dataset/test, n = 800)", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "classification_metrics.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 6. Grad-CAM samples (1 per class)
    fig, axes = plt.subplots(n_classes, 3, figsize=(9.5, 11.5))
    for row, folder in enumerate(class_folders):
        fname = sorted(os.listdir(os.path.join(TEST_DIR, folder)))[0]
        img = Image.open(os.path.join(TEST_DIR, folder, fname))
        arr = np.expand_dims(np.array(img.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0, axis=0)
        heatmap, preds = make_gradcam_heatmap(arr, model, last_conv_name="conv2d_2")
        pred_idx = int(np.argmax(preds[0]))
        conf = float(np.max(preds[0]) * 100.0)
        orig, hm_rgb, overlay = overlay_gradcam(img, heatmap, alpha=0.45)

        axes[row, 0].imshow(orig)
        axes[row, 0].set_ylabel(f"True:\n{DISPLAY_LABELS[folder]}", fontsize=9.5, fontweight="bold")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        axes[row, 1].imshow(hm_rgb)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"Pred: {ordered_names[pred_idx]} ({conf:.1f}%)", fontsize=9)
        axes[row, 2].axis("off")

        if row == 0:
            axes[row, 0].set_title("Original MRI (128×128)", fontsize=10, fontweight="bold")
            axes[row, 1].set_title("Grad-CAM Heatmap (conv2d_2)", fontsize=10, fontweight="bold")

    fig.suptitle("Grad-CAM Explainability Samples (One per Class from dataset/test)", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(os.path.join(ASSETS_DIR, "gradcam_samples.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 7. Save JSON & TXT reports
    summary = {
        "evaluation_dataset": "dataset/test",
        "caveat": "dataset/test was used as validation_data during training in train.py; not an independent untouched hold-out test set.",
        "samples": int(len(y_true)),
        "correct": int(np.sum(y_pred == y_true)),
        "test_loss": round(float(loss), 6),
        "test_accuracy": round(float(acc), 6),
        "roc_auc_per_class": {ordered_names[i]: round(float(roc_auc[i]), 6) for i in range(n_classes)},
        "roc_auc_macro": round(float(roc_auc["macro"]), 6),
        "roc_auc_micro": round(float(roc_auc["micro"]), 6),
        "confusion_matrix": cm.tolist(),
        "class_names": ordered_names,
        "classification_report": report_dict,
    }
    with open(os.path.join(ASSETS_DIR, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ASSETS_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write("Alzheimer's Disease Detection System — Evaluation Report\n")
        f.write("Dataset: dataset/test (n = 800; 200 per class)\n")
        f.write("Caveat: dataset/test was used as validation_data in train.py.\n\n")
        f.write(f"Loss: {loss:.4f}\n")
        f.write(f"Accuracy: {acc:.4f} ({acc*100:.2f}%, {int(np.sum(y_pred == y_true))}/{len(y_true)})\n")
        f.write(f"ROC-AUC (Macro OvR): {roc_auc['macro']:.4f}\n")
        f.write(f"ROC-AUC (Micro OvR): {roc_auc['micro']:.4f}\n\n")
        f.write(report_text + "\n")
        f.write("Confusion Matrix (rows=true, cols=pred):\n")
        f.write(str(cm) + "\n")

    print(f"DONE! Saved all artifacts to {ASSETS_DIR}")
    print(f"Loss={loss:.4f} | Acc={acc*100:.2f}% | Macro AUC={roc_auc['macro']:.4f} | Micro AUC={roc_auc['micro']:.4f}")


if __name__ == "__main__":
    main()
