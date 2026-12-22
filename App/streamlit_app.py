"""Alzheimer's Disease Detection System — Streamlit Dashboard.

Provides single MRI classification with 4-class probabilities and Grad-CAM
explainability, batch MRI classification with CSV export, and exploratory
CSV analysis. For educational and research purposes only.
"""

import io
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Alzheimer's Disease Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- STYLING ----------------
st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #F8FAFC;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        .hero-box h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.95rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-box p {
            margin: 0;
            font-size: 0.98rem;
            color: #CBD5E1;
        }
        .disclaimer-box {
            background-color: #FEF3C7;
            border-left: 4px solid #D97706;
            color: #78350F;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            font-size: 0.88rem;
            margin-bottom: 1rem;
        }
        .pred-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #2563EB;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }
        .pred-card-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            font-weight: 600;
        }
        .pred-card-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        .stage-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }
        .footer-note {
            text-align: center;
            color: #64748B;
            font-size: 0.8rem;
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- CONSTANTS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")
MODEL_CANDIDATES = [
    ("CNN v2 (model_v2.keras)", os.path.join(BASE_DIR, "model_v2.keras")),
    ("CNN v2 (model_v2.h5)", os.path.join(BASE_DIR, "model_v2.h5")),
    ("Baseline CNN (model.h5)", os.path.join(BASE_DIR, "model.h5")),
]
V2_METRICS_PATH = os.path.join(ASSETS_DIR, "v2_evaluation_report.json")
V1_METRICS_PATH = os.path.join(ASSETS_DIR, "evaluation_report.json")
IMG_SIZE = (128, 128)
LAST_CONV_LAYER = "conv2d_2"
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB per uploaded image

CLASSES = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
]

CLASS_COLORS = {
    "Mild Demented": "#F59E0B",
    "Moderate Demented": "#EF4444",
    "Non Demented": "#10B981",
    "Very Mild Demented": "#3B82F6",
}


# ---------------- LOAD MODEL ----------------
@st.cache_resource(show_spinner="Loading CNN model...")
def load_model(path: str, file_mtime: float):
    """Cache model keyed by both path and modification time to prevent stale reloads."""
    return tf.keras.models.load_model(path)


@st.cache_data(show_spinner=False)
def load_metrics_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


available_models = [(label, p) for label, p in MODEL_CANDIDATES if os.path.exists(p)]
if not available_models:
    st.error(
        f"No trained model file found inside `{BASE_DIR}`. "
        "Expected `model_v2.keras`, `model_v2.h5`, or `model.h5`."
    )
    st.stop()

with st.sidebar:
    st.header("Navigation")
    mode = st.radio(
        "Select Mode",
        ["Single Image", "Multiple Images", "CSV Analysis"],
        index=0,
    )
    model_labels = [label for label, _ in available_models]
    selected_model_label = st.selectbox(
        "Active Model",
        model_labels,
        index=0,
        help="Defaults to CNN v2 (model_v2.keras) trained on the deduplicated dataset_clean/ split.",
    )
    MODEL_PATH = dict(available_models)[selected_model_label]

try:
    model = load_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))
except Exception as exc:
    st.error(f"Failed to load model from `{MODEL_PATH}`: {exc}")
    st.stop()


# ---------------- IMAGE & GRAD-CAM HELPERS ----------------
def load_validated_image(uploaded_file) -> Image.Image:
    """Validate upload size and decode into a PIL Image."""
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("Uploaded file is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"File exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB size limit."
        )
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc
    return image


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert to RGB, resize to 128x128, normalize to [0, 1], and add batch dim."""
    rgb = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def find_last_conv_layer(keras_model, preferred: str = LAST_CONV_LAYER) -> int:
    """Return layer index of the preferred Conv2D layer, or the last Conv2D layer."""
    for idx, layer in enumerate(keras_model.layers):
        if layer.name == preferred:
            return idx
    for idx in range(len(keras_model.layers) - 1, -1, -1):
        if isinstance(keras_model.layers[idx], tf.keras.layers.Conv2D):
            return idx
    raise ValueError("No Conv2D layer found in model for Grad-CAM.")


def compute_gradcam(
    img_array: np.ndarray, keras_model, class_index: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a [0, 1] Grad-CAM heatmap and softmax predictions for Keras 3 Sequential CNNs."""
    conv_idx = find_last_conv_layer(keras_model)
    x = tf.cast(img_array, tf.float32)

    with tf.GradientTape() as tape:
        for layer in keras_model.layers[: conv_idx + 1]:
            x = layer(x, training=False)
        conv_outputs = x
        tape.watch(conv_outputs)

        y = conv_outputs
        for layer in keras_model.layers[conv_idx + 1 :]:
            y = layer(y, training=False)
        preds = y

        target_idx = tf.argmax(preds[0]) if class_index is None else tf.constant(class_index)
        class_channel = preds[:, target_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return np.zeros(conv_outputs.shape[1:3], dtype=np.float32), preds.numpy()[0]

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.squeeze(conv_map @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.math.reduce_max(heatmap)
    heatmap = (heatmap / max_val) if max_val > 0 else tf.zeros_like(heatmap)
    return heatmap.numpy(), preds.numpy()[0]


def create_gradcam_overlay(
    image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (original_128x128, colored_heatmap, overlay_image) arrays in [0, 1]."""
    orig = np.asarray(
        image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.float32
    ) / 255.0
    hm_resized = np.asarray(
        Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)).resize(
            IMG_SIZE, Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    hm_color = matplotlib.colormaps["jet"](hm_resized)[..., :3]
    overlay = np.clip((1.0 - alpha) * orig + alpha * hm_color, 0.0, 1.0)
    return orig, hm_color, overlay


def plot_probability_bars(probs: np.ndarray, highlight_idx: int):
    """Build a clean horizontal probability bar chart for all 4 classes."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    order = np.argsort(probs)
    labels = [CLASSES[i] for i in order]
    values = [float(probs[i]) * 100.0 for i in order]
    colors = [CLASS_COLORS[lbl] for lbl in labels]
    edge_colors = ["#0F172A" if order[k] == highlight_idx else "#CBD5E1" for k in range(len(order))]
    widths = [1.5 if order[k] == highlight_idx else 0.7 for k in range(len(order))]

    bars = ax.barh(labels, values, color=colors, edgecolor=edge_colors, linewidth=widths)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probability (%)")
    ax.set_title("Class Probability Distribution", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------- HEADER ----------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🧠 Alzheimer's Disease Detection System</h1>
        <p>Deep learning MRI classification with 4-class probability scoring, Grad-CAM explainability, batch CSV export, and exploratory CSV analytics.</p>
    </div>
    <div class="disclaimer-box">
        <strong>Medical Disclaimer:</strong> This application is intended strictly for <strong>educational and research purposes</strong>.
        It is <strong>not</strong> a certified medical device and must <strong>not</strong> be used for clinical diagnosis or patient treatment decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- MODEL EVALUATION STRIP ----------------
v2_metrics = load_metrics_json(V2_METRICS_PATH)
v1_metrics = load_metrics_json(V1_METRICS_PATH)

is_v2_active = "v2" in selected_model_label.lower()
if is_v2_active and v2_metrics:
    rep = v2_metrics.get("classification_report", {})
    macro = rep.get("macro avg", {})
    cm_arr = np.array(v2_metrics.get("confusion_matrix", []))
    total_n = int(cm_arr.sum()) if cm_arr.size else 6530
    correct_n = int(np.trace(cm_arr)) if cm_arr.size else 0
    incorrect_n = total_n - correct_n

    with st.expander(
        f"📊 Active Model Evaluation Metrics — {selected_model_label} (dataset_clean/test, n = {total_n:,})",
        expanded=True,
    ):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{v2_metrics['accuracy'] * 100:.2f}%")
        m2.metric("Macro Precision", f"{macro.get('precision', 0) * 100:.2f}%")
        m3.metric("Macro Recall", f"{macro.get('recall', 0) * 100:.2f}%")
        m4.metric("Macro F1-Score", f"{macro.get('f1-score', 0) * 100:.2f}%")

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Macro ROC-AUC", f"{v2_metrics['roc_auc_macro'] * 100:.2f}%")
        m6.metric("Micro ROC-AUC", f"{v2_metrics['roc_auc_micro'] * 100:.2f}%")
        m7.metric("Test Loss", f"{v2_metrics['loss']:.4f}")
        m8.metric("Correct / Incorrect", f"{correct_n:,} / {incorrect_n:,}")

        st.caption(
            "Evaluated on deduplicated, exact MD5 & 64-bit dHash cluster-grouped "
            "`dataset_clean/test/` (n = 6,530; 0 MD5/dHash overlap with train/val). "
            "Note: reliable patient IDs are not available in the source dataset."
        )
elif not is_v2_active and v1_metrics:
    rep = v1_metrics.get("classification_report", {})
    macro = rep.get("macro avg", {})
    with st.expander(
        f"📊 Active Model Evaluation Metrics — {selected_model_label} (original dataset/test, n = {v1_metrics.get('samples', 800):,})",
        expanded=False,
    ):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{v1_metrics['test_accuracy'] * 100:.2f}%")
        m2.metric("Macro Precision", f"{macro.get('precision', 0) * 100:.2f}%")
        m3.metric("Macro Recall", f"{macro.get('recall', 0) * 100:.2f}%")
        m4.metric("Macro F1-Score", f"{macro.get('f1-score', 0) * 100:.2f}%")
        st.caption(
            "Caveat: Baseline `model.h5` was evaluated on original `dataset/test` "
            "(used as `validation_data` during training with 11 exact MD5 overlaps)."
        )


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.divider()
    st.subheader("Grad-CAM Settings")
    enable_gradcam = st.checkbox("Enable Grad-CAM heatmap", value=True)
    gradcam_alpha = st.slider(
        "Heatmap overlay opacity",
        min_value=0.15,
        max_value=0.85,
        value=0.45,
        step=0.05,
        disabled=not enable_gradcam,
    )

    st.divider()
    st.subheader("Model Summary")
    st.caption(f"**File:** `App/{os.path.basename(MODEL_PATH)}`")
    st.caption(f"**Input:** `128 × 128 × 3` (RGB, `[0, 1]`)")
    st.caption(f"**Parameters:** `{model.count_params():,}`")
    st.caption(f"**Classes:** {len(CLASSES)}")
    for cls in CLASSES:
        st.caption(f"• {cls}")

    st.divider()
    if is_v2_active:
        st.caption(
            "Active model (`CNN v2`) trained on `dataset_clean/` (30,478 train / 6,530 val) "
            "and evaluated on `dataset_clean/test/` (6,530 images, 0 MD5/dHash overlap). "
            "True patient-level IDs are not available in source files."
        )
    else:
        st.caption(
            "Baseline `model.h5` caveat: evaluated on original `dataset/test` "
            "(used as `validation_data` during training, 11 exact MD5 overlaps)."
        )


# ---------------- MODE 1: SINGLE IMAGE ----------------
if mode == "Single Image":
    st.subheader("Single MRI Scan Analysis")
    file = st.file_uploader(
        "Upload a brain MRI image (JPG, JPEG, PNG — max 15 MB)",
        type=["jpg", "png", "jpeg"],
        key="single_uploader",
    )

    if file is not None:
        try:
            image = load_validated_image(file)
        except ValueError as err:
            st.error(f"Could not load `{file.name}`: {err}")
            st.stop()

        col_img, col_info = st.columns([1, 1.35], gap="large")
        with col_img:
            st.image(image, caption=f"Uploaded: {file.name}", use_container_width=True)
            meta1, meta2, meta3 = st.columns(3)
            meta1.metric("Width", f"{image.size[0]} px")
            meta2.metric("Height", f"{image.size[1]} px")
            meta3.metric("Mode", image.mode)

        with col_info:
            target_option = st.selectbox(
                "Grad-CAM target class",
                ["Predicted Class"] + CLASSES,
                help="Visualize regions supporting either the top prediction or any specific stage.",
                disabled=not enable_gradcam,
            )
            run_clicked = st.button("Analyze MRI Scan", type="primary", use_container_width=True)

            if run_clicked:
                try:
                    with st.spinner("Running CNN inference..."):
                        img_batch = preprocess_image(image)
                        target_idx = (
                            None if target_option == "Predicted Class" else CLASSES.index(target_option)
                        )
                        if enable_gradcam:
                            heatmap, probs = compute_gradcam(img_batch, model, class_index=target_idx)
                        else:
                            probs = model.predict(img_batch, verbose=0)[0]
                            heatmap = None

                    pred_idx = int(np.argmax(probs))
                    pred_label = CLASSES[pred_idx]
                    pred_conf = float(probs[pred_idx]) * 100.0
                    badge_color = CLASS_COLORS[pred_label]

                    st.markdown(
                        f"""
                        <div class="pred-card" style="border-left-color: {badge_color};">
                            <div class="pred-card-label">Predicted Classification</div>
                            <div class="pred-card-value">{pred_label}</div>
                            <span class="stage-badge" style="background:{badge_color}22; color:{badge_color};">
                                Confidence: {pred_conf:.2f}%
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Full 4-class probability bar chart
                    prob_fig = plot_probability_bars(probs, pred_idx)
                    st.pyplot(prob_fig)
                    plt.close(prob_fig)

                    prob_df = pd.DataFrame(
                        {
                            "Class": CLASSES,
                            "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
                        }
                    ).sort_values("Probability (%)", ascending=False, ignore_index=True)
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)

                except Exception as exc:
                    st.error(f"Prediction failed for `{file.name}`: {exc}")
                    heatmap = None
                    probs = None

                # Grad-CAM section across full width below
                if enable_gradcam and heatmap is not None:
                    st.divider()
                    cam_target_name = pred_label if target_idx is None else CLASSES[target_idx]
                    st.subheader(f"Grad-CAM Explainability — Target: {cam_target_name}")
                    st.caption(
                        f"Highlights regions in the final convolutional layer (`{LAST_CONV_LAYER}`) "
                        "that most strongly influenced the selected class score. Red/yellow = higher importance; "
                        "blue = lower importance."
                    )
                    orig, hm_color, overlay = create_gradcam_overlay(image, heatmap, alpha=gradcam_alpha)
                    g1, g2, g3 = st.columns(3)
                    g1.image(orig, caption="Preprocessed MRI (128×128)", use_container_width=True, clamp=True)
                    g2.image(hm_color, caption="Grad-CAM Heatmap", use_container_width=True, clamp=True)
                    g3.image(overlay, caption=f"Overlay (opacity = {gradcam_alpha:.2f})", use_container_width=True, clamp=True)
    else:
        st.info("Upload a brain MRI image above to run classification, probability scoring, and Grad-CAM visualization.")


# ---------------- MODE 2: MULTIPLE IMAGES ----------------
elif mode == "Multiple Images":
    st.subheader("Batch MRI Classification & CSV Export")
    files = st.file_uploader(
        "Upload multiple MRI images (JPG, JPEG, PNG — max 15 MB each)",
        type=["jpg", "png", "jpeg"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if files:
        records = []
        previews = []
        errors = []

        progress = st.progress(0, text="Processing uploaded images...")
        total = len(files)
        for i, file in enumerate(files):
            try:
                image = load_validated_image(file)
                probs = model.predict(preprocess_image(image), verbose=0)[0]
                pred_idx = int(np.argmax(probs))
                label = CLASSES[pred_idx]
                conf = float(probs[pred_idx]) * 100.0

                row = {
                    "Filename": file.name,
                    "Predicted Class": label,
                    "Confidence (%)": round(conf, 2),
                }
                for cls_i, cls_name in enumerate(CLASSES):
                    row[f"Prob: {cls_name} (%)"] = round(float(probs[cls_i]) * 100.0, 2)
                records.append(row)
                previews.append((file.name, image, label, conf))
            except Exception as exc:
                errors.append((file.name, str(exc)))
            progress.progress((i + 1) / total, text=f"Processed {i + 1}/{total} images")
        progress.empty()

        if errors:
            for fname, msg in errors:
                st.warning(f"Skipped `{fname}`: {msg}")

        if records:
            results_df = pd.DataFrame(records)
            top_class = results_df["Predicted Class"].mode().iloc[0]
            avg_conf = results_df["Confidence (%)"].mean()

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Processed", len(records))
            k2.metric("Skipped / Errors", len(errors))
            k3.metric("Most Common Class", top_class)
            k4.metric("Mean Confidence", f"{avg_conf:.2f}%")

            st.divider()
            col_chart, col_table = st.columns([1, 1.35], gap="large")
            with col_chart:
                st.markdown("#### Prediction Summary")
                summary = results_df["Predicted Class"].value_counts()
                fig, ax = plt.subplots(figsize=(6.0, 4.0))
                bar_colors = [CLASS_COLORS.get(c, "#64748B") for c in summary.index]
                summary.plot(kind="bar", ax=ax, color=bar_colors, edgecolor="#1E293B", linewidth=0.7)
                ax.set_title("Predicted Class Counts", fontweight="bold")
                ax.set_xlabel("Class")
                ax.set_ylabel("Count")
                ax.tick_params(axis="x", rotation=18)
                ax.grid(axis="y", linestyle="--", alpha=0.35)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_table:
                st.markdown("#### Detailed Predictions & Export")
                st.dataframe(results_df, use_container_width=True, hide_index=True)
                csv_bytes = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Batch Predictions (CSV)",
                    data=csv_bytes,
                    file_name="alzheimers_batch_predictions.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )

            st.divider()
            st.markdown("#### Image Previews")
            cols_per_row = 4
            for start in range(0, len(previews), cols_per_row):
                row_items = previews[start : start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, (fname, img, label, conf) in zip(cols, row_items):
                    with col:
                        st.image(img, caption=fname, use_container_width=True)
                        color = CLASS_COLORS[label]
                        st.markdown(
                            f"<div style='text-align:center; font-size:0.86rem; font-weight:600; color:{color};'>"
                            f"{label} ({conf:.1f}%)</div>",
                            unsafe_allow_html=True,
                        )
    else:
        st.info("Upload one or more brain MRI images to run batch classification and export results to CSV.")


# ---------------- MODE 3: CSV ANALYSIS ----------------
else:
    st.subheader("Exploratory CSV Data Analysis")
    csv_file = st.file_uploader(
        "Upload a tabular CSV dataset",
        type=["csv"],
        key="csv_uploader",
    )

    if csv_file is not None:
        try:
            df = pd.read_csv(csv_file)
        except Exception as exc:
            st.error(f"Could not read CSV file `{csv_file.name}`: {exc}")
            st.stop()

        if df.empty:
            st.warning("The uploaded CSV file contains no rows.")
            st.stop()

        numeric_cols = [
            col
            for col in df.select_dtypes(include=np.number).columns
            if "id" not in col.lower()
        ]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rows", f"{len(df):,}")
        k2.metric("Columns", f"{df.shape[1]:,}")
        k3.metric("Numeric Features", len(numeric_cols))
        k4.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")

        st.markdown("#### Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

        if not numeric_cols:
            st.warning("No numeric columns (excluding ID columns) were found to visualize.")
            st.stop()

        with st.expander("Summary Statistics"):
            st.dataframe(df[numeric_cols].describe().T.round(3), use_container_width=True)

        st.divider()
        selected_col = st.selectbox("Select Numeric Column to Visualize", numeric_cols)
        series = df[selected_col].dropna()

        if series.empty:
            st.warning(f"Column `{selected_col}` contains only missing values.")
            st.stop()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mean", f"{series.mean():.2f}")
        s2.metric("Median", f"{series.median():.2f}")
        s3.metric("Std Dev", f"{series.std():.2f}" if len(series) > 1 else "0.00")
        s4.metric("Valid Count", f"{len(series):,}")

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.markdown(f"#### Distribution of `{selected_col}`")
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            ax.hist(series, bins=min(20, max(5, series.nunique())), color="#2563EB", edgecolor="#1E293B", alpha=0.85)
            ax.set_title(f"{selected_col} Histogram", fontweight="bold")
            ax.set_xlabel(selected_col)
            ax.set_ylabel("Frequency")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c_right:
            st.markdown(f"#### Boxplot of `{selected_col}`")
            fig2, ax2 = plt.subplots(figsize=(6.0, 4.0))
            ax2.boxplot(
                series,
                vert=True,
                patch_artist=True,
                boxprops=dict(facecolor="#93C5FD", edgecolor="#1E3A8A"),
                medianprops=dict(color="#DC2626", linewidth=2),
            )
            ax2.set_title(f"{selected_col} Boxplot", fontweight="bold")
            ax2.set_ylabel(selected_col)
            ax2.grid(axis="y", linestyle="--", alpha=0.35)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        if len(numeric_cols) > 1:
            st.divider()
            st.markdown("#### Feature Correlation Heatmap")
            fig3, ax3 = plt.subplots(figsize=(10, 6.8))
            corr = df[numeric_cols].corr()
            sns.heatmap(
                corr,
                ax=ax3,
                cmap="coolwarm",
                center=0,
                square=True,
                annot=len(numeric_cols) <= 12,
                fmt=".2f",
                cbar=True,
                linewidths=0.5,
            )
            ax3.set_title("Feature Correlation Heatmap", fontweight="bold")
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)
    else:
        st.info("Upload a `.csv` file to preview statistics, distributions, boxplots, and correlation heatmaps.")


# ---------------- FOOTER ----------------
st.markdown(
    """
    <div class="footer-note">
        Alzheimer's Disease Detection System &nbsp;|&nbsp; Educational &amp; Research Prototype Only (Not for Clinical Diagnosis)
        &nbsp;|&nbsp; Built with TensorFlow, Keras &amp; Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
