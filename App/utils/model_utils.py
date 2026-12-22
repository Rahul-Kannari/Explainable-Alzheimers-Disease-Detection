"""Cached model loading, exact inference preprocessing, and Grad-CAM engine."""

from __future__ import annotations

import time
from typing import Any

import cv2
import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from utils.constants import CLASSES, MODEL_PATH


@st.cache_resource(show_spinner=False)
def load_cnn_model() -> tuple[tf.keras.Model | None, str | None]:
    """Load App/model.h5 once per server session with compile=False."""
    if not MODEL_PATH.exists():
        return None, f"Model file not found at `{MODEL_PATH.name}`. Please verify `App/model.h5` exists."
    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return model, None
    except Exception as exc:
        return None, f"Unable to load trained model (`App/model.h5`). Details: {type(exc).__name__}"


@st.cache_resource(show_spinner=False)
def get_last_conv_layer_name(_model: tf.keras.Model) -> str | None:
    for layer in reversed(_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


@st.cache_resource(show_spinner=False)
def build_gradcam_model(_model: tf.keras.Model, last_conv_layer_name: str) -> tf.keras.Model | None:
    """Build functional sub-model once to avoid Keras Sequential graph issues."""
    try:
        inputs = tf.keras.Input(shape=_model.input_shape[1:])
        x = inputs
        last_conv_output = None
        for layer in _model.layers:
            x = layer(x)
            if layer.name == last_conv_layer_name:
                last_conv_output = x
        if last_conv_output is None:
            return None
        return tf.keras.Model(inputs, [last_conv_output, x])
    except Exception:
        return None


def get_model_summary_info(model: tf.keras.Model | None) -> dict[str, Any]:
    """Extract live architecture metadata directly from the loaded Keras model."""
    if model is None:
        return {"available": False}
    layers_info = []
    for layer in model.layers:
        try:
            out_shape = str(tuple(layer.output.shape))
        except Exception:
            out_shape = "—"
        layers_info.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": out_shape,
                "params": int(layer.count_params()),
            }
        )
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))
    return {
        "available": True,
        "file_name": MODEL_PATH.name,
        "file_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 2) if MODEL_PATH.exists() else None,
        "input_shape": tuple(model.input_shape[1:]),
        "output_shape": tuple(model.output_shape[1:]),
        "total_params": int(model.count_params()),
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
        "last_conv_layer": get_last_conv_layer_name(model),
        "layers": layers_info,
    }


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Exact verified inference preprocessing matching original App/streamlit_app.py."""
    rgb = image.convert("RGB")
    resized = rgb.resize((128, 128))
    arr = np.array(resized) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_mri(model: tf.keras.Model, image: Image.Image) -> dict[str, Any]:
    """Run CNN inference and return exact class probabilities & latency."""
    t0 = time.perf_counter()
    tensor = preprocess_image(image)
    raw_probs = model.predict(tensor, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    idx = int(np.argmax(raw_probs))
    probs_dict = {CLASSES[i]: float(raw_probs[i]) for i in range(len(CLASSES))}
    return {
        "predicted_index": idx,
        "predicted_label": CLASSES[idx],
        "confidence": float(raw_probs[idx]) * 100.0,
        "probabilities": probs_dict,
        "raw_probs": [float(p) for p in raw_probs],
        "inference_time_ms": round(elapsed_ms, 2),
        "input_tensor": tensor,
    }


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    pred_index: int | None = None,
) -> tuple[np.ndarray | None, str | None, str | None]:
    """Compute normalized Grad-CAM heatmap in [0, 1] with safe zero-max guard."""
    last_conv_name = get_last_conv_layer_name(model)
    if not last_conv_name:
        return None, None, "No Conv2D layer found in model for Grad-CAM."
    grad_model = build_gradcam_model(model, last_conv_name)
    if grad_model is None:
        return None, last_conv_name, "Unable to construct functional Grad-CAM graph."

    try:
        tensor_in = tf.cast(img_array, tf.float32)
        with tf.GradientTape() as tape:
            last_conv_output, preds = grad_model(tensor_in)
            if pred_index is None:
                pred_index = int(tf.argmax(preds[0]))
            class_channel = preds[:, pred_index]

        grads = tape.gradient(class_channel, last_conv_output)
        if grads is None:
            return None, last_conv_name, "Gradients could not be computed for the target layer."
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = last_conv_output[0]
        heatmap = conv_out @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
        return heatmap.numpy().astype(np.float32), last_conv_name, None
    except Exception as exc:
        return None, last_conv_name, f"Grad-CAM generation failed ({type(exc).__name__})."


def render_gradcam_visuals(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap_name: str = "jet",
    show_contours: bool = True,
    contour_threshold: int = 150,
    contour_color_rgb: tuple[int, int, int] = (255, 0, 0),
    contour_thickness: int = 2,
) -> dict[str, Image.Image | int]:
    """Generate standalone heatmap, blended overlay, and contoured overlay."""
    img_array = np.array(image.convert("RGB"))
    h, w = img_array.shape[:2]
    hm_u8 = np.uint8(np.clip(255.0 * heatmap, 0, 255))

    cmap = matplotlib.colormaps[colormap_name]
    colors = cmap(np.arange(256))[:, :3]
    colored_hm = colors[hm_u8]
    colored_pil = Image.fromarray(np.uint8(np.clip(colored_hm * 255.0, 0, 255))).resize((w, h))
    colored_arr = np.array(colored_pil, dtype=np.float32)

    superimposed = colored_arr * float(alpha) + img_array.astype(np.float32) * (1.0 - float(alpha))
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)

    contoured = superimposed.copy()
    contour_count = 0
    if show_contours:
        _, thresh = cv2.threshold(hm_u8, int(contour_threshold), 255, cv2.THRESH_BINARY)
        thresh_resized = cv2.resize(thresh, (w, h))
        contours, _ = cv2.findContours(thresh_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_count = len(contours)
        if contour_count > 0:
            cv2.drawContours(contoured, contours, -1, contour_color_rgb, contour_thickness)

    return {
        "heatmap_only": colored_pil,
        "overlay": Image.fromarray(superimposed),
        "contoured": Image.fromarray(contoured),
        "contour_count": contour_count,
    }
