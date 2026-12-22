"""Image validation, OpenCV preprocessing/segmentation pipeline, and export helpers."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, UnidentifiedImageError

from utils.constants import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_IMAGE_DIM,
    MIN_IMAGE_DIM,
)


def validate_and_load_image(uploaded_file: Any) -> tuple[Image.Image | None, dict[str, Any] | None, str | None]:
    """Validate uploaded file extension, size, integrity, and dimensions cleanly."""
    if uploaded_file is None:
        return None, None, "No file uploaded."

    file_name = getattr(uploaded_file, "name", "uploaded_image")
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    if ext not in ALLOWED_EXTENSIONS:
        return (
            None,
            None,
            f"Unsupported format '.{ext or 'unknown'}' for '{file_name}'. Please upload JPG, JPEG, or PNG.",
        )

    try:
        raw_bytes = uploaded_file.getvalue()
    except Exception:
        return None, None, f"Could not read uploaded file '{file_name}'."

    if not raw_bytes:
        return None, None, f"'{file_name}' is empty (0 bytes)."

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        return (
            None,
            None,
            f"'{file_name}' ({size_mb:.1f} MB) exceeds the {MAX_FILE_SIZE_MB} MB upload limit.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.load()
            original_mode = probe.mode
            original_format = probe.format or ext.upper()
            w, h = probe.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                return (
                    None,
                    None,
                    f"'{file_name}' is too small ({w}×{h} px). Minimum dimension is {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px.",
                )
            if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                return (
                    None,
                    None,
                    f"'{file_name}' is too large ({w}×{h} px). Maximum supported is {MAX_IMAGE_DIM}×{MAX_IMAGE_DIM} px.",
                )
            loaded = probe.copy()
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            None,
            None,
            f"'{file_name}' appears to be corrupted or not a valid image file.",
        )

    meta = {
        "name": file_name,
        "format": original_format,
        "mode": original_mode,
        "width": w,
        "height": h,
        "size_kb": round(len(raw_bytes) / 1024.0, 2),
        "raw_bytes": raw_bytes,
    }
    return loaded, meta, None


def run_cv_pipeline(
    image: Image.Image,
    gaussian_kernel: int = 5,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: int = 8,
    morph_kernel_size: int = 3,
    open_iterations: int = 2,
    erode_iterations: int = 0,
    dilate_iterations: int = 1,
) -> dict[str, Any]:
    """Run OpenCV preprocessing & segmentation returning EVERY intermediate stage.

    Default parameters match the exact original App/streamlit_app.py pipeline:
      gaussian_kernel=5, clahe_clip_limit=2.0, clahe_tile_grid=8,
      morph_kernel_size=3, open_iterations=2, erode_iterations=0, dilate_iterations=1.
    """
    # Ensure odd positive kernel sizes
    g_k = max(3, int(gaussian_kernel))
    if g_k % 2 == 0:
        g_k += 1
    m_k = max(3, int(morph_kernel_size))
    if m_k % 2 == 0:
        m_k += 1
    tile = max(2, int(clahe_tile_grid))

    img_rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (g_k, g_k), 0)

    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_limit), tileGridSize=(tile, tile))
    clahe_gray = clahe.apply(blurred)

    otsu_threshold, otsu_mask = cv2.threshold(
        clahe_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = np.ones((m_k, m_k), np.uint8)
    mask = otsu_mask.copy()
    if open_iterations > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=int(open_iterations))
    if erode_iterations > 0:
        mask = cv2.erode(mask, kernel, iterations=int(erode_iterations))
    if dilate_iterations > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=int(dilate_iterations))

    segmented = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
    fg_ratio = float(np.count_nonzero(mask)) / float(mask.size) * 100.0

    # Extra standalone erosion/dilation previews for the lab page
    eroded_preview = cv2.erode(otsu_mask, kernel, iterations=max(1, int(erode_iterations) or 1))
    dilated_preview = cv2.dilate(otsu_mask, kernel, iterations=max(1, int(dilate_iterations) or 1))

    return {
        "original": Image.fromarray(img_rgb),
        "grayscale": Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)),
        "gaussian": Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)),
        "clahe": Image.fromarray(cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2RGB)),
        "otsu_mask": Image.fromarray(cv2.cvtColor(otsu_mask, cv2.COLOR_GRAY2RGB)),
        "eroded_preview": Image.fromarray(cv2.cvtColor(eroded_preview, cv2.COLOR_GRAY2RGB)),
        "dilated_preview": Image.fromarray(cv2.cvtColor(dilated_preview, cv2.COLOR_GRAY2RGB)),
        "morph_mask": Image.fromarray(cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)),
        "segmented": Image.fromarray(segmented),
        "otsu_threshold": float(otsu_threshold),
        "foreground_pct": round(fg_ratio, 2),
        "params": {
            "gaussian_kernel": g_k,
            "clahe_clip_limit": float(clahe_clip_limit),
            "clahe_tile_grid": tile,
            "morph_kernel_size": m_k,
            "open_iterations": int(open_iterations),
            "erode_iterations": int(erode_iterations),
            "dilate_iterations": int(dilate_iterations),
        },
    }


def build_side_by_side_comparison(img_left: Image.Image, img_right: Image.Image, split_ratio: float = 0.5) -> Image.Image:
    """Create a crisp interactive split-wipe comparison image."""
    left = np.array(img_left.convert("RGB"))
    right_pil = img_right.convert("RGB").resize((left.shape[1], left.shape[0]))
    right = np.array(right_pil)
    split_x = int(np.clip(split_ratio, 0.0, 1.0) * left.shape[1])
    combined = right.copy()
    combined[:, :split_x] = left[:, :split_x]
    # Crisp teal divider line
    x0 = max(0, split_x - 1)
    x1 = min(left.shape[1], split_x + 1)
    combined[:, x0:x1] = (14, 165, 233)
    return Image.fromarray(combined)


def apply_zoom(image: Image.Image, zoom_factor: float = 1.0) -> Image.Image:
    """Center-crop zoom for detailed MRI inspection."""
    zoom = max(1.0, min(float(zoom_factor), 3.0))
    if zoom <= 1.01:
        return image
    w, h = image.size
    crop_w = int(round(w / zoom))
    crop_h = int(round(h / zoom))
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.BICUBIC)


def apply_display_adjustments(image: Image.Image, brightness: float = 1.0, contrast: float = 1.0) -> Image.Image:
    """Display-only brightness/contrast adjustment (never affects CNN inference input)."""
    out = image.convert("RGB")
    if abs(float(brightness) - 1.0) > 0.01:
        out = ImageEnhance.Brightness(out).enhance(max(0.2, min(float(brightness), 2.5)))
    if abs(float(contrast) - 1.0) > 0.01:
        out = ImageEnhance.Contrast(out).enhance(max(0.2, min(float(contrast), 2.5)))
    return out


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
