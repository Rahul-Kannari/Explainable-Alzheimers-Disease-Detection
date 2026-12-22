"""Phase 2 Flagship Explainable AI Studio (dedicated dark imaging canvas, reset & expanded view)."""

from __future__ import annotations

import streamlit as st

from components.charts import chart_probability_distribution
from components.ui_cards import render_canvas_header, render_disclaimer_banner, render_info_banner, render_page_header
from utils.constants import ALLOWED_EXTENSIONS, CLASSES, GRADCAM_COLORMAPS, GRADCAM_DISCLAIMER
from utils.image_utils import build_side_by_side_comparison, image_to_png_bytes, validate_and_load_image
from utils.model_utils import compute_gradcam_heatmap, predict_mri, render_gradcam_visuals


def _reset_xai_controls(default_label: str) -> None:
    st.session_state["xai_target_class"] = default_label
    st.session_state["xai_opacity"] = 0.40
    st.session_state["xai_cmap"] = "jet"
    st.session_state["xai_contours"] = True
    st.session_state["xai_thresh"] = 150
    st.session_state["xai_split"] = 0.50
    st.session_state["xai_expanded"] = False


def render_explainable_ai(model, is_dark: bool) -> None:
    render_page_header(
        "Attribution & Interpretability Studio",
        "Explainable AI Studio",
        "Examine regions influencing App/model.h5 predictions across a dedicated dark imaging canvas "
        "with adjustable opacity, colormaps, contour thresholds, target class selection, and expanded view.",
    )

    if model is None:
        st.error("Trained model (`App/model.h5`) could not be loaded.")
        return

    uploaded = st.file_uploader(
        "Upload brain MRI scan (or reuse the active scan from Single MRI Analysis)",
        type=ALLOWED_EXTENSIONS,
        key="xai_uploader",
    )
    if uploaded is not None:
        img, meta, err = validate_and_load_image(uploaded)
        if err or img is None or meta is None:
            st.error(err or "Invalid image file.")
            return
        st.session_state["shared_image"] = img
        st.session_state["shared_meta"] = meta
    else:
        img = st.session_state.get("shared_image")
        meta = st.session_state.get("shared_meta")

    if img is None:
        render_info_banner("Upload a JPG, JPEG, or PNG MRI scan above (or analyze one in Single MRI Analysis) to open the Grad-CAM Studio.")
        render_disclaimer_banner()
        return

    # Cache CNN prediction per image so slider updates trigger zero repeated inference
    img_sig = f"{meta['name']}_{len(meta['raw_bytes'])}"
    if st.session_state.get("xai_pred_sig") != img_sig:
        with st.spinner("Running CNN prediction for Grad-CAM..."):
            pred = predict_mri(model, img)
        st.session_state["xai_pred_sig"] = img_sig
        st.session_state["xai_pred"] = pred
        st.session_state["xai_hm_cache"] = {}
        _reset_xai_controls(pred["predicted_label"])
    pred = st.session_state["xai_pred"]

    # Ensure defaults initialized cleanly
    st.session_state.setdefault("xai_target_class", pred["predicted_label"])
    st.session_state.setdefault("xai_opacity", 0.40)
    st.session_state.setdefault("xai_cmap", "jet")
    st.session_state.setdefault("xai_contours", True)
    st.session_state.setdefault("xai_thresh", 150)
    st.session_state.setdefault("xai_split", 0.50)
    st.session_state.setdefault("xai_expanded", False)

    # Compact interactive control toolbar
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.3, 1.0, 0.9, 1.0, 0.8])
        with c1:
            target_label = st.selectbox("Target Class", options=CLASSES, key="xai_target_class")
        with c2:
            alpha = st.slider("Heatmap Opacity", 0.05, 0.95, step=0.05, key="xai_opacity")
        with c3:
            cmap_name = st.selectbox("Colormap", options=GRADCAM_COLORMAPS, key="xai_cmap")
        with c4:
            contour_thresh = st.slider("Contour Threshold", 50, 240, step=5, key="xai_thresh", disabled=not st.session_state["xai_contours"])
        with c5:
            show_contours = st.toggle("Contours", key="xai_contours")

        a1, a2, a3, _ = st.columns([1.3, 0.9, 0.9, 1.9])
        with a1:
            split_pos = st.slider("Split Divider", 0.0, 1.0, step=0.05, key="xai_split")
        with a2:
            expanded = st.toggle("Expanded View", key="xai_expanded")
        with a3:
            if st.button("Reset Controls", width="stretch"):
                _reset_xai_controls(pred["predicted_label"])
                st.rerun()

    # Cached heatmap per (image, target_class)
    target_idx = CLASSES.index(target_label)
    hm_cache = st.session_state.setdefault("xai_hm_cache", {})
    if target_idx not in hm_cache:
        with st.spinner(f"Computing Grad-CAM for '{target_label}'..."):
            hm, last_conv, gerr = compute_gradcam_heatmap(model, pred["input_tensor"], target_idx)
        hm_cache[target_idx] = (hm, last_conv, gerr)
    heatmap, last_conv, gerr = hm_cache[target_idx]

    if gerr or heatmap is None:
        st.error(gerr or "Grad-CAM heatmap could not be computed.")
        return

    visuals = render_gradcam_visuals(
        img,
        heatmap,
        alpha=alpha,
        colormap_name=cmap_name,
        show_contours=show_contours,
        contour_threshold=contour_thresh,
    )
    active_overlay = visuals["contoured"] if show_contours else visuals["overlay"]

    # Large Dark Imaging Canvas (side-by-side Original vs. Heatmap/Overlay, or Fullscreen Expanded View)
    if expanded:
        render_canvas_header(
            f"Expanded Comparison Canvas • {target_label}",
            f"Layer: {last_conv} | Opacity: {alpha:.2f} | Regions: {visuals['contour_count'] if show_contours else 0}",
        )
        with st.container(border=True):
            st.image(build_side_by_side_comparison(img.convert("RGB"), active_overlay, split_pos), width="stretch")
    else:
        left_c, right_c = st.columns(2, gap="medium")
        with left_c:
            render_canvas_header("Original Brain MRI", f"{meta['name']} • {meta['width']}×{meta['height']} px")
            with st.container(border=True):
                st.image(img.convert("RGB"), width="stretch")
        with right_c:
            render_canvas_header(
                f"Grad-CAM Overlay • {target_label}",
                f"Layer: {last_conv} | α={alpha:.2f} | {cmap_name}" + (f" | {visuals['contour_count']} contour(s)" if show_contours else ""),
            )
            with st.container(border=True):
                st.image(active_overlay, width="stretch")

    st.markdown("")
    bottom_l, bottom_m, bottom_r = st.columns([0.95, 0.95, 1.4], gap="medium")
    with bottom_l:
        render_canvas_header("Standalone Heatmap", f"Colormap: {cmap_name}")
        with st.container(border=True):
            st.image(visuals["heatmap_only"], width="stretch")
    with bottom_m:
        render_canvas_header("Interactive Split Wipe", f"Divider: {int(split_pos*100)}%")
        with st.container(border=True):
            st.image(build_side_by_side_comparison(img.convert("RGB"), active_overlay, split_pos), width="stretch")
    with bottom_r:
        st.plotly_chart(chart_probability_distribution(pred["probabilities"], is_dark=is_dark), width="stretch")
        stem = meta["name"].rsplit(".", 1)[0]
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Heatmap (PNG)",
            data=image_to_png_bytes(visuals["heatmap_only"]),
            file_name=f"{stem}_gradcam_{target_label.replace(' ', '_').lower()}.png",
            mime="image/png",
            width="stretch",
        )
        dl2.download_button(
            "Download Overlay (PNG)",
            data=image_to_png_bytes(active_overlay),
            file_name=f"{stem}_overlay_{target_label.replace(' ', '_').lower()}.png",
            mime="image/png",
            width="stretch",
        )

    render_info_banner(GRADCAM_DISCLAIMER)
    render_disclaimer_banner()
