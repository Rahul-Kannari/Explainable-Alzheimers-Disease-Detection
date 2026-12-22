"""Explainable AI Lab: interactive Grad-CAM heatmap, colormap, opacity, contour & target class explorer."""

from __future__ import annotations

import streamlit as st

from components.charts import chart_probability_distribution
from components.ui_cards import render_disclaimer_banner, render_info_banner, render_page_header
from utils.constants import ALLOWED_EXTENSIONS, CLASSES, GRADCAM_COLORMAPS, GRADCAM_DISCLAIMER
from utils.image_utils import build_side_by_side_comparison, image_to_png_bytes, validate_and_load_image
from utils.model_utils import compute_gradcam_heatmap, predict_mri, render_gradcam_visuals


def render_explainable_ai(model, is_dark: bool) -> None:
    render_page_header(
        "Model Interpretability",
        "Explainable AI (Grad-CAM) Studio",
        "Inspect which spatial regions influence App/model.h5 predictions across any target class "
        "using interactive opacity, colormap, contour threshold, and side-by-side comparison controls.",
    )

    if model is None:
        st.error("Trained model (`App/model.h5`) could not be loaded.")
        return

    uploaded = st.file_uploader(
        "Upload an MRI image (or reuse the active scan from Single MRI Analysis)",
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
        render_info_banner("Upload a brain MRI image above (or analyze one in Single MRI Analysis first) to explore interactive Grad-CAM visualizations.")
        render_disclaimer_banner()
        return

    # Cache CNN prediction per image signature so slider moves NEVER re-run model.predict()
    img_sig = f"{meta['name']}_{len(meta['raw_bytes'])}"
    if st.session_state.get("xai_pred_sig") != img_sig:
        with st.spinner("Running CNN prediction for Grad-CAM..."):
            pred = predict_mri(model, img)
        st.session_state["xai_pred_sig"] = img_sig
        st.session_state["xai_pred"] = pred
        st.session_state["xai_hm_cache"] = {}
    pred = st.session_state["xai_pred"]

    # Controls column + Visualization column
    ctrl_col, vis_col = st.columns([1.0, 2.55])
    with ctrl_col:
        with st.container(border=True):
            st.markdown("#### Grad-CAM Controls")
            default_idx = pred["predicted_index"]
            target_label = st.selectbox(
                "Target Classification Class",
                options=CLASSES,
                index=default_idx,
                help="Inspect regions influencing either the predicted class or any alternative class.",
            )
            target_idx = CLASSES.index(target_label)
            alpha = st.slider("Heatmap Opacity", 0.05, 0.95, 0.40, 0.05)
            cmap_name = st.selectbox("Colormap", options=GRADCAM_COLORMAPS, index=0)
            show_contours = st.toggle("Show Contour Highlighting", value=True)
            contour_thresh = st.slider("Contour Threshold (0–255)", 50, 240, 150, 5, disabled=not show_contours)
            split_pos = st.slider("Comparison Split", 0.0, 1.0, 0.5, 0.05)

            st.caption(
                f"Predicted: **{pred['predicted_label']}** ({pred['confidence']:.2f}%)\n\n"
                f"Viewing attribution for: **{target_label}** ({pred['probabilities'][target_label]*100:.2f}%)"
            )

    # Cache heatmap per (image, target_class) so colormap/opacity/threshold updates are instant!
    hm_cache = st.session_state.setdefault("xai_hm_cache", {})
    if target_idx not in hm_cache:
        with st.spinner(f"Computing Grad-CAM for '{target_label}'..."):
            hm, last_conv, gerr = compute_gradcam_heatmap(model, pred["input_tensor"], target_idx)
        hm_cache[target_idx] = (hm, last_conv, gerr)
    heatmap, last_conv, gerr = hm_cache[target_idx]

    with vis_col:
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

        v1, v2, v3, v4 = st.columns(4)
        v1.image(img.convert("RGB"), caption="1. Original MRI", width="stretch")
        v2.image(visuals["heatmap_only"], caption=f"2. Heatmap ({cmap_name})", width="stretch")
        v3.image(visuals["overlay"], caption=f"3. Superimposed (α={alpha:.2f})", width="stretch")
        v4.image(
            visuals["contoured"],
            caption=f"4. Contours ({visuals['contour_count']} region(s))" if show_contours else "4. Contours Hidden",
            width="stretch",
        )

        comp_col, prob_col = st.columns([1.05, 1.15])
        with comp_col:
            wiped = build_side_by_side_comparison(img.convert("RGB"), visuals["contoured"], split_ratio=split_pos)
            st.image(wiped, caption=f"Side-by-Side Split: Original vs. Contoured ({last_conv})", width="stretch")
        with prob_col:
            st.plotly_chart(chart_probability_distribution(pred["probabilities"], is_dark=is_dark), width="stretch")

        stem = meta["name"].rsplit(".", 1)[0]
        dl1, dl2, _ = st.columns([1.3, 1.4, 1.2])
        with dl1:
            st.download_button(
                "Download Heatmap (PNG)",
                data=image_to_png_bytes(visuals["heatmap_only"]),
                file_name=f"{stem}_gradcam_{target_label.replace(' ', '_').lower()}.png",
                mime="image/png",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Download Overlay (PNG)",
                data=image_to_png_bytes(visuals["contoured"]),
                file_name=f"{stem}_overlay_{target_label.replace(' ', '_').lower()}.png",
                mime="image/png",
                width="stretch",
            )

    render_info_banner(GRADCAM_DISCLAIMER)
    render_disclaimer_banner()
