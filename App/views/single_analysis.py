"""Phase 2 Professional MRI Workstation (Single MRI Analysis)."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from components.charts import chart_probability_distribution
from components.ui_cards import (
    render_canvas_header,
    render_disclaimer_banner,
    render_info_banner,
    render_page_header,
    render_prediction_card,
)
from utils.constants import ALLOWED_EXTENSIONS, GRADCAM_DISCLAIMER, MAX_FILE_SIZE_MB
from utils.image_utils import (
    apply_display_adjustments,
    apply_zoom,
    build_side_by_side_comparison,
    image_to_png_bytes,
    run_cv_pipeline,
    validate_and_load_image,
)
from utils.metrics_utils import load_evaluation_report
from utils.model_utils import compute_gradcam_heatmap, predict_mri, render_gradcam_visuals
from utils.report_utils import (
    build_probabilities_csv,
    build_single_pdf_report,
    build_single_summary_json,
)

STAGE_OPTIONS = [
    "Original MRI",
    "Preprocessed (CLAHE)",
    "Grayscale",
    "Gaussian Blur",
    "Otsu Threshold Mask",
    "Morphological Mask",
    "Brain Segmentation",
    "Grad-CAM Heatmap",
    "Contour Overlay",
]


def _record_history(filename: str, mode: str, pred: dict) -> None:
    hist = st.session_state.setdefault("analysis_history", [])
    hist.append(
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Mode": mode,
            "Filename": filename,
            "Prediction": pred["predicted_label"],
            "Confidence (%)": round(pred["confidence"], 2),
            "Latency (ms)": round(pred["inference_time_ms"], 1),
        }
    )


def render_single_analysis(model, is_dark: bool) -> None:
    render_page_header(
        "Dedicated MRI Workstation",
        "Single MRI Analysis",
        "Upload a brain MRI scan into the central imaging viewer, switch across 9 processing and "
        "explainability stages, adjust display parameters safely, and export research reports.",
    )

    if model is None:
        st.error("Trained model (`App/model.h5`) could not be loaded. Verify `App/model.h5` exists.")
        return

    reset_counter = st.session_state.get("single_reset_counter", 0)
    up_col, ctrl_col = st.columns([1.85, 1.0])
    with up_col:
        uploaded = st.file_uploader(
            f"Drop brain MRI scan (JPG, JPEG, PNG — max {MAX_FILE_SIZE_MB} MB)",
            type=ALLOWED_EXTENSIONS,
            accept_multiple_files=False,
            key=f"single_uploader_{reset_counter}",
        )
    with ctrl_col:
        st.markdown("")
        b1, b2 = st.columns(2)
        with b1:
            analyze_clicked = st.button("Analyze MRI", type="primary", width="stretch", disabled=uploaded is None)
        with b2:
            if st.button("Reset", width="stretch"):
                st.session_state.pop("single_result", None)
                st.session_state.pop("single_active_sig", None)
                st.session_state["single_reset_counter"] = reset_counter + 1
                st.rerun()

    if uploaded is None:
        st.session_state.pop("single_result", None)
        render_info_banner("Upload a JPG, JPEG, or PNG MRI scan to activate the imaging workstation. Scans stay in memory only.")
        render_disclaimer_banner()
        return

    image, meta, err = validate_and_load_image(uploaded)
    if err or image is None or meta is None:
        st.error(err or "Invalid image file.")
        return

    file_sig = f"{meta['name']}_{len(meta['raw_bytes'])}"
    if st.session_state.get("single_active_sig") != file_sig:
        st.session_state["single_active_sig"] = file_sig
        st.session_state.pop("single_result", None)

    st.session_state["shared_image"] = image
    st.session_state["shared_meta"] = meta

    # Auto-analyze only when user clicks Analyze MRI
    if analyze_clicked:
        prog = st.progress(0, text="Running OpenCV preprocessing & segmentation...")
        with st.spinner("Analyzing brain MRI..."):
            cv_res = run_cv_pipeline(image)
            prog.progress(35, text="Running CNN inference (App/model.h5)...")
            pred = predict_mri(model, image)
            prog.progress(72, text="Computing Grad-CAM heatmap & contours...")
            heatmap, last_conv, gcam_err = compute_gradcam_heatmap(model, pred["input_tensor"], pred["predicted_index"])
            prog.progress(100, text="Analysis complete.")
            st.session_state["single_result"] = {
                "meta": meta,
                "cv": cv_res,
                "pred": pred,
                "heatmap": heatmap,
                "last_conv": last_conv,
                "gcam_err": gcam_err,
            }
            _record_history(meta["name"], "Single", pred)
        prog.empty()

    result = st.session_state.get("single_result")

    # Workstation layout: Central MRI Viewer (left, large) + Compact Prediction Panel (right)
    viewer_col, panel_col = st.columns([1.62, 1.0], gap="large")

    with viewer_col:
        # Interactive Stage Selector
        available_stages = STAGE_OPTIONS if result else STAGE_OPTIONS[:7]
        stage = st.selectbox("Imaging Stage Selector", options=available_stages, index=0 if not result else 8, key="ws_stage_select")

        # Interactive Analysis Toolbar (display-only; never alters CNN inference input!)
        with st.container(border=True):
            t1, t2, t3, t4 = st.columns(4)
            with t1:
                zoom = st.slider("Zoom", 1.0, 3.0, 1.0, 0.1, key="ws_zoom")
            with t2:
                brightness = st.slider("Brightness", 0.5, 1.8, 1.0, 0.05, key="ws_bright")
            with t3:
                contrast = st.slider("Contrast", 0.5, 1.8, 1.0, 0.05, key="ws_contrast")
            with t4:
                hm_opacity = st.slider("Heatmap Opacity", 0.05, 0.95, 0.40, 0.05, key="ws_opacity", disabled=(result is None))

            m1, m2, m3 = st.columns([1.25, 1.15, 0.9])
            with m1:
                view_mode = st.radio("Viewer Mode", ["Single Canvas", "Split Compare"], horizontal=True, key="ws_mode")
            with m2:
                split_ratio = st.slider("Original vs. Stage Split", 0.0, 1.0, 0.5, 0.05, key="ws_split", disabled=(view_mode != "Split Compare"))
            with m3:
                st.markdown("")
                show_contours = st.toggle("Contours", value=True, key="ws_contours", disabled=(result is None))

        # Compute stage image on demand (fast CPU ops; ZERO repeated CNN inference!)
        cv_res = result["cv"] if result else run_cv_pipeline(image)
        gcam_vis = None
        if result and result["heatmap"] is not None:
            gcam_vis = render_gradcam_visuals(
                image,
                result["heatmap"],
                alpha=hm_opacity,
                colormap_name="jet",
                show_contours=show_contours,
                contour_threshold=150,
            )

        stage_map = {
            "Original MRI": cv_res["original"],
            "Preprocessed (CLAHE)": cv_res["clahe"],
            "Grayscale": cv_res["grayscale"],
            "Gaussian Blur": cv_res["gaussian"],
            "Otsu Threshold Mask": cv_res["otsu_mask"],
            "Morphological Mask": cv_res["morph_mask"],
            "Brain Segmentation": cv_res["segmented"],
        }
        if gcam_vis:
            stage_map["Grad-CAM Heatmap"] = gcam_vis["heatmap_only"]
            stage_map["Contour Overlay"] = gcam_vis["contoured"] if show_contours else gcam_vis["overlay"]

        selected_img = stage_map.get(stage, cv_res["original"])
        disp_left = apply_zoom(apply_display_adjustments(cv_res["original"], brightness, contrast), zoom)
        disp_right = apply_zoom(apply_display_adjustments(selected_img, brightness, contrast), zoom)

        render_canvas_header(
            f"Viewport • {stage}",
            f"{meta['width']}×{meta['height']} px | {meta['format']} | Zoom {zoom:.1f}×",
        )
        with st.container(border=True):
            if view_mode == "Split Compare":
                st.image(build_side_by_side_comparison(disp_left, disp_right, split_ratio), width="stretch")
                st.caption(f"Split view: Original MRI (left) vs. {stage} (right). Display controls do NOT alter CNN inference.")
            else:
                st.image(disp_right, width="stretch")
                st.caption(f"{meta['name']} • Display controls (zoom/brightness/contrast) affect visualization only.")

    with panel_col:
        # Compact zero-truncation file metadata bar
        st.markdown(
            f"""
            <div class="toolbar-strip">
                <strong>Scan:</strong> {meta['width']}×{meta['height']} px &nbsp;&bull;&nbsp;
                <strong>Format:</strong> {meta['format']} / {meta['mode']} &nbsp;&bull;&nbsp;
                <strong>Size:</strong> {meta['size_kb']:.1f} KB
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not result:
            render_info_banner("Click 'Analyze MRI' above to run 4-class CNN prediction, Grad-CAM explainability, and enable report downloads.")
        else:
            pred = result["pred"]
            render_prediction_card(pred, filename=meta["name"])
            if result["gcam_err"]:
                st.warning(result["gcam_err"])
            st.plotly_chart(chart_probability_distribution(pred["probabilities"], is_dark=is_dark), width="stretch")

            # Compact download controls
            eval_data, _ = load_evaluation_report()
            eval_acc = eval_data["evaluation_app_preprocessing"]["accuracy"] * 100 if eval_data and "evaluation_app_preprocessing" in eval_data else None
            stem = meta["name"].rsplit(".", 1)[0]

            with st.expander("Downloads & Research Reports", expanded=True):
                d1, d2 = st.columns(2)
                d1.download_button("Summary (JSON)", build_single_summary_json(meta, pred), f"{stem}_summary.json", "application/json", width="stretch")
                d2.download_button("Probabilities (CSV)", build_probabilities_csv(pred), f"{stem}_probs.csv", "text/csv", width="stretch")
                d3, d4 = st.columns(2)
                d3.download_button("Segmented (PNG)", image_to_png_bytes(cv_res["segmented"]), f"{stem}_segmented.png", "image/png", width="stretch")
                if gcam_vis:
                    d4.download_button("Grad-CAM (PNG)", image_to_png_bytes(gcam_vis["contoured"]), f"{stem}_gradcam.png", "image/png", width="stretch")
                pdf_bytes = build_single_pdf_report(meta, pred, eval_accuracy_pct=eval_acc)
                if pdf_bytes:
                    st.download_button("Research Report (PDF)", pdf_bytes, f"{stem}_report.pdf", "application/pdf", width="stretch")

    # Expandable preprocessing & stage strip
    with st.expander("All Preprocessing & Segmentation Stages", expanded=False):
        s_cols = st.columns(4)
        s_cols[0].image(cv_res["original"], caption="Original RGB", width="stretch")
        s_cols[1].image(cv_res["grayscale"], caption="Grayscale", width="stretch")
        s_cols[2].image(cv_res["gaussian"], caption="Gaussian Blur (5×5)", width="stretch")
        s_cols[3].image(cv_res["clahe"], caption="CLAHE (2.0, 8×8)", width="stretch")
        s2_cols = st.columns(3)
        s2_cols[0].image(cv_res["otsu_mask"], caption=f"Otsu Mask (t*={cv_res['otsu_threshold']:.1f})", width="stretch")
        s2_cols[1].image(cv_res["morph_mask"], caption=f"Morph Mask ({cv_res['foreground_pct']:.1f}% fg)", width="stretch")
        s2_cols[2].image(cv_res["segmented"], caption="Segmented Brain", width="stretch")
        st.caption("CNN inference preserves the verified pipeline: RGB conversion → 128×128 resize → divide by 255.0.")

    if result:
        render_info_banner(GRADCAM_DISCLAIMER)
    render_disclaimer_banner()
