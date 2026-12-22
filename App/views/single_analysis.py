"""Single MRI Analysis: upload, validate, visualize full pipeline, CNN prediction, Grad-CAM, downloads."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from components.charts import chart_probability_distribution
from components.ui_cards import (
    render_disclaimer_banner,
    render_info_banner,
    render_page_header,
    render_prediction_card,
)
from utils.constants import ALLOWED_EXTENSIONS, GRADCAM_DISCLAIMER, MAX_FILE_SIZE_MB
from utils.image_utils import (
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
        "Diagnostic Prototype Workspace",
        "Single MRI Analysis",
        "Upload a single brain MRI slice to inspect all OpenCV preprocessing & segmentation stages, "
        "run 4-class CNN classification, explore Grad-CAM contours, and export research reports.",
    )

    if model is None:
        st.error("Trained model (`App/model.h5`) could not be loaded. Check that the file exists in `App/`.")
        return

    # Uploader with dynamic reset key
    reset_counter = st.session_state.get("single_reset_counter", 0)
    uploaded = st.file_uploader(
        f"Drag and drop a brain MRI image (JPG, JPEG, PNG — max {MAX_FILE_SIZE_MB} MB)",
        type=ALLOWED_EXTENSIONS,
        accept_multiple_files=False,
        key=f"single_uploader_{reset_counter}",
    )

    if uploaded is None:
        st.session_state.pop("single_result", None)
        render_info_banner("Upload a JPG, JPEG, or PNG brain MRI image to begin. Images remain in memory during this session only.")
        render_disclaimer_banner()
        return

    image, meta, err = validate_and_load_image(uploaded)
    if err or image is None or meta is None:
        st.error(err or "Invalid image file.")
        return

    # Track active file key so switching uploads resets stale results cleanly
    file_sig = f"{meta['name']}_{len(meta['raw_bytes'])}"
    if st.session_state.get("single_active_sig") != file_sig:
        st.session_state["single_active_sig"] = file_sig
        st.session_state.pop("single_result", None)

    # Keep active MRI available for Image Processing Lab & Explainable AI pages
    st.session_state["shared_image"] = image
    st.session_state["shared_meta"] = meta

    # Preview + File Info + Action Buttons
    p_col, info_col = st.columns([1.0, 1.4])
    with p_col:
        st.image(image.convert("RGB"), caption="Uploaded MRI Preview", width="stretch")
    with info_col:
        st.markdown("#### File Information")
        m1, m2, m3 = st.columns(3)
        m1.metric("Dimensions", f"{meta['width']} × {meta['height']}")
        m2.metric("Format / Mode", f"{meta['format']} / {meta['mode']}")
        m3.metric("File Size", f"{meta['size_kb']:.1f} KB")
        st.caption(f"Filename: `{meta['name']}`")

        btn_col1, btn_col2, _ = st.columns([1.15, 0.9, 1.2])
        with btn_col1:
            analyze_clicked = st.button("Analyze MRI", type="primary", width="stretch")
        with btn_col2:
            if st.button("Reset Analysis", width="stretch"):
                st.session_state.pop("single_result", None)
                st.session_state.pop("single_active_sig", None)
                st.session_state["single_reset_counter"] = reset_counter + 1
                st.rerun()

    if analyze_clicked:
        prog = st.progress(0, text="Preparing image and running OpenCV pipeline...")
        with st.spinner("Analyzing brain MRI..."):
            cv_res = run_cv_pipeline(image)
            prog.progress(35, text="Running CNN inference (App/model.h5)...")
            pred = predict_mri(model, image)
            prog.progress(70, text="Computing Grad-CAM heatmap and red contours...")
            heatmap, last_conv, gcam_err = compute_gradcam_heatmap(model, pred["input_tensor"], pred["predicted_index"])
            gcam_vis = None
            if heatmap is not None:
                gcam_vis = render_gradcam_visuals(image, heatmap, alpha=0.4, colormap_name="jet", show_contours=True, contour_threshold=150)
            prog.progress(100, text="Analysis complete.")
            st.session_state["single_result"] = {
                "meta": meta,
                "cv": cv_res,
                "pred": pred,
                "heatmap": heatmap,
                "last_conv": last_conv,
                "gcam_err": gcam_err,
                "gcam_vis": gcam_vis,
            }
            _record_history(meta["name"], "Single", pred)
        prog.empty()

    result = st.session_state.get("single_result")
    if not result:
        render_disclaimer_banner()
        return

    pred = result["pred"]
    cv_res = result["cv"]
    gcam_vis = result["gcam_vis"]
    gcam_err = result["gcam_err"]

    st.markdown("---")
    res_left, res_right = st.columns([1.05, 1.15])
    with res_left:
        render_prediction_card(pred, filename=meta["name"])
    with res_right:
        st.plotly_chart(chart_probability_distribution(pred["probabilities"], is_dark=is_dark), width="stretch")

    if gcam_err:
        st.warning(gcam_err)

    # Organized Tabs for all required visual stages
    tab_overview, tab_pre, tab_seg, tab_xai, tab_compare, tab_export = st.tabs(
        [
            "Key Views",
            "Preprocessing Stages",
            "Segmentation Masks",
            "Grad-CAM & Contours",
            "Compare & Zoom",
            "Downloads & Reports",
        ]
    )

    with tab_overview:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(cv_res["original"], caption="Original MRI", width="stretch")
        with c2:
            st.image(cv_res["clahe"], caption="CLAHE Enhanced", width="stretch")
        with c3:
            st.image(cv_res["segmented"], caption="Segmented Brain", width="stretch")
        with c4:
            if gcam_vis:
                st.image(gcam_vis["contoured"], caption="Grad-CAM + Red Contours", width="stretch")
            else:
                st.info("Grad-CAM overlay unavailable.")

    with tab_pre:
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.image(cv_res["original"], caption="1. Original RGB", width="stretch")
        with p2:
            st.image(cv_res["grayscale"], caption="2. Grayscale", width="stretch")
        with p3:
            st.image(cv_res["gaussian"], caption="3. Gaussian Blur (5×5)", width="stretch")
        with p4:
            st.image(cv_res["clahe"], caption="4. CLAHE (2.0, 8×8)", width="stretch")
        st.caption(
            "Visualization branch only: these OpenCV steps highlight anatomy for inspection. "
            "CNN inference uses RGB → 128×128 resize → / 255.0."
        )

    with tab_seg:
        s1, s2, s3 = st.columns(3)
        with s1:
            st.image(cv_res["otsu_mask"], caption=f"Otsu Threshold Mask (t*={cv_res['otsu_threshold']:.1f})", width="stretch")
        with s2:
            st.image(cv_res["morph_mask"], caption=f"Morphological Mask ({cv_res['foreground_pct']:.1f}% foreground)", width="stretch")
        with s3:
            st.image(cv_res["segmented"], caption="Segmented Brain (Bitwise AND)", width="stretch")
        st.caption("Intensity-based foreground mask (not a clinically verified lesion or disease region).")

    with tab_xai:
        if gcam_vis:
            x1, x2, x3 = st.columns(3)
            with x1:
                st.image(cv_res["original"], caption="Original MRI", width="stretch")
            with x2:
                st.image(gcam_vis["heatmap_only"], caption=f"Grad-CAM Heatmap ({result['last_conv']})", width="stretch")
            with x3:
                st.image(gcam_vis["contoured"], caption=f"Overlay + Red Contours ({gcam_vis['contour_count']} regions)", width="stretch")
        render_info_banner(GRADCAM_DISCLAIMER)

    with tab_compare:
        comp_choices = {
            "CLAHE Enhanced": cv_res["clahe"],
            "Segmented Brain": cv_res["segmented"],
            "Otsu Mask": cv_res["otsu_mask"],
            "Morphological Mask": cv_res["morph_mask"],
        }
        if gcam_vis:
            comp_choices["Grad-CAM + Contours"] = gcam_vis["contoured"]
            comp_choices["Grad-CAM Overlay"] = gcam_vis["overlay"]

        ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1.0, 1.0])
        with ctrl1:
            target_key = st.selectbox("Compare Original vs.", list(comp_choices.keys()), key="single_comp_target")
        with ctrl2:
            split_ratio = st.slider("Split Divider Position", 0.0, 1.0, 0.5, 0.05, key="single_split_slider")
        with ctrl3:
            zoom_factor = st.slider("Zoom Level", 1.0, 3.0, 1.0, 0.1, key="single_zoom_slider")

        left_z = apply_zoom(cv_res["original"], zoom_factor)
        right_z = apply_zoom(comp_choices[target_key], zoom_factor)
        wiped = build_side_by_side_comparison(left_z, right_z, split_ratio=split_ratio)
        zc1, zc2 = st.columns([1.15, 1.0])
        with zc1:
            st.image(wiped, caption=f"Split View: Original (left) vs. {target_key} (right) | Zoom {zoom_factor:.1f}×", width="stretch")
        with zc2:
            st.image(right_z, caption=f"Zoomed View: {target_key} ({zoom_factor:.1f}×)", width="stretch")

    with tab_export:
        eval_data, _ = load_evaluation_report()
        eval_acc = eval_data["evaluation_app_preprocessing"]["accuracy"] * 100 if eval_data and "evaluation_app_preprocessing" in eval_data else None
        stem = meta["name"].rsplit(".", 1)[0]

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "Prediction Summary (JSON)",
                data=build_single_summary_json(meta, pred),
                file_name=f"{stem}_summary.json",
                mime="application/json",
                width="stretch",
            )
            st.download_button(
                "Class Probabilities (CSV)",
                data=build_probabilities_csv(pred),
                file_name=f"{stem}_probabilities.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Original Image (PNG)",
                data=image_to_png_bytes(cv_res["original"]),
                file_name=f"{stem}_original.png",
                mime="image/png",
                width="stretch",
            )
            st.download_button(
                "Segmented Brain (PNG)",
                data=image_to_png_bytes(cv_res["segmented"]),
                file_name=f"{stem}_segmented.png",
                mime="image/png",
                width="stretch",
            )
        with d3:
            if gcam_vis:
                st.download_button(
                    "Grad-CAM Heatmap (PNG)",
                    data=image_to_png_bytes(gcam_vis["heatmap_only"]),
                    file_name=f"{stem}_gradcam_heatmap.png",
                    mime="image/png",
                    width="stretch",
                )
                st.download_button(
                    "Grad-CAM Overlay (PNG)",
                    data=image_to_png_bytes(gcam_vis["contoured"]),
                    file_name=f"{stem}_gradcam_overlay.png",
                    mime="image/png",
                    width="stretch",
                )

        pdf_bytes = build_single_pdf_report(meta, pred, eval_accuracy_pct=eval_acc)
        if pdf_bytes:
            st.markdown("")
            st.download_button(
                "Download Research Analysis Report (PDF)",
                data=pdf_bytes,
                file_name=f"{stem}_research_report.pdf",
                mime="application/pdf",
                width="stretch",
            )

    render_disclaimer_banner()
