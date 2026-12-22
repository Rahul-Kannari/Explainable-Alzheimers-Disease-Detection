"""Batch MRI Analysis: multi-upload, gallery, resilient analysis, search/filter/sort, CSV & summary exports."""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from components.charts import chart_batch_distribution
from components.ui_cards import (
    render_class_badge,
    render_disclaimer_banner,
    render_info_banner,
    render_kpi_card,
    render_page_header,
)
from utils.constants import ALLOWED_EXTENSIONS, CLASSES, MAX_FILE_SIZE_MB
from utils.image_utils import run_cv_pipeline, validate_and_load_image
from utils.model_utils import compute_gradcam_heatmap, predict_mri, render_gradcam_visuals
from utils.report_utils import build_batch_csv, build_batch_summary_json


def render_batch_analysis(model, is_dark: bool) -> None:
    render_page_header(
        "High-Throughput Prototype",
        "Batch MRI Analysis",
        "Upload multiple brain MRI scans for batch classification, Grad-CAM explainability, "
        "searchable filtering, class-distribution charts, and CSV/JSON research export.",
    )

    if model is None:
        st.error("Trained model (`App/model.h5`) could not be loaded.")
        return

    reset_idx = st.session_state.get("batch_reset_counter", 0)
    files = st.file_uploader(
        f"Drag and drop multiple MRI images (JPG, JPEG, PNG — max {MAX_FILE_SIZE_MB} MB each)",
        type=ALLOWED_EXTENSIONS,
        accept_multiple_files=True,
        key=f"batch_uploader_{reset_idx}",
    )

    if not files:
        st.session_state.pop("batch_results", None)
        render_info_banner("Upload one or more brain MRI images to preview them and run batch analysis.")
        render_disclaimer_banner()
        return

    # Validate uploaded files up front without crashing on corrupt files
    valid_items = []
    failed_upload = []
    for f in files:
        img, meta, err = validate_and_load_image(f)
        if err or img is None or meta is None:
            failed_upload.append({"filename": getattr(f, "name", "unknown"), "error": err or "Invalid image"})
        else:
            valid_items.append((img, meta))

    if failed_upload:
        with st.expander(f"{len(failed_upload)} skipped file(s) with validation errors", expanded=True):
            for fi in failed_upload:
                st.warning(f"**{fi['filename']}**: {fi['error']}")

    if not valid_items:
        st.error("None of the uploaded files passed validation.")
        return

    # Reset stale results if file signature set changes
    batch_sig = "|".join(f"{m['name']}_{len(m['raw_bytes'])}" for _, m in valid_items)
    if st.session_state.get("batch_active_sig") != batch_sig:
        st.session_state["batch_active_sig"] = batch_sig
        st.session_state.pop("batch_results", None)

    # Uploaded image gallery preview
    with st.expander(f"Uploaded Image Gallery ({len(valid_items)} valid file(s))", expanded="batch_results" not in st.session_state):
        cols_per_row = min(4, max(1, len(valid_items)))
        for row_start in range(0, len(valid_items), cols_per_row):
            cols = st.columns(cols_per_row)
            for idx_col, (img, meta) in enumerate(valid_items[row_start : row_start + cols_per_row]):
                with cols[idx_col]:
                    st.image(img.convert("RGB"), caption=f"{meta['name']} ({meta['width']}×{meta['height']})", width="stretch")

    # Action controls
    opt_c1, opt_c2, opt_c3, _ = st.columns([1.2, 1.1, 1.5, 1.5])
    with opt_c1:
        analyze_all = st.button("Analyze All", type="primary", width="stretch")
    with opt_c2:
        if st.button("Clear Batch", width="stretch"):
            st.session_state.pop("batch_results", None)
            st.session_state.pop("batch_active_sig", None)
            st.session_state["batch_reset_counter"] = reset_idx + 1
            st.rerun()
    with opt_c3:
        include_gcam = st.checkbox("Generate Grad-CAM & Contours", value=True, help="Slightly slower on CPU for large batches.")

    if analyze_all:
        rows = []
        failed_runtime = list(failed_upload)
        prog = st.progress(0, text="Starting batch analysis...")
        total = len(valid_items)
        hist = st.session_state.setdefault("analysis_history", [])

        for i, (img, meta) in enumerate(valid_items):
            prog.progress(int((i / total) * 100), text=f"Analyzing {i + 1}/{total}: {meta['name']}")
            try:
                cv_res = run_cv_pipeline(img)
                pred = predict_mri(model, img)
                gcam_img = None
                if include_gcam:
                    hm, _, _ = compute_gradcam_heatmap(model, pred["input_tensor"], pred["predicted_index"])
                    if hm is not None:
                        vis = render_gradcam_visuals(img, hm, alpha=0.4, colormap_name="jet", show_contours=True, contour_threshold=150)
                        gcam_img = vis["contoured"]
                rows.append(
                    {
                        "filename": meta["name"],
                        "dimensions": f"{meta['width']}×{meta['height']}",
                        "predicted_label": pred["predicted_label"],
                        "confidence": pred["confidence"],
                        "inference_time_ms": pred["inference_time_ms"],
                        "probabilities": pred["probabilities"],
                        "original": cv_res["original"],
                        "preprocessed": cv_res["clahe"],
                        "segmented": cv_res["segmented"],
                        "gradcam": gcam_img,
                    }
                )
                hist.append(
                    {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Mode": "Batch",
                        "Filename": meta["name"],
                        "Prediction": pred["predicted_label"],
                        "Confidence (%)": round(pred["confidence"], 2),
                        "Latency (ms)": round(pred["inference_time_ms"], 1),
                    }
                )
            except Exception as exc:
                failed_runtime.append({"filename": meta["name"], "error": f"Processing failed ({type(exc).__name__})."})

        prog.progress(100, text="Batch analysis complete.")
        prog.empty()
        st.session_state["batch_results"] = {"rows": rows, "failed": failed_runtime}

    batch_data = st.session_state.get("batch_results")
    if not batch_data:
        render_disclaimer_banner()
        return

    rows = batch_data["rows"]
    failed = batch_data["failed"]

    if not rows:
        st.error("No images could be analyzed successfully.")
        return

    # KPI summary row
    class_counts: dict[str, int] = {}
    for r in rows:
        class_counts[r["predicted_label"]] = class_counts.get(r["predicted_label"], 0) + 1
    avg_conf = sum(r["confidence"] for r in rows) / len(rows)
    avg_lat = sum(r["inference_time_ms"] for r in rows) / len(rows)

    st.markdown("---")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Analyzed Scans", f"{len(rows)}", f"{len(failed)} skipped/failed", "blue")
    with k2:
        render_kpi_card("Avg. Confidence", f"{avg_conf:.2f}%", "Mean raw softmax max", "teal")
    with k3:
        top_cls = max(class_counts.items(), key=lambda x: x[1])[0]
        render_kpi_card("Most Frequent", top_cls, f"{class_counts[top_cls]} of {len(rows)} scans", "blue")
    with k4:
        render_kpi_card("Avg. Latency", f"{avg_lat:.1f} ms", "CPU inference per scan", "teal")

    st.markdown("")
    st.plotly_chart(chart_batch_distribution(class_counts, is_dark=is_dark), width="stretch")

    # Search, filter & sort controls
    f1, f2, f3 = st.columns([1.4, 1.1, 1.1])
    with f1:
        search_q = st.text_input("Search by filename", placeholder="e.g. scan_01...")
    with f2:
        class_filter = st.multiselect("Filter by prediction", options=CLASSES, default=CLASSES)
    with f3:
        sort_by = st.selectbox("Sort by", ["Confidence (High → Low)", "Confidence (Low → High)", "Filename (A → Z)", "Prediction (A → Z)"])

    filtered = [
        r for r in rows
        if r["predicted_label"] in class_filter and search_q.strip().lower() in r["filename"].lower()
    ]
    if sort_by == "Confidence (High → Low)":
        filtered.sort(key=lambda r: r["confidence"], reverse=True)
    elif sort_by == "Confidence (Low → High)":
        filtered.sort(key=lambda r: r["confidence"])
    elif sort_by == "Filename (A → Z)":
        filtered.sort(key=lambda r: r["filename"].lower())
    else:
        filtered.sort(key=lambda r: r["predicted_label"])

    st.markdown(f"### Classification Cards ({len(filtered)} shown)")
    for r in filtered:
        with st.container(border=True):
            header_l, header_r = st.columns([3, 1])
            with header_l:
                st.markdown(
                    f"**{html.escape(r['filename'])}** &nbsp; {render_class_badge(r['predicted_label'])}",
                    unsafe_allow_html=True,
                )
            with header_r:
                st.caption(f"Confidence: **{r['confidence']:.2f}%** | {r['inference_time_ms']:.1f} ms")

            if r["gradcam"] is not None:
                c1, c2, c3, c4 = st.columns(4)
                c1.image(r["original"], caption="Original", width="stretch")
                c2.image(r["preprocessed"], caption="CLAHE Preprocessed", width="stretch")
                c3.image(r["segmented"], caption="Segmented", width="stretch")
                c4.image(r["gradcam"], caption=f"Focus ({r['predicted_label']})", width="stretch")
            else:
                c1, c2, c3 = st.columns(3)
                c1.image(r["original"], caption="Original", width="stretch")
                c2.image(r["preprocessed"], caption="CLAHE Preprocessed", width="stretch")
                c3.image(r["segmented"], caption="Segmented", width="stretch")

    # Summary table & downloads
    st.markdown("### Batch Summary Table & Export")
    df_sum = pd.DataFrame(
        [
            {
                "Filename": r["filename"],
                "Dimensions": r["dimensions"],
                "Prediction": r["predicted_label"],
                "Confidence (%)": round(r["confidence"], 2),
                "Latency (ms)": round(r["inference_time_ms"], 1),
            }
            for r in filtered
        ]
    )
    st.dataframe(df_sum, width="stretch", hide_index=True)

    dl1, dl2, _ = st.columns([1.2, 1.3, 2.0])
    with dl1:
        st.download_button(
            "Export Batch Results (CSV)",
            data=build_batch_csv(rows),
            file_name="batch_mri_predictions.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Export Research Summary (JSON)",
            data=build_batch_summary_json(rows, failed),
            file_name="batch_research_summary.json",
            mime="application/json",
            width="stretch",
        )

    render_disclaimer_banner()
