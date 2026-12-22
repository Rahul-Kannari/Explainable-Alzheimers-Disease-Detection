"""Phase 2 Dashboard Homepage: prominent MRI preview, quick access, verified metrics & nav cards."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from components.charts import chart_dataset_distribution
from components.ui_cards import (
    render_canvas_header,
    render_disclaimer_banner,
    render_info_banner,
    render_kpi_card,
    render_nav_tile,
    render_page_header,
)
from utils.constants import ASSETS_DIR, PROJECT_SUBTITLE, PROJECT_TITLE
from utils.metrics_utils import load_evaluation_report
from utils.model_utils import get_model_summary_info


def _get_preview_image() -> tuple[Image.Image | None, str]:
    """Return active session MRI if loaded, else real verified pipeline asset (zero fabricated data)."""
    shared = st.session_state.get("shared_image")
    shared_meta = st.session_state.get("shared_meta")
    if shared is not None and shared_meta is not None:
        return shared.convert("RGB"), f"Active Scan: {shared_meta['name']}"
    pipeline_path = ASSETS_DIR / "pipeline_and_gradcam.png"
    if pipeline_path.exists():
        return Image.open(pipeline_path), "Verified 4-Class Pipeline & Grad-CAM Reference"
    return None, ""


def render_dashboard(model, is_dark: bool) -> None:
    eval_data, eval_err = load_evaluation_report()
    model_info = get_model_summary_info(model)

    # Top Hero + Prominent MRI Preview Split
    hero_left, hero_right = st.columns([1.22, 1.0], gap="large")
    with hero_left:
        render_page_header(
            "Medical Imaging Workstation",
            PROJECT_TITLE,
            f"{PROJECT_SUBTITLE} — inspect brain MRI preprocessing, segmentation, 4-class CNN predictions, "
            "and Grad-CAM explanations using the verified App/model.h5 model.",
        )
        theme_tag = "Violet Dark Workstation" if is_dark else "Minimal Blue Light Console"
        st.markdown(
            f"""
            <div class="hero-card">
                <div class="hero-tag">Final College Project &bull; {theme_tag}</div>
                <h2>Explainable Brain MRI Classification</h2>
                <p>
                    Built on a 3-block Sequential CNN trained across 44,000 dataset scans with integrated
                    OpenCV preprocessing, Otsu brain segmentation, and Grad-CAM contour explainability.
                    All headline metrics load directly from verified evaluation outputs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cta1, cta2 = st.columns([1.15, 1.0])
        with cta1:
            if st.button("New Analysis", type="primary", width="stretch"):
                st.session_state["pending_nav"] = "Single MRI Analysis"
                st.rerun()
        with cta2:
            if st.button("Open Explainable AI Studio", width="stretch"):
                st.session_state["pending_nav"] = "Explainable AI Studio"
                st.rerun()

    with hero_right:
        preview_img, preview_meta = _get_preview_image()
        render_canvas_header("MRI Preview Canvas", preview_meta or "No scan loaded")
        with st.container(border=True):
            if preview_img is not None:
                st.image(preview_img, width="stretch")
            else:
                st.info("Upload an MRI scan in Single MRI Analysis to display it here.")

    st.markdown("")

    # Dynamically loaded verified evaluation metrics
    if eval_err or not eval_data:
        render_info_banner(eval_err or "Evaluation metrics unavailable. Run `python evaluate.py` to generate them.")
    else:
        ev = eval_data.get("evaluation_app_preprocessing", {})
        ds = eval_data.get("dataset", {})
        dedup = eval_data.get("evaluation_deduplicated_subset")
        total_params = model_info.get("trainable_params") or eval_data.get("model", {}).get("total_params", 0)

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Accuracy", f"{ev.get('accuracy', 0)*100:.2f}%", f"Full split (n={ev.get('n_samples', 0)})", "blue")
        with k2:
            render_kpi_card("Macro Precision", f"{ev.get('precision_macro', 0)*100:.2f}%", "4-class average", "alt")
        with k3:
            render_kpi_card("Macro Recall", f"{ev.get('recall_macro', 0)*100:.2f}%", "4-class average", "blue")
        with k4:
            render_kpi_card("Macro F1-Score", f"{ev.get('f1_macro', 0)*100:.2f}%", "Harmonic mean", "alt")
        with k5:
            render_kpi_card("Macro ROC-AUC", f"{ev.get('roc_auc_ovr_macro', 0)*100:.2f}%", "One-vs-Rest", "blue")

        st.caption(
            f"Dataset: {ds.get('combined_total', 0):,} images ({ds.get('train_total', 0):,} train / {ds.get('test_total', 0):,} test) "
            f"| Model: {total_params:,} trainable params "
            + (f"| Deduplicated acc.: {dedup.get('accuracy', 0)*100:.2f}% (n={dedup.get('n_samples', 0)}) " if dedup else "")
            + "| Offline evaluation only — not clinical diagnostic performance."
        )

    st.markdown("")

    # Interactive navigation cards
    st.markdown("### Workspace Modules")
    nc1, nc2, nc3, nc4 = st.columns(4)
    nav_specs = [
        ("Single MRI Analysis", "Central MRI viewer, 9-stage selector, zoom/brightness toolbar & PDF/CSV reports.", "Open Workstation"),
        ("Batch MRI Analysis", "Upload multiple MRI scans with resilient validation, filtering, sorting & CSV export.", "Open Batch View"),
        ("Image Processing Lab", "Interactive Gaussian blur, CLAHE, Otsu & morphology tuning (visualization only).", "Open Lab"),
        ("Explainable AI Studio", "Dark-canvas Grad-CAM studio with colormap, opacity, contour & target class controls.", "Open XAI Studio"),
    ]
    for col, (target, desc, btn_lbl) in zip([nc1, nc2, nc3, nc4], nav_specs):
        with col:
            render_nav_tile(target, desc)
            if st.button(btn_lbl, key=f"dash_nav_{target}", width="stretch"):
                st.session_state["pending_nav"] = target
                st.rerun()

    st.markdown("")

    # Dataset Distribution + Session History
    c_left, c_right = st.columns([1.35, 1.0], gap="large")
    with c_left:
        if eval_data and "dataset" in eval_data:
            ds = eval_data["dataset"]
            st.plotly_chart(chart_dataset_distribution(ds.get("train_counts", {}), ds.get("test_counts", {}), is_dark=is_dark), width="stretch")
        else:
            st.info("Evaluation report missing.")

    with c_right:
        st.markdown("### Recent Session Analyses")
        history = st.session_state.get("analysis_history", [])
        if history:
            st.dataframe(pd.DataFrame(history[-8:][::-1]), width="stretch", hide_index=True)
        else:
            render_info_banner("No MRI scans analyzed in this session yet. Click 'New Analysis' to run your first scan.")
        if st.button("View Full Model Performance", width="stretch"):
            st.session_state["pending_nav"] = "Model Performance"
            st.rerun()

    render_disclaimer_banner()
