"""Dashboard Homepage: live metrics from evaluation_report.json, dataset chart, model overview, history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import chart_dataset_distribution
from components.ui_cards import (
    render_disclaimer_banner,
    render_info_banner,
    render_info_card,
    render_kpi_card,
    render_page_header,
)
from utils.constants import PROJECT_TITLE
from utils.metrics_utils import load_evaluation_report
from utils.model_utils import get_model_summary_info


def render_dashboard(model, is_dark: bool) -> None:
    render_page_header(
        "Medical Imaging Research Console",
        PROJECT_TITLE,
        "Interactive 4-class brain MRI classification combining a trained Keras CNN (App/model.h5), "
        "OpenCV preprocessing & segmentation, and Grad-CAM visual explanations.",
    )

    eval_data, eval_err = load_evaluation_report()
    model_info = get_model_summary_info(model)

    # Hero card with clear non-clinical framing
    st.markdown(
        """
        <div class="hero-card">
            <div>
                <div class="hero-tag">Final College Demonstration Build &bull; App/model.h5</div>
                <h2>Explainable Brain MRI Classification Dashboard</h2>
                <p>
                    Inspect MRI preprocessing and threshold-based brain segmentation, classify scans across
                    four dementia stages, examine Grad-CAM focus regions with red contour outlines, and
                    review verified evaluation performance computed directly from the bundled model.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick-access action buttons (functional navigation via session state)
    qa1, qa2, qa3, _ = st.columns([1.3, 1.2, 1.2, 2.3])
    with qa1:
        if st.button("Analyze Single MRI", type="primary", width="stretch"):
            st.session_state["pending_nav"] = "Single MRI Analysis"
            st.rerun()
    with qa2:
        if st.button("Batch MRI Analysis", width="stretch"):
            st.session_state["pending_nav"] = "Batch MRI Analysis"
            st.rerun()
    with qa3:
        if st.button("Model Performance", width="stretch"):
            st.session_state["pending_nav"] = "Model Performance"
            st.rerun()

    st.markdown("")

    # Dynamically loaded KPI row
    if eval_err or not eval_data:
        render_info_banner(eval_err or "Evaluation metrics unavailable. Run `python evaluate.py` to generate them.")
    else:
        ev = eval_data.get("evaluation_app_preprocessing", {})
        ds = eval_data.get("dataset", {})
        total_params = model_info.get("trainable_params") or eval_data.get("model", {}).get("total_params", 0)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Evaluation Accuracy", f"{ev.get('accuracy', 0)*100:.2f}%", f"Full test split (n={ev.get('n_samples', 0)})", "blue")
        with c2:
            render_kpi_card("Macro Precision", f"{ev.get('precision_macro', 0)*100:.2f}%", "4-class macro average", "teal")
        with c3:
            render_kpi_card("Macro Recall", f"{ev.get('recall_macro', 0)*100:.2f}%", "4-class macro average", "blue")
        with c4:
            render_kpi_card("Macro F1-Score", f"{ev.get('f1_macro', 0)*100:.2f}%", "Balanced precision & recall", "teal")

        st.markdown("")
        c5, c6, c7, c8 = st.columns(4)
        with c5:
            render_kpi_card("Macro ROC-AUC", f"{ev.get('roc_auc_ovr_macro', 0)*100:.2f}%", "One-vs-Rest evaluation", "teal")
        with c6:
            render_kpi_card("Dataset Images", f"{ds.get('combined_total', 0):,}", f"{ds.get('train_total', 0):,} train / {ds.get('test_total', 0):,} test", "blue")
        with c7:
            render_kpi_card("CNN Parameters", f"{total_params:,}", "Trainable float32 weights", "teal")
        with c8:
            dedup = eval_data.get("evaluation_deduplicated_subset")
            dedup_acc = f"{dedup.get('accuracy', 0)*100:.2f}%" if dedup else "N/A"
            dedup_n = dedup.get("n_samples", 0) if dedup else 0
            render_kpi_card("Deduplicated Acc.", dedup_acc, f"Excl. exact MD5 matches (n={dedup_n})", "blue")

        st.caption(
            "Note: Metrics above reflect offline evaluation on the local Kaggle-derived test split (App/model.h5, no retraining). "
            "They do NOT represent clinical diagnostic performance."
        )

    st.markdown("")

    # Main 2-column content: Dataset chart + Model Architecture overview
    left, right = st.columns([1.45, 1.0])
    with left:
        if eval_data and "dataset" in eval_data:
            ds = eval_data["dataset"]
            fig = chart_dataset_distribution(ds.get("train_counts", {}), ds.get("test_counts", {}), is_dark=is_dark)
            st.plotly_chart(fig, width="stretch")
        else:
            render_info_card("Dataset Distribution", "Evaluation report missing. Generate `assets/evaluation_report.json` via `python evaluate.py`.")

    with right:
        if model_info.get("available"):
            size_txt = f"{model_info['file_size_mb']} MB" if model_info.get("file_size_mb") else "—"
            st.markdown(
                """<div class="med-card"><div class="card-title">Model Architecture Overview</div>"""
                f"""<div class="card-sub">
                    <strong>File:</strong> App/{model_info['file_name']} ({size_txt})<br/>
                    <strong>Input Shape:</strong> {model_info['input_shape']} (RGB normalized / 255.0)<br/>
                    <strong>Architecture:</strong> 3-Block Sequential CNN (Conv2D 32 &rarr; 64 &rarr; 128 + MaxPool) &rarr; Flatten (25,088) &rarr; Dense (128, ReLU) &rarr; Dropout (0.5) &rarr; Dense (4, Softmax)<br/>
                    <strong>Grad-CAM Layer:</strong> {model_info['last_conv_layer']} (28&times;28 spatial map)<br/>
                    <strong>Optimizer (saved):</strong> Adam (lr=0.001), Categorical Cross-Entropy
                </div></div>""",
                unsafe_allow_html=True,
            )
        else:
            render_info_card("Model Status", "Trained model `App/model.h5` is currently unavailable.")

        st.markdown("")
        render_info_card(
            "Pipeline Design",
            "OpenCV preprocessing & segmentation run strictly for visual inspection alongside the MRI. "
            "CNN inference preserves the verified training pipeline: RGB conversion, 128×128 resize, and / 255.0 scaling.",
        )

    # Session analysis history
    st.markdown("### Recent Session Analysis History")
    history = st.session_state.get("analysis_history", [])
    if history:
        df_hist = pd.DataFrame(history[-10:][::-1])
        st.dataframe(df_hist, width="stretch", hide_index=True)
    else:
        render_info_banner("No MRI scans analyzed in this session yet. Use 'Single MRI Analysis' or 'Batch MRI Analysis' to get started.")

    render_disclaimer_banner()
