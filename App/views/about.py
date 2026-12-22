"""About Project Page: structured expanders with full technical, attribution, and disclaimer details."""

from __future__ import annotations

import streamlit as st

from components.ui_cards import render_disclaimer_banner, render_page_header
from utils.constants import PROJECT_TITLE, REPO_URL, UPSTREAM_URL


def render_about_project(model, is_dark: bool) -> None:
    render_page_header(
        "Documentation & Attribution",
        "About Project",
        "Structured overview of methodology, architecture, limitations, future scope, "
        "and upstream attribution for the final college demonstration project.",
    )

    with st.expander("Project Title & Overview", expanded=True):
        st.markdown(
            f"**{PROJECT_TITLE}** is an interactive academic web application built with **Streamlit**, "
            "**TensorFlow/Keras**, **OpenCV**, and **Plotly**. It classifies 2D brain MRI slices into four stages "
            "(*Mild Demented*, *Moderate Demented*, *Non Demented*, *Very Mild Demented*) using the original "
            "trained **`App/model.h5`** model while pairing predictions with visual preprocessing, "
            "brain segmentation, and **Grad-CAM** contour explanations."
        )

    with st.expander("Project Objectives"):
        st.markdown(
            """
            - Classify brain MRI slices into four stages using the trained 3-block Sequential CNN (`App/model.h5`).
            - Visualize classical OpenCV preprocessing (`Grayscale → Gaussian Blur → CLAHE`) and threshold-based segmentation (`Otsu → Morphology → Bitwise AND`).
            - Provide transparent post-hoc explainability via Grad-CAM heatmaps and red contour highlighting on `conv2d_2`.
            - Support both Single MRI inspection and Multi-Image batch workflows with searchable exports.
            - Report verified evaluation metrics (`90.62%` accuracy on `n=800`) and honest dataset-leakage diagnostics.
            """
        )

    with st.expander("Implemented Methodology & Pipelines"):
        st.markdown(
            """
            **1. Visualization Branch (OpenCV):**
            - RGB → Grayscale (`cv2.cvtColor`) → `5×5` Gaussian Blur (`sigma=0`) → CLAHE (`clipLimit=2.0, tileGridSize=(8,8)`).
            - Otsu automatic thresholding → Morphological Opening (`3×3`, 2 iterations) → Dilation (`3×3`, 1 iteration) → `cv2.bitwise_and` masking.

            **2. CNN Inference Branch (Preserved Exactly):**
            - RGB conversion → PIL resize to `128×128` → divide by `255.0` → expand batch dimension → `App/model.h5` softmax output.

            **3. Grad-CAM Explainability Branch:**
            - Functional sub-model exposing `conv2d_2` (`28×28×128`) and class predictions.
            - `tf.GradientTape` gradient weighting → global average pooling → ReLU → zero-max-safe normalization → colormap overlay (`alpha=0.4`) → contour outline (`threshold > 150`).
            """
        )

    with st.expander("Technology Stack & Architecture"):
        st.markdown(
            """
            - **Languages & Frameworks:** Python `3.13`, TensorFlow `2.21`, Keras `3.15`, Streamlit `1.69`
            - **Computer Vision:** OpenCV (`cv2`), Pillow (`PIL`)
            - **Data & Visualization:** NumPy, Pandas, Plotly, Matplotlib, Seaborn, Scikit-learn, `fpdf2`
            - **CNN Architecture:** `Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool → Flatten(25,088) → Dense(128, ReLU) → Dropout(0.5) → Dense(4, Softmax)` — **`3,305,156` trainable parameters** (`37.87 MB`).
            """
        )

    with st.expander("Advantages & Limitations"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Advantages**")
            st.markdown(
                """
                - Runs smoothly on CPU laptops (`~0.29 s` inference, `~0.76 s` Grad-CAM).
                - Combines classical CV inspection with deep learning explainability.
                - Interactive single, batch, processing lab, and Grad-CAM studio views.
                - Honest metrics directly loaded from `assets/evaluation_report.json`.
                """
            )
        with c2:
            st.markdown("**Limitations**")
            st.markdown(
                """
                - Not clinically validated; academic/research demonstration only.
                - Exact MD5 audit found `11/800` duplicate test images (`50` train copies); no patient IDs exist.
                - `dataset/test` doubled as `validation_data` during original training.
                - Otsu thresholding is intensity-only (not skull-stripping or lesion segmentation).
                - Grad-CAM is coarse (`28×28`) and softmax confidence is not calibrated clinical risk.
                """
            )

    with st.expander("Future Enhancements (Proposed — Not Implemented)"):
        st.markdown(
            """
            - Strict patient-independent dataset curation and deduplication (e.g., OASIS/ADNI).
            - U-Net / deep-learning brain & hippocampal segmentation.
            - Transfer learning & ensemble benchmarks (EfficientNet, DenseNet, ViT).
            - 3D volumetric MRI analysis with multimodal clinical scores (MMSE, CDR).
            - Probability calibration (temperature scaling, ECE) and external multi-center validation.
            - Additional XAI methods (Grad-CAM++, Score-CAM, Integrated Gradients).
            """
        )

    with st.expander("GitHub Repository, Attribution & Licensing"):
        st.markdown(
            f"""
            - **Project Repository:** [{REPO_URL}]({REPO_URL})
            - **Upstream Inspiration:** [HealthCoder — `Nirmit1910/alzheimers-detection`]({UPSTREAM_URL})
              - Credit to original authors: **B. Prithiraj**, **Nirmit Gupta**, and **Sarit Samyak Rath**.
            - **Licensing Note:** The upstream repository has **no explicit open-source license** (default copyright applies). The `44,000`-image local dataset is not redistributed in Git; verify exact Kaggle archive terms before redistribution.
            """
        )

    render_disclaimer_banner()
