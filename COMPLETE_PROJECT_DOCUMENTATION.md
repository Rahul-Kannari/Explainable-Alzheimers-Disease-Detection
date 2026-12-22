# Complete Project Documentation: Explainable Alzheimer's Disease Detection System

> **Document Purpose:** Comprehensive technical, academic, evaluation, interview, and maintenance reference for the **actual final college demonstration project** using the original trained **`App/model.h5`** model.
>
> **Important Distinction:** This documentation describes **only** the final college demonstration project (`App/model.h5`, achieving **90.625%** / **90.62%** reported test accuracy on `n = 800` evaluation images). It does **not** describe or reuse metrics from any separate optimized CNN v2 experiment (`94.95%`).
>
> **Medical Disclaimer:** This system is an **academic and research prototype** intended strictly for educational demonstration. It is **not** a clinically validated medical device and must **not** be used for real-world clinical diagnosis, screening, or treatment decisions.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Complete Project Structure](#2-complete-project-structure)
3. [Technology Stack](#3-technology-stack)
4. [Dataset Analysis](#4-dataset-analysis)
5. [Complete Image Processing Pipeline](#5-complete-image-processing-pipeline)
6. [Brain MRI Segmentation](#6-brain-mri-segmentation)
7. [CNN Architecture](#7-cnn-architecture)
8. [Grad-CAM Explainable AI](#8-grad-cam-explainable-ai)
9. [Classification and Prediction](#9-classification-and-prediction)
10. [Streamlit Application](#10-streamlit-application)
11. [System Architecture and Diagrams](#11-system-architecture-and-diagrams)
12. [Model Evaluation and Performance](#12-model-evaluation-and-performance)
13. [Testing and Verification](#13-testing-and-verification)
14. [Hardware and Software Requirements](#14-hardware-and-software-requirements)
15. [Installation and Execution](#15-installation-and-execution)
16. [Advantages, Disadvantages and Limitations](#16-advantages-disadvantages-and-limitations)
17. [Novelty and Project Contributions](#17-novelty-and-project-contributions)
18. [Future Enhancements](#18-future-enhancements)
19. [GitHub Documentation](#19-github-documentation)
20. [Resume and Interview Preparation](#20-resume-and-interview-preparation)
21. [Viva Questions and Answers (105 Q&As)](#21-viva-questions-and-answers-105-qas)
22. [Final Project Summary](#22-final-project-summary)

---

# 1. Project Overview

## 1.1 Full Project Title

**Explainable Alzheimer's Disease Detection System Using Convolutional Neural Networks, OpenCV Brain MRI Preprocessing/Segmentation, and Grad-CAM Visualization**

*(Deployed interactively via Streamlit using the trained `App/model.h5` model.)*

## 1.2 Abstract

Alzheimer's disease (AD) is a progressive neurodegenerative disorder characterized by structural brain changes such as cortical atrophy and ventricular enlargement. Early-stage differentiation between healthy aging (*Non Demented*) and subtle cognitive decline (*Very Mild Demented*) from Magnetic Resonance Imaging (MRI) scans is challenging for both manual inspection and automated classifiers.

This project presents an **Explainable Alzheimer's Disease Detection System** built for our final college project evaluation. The system combines:
1. A **3-block Sequential Convolutional Neural Network (CNN)** trained in TensorFlow/Keras (`App/model.h5`, **3,305,156** trainable parameters) to classify 2D brain MRI slices into four stages: **Mild Demented**, **Moderate Demented**, **Non Demented**, and **Very Mild Demented**.
2. An **OpenCV image processing and brain segmentation visualization pipeline** performing grayscale conversion, `5×5` Gaussian blur, CLAHE contrast enhancement (`clipLimit=2.0`, `tileGridSize=(8,8)`), Otsu automatic thresholding, morphological opening and dilation, and bitwise-AND brain region masking.
3. **Grad-CAM (Gradient-weighted Class Activation Mapping)** explainability computed on the final convolutional layer (`conv2d_2`, spatial resolution `28×28`), overlaid as a `jet` heatmap with **red contour highlighting** around regions where heatmap intensity exceeds `150` (on a `0–255` scale).
4. An interactive **Streamlit** web application supporting both **Single Image** inspection (with confidence score) and **Multiple Images** batch classification (with a class-distribution bar chart).

Evaluated directly against the local `dataset/test` split (**800 images**, 200 per class) without retraining, `App/model.h5` achieved **90.625% accuracy** (reported as **90.62%**), **90.65% macro precision**, **90.62% macro recall**, **90.58% macro F1-score**, and **0.9865 macro One-vs-Rest ROC-AUC** under the exact Streamlit application preprocessing pipeline. An exact MD5 leakage audit also identified **11 duplicate test images (1.38%)** matching **50 copies** inside `dataset/train`; on the **789-image deduplicated subset**, accuracy remained **90.49%** with macro ROC-AUC **0.9862**.

## 1.3 Introduction

Deep learning has significantly improved automated pattern recognition on medical imaging data. However, standard "black-box" CNN classifiers return only a predicted class label and probability, giving users no visual insight into *why* a prediction was produced. In academic demonstrations and healthcare-oriented AI prototypes, visual interpretability alongside raw predictions helps users critically inspect model behavior—including catching spurious edge or background focus.

This project integrates **classical computer vision** (OpenCV preprocessing and threshold-based brain segmentation) with **deep learning classification** (Sequential CNN) and **post-hoc explainability** (Grad-CAM with contour outlines) inside a lightweight, single-command Streamlit web app.

## 1.4 Problem Statement

Manual interpretation of brain MRI scans for early Alzheimer's staging is time-consuming, requires specialized radiological training, and can suffer from inter-observer variability—especially in distinguishing *Non Demented* from *Very Mild Demented* scans. Meanwhile, existing basic CNN classification demos often:
- Output predictions without visual explanations ("black-box" behavior).
- Lack interactive preprocessing and brain region segmentation previews.
- Restrict testing to a single script or single image rather than offering both single-image and batch web workflows.
- Fail to transparently evaluate performance, check dataset counts, or audit train-test duplicate leakage.

Therefore, there is a need for an accessible, explainable, end-to-end academic web prototype that classifies four stages of Alzheimer's MRI images while showing preprocessing, segmentation, prediction confidence, and Grad-CAM focus regions side by side.

## 1.5 Motivation

- **Educational & Research Value:** Demonstrates the full applied AI lifecycle—data loading, augmentation, CNN training, OpenCV image processing, gradient-based explainability, rigorous evaluation, and web deployment.
- **Transparency Over Blind Accuracy:** Showing *where* the CNN focuses via Grad-CAM and contours helps evaluators and students understand model strengths and weaknesses.
- **Accessibility:** A CPU-friendly `3.3M`-parameter CNN packaged in Streamlit runs locally on a standard laptop without requiring a dedicated GPU.
- **Scientific Honesty:** Replacing inherited inaccurate dataset figures (`6,400` claimed vs. `44,000` actual) and auditing train-test overlap sets a rigorous standard for college evaluation reporting.

## 1.6 Project Objectives

1. Load and serve the trained 4-class CNN model (`App/model.h5`) reliably inside a Streamlit web application using a portable relative path.
2. Visualize classical OpenCV MRI preprocessing steps: grayscale conversion, Gaussian blur noise reduction, and CLAHE contrast enhancement.
3. Segment the brain region visually using Otsu's automatic thresholding, morphological opening/dilation, and bitwise-AND masking.
4. Classify uploaded MRI scans into four categories (*Mild Demented*, *Moderate Demented*, *Non Demented*, *Very Mild Demented*) with predicted confidence scores.
5. Implement Grad-CAM explainability using the final convolutional layer (`conv2d_2`) and highlight high-activation regions with red contours.
6. Support both **Single Image** and **Multiple Images** prediction workflows with a batch prediction summary bar chart.
7. Independently evaluate the actual `App/model.h5` using accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC, and duplicate-leakage diagnostics.
8. Document the project honestly, including limitations, upstream attribution, licensing status, and deployment instructions.

## 1.7 Existing System

The inherited upstream project template (**HealthCoder**, `Nirmit1910/alzheimers-detection`) and typical introductory Alzheimer's MRI classifiers consist of:
- Jupyter notebooks comparing classical ML, CNN, and transfer learning models on a 4-class Kaggle dataset (the upstream README references `sachinkumar413/alzheimer-mri-dataset`, `6,400` images).
- A basic Streamlit demo (still visible in commented-out legacy code at the bottom of `App/streamlit_app.py`) that only resized an image, ran `model.predict()`, and printed a raw class label without rescaling by `1/255.0`, without preprocessing/segmentation visualization, and without Grad-CAM explainability.

## 1.8 Limitations of the Existing System

1. **No Explainability:** Returned class labels with zero visual justification of image regions influencing predictions.
2. **No Image Preprocessing or Segmentation UI:** Did not show grayscale, denoising, contrast enhancement, thresholding, or segmented brain masks.
3. **Unverified Model Path & Deprecated APIs:** Hardcoded `"model.h5"` failed when launched from outside `App/`, and `matplotlib.cm.get_cmap("jet")` was deprecated in Matplotlib 3.7+ (scheduled for removal in 3.11).
4. **Inaccurate Legacy Preprocessing in Commented App:** The commented-out version passed raw `[0, 255]` pixel values into a model trained with `rescale=1./255` and lacked confidence score output.
5. **Inaccurate Documentation:** The inherited README reported `6,400` images (`896 / 64 / 3,200 / 2,240`) and metrics from unrelated notebooks rather than the actual local `44,000`-image dataset and actual `App/model.h5`.
6. **Grad-CAM Safety Gap:** Unchecked division by `tf.math.reduce_max(heatmap)` could produce `NaN` values on zero-activation inputs.

## 1.9 Proposed System

The actual final college demonstration system addresses these issues with:
- **Dual-branch Streamlit interface:**
  - *Visualization branch:* Displays the original MRI, Gaussian-blurred + CLAHE-enhanced image, and Otsu + morphological segmented brain image side by side.
  - *Inference & explainability branch:* Resizes RGB input to `128×128`, normalizes to `[0, 1]`, runs `App/model.h5` softmax classification, displays predicted class + confidence (single mode), computes safe `conv2d_2` Grad-CAM, overlays a `jet` heatmap (`alpha=0.4`), and outlines high-activation regions (`threshold > 150`) in red.
- **Single & Multiple Image Modes:** Supports inspecting one scan (`jpg`, `jpeg`, `png`) with a Predict button or uploading multiple scans simultaneously with automatic Grad-CAM cards and a class-count bar chart.
- **Portable, Robust Implementation:** Resolves `model.h5` via `Path(__file__).resolve().parent`, loads with `compile=False`, uses `matplotlib.colormaps["jet"]`, guards Grad-CAM normalization against divide-by-zero, and caches the loaded model via `@st.cache_resource`.
- **Reproducible Independent Evaluation:** `evaluate.py` computes actual metrics directly from `App/model.h5`, checks exact MD5 train-test overlap, cross-checks `ImageDataGenerator` resizing, and generates all plots and reports in `assets/`.

## 1.10 Scope of the Project

**In Scope:**
- 4-class 2D brain MRI classification (*Mild*, *Moderate*, *Non*, *Very Mild Demented*).
- OpenCV preprocessing and threshold-based brain segmentation visualization.
- Post-hoc Grad-CAM heatmap and red contour visualization.
- Local interactive Streamlit web interface (single & batch upload).
- Offline evaluation reporting and dataset leakage auditing.

**Out of Scope:**
- Clinical diagnosis, regulatory approval (FDA/CE), or hospital PACS/DICOM integration.
- 3D volumetric MRI analysis, fMRI, PET, or multimodal clinical/genetic fusion.
- Patient-level longitudinal progression tracking (dataset has no verified patient IDs).
- Retraining or modifying `App/model.h5` weights during this documentation phase.

## 1.11 Real-World Applications

*(As an educational/research foundation; real clinical deployment would require external validation, regulatory clearance, and clinician oversight.)*
- **Academic & Teaching Tool:** Demonstrates CNN classification, classical OpenCV pipelines, and Grad-CAM XAI in biomedical engineering / AI classrooms.
- **Research Prototyping:** Serves as a reproducible baseline for comparing custom CNNs against transfer learning, U-Net segmentation, or multimodal models.
- **Decision-Support Exploration:** Illustrates how visual explanation overlays might assist human reviewers in interpreting automated screening prototypes.
- **Error-Analysis Demonstration:** Highlights how explainability reveals peripheral/border contour focus in ambiguous early-stage scans.

## 1.12 Project Contributions

1. Integrated OpenCV MRI preprocessing (`Grayscale → Gaussian Blur → CLAHE`) and brain segmentation (`Otsu → Opening → Dilation → Bitwise AND`) directly into the Streamlit UI.
2. Implemented functional-rebuilt Grad-CAM on the final convolutional layer (`conv2d_2`) of the Sequential CNN to avoid Keras Sequential graph issues, paired with OpenCV red contour highlighting.
3. Built dual-mode interactive inference (**Single Image** with confidence readout and **Multiple Images** with batch summary bar chart).
4. Applied minimal production-readiness fixes (`Path(__file__)` model path, `compile=False`, `matplotlib.colormaps["jet"]`, zero-max Grad-CAM guard, consistent `jpeg` support, updated `App/requirements.txt`).
5. Performed independent, transparent evaluation of `App/model.h5` (`evaluate.py`), correcting the inherited README's dataset count (`6,400 → 44,000`) and quantifying exact MD5 train-test overlap (`11 / 800` unique test images).

---

# 2. Complete Project Structure

## 2.1 Verified Folder and File Tree

*(Local workspace root: `c:\Users\RAHUL KANNARI\Desktop\ml project final\alzheimers-detection-main\alzheimers-detection-main`)*

```text
alzheimers-detection-main/
├── .gitignore                                # Excludes dataset/, archives, caches, secrets, backups & streamlit_app_backup.py
├── .streamlit/
│   └── config.toml                           # Base Streamlit theme, 25 MB upload limit & XSRF config
├── COMPLETE_PROJECT_DOCUMENTATION.md         # This complete 22-section analysis document
├── evaluate.py                               # Independent evaluation, MD5 overlap audit & plot generator
├── README.md                                 # GitHub-ready project documentation with dashboard screenshots
├── train.py                                  # Original 3-block CNN training script (15 epochs)
├── App/
│   ├── __pycache__/                          # Auto-generated Python bytecode cache (gitignored)
│   ├── components/
│   │   ├── __init__.py
│   │   ├── charts.py                         # Interactive Light/Dark Plotly charts
│   │   └── ui_cards.py                       # Reusable KPI, prediction, badge, info & disclaimer cards
│   ├── styles/
│   │   ├── __init__.py
│   │   └── theme.py                          # Inter font, navy/blue/teal Light & Dark CSS + responsive layout
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── constants.py                      # Exact class mapping (0..3), colors, upload limits & disclaimers
│   │   ├── image_utils.py                    # Validation, full OpenCV pipeline, zoom & split-compare
│   │   ├── metrics_utils.py                  # Dynamic JSON/TXT report loader & live ROC helper
│   │   ├── model_utils.py                    # Cached model.h5 loader, inference & Grad-CAM functional engine
│   │   └── report_utils.py                   # JSON, CSV & fpdf2 PDF research report exporters
│   ├── views/                                # 7 interactive dashboard pages (avoids Streamlit auto-sidebar dupes)
│   │   ├── __init__.py
│   │   ├── about.py                          # Expandable docs, architecture, limitations & attribution
│   │   ├── batch_analysis.py                 # Multi-upload gallery, search/filter/sort, CSV/JSON export
│   │   ├── dashboard.py                      # KPI cards, dataset chart, quick actions & session history
│   │   ├── explainable_ai.py                 # Interactive Grad-CAM Studio (opacity, cmap, contours, target class)
│   │   ├── image_processing.py               # Interactive OpenCV Lab (viz-only parameter sliders)
│   │   ├── model_performance.py              # Interactive CM, ROC, per-class, dedup & CNN architecture
│   │   └── single_analysis.py                # Single MRI workflow, tabs, zoom/split-compare & downloads
│   ├── model.h5                              # Untouched actual trained 4-class CNN model (39,708,960 bytes / 37.87 MB)
│   ├── requirements.txt                      # Verified Python dependencies (incl. plotly, fpdf2)
│   ├── streamlit_app.py                      # NeuroScan AI dashboard entry point (sidebar nav, theme, routing)
│   └── streamlit_app_backup.py               # Local-only backup of original Streamlit app (gitignored)
├── assets/
│   ├── classification_metrics.png            # Per-class precision, recall, F1 bar chart (55,638 bytes)
│   ├── classification_report.txt             # Text classification report + leakage & cross-check summary
│   ├── confusion_matrix.png                  # Counts + row-normalized confusion matrices (107,045 bytes)
│   ├── evaluation_report.json                # Machine-readable metrics, counts & model metadata
│   ├── pipeline_and_gradcam.png              # 4-class end-to-end preprocessing, seg & Grad-CAM figure
│   └── roc_curves.png                        # One-vs-Rest multi-class ROC curves (76,162 bytes)
├── screenshots/                              # 8 live rendered NeuroScan AI dashboard screenshots
│   ├── about_project.png
│   ├── dashboard_dark_desktop.png
│   ├── dashboard_light_desktop.png
│   ├── dashboard_light_mobile.png
│   ├── explainable_ai_studio.png
│   ├── image_processing_lab.png
│   ├── model_performance_light.png
│   └── single_mri_analysis.png
└── dataset/                                  # Local only — excluded from Git via .gitignore
    ├── train/                                # 43,200 .jpg images
    └── test/                                 # 800 .jpg images
```

*(Note: A separate sibling folder `github_staging/` holds the cloned GitHub repository used for staging commits without disturbing the original local project or dataset.)*

## 2.2 Purpose of Every Important File and Directory

| Path | Role / Purpose |
| :--- | :--- |
| `App/streamlit_app.py` | **Application entry point (NeuroScan AI).** Configures the wide layout, SVG medical emblem, collapsible 7-page sidebar navigation, Light/Dark theme toggle, model readiness pill, session controls, and page routing. |
| `App/streamlit_app_backup.py` | **Local backup only (gitignored).** Exact snapshot of the original pre-redesign `App/streamlit_app.py`. |
| `App/styles/theme.py` | Defines Inter font, navy/blue/teal/white Light & Dark CSS variables, card/badge styles, subtle hover transitions, and mobile-responsive breakpoints. |
| `App/utils/*` | Clean separation of concerns: `constants.py` (exact class mapping & disclaimers), `model_utils.py` (cached `load_model`, exact `preprocess_image`, cached functional Grad-CAM), `image_utils.py` (hardened upload validation, full OpenCV stages, zoom & split-compare), `metrics_utils.py` (dynamic `evaluation_report.json` loader + live ROC curves), `report_utils.py` (JSON/CSV/`fpdf2` PDF exporters). |
| `App/components/*` | `charts.py` (Light/Dark-aware Plotly visualizations) and `ui_cards.py` (KPI, prediction, info, badge, and disclaimer cards). |
| `App/views/*` | All 7 interactive dashboard pages (`dashboard`, `single_analysis`, `batch_analysis`, `image_processing`, `explainable_ai`, `model_performance`, `about`). Named `views/` rather than `pages/` to avoid duplicate auto-generated Streamlit sidebar links. |
| `App/model.h5` | **Actual trained model (untouched).** `39,708,960` bytes (`37.87 MB`), Keras `3.14.0` HDF5, `SHA-256: 3ABEB0DF8EEC33D69189AA0F7D3B2EB19B17B5A4BC93B7B122ABF7132423393B`. |
| `App/requirements.txt` | Verified Python requirements including `plotly>=5.18.0` and `fpdf2>=2.7.0`. |
| `.streamlit/config.toml` | Base Streamlit theme, upload size limit (`25 MB`), XSRF protection, and telemetry off. |
| `train.py` | Original training script reading `dataset/train` and `dataset/test` via `ImageDataGenerator` (`15` epochs, Adam, `categorical_crossentropy`). |
| `evaluate.py` | Reproducible offline evaluation script (no retraining) generating `assets/evaluation_report.json`, `classification_report.txt`, and 4 evaluation PNGs. |
| `assets/*` | Verified evaluation outputs and pipeline visualizations generated directly from `App/model.h5`. |
| `screenshots/*` | 8 live rendered screenshots of the redesigned NeuroScan AI dashboard (Light, Dark, Mobile, Single, Lab, XAI, Performance, About). |
| `README.md` | Updated GitHub documentation embedding live dashboard screenshots and verified evaluation metrics. |
| `.gitignore` | Excludes `dataset/`, archives, caches, virtualenvs, secrets, `*.keras`/`model_v2*`, `App/streamlit_app_backup.py`, IDE files, and `github_staging/`. |
| `dataset/` | Local only: `44,000` `.jpg` MRI images (`43,200` train / `800` test). Never pushed to Git. |

## 2.3 Application Entry Point & Module Connections

- **Entry point:** `App/streamlit_app.py`, executed via `streamlit run App/streamlit_app.py` (works from either the project root or `App/`).
- **Training → Model Artifact:** `train.py` trains the CNN on `dataset/train`, validates on `dataset/test`, and serializes `App/model.h5`.
- **Model Loading:**
  ```python
  MODEL_PATH = Path(__file__).resolve().parent / "model.h5"

  @st.cache_resource
  def load_model():
      return tf.keras.models.load_model(MODEL_PATH, compile=False)

  model = load_model()
  ```
  - `Path(__file__).resolve().parent / "model.h5"` guarantees the app finds `model.h5` regardless of the terminal's current working directory.
  - `@st.cache_resource` loads the `37.87 MB` model **once** per Streamlit server session rather than reloading on every UI interaction.
  - `compile=False` skips rebuilding unused training metrics during inference (verified `0.0` max prediction difference vs. `compile=True`).
- **Connection Between Modules at Runtime:**
  - Uploaded file → `PIL.Image.open(file)`
  - Branch A (Visualization): `apply_preprocessing_and_segmentation(image)` → `preprocessed_img`, `segmented_img`
  - Branch B (Inference): `preprocess_image(image)` → `model.predict(pred_array)` → class index + confidence
  - Branch C (Explainability): detects last `Conv2D` layer (`conv2d_2`) → `get_gradcam_heatmap(...)` → `draw_gradcam_overlay(image, heatmap)` → heatmap + red contour overlay
  - Batch Summary (Multiple mode): collects labels → `pd.Series(results).value_counts()` → Matplotlib bar chart rendered with `st.pyplot(fig)`.

---

# 3. Technology Stack

| Technology | Verified Installed Version | Spec in `App/requirements.txt` | Purpose & Actual Usage in Project |
| :--- | :--- | :--- | :--- |
| **Python** | `3.13.3` | Compatible `3.10–3.13` | Core programming language for training (`train.py`), evaluation (`evaluate.py`), and web app (`App/streamlit_app.py`). |
| **TensorFlow** | `2.21.0` | `tensorflow>=2.16.0` | Deep learning runtime backend: loads `model.h5`, executes CNN forward passes, and runs `tf.GradientTape` automatic differentiation for Grad-CAM. |
| **Keras** | `3.15.1` *(model saved with `3.14.0`)* | `keras>=3.0.0` | High-level neural network API: defines `Sequential` layers in `train.py`, builds functional sub-model for Grad-CAM, and converts arrays/images (`array_to_img`, `img_to_array`). |
| **CNN** | Custom 3-block | Built via Keras | Learns hierarchical spatial features (`32 → 64 → 128` filters) from `128×128×3` MRI inputs for 4-class classification. |
| **OpenCV (`cv2`)** | `4.12.0` (`opencv-python 4.12.0.88` installed locally) | `opencv-python-headless>=4.8.0` | Executes grayscale conversion, `5×5` Gaussian blur, CLAHE, Otsu thresholding, morphological open/dilate, bitwise-AND segmentation, heatmap thresholding, resizing, contour extraction, and red contour drawing. *(Headless build is recommended in `requirements.txt` for server/cloud compatibility without `libGL.so.1`.)* |
| **Streamlit** | `1.69.0` | `streamlit>=1.39.0` | Builds the interactive web frontend (`st.set_page_config`, `st.radio`, `st.file_uploader`, `st.columns`, `st.image`, `st.button`, `st.success`, `st.info`, `st.pyplot`, `@st.cache_resource`). |
| **NumPy** | `2.2.6` | `numpy>=1.26.0` | Array manipulation, image normalization (`/ 255.0`), batch dimension expansion (`np.expand_dims`), `argmax`/`max`, morphological `3×3` kernel creation, `uint8` clipping, and metric arrays. |
| **Pandas** | `2.2.3` | `pandas>=2.0.0` | Used in `Multiple Images` mode (`pd.Series(results).value_counts()`) to aggregate predicted class frequencies for the summary bar chart. |
| **Matplotlib** | `3.10.3` | `matplotlib>=3.7.0` | Provides `matplotlib.colormaps["jet"]` for Grad-CAM coloring, renders the batch prediction summary bar chart in Streamlit, and generates evaluation figures in `evaluate.py`. |
| **Seaborn** | `0.13.2` | `seaborn>=0.13.0` | Imported in `streamlit_app.py`; actively used in `evaluate.py` to plot styled raw and normalized confusion matrix heatmaps. |
| **Pillow (`PIL`)** | `11.2.1` | `pillow>=10.0.0` | Opens uploaded image streams (`Image.open`), converts color modes (`convert("RGB")`), resizes inputs to `(128, 128)`, and wraps NumPy outputs back into displayable `Image` objects. |
| **Scikit-learn** | `1.9.0` | `scikit-learn>=1.3.0` | Used in `evaluate.py` and live ROC computation (`utils/metrics_utils.py`) for `accuracy_score`, `precision_recall_fscore_support`, `confusion_matrix`, `classification_report`, `label_binarize`, `roc_curve`, `auc`, and `roc_auc_score`. |
| **Plotly** | `7.1.0` | `plotly>=5.18.0` | Renders all interactive, theme-aware charts in `App/components/charts.py` (dataset distribution, 4-class probabilities, raw/normalized confusion matrix, live ROC curves, per-class metrics, evaluation setting comparison, CNN parameter log-scale bars). |
| **fpdf2** | `2.8.7` | `fpdf2>=2.7.0` | Generates downloadable research-use PDF analysis summaries in `App/utils/report_utils.py` (no fabricated patient details or clinical diagnoses). |

*(Additional transitive packages verified: `h5py 3.14.0`, `scipy 1.17.1`, `protobuf 7.36.2`.)*

---

# 4. Dataset Analysis

## 4.1 Dataset Name and Source Verification

- **Inherited (Incorrect) README Claim:** The original upstream README (from HealthCoder / `Nirmit1910/alzheimers-detection`) cited `sachinkumar413/alzheimer-mri-dataset` with **6,400** `128×128` images (`Mild: 896`, `Moderate: 64`, `Non: 3,200`, `Very Mild: 2,240`).
- **Actual Local Dataset Verified:** Our local `dataset/` directory contains **44,000 `.jpg` images** (`43,200` in `train/`, `800` in `test/`), with totals of **10,000 Mild**, **10,000 Moderate**, **12,800 Non**, and **11,200 Very Mild**.
- **Exact Origin Verification Status:** **Not verified from local metadata.** There is no local `manifest.json`, `LICENSE`, or download log inside `dataset/`. The exact class totals (`44,000`: `12,800 / 11,200 / 10,000 / 10,000`) match the structure commonly distributed on Kaggle as balanced/augmented 4-class Alzheimer's MRI datasets (e.g., Aryan Singhal's *Alzheimer's Disease Multiclass Images Dataset*, derived from earlier 4-class MRI collections). Because no local provenance file exists, we explicitly mark the exact download source as *likely Kaggle-derived, exact archive provenance not locally verified*.

## 4.2 Verified Image Counts & Class-Wise Distribution

Every file in `dataset/train` and `dataset/test` was counted directly via Python filesystem inspection:

| Class Index | Folder Name | Display Label | Train Images | Test Images | Total Images | Share of Total |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `0` | `MildDemented` | Mild Demented | 9,800 | 200 | 10,000 | 22.73% |
| `1` | `ModerateDemented` | Moderate Demented | 9,800 | 200 | 10,000 | 22.73% |
| `2` | `NonDemented` | Non Demented | 12,600 | 200 | 12,800 | 29.09% |
| `3` | `VeryMildDemented` | Very Mild Demented | 11,000 | 200 | 11,200 | 25.45% |
| — | **TOTAL** | — | **43,200** | **800** | **44,000** | **100.00%** |

- **Train / Test Split Ratio:** `43,200 / 44,000 = 98.18%` training, `800 / 44,000 = 1.82%` evaluation.
- **Note on Validation Set:** `train.py` sets `val_dir = "dataset/test"`. There is **no separate held-out validation split** distinct from the test split—meaning `dataset/test` served as `validation_data` during training epochs and also as our evaluation split.

## 4.3 Verified Image Formats, Dimensions & Color Modes

- **File Format (Exhaustive):**
  - `train/`: **43,200 / 43,200** files are `.jpg`
  - `test/`: **800 / 800** files are `.jpg`
- **Image Dimensions & Color Modes:**
  - **Test split (exhaustive, `n = 800`):**
    - `200×190` px: `661` images (`82.63%`)
    - `180×180` px: `139` images (`17.38%`)
    - Color mode: `RGB` for **800 / 800** images (`100%`)
  - **Train split (stratified sample, `n = 4,000`, 1,000 per class):**
    - `200×190` px: `3,281` images (`82.03%`)
    - `180×180` px: `713` images (`17.83%`)
    - `176×208` px: `6` images (`0.15%`)
    - Color mode: `RGB` (`3,994`), grayscale `L` (`6`). *(Keras `flow_from_directory` and Streamlit's `.convert("RGB")` convert grayscale images to 3 channels automatically.)*

## 4.4 Four Classification Categories

| Index | Label | General Clinical Concept *(Educational Context Only)* |
| :---: | :--- | :--- |
| `0` | **Mild Demented** | Noticeable memory and cognitive difficulties affecting some daily activities; more pronounced cortical/ventricular changes than very mild cases. |
| `1` | **Moderate Demented** | More significant cognitive impairment and functional decline; more visible structural atrophy in typical MRI examples. |
| `2` | **Non Demented** | No dementia-related cognitive impairment represented in the class label. |
| `3` | **Very Mild Demented** | Subtle early memory/cognitive changes that closely resemble healthy aging in 2D MRI slices. |

## 4.5 Class Imbalance

- **Training split:** Mildly imbalanced (ratio of largest to smallest class = `12,600 / 9,800 = 1.29 : 1`). This is far more balanced than the original 6,400-image dataset (where `Non: 3,200` vs. `Moderate: 64` was `50 : 1`!), because balanced/augmented or synthetic samples were likely used to expand *Moderate Demented* and *Mild Demented*.
- **Test split:** Perfectly balanced (`200` images per class, `1 : 1 : 1 : 1`). Because every class has equal support (`200`), macro-average and weighted-average metrics are identical on the full test split.

## 4.6 Data Augmentation & Normalization (`train.py`)

```python
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)
val_gen = ImageDataGenerator(rescale=1./255)
```
- **Rescaling:** Multiplies pixel intensities `[0, 255]` by `1/255` → `[0.0, 1.0]`.
- **Random Rotation:** `±10°` small angular jitter.
- **Random Zoom:** `±10%` scale variation.
- **Horizontal Flip:** Mirrors the MRI slice left-to-right (anatomically plausible for coronal/axial views assumed roughly symmetric).
- **Evaluation:** Only `rescale=1./255` (no random augmentation).

## 4.7 Exact Duplicate Findings & Potential Data Leakage

An exhaustive **MD5 byte-level hash comparison** was executed by `evaluate.py` across all `43,200` training files and all `800` test files:

| Audit Metric | Verified Result |
| :--- | :--- |
| Unique hashes inside `dataset/test` | **800 / 800** (no internal exact duplicates inside `test/`) |
| Unique test images with exact MD5 match in `dataset/train` | **11 / 800 (`1.38%`)** |
| Total training file copies matching those 11 test images | **50** (`MildDemented`: `5` copies; `ModerateDemented`: `45` copies) |
| Same-class exact test matches | `MildDemented`: **3**, `ModerateDemented`: **8**, `NonDemented`: **0**, `VeryMildDemented`: **0** |
| Cross-class exact test matches | **0** |

**Important Scientific Integrity Disclosures:**
1. **Not Verified Patient-Independent:** Neither filenames (UUID-style strings such as `00046ff7-0fae-4796-9a2b-2df47095bfe6.jpg`) nor local metadata contain patient/subject IDs. **We cannot claim that `train/` and `test/` are patient-independent.**
2. **Near-Duplicate / Augmented Leakage Risk:** Because augmented datasets commonly generate rotated, shifted, brightness-adjusted, or GAN-synthesized copies of a much smaller pool of original MRI scans, near-duplicate images derived from the same patient scan may exist across `train/` and `test/` even when MD5 hashes differ.
3. **Validation/Test Reuse:** `train.py` passed `dataset/test` as `validation_data`, meaning there is no strictly blind third split.

## 4.8 Dataset Limitations Summary

- Exact Kaggle dataset URL/license provenance is not locally stored.
- No patient IDs or demographic/clinical metadata (age, sex, MMSE, CDR, scanner type).
- `11` exact byte-identical duplicates (plus possible near-duplicates) overlap between `train/` and `test/`.
- Only `800` test images (`1.82%` of total `44,000`), and `dataset/test` doubled as `validation_data`.
- 2D JPEG lossy-compressed slices (not clinical 3D NIfTI/DICOM volumes).

---

# 5. Complete Image Processing Pipeline

> **Critical Distinction (Visualization Branch vs. CNN Inference Branch):**
> In `App/streamlit_app.py`, the **OpenCV preprocessing and segmentation pipeline** (`Grayscale → Gaussian Blur → CLAHE → Otsu → Morphology → Bitwise AND`) produces images for **visual inspection in the UI only**. The **actual tensor fed to `App/model.h5`** is generated by `preprocess_image()`, which performs **RGB conversion → PIL resize to `128×128` → division by `255.0`** (matching `train.py`'s `ImageDataGenerator`).

## 5.1 Dual-Branch Image Processing Workflow Diagram

```mermaid
flowchart TD
    A["Uploaded Brain MRI (JPG / JPEG / PNG)"] --> B["PIL.Image.open(file)"]
    B --> C["Convert to RGB (image.convert('RGB'))"]

    subgraph VIS["Branch A: Visualization Only (apply_preprocessing_and_segmentation)"]
        C --> V1["Grayscale Conversion (cv2.cvtColor RGB2GRAY)"]
        V1 --> V2["Gaussian Blur (5x5 kernel, sigma=0)"]
        V2 --> V3["CLAHE (clipLimit=2.0, tileGridSize=8x8)"]
        V3 --> V4["Preprocessed Image Display (GRAY2RGB)"]
        V3 --> V5["Otsu Thresholding (BINARY + OTSU)"]
        V5 --> V6["Morphological Opening (3x3 ones, 2 iterations)"]
        V6 --> V7["Morphological Dilation (3x3 ones, 1 iteration)"]
        V7 --> V8["Bitwise AND Masking with Original RGB"]
        V8 --> V9["Segmented Brain Display"]
    end

    subgraph INF["Branch B: CNN Inference Input (preprocess_image)"]
        C --> I1["PIL Resize to (128, 128)"]
        I1 --> I2["Convert to NumPy & Normalize (/ 255.0)"]
        I2 --> I3["Expand Batch Dimension -> (1, 128, 128, 3)"]
        I3 --> I4["CNN Model Prediction (App/model.h5)"]
    end
```

## 5.2 Step-by-Step Technical Breakdown

| Step | Stage | Input → Output | Key Implementation |
| :---: | :--- | :--- | :--- |
| **1** | **Original MRI Acquisition** | Upload stream → `PIL.Image` | `image = Image.open(file)` (`jpg`, `jpeg`, `png`). Preserves original dimensions (e.g., `200×190`). |
| **2** | **RGB Conversion** | `PIL.Image` (any mode) → 3-ch RGB `(H, W, 3)` | `image.convert("RGB")`. Ensures grayscale (`L`) and alpha (`RGBA`) images work cleanly in both branches. |
| **3** | **Grayscale Conversion** *(Viz)* | `(H, W, 3)` RGB → `(H, W)` `uint8` | `gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)`. Reduces redundant color channels because structural MRI is intensity-based. **Formula:** $Y = 0.299R + 0.587G + 0.114B$. |
| **4** | **Gaussian Blur / Noise Reduction** *(Viz)* | `(H, W)` → `(H, W)` smoothed | `blurred = cv2.GaussianBlur(gray, (5, 5), 0)`. Smooths high-frequency acquisition/JPEG noise while keeping larger anatomical contours intact. **Formula:** $G(x,y) = \frac{1}{2\pi\sigma^2}\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right)$; for `ksize=5, σ=0`, OpenCV computes $\sigma = 0.3 \times ((5-1)\times 0.5 - 1) + 0.8 = 1.1$. |
| **5** | **CLAHE Contrast Enhancement** *(Viz)* | `(H, W)` → `(H, W)` enhanced | `clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` then `preprocessed_gray = clahe.apply(blurred)`. Divides the image into an `8×8` grid of local tiles, computes histograms per tile, clips peaks above relative `clipLimit=2.0` to prevent over-amplifying noise, redistributes clipped counts uniformly, applies CDF equalization, and bilinearly interpolates tile boundaries. **Formula (per tile CDF):** $s_k = \text{round}\left((L-1)\sum_{j=0}^{k}\frac{n_j}{N}\right)$. Displayed as `preprocessed_rgb` via `COLOR_GRAY2RGB`. |
| **6** | **Otsu's Thresholding** *(Viz)* | `(H, W)` → `(H, W)` binary `{0, 255}` | `_, thresholded = cv2.threshold(preprocessed_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`. Automatically selects the threshold $t^*$ maximizing inter-class variance $\sigma_B^2(t) = \omega_0(t)\omega_1(t)(\mu_0(t) - \mu_1(t))^2$. *(Observed on sample Mild scan: $t^* = 96.0$.)* |
| **7** | **Morphological Opening (Erosion → Dilation)** *(Viz)* | Binary → cleaned binary | `kernel = np.ones((3,3), np.uint8)` then `mask = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel, iterations=2)`. **Erosion** $(A \ominus B) = \{z \mid B_z \subseteq A\}$ removes isolated white noise specks; **Dilation** $(A \oplus B) = \{z \mid (\hat{B})_z \cap A \neq \emptyset\}$ restores the main foreground size. Opening is $A \circ B = (A \ominus B) \oplus B$. |
| **8** | **Morphological Dilation** *(Viz)* | Binary → slightly expanded mask | `mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)`. Bridges tiny boundary gaps and preserves subtle perimeter tissue in the mask. |
| **9** | **Bitwise-AND Masking / Brain Segmentation** *(Viz)* | Original RGB + Binary mask → Segmented RGB | `segmented = cv2.bitwise_and(img_array, img_array, mask=mask)`. Keeps original pixel values where `mask == 255` and sets background pixels to `0` (black). **Formula:** $S(x,y,c) = I(x,y,c) \land M(x,y)$. |
| **10** | **Image Resizing to `128×128`** *(CNN)* | `(H, W, 3)` → `(128, 128, 3)` | `image = image.resize((128, 128))`. Matches the fixed `InputLayer` shape `(None, 128, 128, 3)` required by `App/model.h5`. *(PIL default resampling is bicubic; `train.py`'s `ImageDataGenerator` defaults to nearest-neighbor.)* |
| **11** | **Pixel Normalization** *(CNN)* | `uint8 [0, 255]` → `float [0.0, 1.0]` | `image = np.array(image) / 255.0`. Scales inputs to unit range for numerically stable neural network inference matching `rescale=1./255` in `train.py`. **Formula:** $x_{\text{norm}} = \frac{x}{255.0}$. |
| **12** | **Batch Dimension Expansion** *(CNN)* | `(128, 128, 3)` → `(1, 128, 128, 3)` | `image = np.expand_dims(image, axis=0)`. Adds batch axis `N=1` expected by Keras `model.predict()`. |

### Exact Source Snippet (`App/streamlit_app.py`)

```python
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((128, 128))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def apply_preprocessing_and_segmentation(image):
    img_array = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    preprocessed_gray = clahe.apply(blurred)
    preprocessed_rgb = cv2.cvtColor(preprocessed_gray, cv2.COLOR_GRAY2RGB)

    _, thresholded = cv2.threshold(preprocessed_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    segmented = cv2.bitwise_and(img_array, img_array, mask=mask)
    return Image.fromarray(preprocessed_rgb), Image.fromarray(segmented)
```

---

# 6. Brain MRI Segmentation

## 6.1 Definition & Purpose

**Image segmentation** partitions a digital image into meaningful regions based on intensity, texture, or semantic properties. In this application, segmentation isolates the **brighter foreground brain tissue** from the dark MRI background for side-by-side visual inspection.

> **Clinical Disclaimer:** The segmented region produced by Otsu thresholding and morphological filtering is a **visual intensity-based foreground mask**. It is **not** a clinically verified lesion, atrophy, or disease region.

## 6.2 Algorithm, Math & Workflow

1. **Otsu's Automatic Thresholding:** Evaluates all candidate thresholds $t \in [0, 255]$ over the CLAHE-enhanced grayscale histogram $p(i)$:
   $$\omega_0(t) = \sum_{i=0}^{t} p(i), \quad \omega_1(t) = \sum_{i=t+1}^{255} p(i)$$
   $$\mu_0(t) = \frac{\sum_{i=0}^{t} i\,p(i)}{\omega_0(t)}, \quad \mu_1(t) = \frac{\sum_{i=t+1}^{255} i\,p(i)}{\omega_1(t)}$$
   $$t^* = \arg\max_{t} \Big[\omega_0(t)\,\omega_1(t)\,\big(\mu_0(t) - \mu_1(t)\big)^2\Big]$$
   Output mask pixel: $M_0(x,y) = 255$ if $I_{\text{CLAHE}}(x,y) > t^*$, else $0$.
2. **Morphological Cleanup (`3×3` square structuring element of ones):**
   - `cv2.MORPH_OPEN` (`iterations=2`): Two rounds of erosion followed by two rounds of dilation strip small bright speckles outside the brain.
   - `cv2.MORPH_DILATE` (`iterations=1`): Gently expands the mask boundary by 1 pixel to avoid over-clipping cortical edges.
3. **Mask Application:** `cv2.bitwise_and(img_array, img_array, mask=mask)` extracts the foreground RGB pixels onto a clean black background.

```mermaid
flowchart LR
    A["CLAHE Grayscale Image"] --> B["Histogram & Otsu Max Between-Class Variance"]
    B --> C["Binary Mask (0 / 255)"]
    C --> D["Morphological Opening (3x3, 2 iters)"]
    D --> E["Morphological Dilation (3x3, 1 iter)"]
    E --> F["Bitwise AND with Original RGB"]
    F --> G["Segmented Brain Visualization"]
```

## 6.3 Output Visualization

Column 3 of `assets/pipeline_and_gradcam.png` shows the actual segmentation output across all four MRI classes (`Mild`, `Moderate`, `Non`, `Very Mild Demented`). Notice how dark background pixels are cleanly removed while internal dark ventricles/sulci can also fall below the global Otsu threshold.

## 6.4 Advantages, Disadvantages & Limitations

- **Advantages:** Fast (`~59 ms` combined with preprocessing on CPU), deterministic, zero training data needed, automatically adapts threshold $t^*$ per scan.
- **Disadvantages & Limitations:**
  - **Intensity-only assumption:** Assumes a bimodal intensity distribution (bright brain vs. dark background); dark internal cerebrospinal fluid/ventricles and deep sulci get masked out too.
  - **No skull-stripping / semantic understanding:** If a raw MRI contains skull, eyes, neck, or bright artifacts, Otsu includes them in the foreground mask.
  - **Sensitivity to CLAHE / illumination bias:** Non-uniform intensity bias fields can produce patchy holes or clipped cortical tissue (visible in column 3 of the `Very Mild Demented` sample in `assets/pipeline_and_gradcam.png`).
  - **Visualization only:** Not passed into `App/model.h5` for prediction.

---

# 7. CNN Architecture

## 7.1 Inspected Model Metadata (`App/model.h5`)

Verified directly from HDF5 attributes inside `App/model.h5`:
- **Format / Backend:** HDF5 (`.h5`), Keras `3.14.0`, TensorFlow backend, `float32` precision, `channels_last`
- **File Size:** `39,708,960` bytes (`37.87 MB`)
- **Model Class:** `Sequential` (`name="sequential"`)
- **SHA-256:** `3ABEB0DF8EEC33D69189AA0F7D3B2EB19B17B5A4BC93B7B122ABF7132423393B`
- **Input Shape:** `(None, 128, 128, 3)` | **Output Shape:** `(None, 4)`
- **Kernel Initializer:** `GlorotUniform` | **Bias Initializer:** `Zeros`

## 7.2 Layer-by-Layer Architecture & Exact Parameter Counts

| # | Layer Name | Layer Type | Configuration | Output Shape | Param Formula | Parameters |
| :-: | :--- | :--- | :--- | :--- | :--- | ---: |
| 0 | `input_layer` | `InputLayer` | `batch_shape=[None, 128, 128, 3]` | `(None, 128, 128, 3)` | — | `0` |
| 1 | `conv2d` | `Conv2D` | 32 filters, `3×3`, stride `1`, `valid`, ReLU | `(None, 126, 126, 32)` | $(3\times 3\times 3 + 1)\times 32$ | `896` |
| 2 | `max_pooling2d` | `MaxPooling2D` | pool `2×2`, stride `2`, `valid` | `(None, 63, 63, 32)` | — | `0` |
| 3 | `conv2d_1` | `Conv2D` | 64 filters, `3×3`, stride `1`, `valid`, ReLU | `(None, 61, 61, 64)` | $(3\times 3\times 32 + 1)\times 64$ | `18,496` |
| 4 | `max_pooling2d_1` | `MaxPooling2D` | pool `2×2`, stride `2`, `valid` | `(None, 30, 30, 64)` | — | `0` |
| 5 | `conv2d_2` | `Conv2D` | 128 filters, `3×3`, stride `1`, `valid`, ReLU *(Grad-CAM)* | `(None, 28, 28, 128)` | $(3\times 3\times 64 + 1)\times 128$ | `73,856` |
| 6 | `max_pooling2d_2` | `MaxPooling2D` | pool `2×2`, stride `2`, `valid` | `(None, 14, 14, 128)` | — | `0` |
| 7 | `flatten` | `Flatten` | $14 \times 14 \times 128$ | `(None, 25088)` | — | `0` |
| 8 | `dense` | `Dense` | 128 units, ReLU | `(None, 128)` | $(25088 + 1)\times 128$ | `3,211,392` |
| 9 | `dropout` | `Dropout` | rate `0.5` (training only) | `(None, 128)` | — | `0` |
| 10 | `dense_1` | `Dense` | 4 units, Softmax | `(None, 4)` | $(128 + 1)\times 4$ | `516` |

- **Total Trainable Parameters:** **`3,305,156`** (`97.16%` of weights reside in the `flatten → dense` transition!)
- **Non-Trainable Parameters:** **`0`**
- **Optimizer State Parameters (when loaded compiled):** `2` (`total = 3,305,158` shown by Keras `model.summary()` with `compile=True`)

## 7.3 Training Configuration (Verified from `model.h5` & `train.py`)

| Setting | Verified Value |
| :--- | :--- |
| Optimizer | `Adam` |
| Learning Rate | `0.001` (`0.0010000000474974513` in float32) |
| Adam Hyperparameters | `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-7`, `amsgrad = False`, `weight_decay = None` |
| Loss Function | `categorical_crossentropy` |
| Training Metric | `accuracy` |
| Batch Size (`train.py`) | `32` |
| Epochs (`train.py`) | `15` |
| Training Augmentation | `rescale=1/255`, `rotation_range=10`, `zoom_range=0.1`, `horizontal_flip=True` |
| Validation Directory (`train.py`) | `dataset/test` (`rescale=1/255`) |
| Serialization | `model.save("App/model.h5")` |
| Epoch-by-Epoch Training History | *Not verified (no training log file saved in project).* |

## 7.4 Core Mathematical Formulas

- **Output Spatial Dimension (Valid Conv / Pool):**
  $$O = \left\lfloor \frac{I - K}{S} \right\rfloor + 1$$
  *(Example: `conv2d`: $\lfloor(128-3)/1\rfloor + 1 = 126$; `max_pooling2d_1`: $\lfloor(61-2)/2\rfloor + 1 = 30$.)*
- **2D Convolution:**
  $$Y(i, j, k) = b_k + \sum_{c=1}^{C_{\text{in}}} \sum_{m=0}^{K_h-1} \sum_{n=0}^{K_w-1} X(i+m, j+n, c)\, W(m, n, c, k)$$
- **ReLU Activation:** $\text{ReLU}(z) = \max(0, z)$
- **2×2 Max Pooling (stride 2):**
  $$P(i, j, k) = \max_{m, n \in \{0, 1\}} X(2i + m, 2j + n, k)$$
- **Softmax Output (4 classes):**
  $$\hat{y}_i = \frac{e^{z_i}}{\sum_{j=0}^{3} e^{z_j}}, \quad \sum_{i=0}^{3} \hat{y}_i = 1$$
- **Categorical Cross-Entropy Loss (one-hot target $y$):**
  $$\mathcal{L} = -\sum_{i=0}^{3} y_i \log(\hat{y}_i + \epsilon)$$
- **Adam Optimizer Update (step $t$):**
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
- **Parameter Counts:**
  - `Conv2D`: $(K_h \times K_w \times C_{\text{in}} + 1) \times C_{\text{out}}$
  - `Dense`: $(N_{\text{in}} + 1) \times N_{\text{out}}$

## 7.5 CNN Architecture Diagram

```mermaid
flowchart LR
    I["Input\n128x128x3"] --> C1["Conv2D (32, 3x3, ReLU)\n126x126x32 | 896 params"]
    C1 --> P1["MaxPool2D (2x2)\n63x63x32"]
    P1 --> C2["Conv2D (64, 3x3, ReLU)\n61x61x64 | 18,496 params"]
    C2 --> P2["MaxPool2D (2x2)\n30x30x64"]
    P2 --> C3["Conv2D (128, 3x3, ReLU)\n28x28x128 | 73,856 params\n(Grad-CAM Target)"]
    C3 --> P3["MaxPool2D (2x2)\n14x14x128"]
    P3 --> F["Flatten\n25,088"]
    F --> D1["Dense (128, ReLU)\n128 | 3,211,392 params"]
    D1 --> DR["Dropout (0.5)\n128"]
    DR --> D2["Dense (4, Softmax)\n4 | 516 params"]
```

---

# 8. Grad-CAM Explainable AI

## 8.1 Definition & Purpose

**Explainable AI (XAI)** refers to techniques that make machine learning predictions interpretable to humans. **Grad-CAM** (Selvaraju et al., ICCV 2017) is a post-hoc visual explanation method that uses gradients flowing into the final convolutional layer to highlight coarse spatial regions that most strongly influenced the model's prediction for a chosen class.

> **Important Distinction:** Grad-CAM highlights image regions **that influenced the CNN's mathematical score** for the predicted class. It does **not** prove or directly localize clinically damaged, atrophied, or diseased tissue.

## 8.2 Step-by-Step Implementation & Math (`App/streamlit_app.py`)

1. **Target Layer:** Automatically selects the last `Conv2D` layer (`conv2d_2`, output feature maps shape `(1, 28, 28, 128)`).
2. **Functional Rebuild:** Constructs a functional `tf.keras.Model(inputs, [last_conv_output, x])` by looping through `model.layers`, avoiding Keras 3 Sequential `.output` attribute issues.
3. **Gradient Calculation (`tf.GradientTape`):** Computes the partial derivative of the target class score $y^c$ (predicted softmax probability for class $c = \arg\max_j y^j$) with respect to each feature map activation $A^k$ of `conv2d_2`:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^{28} \sum_{j=1}^{28} \frac{\partial y^c}{\partial A_{i,j}^k}, \quad Z = 28 \times 28 = 784$$
   *(Implemented via `pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))`.)*
4. **Weighted Combination + ReLU:** Multiplies each feature map by its importance weight and discards negative contributions:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{128} \alpha_k^c A^k\right)$$
5. **Safe Min-Max Normalization (0–1):**
   $$H(i, j) = \begin{cases} \dfrac{L_{\text{Grad-CAM}}^c(i, j)}{\max_{u,v} L_{\text{Grad-CAM}}^c(u, v)}, & \text{if } \max > 0 \\ 0, & \text{otherwise} \end{cases}$$
6. **Color Mapping & Overlay (`draw_gradcam_overlay`):**
   - Scales heatmap to `uint8` (`0–255`).
   - Maps through `matplotlib.colormaps["jet"]` (blue = low influence, green/yellow = moderate, red = high).
   - Resizes heatmap to the **original** uploaded image dimensions `(W, H)`.
   - Blends with the original RGB image using `alpha = 0.4`:
     $$I_{\text{overlay}} = \text{clip}\big(0.4 \cdot H_{\text{jet}} + 0.6 \cdot I_{\text{orig}},\, 0,\, 255\big)$$
7. **Red Contour Highlighting:**
   - Binary thresholds the `uint8` heatmap at **`150`** (`cv2.threshold(heatmap, 150, 255, cv2.THRESH_BINARY)` — approximately top `41%` of normalized intensity).
   - Resizes binary mask to `(W, H)`.
   - Extracts external boundaries via `cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`.
   - Draws `2`-pixel **red** outlines `(255, 0, 0)` on the RGB overlay using `cv2.drawContours`.

## 8.3 Advantages & Limitations

- **Advantages:** Architecture-agnostic for CNNs, requires no retraining, runs in `~0.76 s` on CPU, visually intuitive red contours pinpoint top-activation regions.
- **Limitations:** Coarse `28×28` spatial resolution before upsampling; uses softmax probabilities (not pre-softmax logits) in the gradient channel, which can saturate when confidence is near `1.0`; occasionally highlights peripheral/border regions on subtle *Non Demented* vs. *Very Mild Demented* scans (visible in `assets/pipeline_and_gradcam.png`).

---

# 9. Classification and Prediction

- **Class Order (alphabetical from `flow_from_directory`):**
  - `0` → `Mild Demented` (`MildDemented`)
  - `1` → `Moderate Demented` (`ModerateDemented`)
  - `2` → `Non Demented` (`NonDemented`)
  - `3` → `Very Mild Demented` (`VeryMildDemented`)
- **Input Validation:** `st.file_uploader` restricts extensions to `["jpg", "png", "jpeg"]` in both modes. Any PIL-supported color mode (`RGB`, `L`, `RGBA`) is converted to 3-channel `RGB`. *(Corrupted files renamed to `.jpg` are not currently caught by `try/except`; see Section 13.)*
- **Tensor Preparation:** `RGB → (128, 128) → float/255.0 → expand_dims(axis=0)` producing shape `(1, 128, 128, 3)`.
- **Prediction & Selection:** `pred = model.predict(pred_array)` returns a `(1, 4)` softmax vector summing to `1.0`. `idx = np.argmax(pred)` selects the winning class; `conf = np.max(pred) * 100` computes the confidence percentage.
- **Single-Image Mode:** Uploads 1 image → displays Original, Preprocessed, and Segmented side by side → waits for **Predict** button → prints `Diagnosis: {classes[idx]}` + `Confidence: {conf:.2f}%` + `400 px` Grad-CAM contour overlay.
- **Multiple-Image Mode:** Uploads `≥1` images → loops automatically through each file → displays 4 columns (`Original`, `Preprocessed`, `Segmented`, `Focus ({label})`) + `filename → **{label}**` → aggregates counts via `pd.Series(results).value_counts()` → plots Matplotlib bar chart titled `"Prediction Summary"`.
- **Confidence Score vs. Model Accuracy:**
  - **Confidence score** (e.g., `87.89%`) is the softmax probability assigned by the network to *one specific uploaded image*; neural networks can be *overconfident* even when wrong.
  - **Model accuracy** (`90.625%` / `90.62%`) is the fraction of correctly classified images across the entire labeled evaluation dataset (`725 / 800`).

---

# 10. Streamlit Application (NeuroScan AI — Phase 2 Dual-Theme Workstation)

## 10.1 Dual-Theme Design System (`App/styles/theme.py`)

NeuroScan AI ships two independently crafted, cohesive visual themes toggled live from the collapsible sidebar (defaulting to the **Violet Dark Workstation**):
- **Violet Dark Workstation:** Near-black obsidian canvas (`#08090F`), subtle purple ambient lighting, violet/indigo accents (`#8B5CF6`, `#6366F1`), dark diagnostic MRI viewport canvases (`#05060A`), thin hairline borders, compact toolbars, and high-contrast typography (`#F1F5F9` / `#CBD5E1`).
- **Minimalist Blue Light Console:** Airy soft-white canvas (`#F6F8FC`), pure white rounded cards with layered subtle shadows, electric blue accents (`#2563EB`), generous whitespace, and large tight-tracked **`Plus Jakarta Sans` + `Inter`** typography.
- **Dynamic Plotly Palettes (`App/components/charts.py`):** Charts automatically match `Purples` / violet-indigo in Dark Mode and `Blues` / electric-blue-teal in Light Mode with high-contrast legends, ticks, and colorbars.

## 10.2 Seven-Page Interactive Workstation

| Page (`App/views/`) | Phase 2 Features & Interactive Controls |
| :--- | :--- |
| **1. Dashboard** (`dashboard.py`) | Prominent dark-canvas MRI preview (active scan or verified `assets/pipeline_and_gradcam.png` reference), **New Analysis** & **Open Explainable AI Studio** CTAs, dynamically loaded verified KPIs (`90.62%` accuracy, `90.65%` macro precision, `90.62%` macro recall, `90.58%` macro F1, `98.65%` macro ROC-AUC), interactive **Workspace Modules** navigation cards, dataset distribution chart, and recent session analyses. |
| **2. Single MRI Analysis** (`single_analysis.py`) | Dedicated **MRI Workstation** with large central dark viewport, **9-stage selector** (`Original MRI`, `Preprocessed (CLAHE)`, `Grayscale`, `Gaussian Blur`, `Otsu Threshold Mask`, `Morphological Mask`, `Brain Segmentation`, `Grad-CAM Heatmap`, `Contour Overlay`), working display-only toolbar (**Zoom `1.0×–3.0×`, Brightness `0.5–1.8`, Contrast `0.5–1.8`, Heatmap Opacity `0.05–0.95`, Contours toggle, Single Canvas / Split Compare**), zero-truncation scan metadata strip, compact prediction panel + 4-class Plotly probability chart, expandable preprocessing gallery, and **JSON / CSV / PNG / PDF** exports. |
| **3. Batch MRI Analysis** (`batch_analysis.py`) | Multi-file drag-and-drop uploader, uploaded preview gallery, resilient error handling (skips corrupt/unsupported files cleanly), `Analyze All` with progress bar, search/filter/sort controls, classification cards with color badges, Plotly distribution chart, summary table, CSV & JSON exports. |
| **4. Image Processing Lab** (`image_processing.py`) | Interactive sliders for Gaussian kernel (`3–11`), CLAHE clip limit (`0.5–8.0`), tile grid (`2–16`), morphological kernel (`3–9`), opening, extra erosion, and dilation iterations *(visualization only — never alters CNN input)*. |
| **5. Explainable AI Studio** (`explainable_ai.py`) | Flagship dark-canvas Grad-CAM Studio comparing **Original Brain MRI** vs. **Grad-CAM Overlay**, target classification selector, opacity slider (`0.05–0.95`), colormap selector (`jet`, `turbo`, `viridis`, `inferno`, `plasma`, `magma`), contour toggle, threshold slider (`50–240`), split divider, **Expanded View** toggle, working **Reset Controls** button, standalone heatmap + split-wipe cards, and PNG downloads. |
| **6. Model Performance** (`model_performance.py`) | Dynamic KPI cards, interactive raw/normalized Plotly confusion matrix, live ROC curves (fallback to `assets/roc_curves.png`), per-class P/R/F1 chart, full vs. deduplicated vs. `ImageDataGenerator` comparison, dataset & MD5 leakage audit, live CNN layer table & log-scale parameter chart, and raw report viewer. |
| **7. About Project** (`about.py`) | Clean expandable sections covering title, overview, objectives, methodology, stack, architecture, advantages, limitations, future enhancements, GitHub link, HealthCoder attribution, licensing, and disclaimer. |

## 10.2 Sidebar, Caching & Error Handling

- **Sidebar:** Original geometric neuroscience SVG emblem, active-highlighted radio navigation (`views/` avoids auto-duplicate links), **Dark Workstation Theme** toggle, compact status pills (`Model Ready • App/model.h5`, active scan name), and session controls.
- **Performance Caching:** `@st.cache_resource` caches `load_cnn_model()`, `get_last_conv_layer_name()`, and `build_gradcam_model()`. `@st.cache_data` caches evaluation reports and live ROC curves. `st.session_state` caches prediction results and per-class Grad-CAM heatmaps so slider adjustments trigger **zero** repeated model inference.
- **Hardened Validation (`validate_and_load_image`):** Gracefully handles unsupported extensions, `0`-byte files, `>15 MB` uploads, corrupted bytes (`UnidentifiedImageError`/`OSError`), tiny (`<32 px`) or huge (`>4096 px`) dimensions, grayscale (`L`), and `RGBA` inputs with clear user-facing alerts.

## 10.3 Frontend ↔ Model Communication

Streamlit runs Python server-side. On every user event (upload, nav switch, slider change), Streamlit reruns `App/streamlit_app.py` in memory while preserving `@st.cache_resource` models and `st.session_state` results, pushing updated components and Plotly figures over WebSocket (`/_stcore/stream`).

---

# 11. System Architecture and Diagrams

### 11.1 Overall System Architecture

```mermaid
flowchart TB
    U["User (Web Browser)"] <-->|"HTTP / WebSocket (localhost:8501)"| ST["Streamlit Frontend (App/streamlit_app.py)"]
    ST --> CV["OpenCV Pipeline\n(Gray -> Blur -> CLAHE -> Otsu -> Morph -> Mask)"]
    ST --> PP["Tensor Prep\n(RGB -> 128x128 -> /255.0)"]
    PP --> M["Cached CNN Model\n(App/model.h5 via @st.cache_resource)"]
    M --> PRED["Softmax Probabilities\n(4 Classes)"]
    M --> GC["Grad-CAM Engine\n(tf.GradientTape on conv2d_2)"]
    GC --> CNT["Jet Heatmap + Contour Overlay\n(Threshold > 150, Red Outline)"]
    PRED --> UI["Diagnosis / Confidence / Batch Bar Chart"]
    CV --> UI
    CNT --> UI
    UI --> ST
```

### 11.2 Image Preprocessing Pipeline

```mermaid
flowchart LR
    A["MRI (RGB)"] --> B["Grayscale\nRGB2GRAY"]
    B --> C["Gaussian Blur\n5x5, sigma=0"]
    C --> D["CLAHE\nclip=2.0, grid=8x8"]
    D --> E["Preprocessed Display\nGRAY2RGB"]
```

### 11.3 Brain Segmentation Workflow

```mermaid
flowchart LR
    A["CLAHE Grayscale"] --> B["Otsu Thresholding\nBINARY + OTSU"]
    B --> C["Morph Open\n3x3, 2 iters"]
    C --> D["Morph Dilate\n3x3, 1 iter"]
    D --> E["Bitwise AND\nwith Original RGB"]
    E --> F["Segmented Brain"]
```

### 11.4 CNN Architecture

```mermaid
flowchart TD
    I["Input (128, 128, 3)"] --> C1["conv2d: 32 filters, 3x3, ReLU -> (126, 126, 32)"]
    C1 --> P1["max_pooling2d: 2x2 -> (63, 63, 32)"]
    P1 --> C2["conv2d_1: 64 filters, 3x3, ReLU -> (61, 61, 64)"]
    C2 --> P2["max_pooling2d_1: 2x2 -> (30, 30, 64)"]
    P2 --> C3["conv2d_2: 128 filters, 3x3, ReLU -> (28, 28, 128)"]
    C3 --> P3["max_pooling2d_2: 2x2 -> (14, 14, 128)"]
    P3 --> FL["flatten -> (25088,)"]
    FL --> D1["dense: 128, ReLU -> (128,)"]
    D1 --> DR["dropout: 0.5 -> (128,)"]
    DR --> D2["dense_1: 4, Softmax -> (4,)"]
```

### 11.5 Model Training Workflow (`train.py`)

```mermaid
flowchart TD
    A["dataset/train (43,200)"] --> B["ImageDataGenerator\nrescale, rot 10, zoom 0.1, flip"]
    C["dataset/test (800)"] --> D["ImageDataGenerator\nrescale 1/255"]
    B --> E["Sequential CNN\n(3 Conv blocks + Dense 128 + Dropout 0.5)"]
    D --> E
    E --> F["Compile: Adam (0.001)\nCategorical Cross-Entropy"]
    F --> G["model.fit (batch=32, epochs=15)"]
    G --> H["Save App/model.h5"]
```

### 11.6 Model Prediction Workflow

```mermaid
flowchart LR
    A["PIL Image"] --> B["convert('RGB')"]
    B --> C["resize(128, 128)"]
    C --> D["array / 255.0"]
    D --> E["expand_dims -> (1,128,128,3)"]
    E --> F["model.predict()"]
    F --> G["argmax -> Class Label"]
    F --> H["max * 100 -> Confidence %"]
```

### 11.7 Grad-CAM Workflow

```mermaid
flowchart TD
    A["Preprocessed Tensor (1,128,128,3)"] --> B["Functional Sub-Model\ninputs -> (conv2d_2, preds)"]
    B --> C["GradientTape: d(y_c) / d(A_k)"]
    C --> D["Global Avg Pool -> alpha_k"]
    D --> E["Weighted Sum + ReLU (28x28)"]
    E --> F{"max > 0?"}
    F -- "Yes" --> G["Divide by max -> [0, 1]"]
    F -- "No" --> H["Return Zero Map"]
    G --> I["Scale x255 -> jet Colormap & Resize (W,H)"]
    H --> I
    I --> J["Blend alpha=0.4 with Original RGB"]
    I --> K["Threshold > 150 -> findContours"]
    K --> L["drawContours in Red (255,0,0)"]
    J --> L
```

### 11.8 Single-Image Classification Workflow

```mermaid
flowchart TD
    A["Select 'Single Image'"] --> B["Upload 1 MRI (jpg/jpeg/png)"]
    B --> C["Show Original, Preprocessed, Segmented (3 cols)"]
    C --> D["Click 'Predict' Button"]
    D --> E["Run CNN -> Diagnosis & Confidence"]
    E --> F["Generate Grad-CAM + Red Contours"]
    F --> G["Display Model Focus Region (400px)"]
```

### 11.9 Batch-Image Classification Workflow

```mermaid
flowchart TD
    A["Select 'Multiple Images'"] --> B["Upload N MRI Files"]
    B --> C["Loop Over Each File"]
    C --> D["Preprocess + Segment + Predict + Grad-CAM"]
    D --> E["Show 4 Columns + Predicted Label"]
    E --> F{"More Files?"}
    F -- "Yes" --> C
    F -- "No" --> G["pd.Series(results).value_counts()"]
    G --> H["Render Bar Chart Summary"]
```

### 11.10 Use Case Diagram

```mermaid
flowchart LR
    User(("Student / Evaluator / Researcher"))
    subgraph SYS["Alzheimer's Disease Detection System"]
        UC1(["Select Single or Batch Mode"])
        UC2(["Upload Brain MRI Images"])
        UC3(["Inspect Preprocessed & Segmented Views"])
        UC4(["Classify Dementia Stage"])
        UC5(["View Grad-CAM & Red Contours"])
        UC6(["View Batch Prediction Bar Chart"])
        UC7(["Run Offline Evaluation (evaluate.py)"])
    end
    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC6
    User --> UC7
```

### 11.11 Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant S as Streamlit App
    participant CV as OpenCV Module
    participant M as Keras Model (model.h5)
    participant G as Grad-CAM Engine
    U->>S: Upload MRI Image(s)
    S->>CV: apply_preprocessing_and_segmentation(image)
    CV-->>S: preprocessed_img, segmented_img
    S-->>U: Render Original, Preprocessed, Segmented
    U->>S: Click Predict (or auto in Batch Mode)
    S->>M: predict(preprocess_image(image))
    M-->>S: softmax probabilities (1x4)
    S->>G: get_gradcam_heatmap(pred_array, model, "conv2d_2")
    G-->>S: normalized heatmap (28x28)
    S->>CV: jet overlay + threshold(>150) + drawContours
    CV-->>S: gradcam_img
    S-->>U: Display Diagnosis, Confidence & Focus Region
```

### 11.12 Activity Diagram

```mermaid
flowchart TD
    S(["Start"]) --> L["Load Cached model.h5"]
    L --> M["Choose Mode"]
    M --> UP["Upload MRI File(s)"]
    UP --> V{"File(s) Present?"}
    V -- "No" --> UP
    V -- "Yes" --> P["Run Grayscale, Blur, CLAHE, Otsu, Morph, Mask"]
    P --> R{"Mode == Single?"}
    R -- "Yes" --> BTN["Wait for Predict Button"]
    BTN --> INF["CNN Predict + Grad-CAM + Contours"]
    INF --> OUT1["Show Label, Confidence, Focus Region"]
    OUT1 --> E(["End"])
    R -- "No" --> LOOP["For Each Image: Predict + Grad-CAM + 4-Col View"]
    LOOP --> BAR["Plot Class Distribution Bar Chart"]
    BAR --> E
```

### 11.13 Data Flow Diagram — Level 0 (Context Diagram)

```mermaid
flowchart LR
    EXT["User / Evaluator"] -->|"MRI Scans (JPG/JPEG/PNG) & Mode Selection"| SYS["0.0 Alzheimer's Disease Detection System"]
    SYS -->|"Preprocessed, Segmented, Class, Confidence, Grad-CAM & Summary Chart"| EXT
```

### 11.14 Data Flow Diagram — Level 1

```mermaid
flowchart TD
    EXT["User"] --> P1["1.0 Upload & RGB Validation"]
    P1 --> P2["2.0 OpenCV Preprocess & Segment"]
    P1 --> P3["3.0 Resize & Normalize (128x128, /255)"]
    P3 --> P4["4.0 CNN Inference"]
    D1[("App/model.h5")] --> P4
    P3 --> P5["5.0 Grad-CAM & Contour Overlay"]
    D1 --> P5
    P2 --> P6["6.0 UI Rendering & Batch Summary"]
    P4 --> P6
    P5 --> P6
    P6 --> EXT
```

### 11.15 Deployment Architecture

```mermaid
flowchart LR
    B["Client Browser\n(Chrome / Edge / Firefox)"] <-->|"http://localhost:8501\nWebSocket + HTTP"| W["Streamlit Server\n(Python 3.13, CPU)"]
    subgraph HOST["Local Machine (Windows 11) or Cloud Host"]
        W --> F1["App/streamlit_app.py"]
        W --> F2["App/model.h5 (37.87 MB)"]
        W --> F3["TensorFlow / Keras / OpenCV"]
    end
```

---

# 12. Model Evaluation and Performance

All metrics below were freshly computed by running `python evaluate.py` directly on the **actual bundled `App/model.h5`** without retraining. Source files: `assets/evaluation_report.json` and `assets/classification_report.txt`. *(No previous CNN v2 `94.95%` metrics are used anywhere.)*

## 12.1 Summary Across Evaluation Settings

| Evaluation Setting | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Macro OvR ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Test Split (App preprocessing: PIL resize)** | **800** | **90.625% (`90.62%`)** | **90.65%** | **90.62%** | **90.58%** | **90.58%** | **0.9865** |
| Deduplicated Subset (excl. 11 exact MD5 matches) | 789 | 90.49% | 90.61% | 90.61% | 90.55% | 90.45% | 0.9862 |
| Cross-check (`ImageDataGenerator` nearest resize) | 800 | 90.125% (`90.12%`) | 90.08% | 90.12% | 90.06% | 90.06% | 0.9866 |

*(Note: Python's IEEE round-half-to-even formats `0.90625` as `90.62%` / `0.9062`, and `0.90125` as `90.12%` / `0.9012`.)*

**Why the three settings differ slightly:**
- **Full Test Split (`90.62%`)** evaluates all 800 test images using the **exact Streamlit app pipeline** (`PIL.Image.resize((128, 128))`, bicubic interpolation).
- **Deduplicated Subset (`90.49%`)** removes the `11` exact byte-identical train-test matches (`3 Mild`, `8 Moderate`, leaving `197 Mild`, `192 Moderate`, `200 Non`, `200 Very Mild`). Accuracy drops by only `0.13` percentage points, showing the headline score is not solely driven by those 11 exact MD5 matches—though near-duplicate/same-patient risk remains unverified.
- **`ImageDataGenerator` Cross-check (`90.12%`)** uses Keras's default nearest-neighbor resizing (`flow_from_directory`), producing a `0.50` percentage point difference relative to PIL bicubic resizing.

## 12.2 Class-Wise Performance (Full Test Split, `n = 800`)

| Class | TP | FN | FP | TN | Precision | Recall | Specificity | F1-Score | ROC-AUC (OvR) | Support |
| :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mild Demented** | 190 | 10 | 24 | 576 | 88.79% | 95.00% | 96.00% | 91.79% | 0.9934 | 200 |
| **Moderate Demented** | 200 | 0 | 0 | 600 | 100.00% | 100.00% | 100.00% | 100.00% | 1.0000 | 200 |
| **Non Demented** | 165 | 35 | 19 | 581 | 89.67% | 82.50% | 96.83% | 85.94% | 0.9789 | 200 |
| **Very Mild Demented** | 170 | 30 | 32 | 568 | 84.16% | 85.00% | 94.67% | 84.58% | 0.9736 | 200 |
| **Macro Avg** | — | — | — | — | **90.65%** | **90.62%** | **96.88%** | **90.58%** | **0.9865** | **800** |
| **Weighted Avg** | — | — | — | — | **90.65%** | **90.62%** | **96.88%** | **90.58%** | **0.9865** | **800** |

- **Total Correct Predictions:** `190 + 200 + 165 + 170 = 725 / 800` (`90.625%`)
- **Total Incorrect Predictions:** `75 / 800` (`9.375%`)

## 12.3 Confusion Matrix (Full Test Split, `n = 800`)

| True \ Predicted | Mild Demented | Moderate Demented | Non Demented | Very Mild Demented | Row Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mild Demented** | **190** | 0 | 2 | 8 | 200 |
| **Moderate Demented** | 0 | **200** | 0 | 0 | 200 |
| **Non Demented** | 11 | 0 | **165** | 24 | 200 |
| **Very Mild Demented** | 13 | 0 | 17 | **170** | 200 |
| **Column Total** | 214 | 200 | 184 | 202 | **800** |

**Key Error Pattern:** `41 / 75` (`54.7%`) of all errors occur between **Non Demented** and **Very Mild Demented** (`24` Non → Very Mild, `17` Very Mild → Non), reflecting subtle structural similarity between healthy brains and very early decline. Zero samples were misclassified as or from **Moderate Demented**.

**Deduplicated Confusion Matrix (`n = 789`):**

| True \ Predicted | Mild Demented | Moderate Demented | Non Demented | Very Mild Demented | Row Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mild Demented** | **187** | 0 | 2 | 8 | 197 |
| **Moderate Demented** | 0 | **192** | 0 | 0 | 192 |
| **Non Demented** | 11 | 0 | **165** | 24 | 200 |
| **Very Mild Demented** | 13 | 0 | 17 | **170** | 200 |

## 12.4 Formulas & Worked Calculation Examples

Using **Mild Demented** (`TP=190, FN=10, FP=24, TN=576`):
- **Overall Accuracy:** $\dfrac{\sum_c TP_c}{N} = \dfrac{190+200+165+170}{800} = \dfrac{725}{800} = 0.90625$ (`90.625%`)
- **Precision:** $\dfrac{TP}{TP + FP} = \dfrac{190}{190 + 24} = \dfrac{190}{214} = 0.8879$ (`88.79%`)
- **Recall (Sensitivity / TPR):** $\dfrac{TP}{TP + FN} = \dfrac{190}{190 + 10} = \dfrac{190}{200} = 0.9500$ (`95.00%`)
- **Specificity (TNR):** $\dfrac{TN}{TN + FP} = \dfrac{576}{576 + 24} = \dfrac{576}{600} = 0.9600$ (`96.00%`)
- **F1-Score:** $2 \cdot \dfrac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \dfrac{2 \times 190}{2 \times 190 + 24 + 10} = \dfrac{380}{414} = 0.9179$ (`91.79%`)
- **ROC-AUC (One-vs-Rest):** Area under the curve of $\text{TPR}(t)$ vs. $\text{FPR}(t) = 1 - \text{Specificity}(t)$ across all probability thresholds $t \in [0, 1]$. For Mild Demented: `0.9934`; macro average across 4 classes: **`0.9865`**.

**Generated Visual Artifacts:** `assets/confusion_matrix.png`, `assets/roc_curves.png`, `assets/classification_metrics.png`, `assets/pipeline_and_gradcam.png`.

---

# 13. Testing and Verification

Every test case below was **actually executed** during verification against the current workspace files (`App/streamlit_app.py`, `App/model.h5`, `evaluate.py`).

| Test ID | Test Description | Input | Expected Output | Actual Verified Output | Result |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TC-01** | Model loading & metadata inspection | `App/model.h5` (`compile=False` & `compile=True`) | Loads cleanly; input `(None,128,128,3)`, output `(None,4)`, identical predictions | Load time `0.402 s` (`compile=False`); max diff vs `compile=True` = `0.0`; `3,305,156` trainable params | **PASS** |
| **TC-02** | Model path portability | `AppTest.from_file('App/streamlit_app.py')` launched from repo root | Finds `App/model.h5` without `FileNotFoundError` | App loaded with zero exceptions; title displayed | **PASS** |
| **TC-03** | Preprocessing & segmentation | `MildDemented/00046ff7-...jpg` (`200×190`, RGB) | Returns `preprocessed_img` and `segmented_img` matching original size | Both returned at `(200, 190)`; Otsu threshold `96.0`; time `58.93 ms` | **PASS** |
| **TC-04** | Single-image prediction | `MildDemented/00046ff7-...jpg` & `NonDemented/00005576-...jpg` | Valid softmax label & confidence `%` | `Mild Demented (100.00%)`; `Non Demented (87.89%)`; warm time `292.65 ms` | **PASS** |
| **TC-05** | Grad-CAM & red contour overlay | Same real test images, `last_conv=conv2d_2` | `(28, 28)` finite `[0,1]` heatmap; overlay matches input size; no warnings | `hm_range=[0.000, 1.000]`, `NaNs=0`; overlay size matched; zero Matplotlib warnings; warm time `765.15 ms` | **PASS** |
| **TC-06** | Zero-input Grad-CAM guard | `np.zeros((1, 128, 128, 3))` | No `NaN`/`Inf` from division by zero | `min=0.0, max=0.0`, no `NaN`/`Inf` | **PASS** |
| **TC-07** | Single-Image UI mode (`AppTest`) | Initial load of `App/streamlit_app.py` | Renders title & radio default `Single Image` | Title = `["🧠 Alzheimer's Disease Detection System"]`, radio = `Single Image`, no exception | **PASS** |
| **TC-08** | Multiple-Images UI mode (`AppTest`) | Switch radio to `Multiple Images` | Switches cleanly without exception | Radio updated to `Multiple Images`, zero exceptions | **PASS** |
| **TC-09** | Batch 4-image full pipeline | 1 test scan from each of the 4 classes | Predictions + Grad-CAM complete for all 4 | `Mild (100.0%)`, `Moderate (100.0%)`, `Non (87.89%)`, `Very Mild (85.74%)` in `1.361 s` | **PASS** |
| **TC-10** | Alternative color modes (`L`, `RGBA`) | Sample image converted to `L` and `RGBA` | `.convert("RGB")` handles seamlessly | Both predicted `Mild Demented (100.00%)` without error | **PASS** |
| **TC-11** | Invalid non-image bytes | `io.BytesIO(b'not an image')` passed to `Image.open()` | Fails cleanly with image-identification error | Raised `PIL.UnidentifiedImageError` *(Note: UI uploader restricts extensions, but corrupt `.jpg` is not yet caught in `try/except`)* | **PARTIAL** |
| **TC-12** | Dependency & API verification | Python imports & `App/requirements.txt` check | All libraries installed; `cv2.createCLAHE`, `matplotlib.colormaps`, `st.image` work | TF `2.21.0`, Keras `3.15.1`, Streamlit `1.69.0`, OpenCV `4.12.0`, Sklearn `1.9.0` verified | **PASS** |
| **TC-13** | Live Streamlit server startup | `python -m streamlit run App/streamlit_app.py --server.headless true --server.port 8505` | HTTP `200` on `/_stcore/health` | Returned `ok` after `2 s`; server cleanly terminated | **PASS** |
| **TC-14** | Full evaluation & MD5 audit | `python evaluate.py` (`800` test vs `43,200` train) | Generates JSON, TXT, 4 PNGs, leakage audit | `90.62%` full acc, `90.49%` dedup acc, `11/800` exact matches, all 6 files saved | **PASS** |

*Note:* All 7 redesigned **NeuroScan AI** pages, Light & Dark modes, mobile (`390×844`) layout, live Single MRI upload + prediction (`max_diff = 0.00e+00` vs. original pre-redesign predictions), reused Image Processing Lab & Explainable AI Studio, hardened validation (`ext`, `empty`, `corrupt`, `tiny`, `oversized`, `L`, `RGBA`), and JSON/CSV/PDF exports were additionally verified via automated `AppTest` checks and 8 live headless Edge CDP screenshots saved in `screenshots/` (`JS Runtime Exceptions: []`).

---

# 14. Hardware and Software Requirements

| Requirement | Minimum | Recommended | Actual Verification Machine |
| :--- | :--- | :--- | :--- |
| **CPU** | Dual-core x86-64 (AVX support for TF) | Quad-core Intel i5/i7 or AMD Ryzen 5+ | Intel Core i7-8665U @ 1.90 GHz (4 cores, 7 logical) |
| **GPU** | None required (CPU inference `<1.2 s`/image) | NVIDIA CUDA GPU (via WSL2/Linux for training) | CPU-only *(TF `>=2.11` native Windows has no CUDA GPU support)* |
| **RAM** | 4 GB | 8 GB – 16 GB | 7.81 GB |
| **Storage** | 2 GB (app + model + Python packages) | 5 GB+ (with `dataset/` for training/evaluation) | Local disk sufficient |
| **OS** | Windows 10/11 (64-bit), Linux, or macOS | Windows 11 Pro 64-bit / Ubuntu 22.04+ | Microsoft Windows 11 Pro 64-bit |
| **Python** | 3.10 – 3.13 (64-bit) | 3.11 – 3.13 | Python `3.13.3` |
| **Libraries** | See `App/requirements.txt` | Exact verified versions in Section 3 | All verified |
| **Browser** | Modern Chrome, Edge, or Firefox | Latest Chrome / Edge | WebSocket-capable browser |
| **IDE / Tools** | VS Code / any terminal | VS Code + Git 2.40+ | Git `2.47.1.windows.1` |

---

# 15. Installation and Execution

*(Windows PowerShell commands; **no virtual environment** required or created.)*

### 1. Navigate to the Project Directory
```powershell
cd "c:\Users\RAHUL KANNARI\Desktop\ml project final\alzheimers-detection-main\alzheimers-detection-main"
```

### 2. Install Dependencies
```powershell
pip install -r App/requirements.txt
```

### 3. Run the Streamlit Web Application
```powershell
streamlit run App/streamlit_app.py
```
Then open **`http://localhost:8501`** in your browser.

### 4. Run Model Evaluation (No Retraining; Requires Local `dataset/`)
```powershell
python evaluate.py
```

### 5. Verify Loading `App/model.h5` Directly
```powershell
python -c "import tensorflow as tf; m = tf.keras.models.load_model('App/model.h5', compile=False); m.summary()"
```

### 6. Retrain the Model *(Only If Required — Do Not Run Unnecessarily)*
```powershell
python train.py
```

### 7. Troubleshooting Common Runtime Errors

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `FileNotFoundError: model.h5` | Older unpatched code run from repo root | Already fixed via `Path(__file__).resolve().parent / "model.h5"`. |
| `AttributeError: module 'matplotlib.cm' has no attribute 'get_cmap'` | Matplotlib `3.11+` removed deprecated API | Already fixed to `matplotlib.colormaps["jet"]`. |
| `ImportError: libGL.so.1` (on Linux/cloud) | Installed `opencv-python` instead of headless | Run `pip install opencv-python-headless`. |
| `TensorFlow GPU support is not available on native Windows` | Normal info warning for TF `>=2.11` | Safe to ignore for inference; app runs fast on CPU. |
| `Port 8501 is already in use` | Previous Streamlit instance still running | Add `--server.port 8502` or stop the old process. |
| `PIL.UnidentifiedImageError` | Corrupted or fake `.jpg` uploaded | Upload a valid `.jpg`, `.jpeg`, or `.png` brain MRI image. |

---

# 16. Advantages, Disadvantages and Limitations

**Advantages:**
- **Technical:** Compact `37.87 MB` model (`3.3M` params), fast CPU inference (`~0.29 s` predict, `~0.76 s` Grad-CAM), portable model path, safe Grad-CAM zero-division guard.
- **User Interface:** Clean wide-layout Streamlit UI, zero coding required for evaluators, both single and batch modes with visual summaries.
- **Explainability:** Combines classical anatomical views (preprocessed + segmented) with deep-learning attribution (Grad-CAM heatmap + red contours).
- **Computational Efficiency:** Runs comfortably on a standard `8 GB` RAM laptop CPU with zero GPU requirement.

**Disadvantages & Limitations:**
- **Dataset Leakage & Split Reuse:** `11 / 800` unique test images (`50` train copies) match `dataset/train` via exact MD5; `dataset/test` doubled as `validation_data` during training.
- **No Patient-Level Grouping:** Cannot verify whether different slices or augmented variants from the same patient span `train/` and `test/`.
- **Threshold-Based Segmentation Limits:** Otsu masks bright intensities globally, clipping dark internal ventricles/sulci and failing to handle skulls or artifacts in unstripped scans.
- **Grad-CAM Resolution & Softmax Saturation:** Coarse `28×28` maps can highlight border/peripheral pixels in subtle *Non* vs. *Very Mild* cases.
- **Confidence Calibration:** Raw softmax probabilities are not calibrated and can read `99%+` even on misclassified or out-of-distribution images.
- **2D Single-Modality Scope:** Ignores 3D volumetric MRI context, longitudinal scans, and clinical biomarkers (MMSE, CDR, APOE, PET/CSF).
- **Clinical Validation:** **Not clinically validated.** Academic and research prototype only—never use for diagnosis or patient care.

---

# 17. Novelty and Project Contributions

*(Honest separation between upstream work and our team's final demo contributions — no unsupported research novelty claimed.)*

- **Upstream Base (HealthCoder — `Nirmit1910/alzheimers-detection`):** Inspired the overall problem framing, initial README template, and baseline 4-class Keras concept (original authors: *B. Prithiraj*, *Nirmit Gupta*, *Sarit Samyak Rath*).
- **Our Team's Actual Final Project Implementation:**
  1. Integrated **OpenCV preprocessing & brain segmentation visualization** (`Grayscale → Gaussian Blur → CLAHE → Otsu → Opening → Dilation → Bitwise AND`).
  2. Implemented **functional-rebuilt Grad-CAM (`conv2d_2`) with OpenCV red contour highlighting** (`threshold > 150`).
  3. Built **Single Image** (with confidence readout) and **Multiple Images** (with 4-column views and class-distribution summary bar chart) Streamlit modes.
  4. Applied **runtime robustness & compatibility fixes** (portable model path, `compile=False`, modern Matplotlib colormap, safe zero-max Grad-CAM normalization, consistent `jpeg` support, complete `requirements.txt`).
  5. Added **independent evaluation & scientific auditing** (`evaluate.py`), correcting dataset counts (`6,400 → 44,000`), quantifying exact MD5 train-test overlap (`11/800`), and reporting actual `App/model.h5` metrics (`90.62%`).

---

# 18. Future Enhancements

*(All items below are **proposed future work** — NOT currently implemented.)*

1. **Patient-Independent Splits:** Curate datasets with verified subject IDs (e.g., OASIS / ADNI) and enforce strict `GroupKFold` / subject-level train/val/test separation.
2. **Improved Dataset Quality & Deduplication:** Remove exact and perceptual near-duplicates before splitting and maintain a separate blind test set.
3. **Deep-Learning Segmentation (U-Net):** Replace global Otsu thresholding with a trained brain/hippocampus U-Net segmentation model.
4. **Transfer Learning & Ensembling:** Benchmark pretrained backbones (*EfficientNet*, *DenseNet*, *ResNet*, *ViT*) and ensembles against the baseline 3-block CNN.
5. **External Multi-Center Validation:** Test generalization on independent hospital scanners and acquisition protocols.
6. **3D MRI & Multimodal Fusion:** Extend to 3D NIfTI volumes combined with cognitive test scores and demographic data.
7. **Probability Calibration:** Apply temperature scaling or isotonic calibration and measure Expected Calibration Error (ECE).
8. **Additional XAI Methods:** Compare Grad-CAM against Grad-CAM++, Integrated Gradients, or Score-CAM, and compute localization metrics.
9. **Hardened Input Handling & Cloud Deployment:** Add `try/except` validation for corrupt files, out-of-distribution rejection, and deploy cleanly via Docker / Streamlit Community Cloud.

---

# 19. GitHub Documentation

- **Professional Project Title:** Explainable Alzheimer's Disease Detection System
- **Recommended Repository Description:** *Interactive Streamlit app for 4-class Alzheimer's MRI classification using a trained Keras CNN, OpenCV preprocessing/brain segmentation, and Grad-CAM contour explainability.*
- **Suggested GitHub Topics:** `alzheimers-detection`, `deep-learning`, `cnn`, `grad-cam`, `explainable-ai`, `medical-imaging`, `mri`, `opencv`, `streamlit`, `tensorflow`, `keras`, `computer-vision`
- **README Structure:** Title & disclaimer → Features → Pipeline visual → Architecture → Corrected dataset details → Actual evaluation results & plots → Repo structure → Installation & usage → Limitations → Upstream attribution & licensing.
- **Original Author Attribution:** HealthCoder ([`Nirmit1910/alzheimers-detection`](https://github.com/Nirmit1910/alzheimers-detection)) — B. Prithiraj, Nirmit Gupta, Sarit Samyak Rath.
- **Licensing & Redistribution Status:**
  - Upstream repo `Nirmit1910/alzheimers-detection`: **No explicit open-source license found** (default copyright applies; obtain author permission before redistributing upstream-derived code/assets).
  - Local `44,000`-image dataset (not committed): Exact Kaggle archive license **not locally verified**; related datasets differ (`sachinkumar413/alzheimer-mri-dataset`: CC0; `uraninjo/augmented-alzheimer-mri-dataset`: LGPL 3.0).
  - `App/model.h5`: Derived locally from that dataset; treat redistribution conservatively until upstream/dataset permissions are confirmed.
- **Verified Staging Git Status (read-only check, no push performed by agent):**
  - Staging folder: `c:\Users\RAHUL KANNARI\Desktop\ml project final\github_staging`
  - Remote `origin`: `https://github.com/Rahul-Kannari/Explainable-Alzheimers-Disease-Detection.git`
  - Current branch: `main` at commit `49ba7a6` (`Update repository with final college demo project (actual model.h5, 90.62% test accuracy)`)
  - Backup branch: `backup/previous-cnn-v2-version` at `acfe7da` (preserves prior CNN v2 version)
  - *(Note: `git branch -vv` showed `origin/main` already pointing at `49ba7a6` — meaning you or an external action may have synced `origin/main` separately; we did **not** run any `git push`.)*

---

# 20. Resume and Interview Preparation

- **ATS-Friendly Project Title:** Explainable Alzheimer's Disease Detection System (CNN, OpenCV, Grad-CAM, Streamlit)
- **Two-Line Resume Description:**
  > Built an end-to-end Streamlit web application for 4-class Alzheimer's MRI classification (`90.62%` test accuracy, `0.9865` macro ROC-AUC on `800` evaluation images) using a custom TensorFlow/Keras CNN (`3.3M` params). Integrated OpenCV preprocessing/brain segmentation and Grad-CAM red-contour explainability supporting single and batch MRI predictions.
- **Five Resume Bullet Points:**
  1. Developed a 4-class brain MRI classifier in TensorFlow/Keras (`3-block Sequential CNN`, `3.31M` trainable params), achieving **90.62% accuracy**, **90.58% macro F1-score**, and **0.9865 macro OvR ROC-AUC** on the 800-image test split (`90.49%` on 789 deduplicated images).
  2. Engineered an OpenCV visualization pipeline (`Grayscale → 5×5 Gaussian Blur → CLAHE → Otsu Thresholding → Morphological Opening/Dilation → Bitwise AND`) to display denoised, contrast-enhanced, and segmented brain regions alongside raw MRI uploads.
  3. Implemented **Grad-CAM** explainability using `tf.GradientTape` on `conv2d_2` (`28×28`) with safe zero-max normalization, `jet` heatmap overlay, and OpenCV red-contour highlighting (`threshold > 150`) to reveal regions influencing predictions.
  4. Deployed an interactive **Streamlit** application with `@st.cache_resource` model caching, single-image confidence inspection, and multi-image batch inference with automated class-distribution bar charts.
  5. Audited dataset integrity via exhaustive MD5 hashing across `44,000` MRI images (`43,200` train / `800` test), identifying `11` exact train-test duplicates (`50` train copies), correcting inaccurate upstream README figures, and publishing reproducible evaluation scripts.
- **Resume Tech Stack:** Python, TensorFlow, Keras, CNN, OpenCV, Grad-CAM, Streamlit, NumPy, Pandas, Matplotlib, Seaborn, Pillow, Scikit-learn, Git/GitHub.
- **30-Second Self-Introduction:**
  > "For my final college project, I built an Explainable Alzheimer's Disease Detection System that classifies brain MRI scans into four stages—Non Demented, Very Mild, Mild, and Moderate Demented. It combines a 3-block TensorFlow/Keras CNN (`90.62%` test accuracy on 800 images) with an OpenCV preprocessing and brain segmentation pipeline and Grad-CAM red-contour explainability inside an interactive Streamlit web app supporting both single and batch predictions."
- **1-Minute Explanation:** Cover the problem (black-box medical AI demos lack transparency), solution (CNN + OpenCV visualization + Grad-CAM + Streamlit), real evaluation (`90.62%` accuracy, `0.9865` macro ROC-AUC, honest `11/800` MD5 overlap audit), and academic disclaimer (research prototype, not clinical diagnosis).
- **2-Minute Technical Explanation:** Walk through the dual-branch architecture (Visualization: RGB→Gray→Gaussian 5×5→CLAHE→Otsu→Morph Open/Dilate→Bitwise AND; Inference: RGB→128×128→/255→3× Conv/MaxPool `32/64/128`→Flatten `25,088`→Dense `128`→Dropout `0.5`→Softmax `4`), explain how Grad-CAM computes gradients on `conv2d_2` with functional rebuild and safe normalization, then discuss confusion matrix insight (41/75 errors between *Non* and *Very Mild*).
- **5-Minute Detailed Presentation Outline:** (1) Problem & Motivation (45s) → (2) Dataset Audit & Leakage Check (45s) → (3) Preprocessing & Brain Segmentation Demo (60s) → (4) CNN Architecture & Math (60s) → (5) Grad-CAM & Contour Explainability (60s) → (6) Live Streamlit Demo + Evaluation Metrics + Limitations (75s).
- **HR Interview Explanation:** Emphasize teamwork, clarity, owning mistakes honestly (correcting inherited `6,400` README count to `44,000`, disclosing `11` exact duplicates instead of cherry-picking), and turning a technical model into an easy-to-use visual tool.
- **Technical Interview Explanation:** Focus on why `conv2d_2` was chosen (last spatial feature map before `MaxPooling`/`Flatten`), why functional rebuild avoids Keras 3 Sequential bugs, difference between visualization branch vs. CNN input, confidence vs. accuracy, why `Dense(128)` holds `97.16%` of weights, and concrete upgrades (patient-level splitting, U-Net, EfficientNet, calibration).

---

# 21. Viva Questions and Answers (105 Q&As)

### A. Project Fundamentals (Q1–Q7)
1. **Q:** What is the main goal of this project?  
   **A:** To classify 2D brain MRI slices into four Alzheimer's stages using a CNN while providing OpenCV preprocessing/segmentation views and Grad-CAM visual explanations inside a Streamlit web app.
2. **Q:** What are the four classification classes?  
   **A:** `Mild Demented` (0), `Moderate Demented` (1), `Non Demented` (2), and `Very Mild Demented` (3).
3. **Q:** Is this system approved for hospital diagnosis?  
   **A:** No. It is strictly an academic and research prototype, not a clinically validated diagnostic tool.
4. **Q:** Which trained model file does this final demo use?  
   **A:** `App/model.h5` (`37.87 MB`, `3,305,156` trainable parameters), achieving `90.62%` test accuracy on the 800-image test split.
5. **Q:** Why did we add Explainable AI (Grad-CAM) instead of showing only predictions?  
   **A:** Standard CNNs act like black boxes. Grad-CAM visualizes which spatial regions influenced the prediction score, increasing transparency and helping spot erroneous edge focus.
6. **Q:** Does this project use the separate CNN v2 `94.95%` model?  
   **A:** No. This is the actual final college demonstration project using the original `App/model.h5` (`90.62%` accuracy).
7. **Q:** Who is the upstream project attribution credited to?  
   **A:** HealthCoder (`Nirmit1910/alzheimers-detection`) authors B. Prithiraj, Nirmit Gupta, and Sarit Samyak Rath.

### B. Python & General Software (Q8–Q13)
8. **Q:** Why is `Path(__file__).resolve().parent / "model.h5"` better than `"model.h5"`?  
   **A:** It resolves the model relative to `streamlit_app.py` regardless of the terminal's current working directory, preventing `FileNotFoundError`.
9. **Q:** Why do we use `np.expand_dims(image, axis=0)`?  
   **A:** Keras models expect a 4D batch tensor `(N, H, W, C)`. Expanding axis 0 converts `(128, 128, 3)` into `(1, 128, 128, 3)`.
10. **Q:** What does `image.convert("RGB")` prevent?  
    **A:** It ensures grayscale (`L`) or 4-channel transparent (`RGBA`) uploads always become 3-channel RGB matching the CNN input.
11. **Q:** Why is Python `3.13` compatible with our app?  
    **A:** All required libraries (`tensorflow 2.21`, `keras 3.15`, `streamlit 1.69`, `opencv 4.12`, `numpy 2.2`, `scikit-learn 1.9`) install and run cleanly on Python `3.13.3`.
12. **Q:** What is the difference between `list` and `np.ndarray` for images?  
    **A:** NumPy arrays store contiguous typed memory (`uint8`/`float32`) and support fast vectorized arithmetic (e.g., `image / 255.0`).
13. **Q:** How does `pd.Series(results).value_counts()` help in batch mode?  
    **A:** It counts how many uploaded images fell into each predicted class so Matplotlib can directly plot the summary bar chart.

### C. Machine Learning Fundamentals (Q14–Q19)
14. **Q:** Is Alzheimer's classification supervised or unsupervised learning?  
    **A:** Supervised multi-class classification, because every training MRI has a labeled class directory.
15. **Q:** What is overfitting?  
    **A:** When a model memorizes training data patterns (high training accuracy) but performs poorly on unseen test data.
16. **Q:** How does `Dropout(0.5)` reduce overfitting?  
    **A:** During training it randomly zeroes `50%` of the `Dense(128)` neurons each step, forcing redundant, generalizable feature representations.
17. **Q:** Why do we normalize pixels by dividing by `255.0`?  
    **A:** Scaling `[0, 255]` integers to `[0.0, 1.0]` floats stabilizes gradients, speeds convergence, and matches `ImageDataGenerator(rescale=1./255)`.
18. **Q:** What is data augmentation and why was it used in `train.py`?  
    **A:** Random small transformations (`rotation_range=10`, `zoom_range=0.1`, `horizontal_flip=True`) expand effective training diversity to reduce overfitting.
19. **Q:** What is the difference between confidence score and model accuracy?  
    **A:** Confidence is the softmax probability for *one* prediction; accuracy is the percentage of correct predictions over the *entire* labeled evaluation set.

### D. Deep Learning & CNN (Q20–Q33)
20. **Q:** Why use a CNN instead of a plain dense neural network for MRI images?  
    **A:** A CNN preserves 2D spatial structure and shares filter weights across the image, capturing edges, textures, and shapes with far fewer parameters.
21. **Q:** How many convolutional layers are in `App/model.h5`?  
    **A:** Three: `conv2d` (32 filters), `conv2d_1` (64 filters), and `conv2d_2` (128 filters), each with `3×3` kernels and ReLU activation.
22. **Q:** How do you calculate the output size of `conv2d`?  
    **A:** With `padding="valid"` and `stride=1`: $\lfloor(128 - 3)/1\rfloor + 1 = 126$, giving `(126, 126, 32)`.
23. **Q:** How do you calculate the parameter count of `conv2d_1`?  
    **A:** $(K_h \times K_w \times C_{\text{in}} + 1) \times C_{\text{out}} = (3 \times 3 \times 32 + 1) \times 64 = 18,496$.
24. **Q:** Which layer contains the most parameters and why?  
    **A:** `dense` (`3,211,392` params — `97.16%` of the model) because it fully connects `25,088` flattened features to `128` neurons.
25. **Q:** What is the total trainable parameter count of `App/model.h5`?  
    **A:** `3,305,156` trainable parameters (`0` non-trainable).
26. **Q:** Why does `MaxPooling2D(2,2)` halve spatial dimensions?  
    **A:** It takes the maximum value in each non-overlapping `2×2` window (`stride=2`), reducing width/height by half, lowering computation, and adding slight translation invariance.
27. **Q:** Why is ReLU used in hidden layers?  
    **A:** $\text{ReLU}(z) = \max(0, z)$ introduces non-linearity, is computationally cheap, and mitigates vanishing gradients for positive activations.
28. **Q:** Why is Softmax used in the output layer?  
    **A:** It turns 4 raw logits into non-negative probabilities summing to `1.0`, ideal for mutually exclusive multi-class classification.
29. **Q:** What loss function was used and why?  
    **A:** `categorical_crossentropy`, which penalizes low probability assigned to the true one-hot class label.
30. **Q:** What optimizer and learning rate were used?  
    **A:** `Adam` with learning rate `0.001`, `β₁=0.9`, `β₂=0.999`, `ε=1e-7`.
31. **Q:** Why does `train.py` use `batch_size=32` and `epochs=15`?  
    **A:** Mini-batches of 32 balance memory usage and noisy-but-fast gradient updates; 15 epochs iterates over the training set 15 times.
32. **Q:** What does `GlorotUniform` initialization do?  
    **A:** Initializes weights from a variance-scaled uniform distribution to keep forward activations and backward gradients balanced at training start.
33. **Q:** How does a Sequential model differ from a Functional model in Keras?  
    **A:** Sequential stacks layers strictly linearly; Functional explicitly connects tensors into graphs—needed here so Grad-CAM can expose both `conv2d_2` and final predictions simultaneously.

### E. TensorFlow & Keras (Q34–Q39)
34. **Q:** What is the relationship between TensorFlow and Keras?  
    **A:** TensorFlow is the low-level numerical/autodiff engine; Keras is the high-level neural network API running on top of TensorFlow.
35. **Q:** Why do we load `model.h5` with `compile=False` in the web app?  
    **A:** Inference and Grad-CAM don't need training loss/metrics rebuilt, eliminating unused-metric startup warnings with `0.0` change to predictions.
36. **Q:** What does `tf.GradientTape` do?  
    **A:** Records tensor operations during the forward pass so TensorFlow can automatically differentiate the class score with respect to `conv2d_2` feature maps.
37. **Q:** What does `@st.cache_resource` achieve when loading TensorFlow models?  
    **A:** Loads `App/model.h5` once into memory and shares it across reruns instead of paying disk/deserialization overhead on every button click.
38. **Q:** Why does TensorFlow print a warning about GPU on native Windows?  
    **A:** Since TF `2.11`, native Windows dropped CUDA GPU support; TensorFlow runs on CPU (which is fast enough for our `3.3M`-param inference).
39. **Q:** What is stored inside an HDF5 `.h5` Keras model file?  
    **A:** Model architecture JSON (`model_config`), learned weight tensors (`model_weights`), and optionally optimizer configuration/state (`training_config`, `optimizer_weights`).

### F. OpenCV, Gaussian Blur & CLAHE (Q40–Q51)
40. **Q:** Why convert RGB to grayscale before OpenCV preprocessing/segmentation?  
    **A:** Structural MRI is inherently intensity-based; converting to 1 channel reduces redundancy and is required by `CLAHE` and `cv2.threshold`.
41. **Q:** What formula does `cv2.cvtColor(..., COLOR_RGB2GRAY)` use?  
    **A:** Luminance weighting: $Y = 0.299R + 0.587G + 0.114B$.
42. **Q:** What does `cv2.GaussianBlur(gray, (5, 5), 0)` do?  
    **A:** Convolves the image with a `5×5` bell-shaped Gaussian kernel (`σ ≈ 1.1` when `sigmaX=0`) to suppress high-frequency noise while smoothing gently.
43. **Q:** Why apply Gaussian blur *before* Otsu thresholding?  
    **A:** Noise creates spurious histogram peaks and speckled binary masks; smoothing produces cleaner separation and fewer stray dots.
44. **Q:** Why prefer Gaussian blur over a simple box (mean) blur?  
    **A:** Gaussian weighting gives higher importance to center pixels, reducing ringing/harsh blocking artifacts and preserving edges better.
45. **Q:** What does CLAHE stand for?  
    **A:** Contrast Limited Adaptive Histogram Equalization.
46. **Q:** How does CLAHE differ from global histogram equalization?  
    **A:** Global equalization uses one histogram for the whole image (often blowing out dark/bright regions); CLAHE equalizes locally in `8×8` tiles and clips histogram peaks to avoid amplifying noise.
47. **Q:** What does `clipLimit=2.0` mean in `cv2.createCLAHE`?  
    **A:** Caps the height of histogram bins relative to the average bin count; excess counts are redistributed uniformly before computing the tile CDF.
48. **Q:** What does `tileGridSize=(8, 8)` specify?  
    **A:** Splits the MRI image into an `8×8` grid (`64` contextual regions/tiles) and interpolates across tile borders so no seams appear.
49. **Q:** Is `opencv-python-headless` functionally identical to `opencv-python` for this app?  
    **A:** Yes for all `cv2` image-processing functions used here; it simply omits desktop GUI window dependencies (`libGL.so.1`) so cloud/Linux installs succeed.
50. **Q:** Are the CLAHE-enhanced images passed into `App/model.h5`?  
    **A:** **No.** They are displayed in the UI for visual inspection only; the CNN receives the resized RGB image normalized by `/ 255.0`.
51. **Q:** Why is `preprocessed_gray` converted back with `COLOR_GRAY2RGB`?  
    **A:** To keep a consistent 3-channel RGB image format for clean display across Streamlit and matplotlib pipelines.

### G. Otsu Thresholding, Morphology & Brain Segmentation (Q52–Q63)
52. **Q:** What is image segmentation?  
    **A:** Partitioning an image into meaningful foreground/background or anatomical regions.
53. **Q:** How does Otsu's thresholding select the threshold automatically?  
    **A:** It searches all thresholds `0–255` and picks $t^*$ maximizing between-class variance $\sigma_B^2(t) = \omega_0\omega_1(\mu_0 - \mu_1)^2$.
54. **Q:** What value must you pass as the threshold argument when using `cv2.THRESH_OTSU`?  
    **A:** `0` (ignored by OpenCV, which computes and returns the optimal $t^*$). On our sample Mild scan, $t^* = 96.0$.
55. **Q:** What is a morphological structuring element (`kernel`)?  
    **A:** A small binary matrix (`np.ones((3,3), np.uint8)`) defining the pixel neighborhood for erosion and dilation operations.
56. **Q:** What does erosion do?  
    **A:** Shrinks bright foreground regions and deletes isolated white specks smaller than the kernel.
57. **Q:** What does dilation do?  
    **A:** Expands bright foreground regions and fills small holes or tiny boundary gaps.
58. **Q:** What is morphological opening (`cv2.MORPH_OPEN`)?  
    **A:** Erosion followed by dilation ($A \circ B = (A \ominus B) \oplus B$). It removes small background noise without substantially shrinking the main brain region.
59. **Q:** Why apply `MORPH_DILATE` (`iterations=1`) after `MORPH_OPEN` (`iterations=2`)?  
    **A:** To slightly recover cortical border pixels lost during opening and reduce minor edge clipping.
60. **Q:** How does `cv2.bitwise_and(img_array, img_array, mask=mask)` create the segmented image?  
    **A:** It keeps original RGB pixel values wherever `mask` is non-zero (`255`) and sets all background pixels (`0`) to black.
61. **Q:** Does our segmented region represent clinically verified diseased tissue?  
    **A:** No—it is an intensity-based foreground mask separating brighter brain pixels from the dark MRI background.
62. **Q:** When does Otsu thresholding struggle on brain MRIs?  
    **A:** When scans have non-uniform brightness bias, bright skull/eyes, or dark internal ventricles/sulci that get mistakenly masked out.
63. **Q:** What deep learning method could replace Otsu in the future?  
    **A:** A trained semantic segmentation network such as U-Net (or dedicated skull-stripping tools like SynthStrip / HD-BET on 3D scans).

### H. Grad-CAM & Contour Highlighting (Q64–Q75)
64. **Q:** What does Grad-CAM stand for?  
    **A:** Gradient-weighted Class Activation Mapping.
65. **Q:** Why is the *last* convolutional layer (`conv2d_2`) used for Grad-CAM?  
    **A:** It captures the highest-level semantic features while still keeping 2D spatial resolution (`28×28`), before `Flatten` discards spatial layout.
66. **Q:** How are importance weights $\alpha_k^c$ computed?  
    **A:** Global average pooling over height and width of the gradient $\frac{\partial y^c}{\partial A^k}$ (`tf.reduce_mean(grads, axis=(0,1,2))`).
67. **Q:** Why apply ReLU (`tf.maximum(heatmap, 0)`) to the Grad-CAM map?  
    **A:** To keep only features that have a *positive* influence toward the target class score, discarding negative contributions.
68. **Q:** Why did we add a `max_val > 0` guard in Grad-CAM normalization?  
    **A:** If a heatmap is all zeros (e.g., blank input), dividing by `0` produces `NaN`s that break colormap indexing and OpenCV contours.
69. **Q:** Why did we replace `cm.get_cmap("jet")` with `matplotlib.colormaps["jet"]`?  
    **A:** `cm.get_cmap` was deprecated in Matplotlib `3.7` and scheduled for removal in `3.11`; `matplotlib.colormaps["jet"]` is the modern API.
70. **Q:** What does `alpha=0.4` mean in the Grad-CAM overlay?  
    **A:** Weighted blend of `40%` jet heatmap and `60%` original MRI image so anatomical structure stays visible underneath.
71. **Q:** How are red contours generated on the Grad-CAM overlay?  
    **A:** The `uint8` heatmap is thresholded at `150`, resized to the original image dimensions, traced with `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`, and drawn in red `(255, 0, 0)` with thickness `2`.
72. **Q:** What does a red contour box/outline mean medically?  
    **A:** Nothing medically definitive—it simply outlines regions in the top intensity band (`>150/255`) of the CNN's coarse `28×28` activation map.
73. **Q:** Why can Grad-CAM sometimes highlight edges or borders in *Non Demented* vs. *Very Mild* scans?  
    **A:** Subtle class differences, coarse `28×28` resolution, and softmax probability saturation can cause gradients to spread toward peripheral features.
74. **Q:** Does Grad-CAM work if the model uses a different number of classes?  
    **A:** Yes—it differentiates whichever `pred_index` class channel is selected.
75. **Q:** What is an alternative to Grad-CAM that handles multiple objects/smaller details better?  
    **A:** Grad-CAM++, Score-CAM, or Integrated Gradients.

### I. Evaluation Metrics & Confusion Matrix (Q76–Q85)
76. **Q:** What is a confusion matrix?  
    **A:** A table comparing true labels (rows) against predicted labels (columns), revealing exact counts of correct predictions (diagonal) and per-class confusions (off-diagonal).
77. **Q:** What is the actual test accuracy of `App/model.h5`?  
    **A:** `725 / 800 = 90.625%` (printed as `90.62%`) under Streamlit app preprocessing (`90.49%` on 789 deduplicated images; `90.12%` with `ImageDataGenerator` nearest resize).
78. **Q:** Where do most misclassifications occur?  
    **A:** Between **Non Demented** and **Very Mild Demented** (`24` Non → Very Mild, `17` Very Mild → Non = `41 / 75` total errors).
79. **Q:** Define Precision and Recall.  
    **A:** Precision = $\frac{TP}{TP+FP}$ (of predicted positives, how many are truly positive). Recall = $\frac{TP}{TP+FN}$ (of actual positives, how many did the model catch).
80. **Q:** Why is Recall especially important in medical screening?  
    **A:** Missing a true positive (false negative) delays follow-up evaluation, whereas a false positive can be resolved with further clinical testing.
81. **Q:** What is the F1-score?  
    **A:** The harmonic mean of precision and recall: $2\cdot\frac{P \cdot R}{P + R}$, useful when balancing both errors.
82. **Q:** Why are macro avg and weighted avg identical on our full test split?  
    **A:** Because every class in `dataset/test` has equal support (`200` images each).
83. **Q:** What does ROC-AUC of `0.9865` (macro OvR) mean?  
    **A:** Across all decision thresholds, the model ranks a random positive example higher than a random negative example ~`98.65%` of the time on average across the 4 one-vs-rest tasks.
84. **Q:** Why should we interpret `100%` on `Moderate Demented` cautiously?  
    **A:** `8` of `200` Moderate test images (`45` train copies) had exact MD5 duplicates in `train/`, and the Moderate class is visually distinct (and likely heavily augmented from fewer originals).
85. **Q:** Why is accuracy alone insufficient for evaluating medical models?  
    **A:** Accuracy hides class imbalance and error types; per-class recall, precision, F1, confusion matrix, and ROC-AUC give the complete picture.

### J. Dataset Leakage & Integrity (Q86–Q90)
86. **Q:** What is data leakage?  
    **A:** When information from the evaluation/test set improperly appears in training (e.g., duplicate or same-patient scans), inflating reported accuracy.
87. **Q:** How did we audit exact duplicates between `train/` and `test/`?  
    **A:** Computed MD5 file hashes of all `43,200` train files and `800` test files in `evaluate.py`.
88. **Q:** How many exact duplicates were found?  
    **A:** `11 / 800` unique test images (`3 Mild`, `8 Moderate`, `0` cross-class) matching `50` training file copies (`5 Mild`, `45 Moderate`).
89. **Q:** Why can't we claim `dataset/train` and `dataset/test` are patient-independent?  
    **A:** Filenames are opaque UUIDs with no patient IDs or metadata, so augmented/adjacent slices from the same patient could appear in both splits.
90. **Q:** What happened when we corrected the README dataset count?  
    **A:** We replaced the inherited upstream claim of `6,400` images with the verified local count of **`44,000`** images (`43,200` train + `800` test).

### K. Streamlit, Git & Deployment (Q91–Q98)
91. **Q:** How does Streamlit execute a script when a user clicks a button?  
    **A:** It reruns the Python file top-to-bottom on the server, preserving cached resources (`@st.cache_resource`) and pushing UI updates via WebSocket.
92. **Q:** What is the difference between `Single Image` and `Multiple Images` modes?  
    **A:** Single mode shows 3 columns + Predict button + confidence `%` + `400px` Grad-CAM; Multiple mode loops over all uploaded scans showing 4 columns each + a class-count bar chart.
93. **Q:** Why did we add `"jpeg"` to `Multiple Images`'s `file_uploader`?  
    **A:** To match `Single Image` so `.jpeg` uploads are accepted consistently in both modes.
94. **Q:** Why must `dataset/` be listed in `.gitignore`?  
    **A:** Git is not designed for `44,000` binary images (exceeds repo size limits, bloats history, and avoids redistributing third-party datasets without license verification).
95. **Q:** How did we safely replace the previous GitHub version without force-pushing?  
    **A:** Cloned into a separate staging folder, created backup branch `backup/previous-cnn-v2-version` at `acfe7da`, removed obsolete tracked files only in staging, copied the final project files, and made a normal Git commit (`49ba7a6`).
96. **Q:** Why is `App/model.h5` (`37.87 MB`) allowed on regular GitHub without Git LFS?  
    **A:** GitHub's hard per-file limit is `100 MB` (warning at `50 MB`); `37.87 MB` fits cleanly.
97. **Q:** Why shouldn't you redistribute `Nirmit1910/alzheimers-detection` code commercially without permission?  
    **A:** That repository has no explicit open-source license, so default exclusive copyright applies.
98. **Q:** What command starts the app locally from the repo root?  
    **A:** `streamlit run App/streamlit_app.py`.

### L. Limitations & Future Enhancements (Q99–Q105)
99. **Q:** What is the biggest scientific limitation of this project?  
    **A:** Absence of patient-level split verification, `11` exact train-test duplicates (plus possible near-duplicates), and lack of external clinical validation.
100. **Q:** Why wasn't the OpenCV segmented image fed into the CNN classifier?  
     **A:** Because `App/model.h5` was originally trained (`train.py`) on raw RGB images resized to `128×128` and rescaled by `1/255.0`; feeding segmented images at inference would cause a train-test domain mismatch.
101. **Q:** How would you detect corrupt `.jpg` files gracefully in a future update?  
     **A:** Wrap `Image.open(file)` and `image.load()` inside `try ... except (UnidentifiedImageError, OSError)` and show `st.error(...)`.
102. **Q:** How would you evaluate probability calibration?  
     **A:** Plot a reliability diagram, compute Expected Calibration Error (ECE), and apply temperature scaling on a held-out validation split.
103. **Q:** Why is 3D MRI better than 2D slices for clinical Alzheimer's research?  
     **A:** Hippocampal and cortical atrophy are 3D volumetric phenomena; single 2D slices lose inter-slice spatial context.
104. **Q:** What modern CNN/ViT architectures would you benchmark next?  
     **A:** EfficientNet, DenseNet121/169, ResNet50, and Vision Transformers (ViT), strictly compared on patient-level splits.
105. **Q:** If an evaluator asks "What would you fix first before real deployment?", what is your best answer?  
     **A:** First, build a strictly patient-independent, deduplicated dataset with a separate blind test set and external multi-center validation; second, integrate clinician review, probability calibration, and regulatory testing—before ever calling it a clinical tool.

---

# 22. Final Project Summary

| Item | Verified Final Detail |
| :--- | :--- |
| **Project Title** | Explainable Alzheimer's Disease Detection System |
| **Project Type** | Final College Demonstration Project (Academic / Research Prototype — Not Clinical) |
| **Actual Model** | `App/model.h5` (`37.87 MB`, 3-block Sequential CNN, `3,305,156` trainable params, Keras `3.14.0` H5) |
| **Final Tech Stack** | Python `3.13.3`, TensorFlow `2.21.0`, Keras `3.15.1`, OpenCV `4.12.0`, Streamlit `1.69.0`, Plotly `7.1.0`, `fpdf2` `2.8.7`, NumPy `2.2.6`, Pandas `2.2.3`, Matplotlib `3.10.3`, Seaborn `0.13.2`, Pillow `11.2.1`, Scikit-learn `1.9.0` |
| **Implemented Features** | **NeuroScan AI Phase 2** dual-theme 7-page workstation (Violet Dark Workstation + Minimal Electric-Blue Light Console): Dashboard with MRI preview & nav cards, Single MRI Workstation (9-stage viewer, zoom/brightness/contrast/opacity/contours/split-compare toolbar, PDF/CSV/JSON/PNG downloads), Batch MRI Analysis, Image Processing Lab, Explainable AI Studio (`Reset Controls`, `Expanded View`, colormaps, target class), Model Performance, and About Project — all preserving exact `App/model.h5` CNN inference & Grad-CAM |
| **Dataset Verified** | `44,000` `.jpg` images (`43,200` train + `800` test; `10,000` Mild, `10,000` Moderate, `12,800` Non, `11,200` Very Mild) |
| **Actual Evaluation Results** | Full split (`n=800`): **90.62%** accuracy (`725/800`), **90.65%** macro precision, **90.62%** macro recall, **90.58%** macro F1, **0.9865** macro OvR ROC-AUC. Deduplicated (`n=789`): **90.49%** acc, **0.9862** ROC-AUC. `ImageDataGenerator` cross-check: **90.12%** acc. |
| **Completion Status** | Complete, tested, minimally fixed, evaluated, and documented (zero retraining, original files/dataset preserved, no virtual environment created) |
| **Key Limitations** | Academic prototype only; `11/800` exact MD5 train-test matches (`50` train copies); no patient IDs; `dataset/test` reused as `validation_data`; visualization-only Otsu segmentation; coarse `28×28` Grad-CAM; upstream repo has no explicit open-source license |
| **GitHub Repository URL** | `https://github.com/Rahul-Kannari/Explainable-Alzheimers-Disease-Detection.git` |
| **Correct App Command** | `streamlit run App/streamlit_app.py` (then open `http://localhost:8501`) |
