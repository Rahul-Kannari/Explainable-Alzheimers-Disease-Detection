# Explainable Alzheimer's Disease Detection System

An interactive **Streamlit** web application for **4-class Alzheimer's disease stage classification** from brain MRI scans, pairing a trained **Convolutional Neural Network (CNN)** with **OpenCV image preprocessing & brain segmentation** and **Grad-CAM explainability with contour highlighting**.

> **Note:** This is the **final college project evaluation demonstration version**. All reported metrics below were freshly computed directly from the actual bundled model (`App/model.h5`) without retraining or reusing metrics from any other model version.

> **Medical Disclaimer:** This system is intended strictly for **educational and research demonstration purposes**. It is **not** a certified medical device and must **not** be used for clinical diagnosis, screening, or treatment decisions.

---

## Features

- **NeuroScan AI — Dual-Theme 7-Page Medical Imaging Workstation (Phase 2 UI):**
  - **Violet Dark Workstation Theme** *(default)*: Obsidian/near-black canvas with subtle violet ambient glow, indigo/violet accents, dark diagnostic MRI viewports, hairline borders, and compact toolbars.
  - **Minimalist Blue Light Console**: Airy soft-white canvas, electric blue accents, large `Plus Jakarta Sans` + `Inter` typography, rounded cards with subtle layered shadows, and generous whitespace.
  - **Dashboard** — Prominent MRI preview canvas, quick-access **New Analysis** & **Explainable AI Studio** CTAs, dynamically loaded verified KPIs (`90.62%` accuracy, `90.65%` macro precision, `90.62%` macro recall, `90.58%` macro F1, `98.65%` macro ROC-AUC), interactive navigation cards, dataset distribution chart, and recent session history.
  - **Single MRI Analysis (MRI Workstation)** — Large central dark-canvas viewer, **9-stage selector** (Original, Preprocessed/CLAHE, Grayscale, Gaussian Blur, Otsu Mask, Morphological Mask, Brain Segmentation, Grad-CAM Heatmap, Contour Overlay), working display-only toolbar (**Zoom `1×–3×`, Brightness, Contrast, Heatmap Opacity, Contours toggle, Single/Split Compare**), compact prediction panel with 4-class Plotly probability chart, expandable preprocessing gallery, and **JSON / CSV / PNG / PDF** downloads.
  - **Explainable AI Studio** — Dedicated dark imaging canvas comparing Original MRI vs. Grad-CAM overlay, interactive target-class selector, opacity slider, colormap selector (`jet`, `turbo`, `viridis`, `inferno`, `plasma`, `magma`), contour toggle & threshold slider, **Reset Controls**, **Expanded View** toggle, split-wipe viewer, and PNG downloads *(inference & Grad-CAM cached in `st.session_state`)*.
  - **Batch MRI Analysis** — Multi-file drag-and-drop gallery, resilient validation (skips corrupt files cleanly), Analyze All with progress bar, search/filter/sort controls, classification cards with badges, Plotly distribution chart, summary table, CSV export, and JSON research summary.
  - **Image Processing Lab** — Live tuning sliders for Gaussian blur kernel, CLAHE `clipLimit` & `tileGridSize`, morphological kernel, opening, extra erosion, and dilation iterations *(visualization only — never alters the verified CNN inference pipeline)*.
  - **Model Performance Dashboard** — Dynamic KPI cards, interactive Plotly confusion matrix (raw & row-normalized), live multi-class ROC curves (falls back to `assets/roc_curves.png` if `dataset/test` is absent), per-class metrics, full vs. deduplicated vs. `ImageDataGenerator` comparison, dataset leakage audit, CNN parameter chart, and raw report viewer.
  - **About Project** — Expandable sections covering methodology, architecture, stack, limitations, future enhancements, upstream attribution, licensing, and disclaimers.
- **Core ML & Computer Vision Pipeline (Preserved Unchanged)** — Grayscale conversion, `5×5` Gaussian blur, CLAHE (`2.0`, `8×8`), Otsu thresholding, morphological opening (`×2`) + dilation (`×1`), bitwise-AND brain segmentation, exact RGB → `128×128` → `/ 255.0` 4-class CNN classification (`App/model.h5`), Grad-CAM on `conv2d_2` with safe zero-max guard, and red contour highlighting (`> 150`).

---

## Dashboard Screenshots

| Dashboard (Light Mode) | Dashboard (Dark Mode) |
| :---: | :---: |
| ![Dashboard Light Mode](screenshots/dashboard_light_desktop.png) | ![Dashboard Dark Mode](screenshots/dashboard_dark_desktop.png) |

| Single MRI Analysis | Explainable AI (Grad-CAM) Studio |
| :---: | :---: |
| ![Single MRI Analysis](screenshots/single_mri_analysis.png) | ![Explainable AI Studio](screenshots/explainable_ai_studio.png) |

| Image Processing Lab | Model Performance Dashboard |
| :---: | :---: |
| ![Image Processing Lab](screenshots/image_processing_lab.png) | ![Model Performance Dashboard](screenshots/model_performance_light.png) |

| Mobile Responsive View (`390×844`) | About Project |
| :---: | :---: |
| ![Mobile Dashboard](screenshots/dashboard_light_mobile.png) | ![About Project](screenshots/about_project.png) |

---

## Visual Pipeline & Explainability

The figure below shows actual test-set MRI scans (one per class) processed through the **exact** preprocessing, segmentation, Grad-CAM, and contour-highlighting logic implemented in `App/streamlit_app.py`:

![End-to-End MRI Pipeline and Grad-CAM Explainability](assets/pipeline_and_gradcam.png)

> **Pipeline note:** The OpenCV preprocessing and segmentation stages (`Grayscale → Gaussian Blur → CLAHE → Otsu → Morphology → Segmentation`) are displayed to help users inspect brain structure alongside the prediction. The CNN classifier itself receives the resized RGB image normalized to `[0, 1]` (`128×128×3`), matching `train.py`.

---

## System Architecture

### Processing Flow

```text
Uploaded MRI (RGB)
  ├─► Visualization Branch: Grayscale → Gaussian Blur (5×5) → CLAHE (2.0, 8×8)
  │     └─► Otsu Thresholding → Morph Open (×2) → Morph Dilate (×1) → Segmented Brain
  └─► Inference Branch: RGB → Resize (128×128) → Normalize (/ 255.0)
        ├─► Sequential CNN (App/model.h5) → Softmax Probabilities (4 classes)
        └─► Grad-CAM on conv2d_2 (28×28) → Jet Heatmap Overlay + Red Contours (>150)
```

### CNN Architecture (`App/model.h5` & `train.py`)

| Layer | Type | Output Shape | Parameters | Details |
| :--- | :--- | :--- | ---: | :--- |
| `conv2d` | `Conv2D` | `(None, 126, 126, 32)` | 896 | 32 filters, `3×3`, ReLU, input `(128, 128, 3)` |
| `max_pooling2d` | `MaxPooling2D` | `(None, 63, 63, 32)` | 0 | Pool size `2×2` |
| `conv2d_1` | `Conv2D` | `(None, 61, 61, 64)` | 18,496 | 64 filters, `3×3`, ReLU |
| `max_pooling2d_1` | `MaxPooling2D` | `(None, 30, 30, 64)` | 0 | Pool size `2×2` |
| `conv2d_2` | `Conv2D` | `(None, 28, 28, 128)` | 73,856 | 128 filters, `3×3`, ReLU *(Grad-CAM target)* |
| `max_pooling2d_2` | `MaxPooling2D` | `(None, 14, 14, 128)` | 0 | Pool size `2×2` |
| `flatten` | `Flatten` | `(None, 25088)` | 0 | — |
| `dense` | `Dense` | `(None, 128)` | 3,211,392 | ReLU |
| `dropout` | `Dropout` | `(None, 128)` | 0 | Rate `0.5` |
| `dense_1` | `Dense` | `(None, 4)` | 516 | Softmax (4 classes) |

- **Trainable Parameters:** `3,305,156` (model file also stores `2` Adam optimizer state variables when loaded compiled; file size: `37.87 MB` / `39,708,960` bytes)
- **Training Configuration (`train.py`):** Adam optimizer, `categorical_crossentropy` loss, batch size `32`, `15` epochs, `ImageDataGenerator` augmentation (`rescale=1/255`, `rotation_range=10`, `zoom_range=0.1`, `horizontal_flip=True`)
- **Saved Format:** Keras `3.14.0` HDF5 (`.h5`), TensorFlow backend

---

## Dataset Details (Corrected)

> **Correction to original README:** The inherited upstream README from HealthCoder listed **6,400** `128×128` images from `sachinkumar413/alzheimer-mri-dataset` (`Mild: 896`, `Moderate: 64`, `Non: 3,200`, `Very Mild: 2,240`). The **actual dataset** used locally with this project contains **44,000** images (`43,200` train + `800` test), matching the 4-class balanced/augmented Alzheimer's MRI dataset structure (`10,000` Mild, `10,000` Moderate, `12,800` Non, `11,200` Very Mild).

| Class Index | Folder Name | Display Label | Train | Test | Total |
| :---: | :--- | :--- | ---: | ---: | ---: |
| `0` | `MildDemented` | Mild Demented | 9,800 | 200 | 10,000 |
| `1` | `ModerateDemented` | Moderate Demented | 9,800 | 200 | 10,000 |
| `2` | `NonDemented` | Non Demented | 12,600 | 200 | 12,800 |
| `3` | `VeryMildDemented` | Very Mild Demented | 11,000 | 200 | 11,200 |
| — | **Total** | — | **43,200** | **800** | **44,000** |

- **Observed Test Image Specs:** All 800 test files are `.jpg`, RGB mode — `661` images at `200×190` px and `139` images at `180×180` px (resized to `128×128` at inference/training time).
- **Dataset Leakage Diagnostic (Exact MD5 Check):** Comparing `dataset/test` against `dataset/train` identified **11 unique test images (1.38%)** with exact byte-identical copies in `dataset/train` (`MildDemented`: 3 test images / 5 train copies; `ModerateDemented`: 8 test images / 45 train copies; **0 cross-class** matches). Metrics are reported for both the full 800-image test split and the 789-image deduplicated subset below.
- The dataset itself is **not** committed to Git (excluded via `.gitignore`).

---

## Actual Model Evaluation Results

Generated by running `python evaluate.py` directly on the bundled **`App/model.h5`** (no retraining). Machine-readable outputs are stored in [`assets/evaluation_report.json`](assets/evaluation_report.json) and [`assets/classification_report.txt`](assets/classification_report.txt).

### Overall Summary

| Evaluation Setting | Samples | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | ROC-AUC (Macro OvR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Test Split (App preprocessing: PIL resize)** | **800** | **90.62%** | **90.65%** | **90.62%** | **90.58%** | **0.9865** |
| Deduplicated Subset (excl. 11 exact MD5 matches) | 789 | 90.49% | 90.61% | 90.61% | 90.55% | 0.9862 |
| Cross-check (`ImageDataGenerator` nearest resize) | 800 | 90.12% | 90.08% | 90.12% | 90.06% | 0.9866 |

### Per-Class Performance (Full Test Split, `n = 800`)

| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mild Demented | 88.79% | 95.00% | 91.79% | 0.9934 | 200 |
| Moderate Demented | 100.00% | 100.00% | 100.00% | 1.0000 | 200 |
| Non Demented | 89.67% | 82.50% | 85.94% | 0.9789 | 200 |
| Very Mild Demented | 84.16% | 85.00% | 84.58% | 0.9736 | 200 |

### Evaluation Visualizations

| Confusion Matrix | Multi-Class ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](assets/confusion_matrix.png) | ![ROC Curves](assets/roc_curves.png) |

![Per-Class Evaluation Metrics](assets/classification_metrics.png)

*Key observation:* Most misclassifications occur between **Non Demented** and **Very Mild Demented** (24 Non → Very Mild, 17 Very Mild → Non), reflecting the subtle structural differences between healthy brains and very early-stage cognitive impairment.

---

## Repository Structure

```text
Explainable-Alzheimers-Disease-Detection/
├── .streamlit/
│   └── config.toml                   # Base Streamlit theme & server configuration
├── App/
│   ├── components/
│   │   ├── charts.py                 # Interactive Plotly charts (Light/Dark aware)
│   │   └── ui_cards.py               # KPI, prediction, info & disclaimer card helpers
│   ├── styles/
│   │   └── theme.py                  # Inter font, Light/Dark CSS variables & responsive styles
│   ├── utils/
│   │   ├── constants.py              # Exact class mapping, colors, limits & disclaimers
│   │   ├── image_utils.py            # Validation, OpenCV pipeline, zoom & split-compare
│   │   ├── metrics_utils.py          # Dynamic JSON/TXT report loader & live ROC helper
│   │   ├── model_utils.py            # Cached model.h5 loader, inference & Grad-CAM engine
│   │   └── report_utils.py           # JSON, CSV & fpdf2 PDF research report exporters
│   ├── views/                        # 7 interactive dashboard pages (avoids auto-sidebar dupes)
│   │   ├── about.py
│   │   ├── batch_analysis.py
│   │   ├── dashboard.py
│   │   ├── explainable_ai.py
│   │   ├── image_processing.py
│   │   ├── model_performance.py
│   │   └── single_analysis.py
│   ├── model.h5                      # Untouched actual trained 4-class CNN model (37.87 MB)
│   ├── requirements.txt              # Verified Python dependencies (incl. plotly, fpdf2)
│   ├── streamlit_app.py              # Main Streamlit dashboard entry point
│   └── streamlit_app_backup.py       # Preserved backup of the original Streamlit app
├── assets/
│   ├── classification_metrics.png    # Per-class precision, recall, F1 bar chart
│   ├── classification_report.txt     # Text evaluation & leakage-check report
│   ├── confusion_matrix.png          # Raw & normalized confusion matrices
│   ├── evaluation_report.json        # Structured evaluation metrics & dataset diagnostics
│   ├── pipeline_and_gradcam.png      # Real 4-class end-to-end pipeline & Grad-CAM samples
│   └── roc_curves.png                # One-vs-Rest multi-class ROC curves
├── screenshots/                      # Live rendered dashboard screenshots (desktop & mobile)
├── .gitignore                        # Excludes datasets, archives, caches, secrets, backups
├── COMPLETE_PROJECT_DOCUMENTATION.md # Full 22-section analysis, diagrams & 105 Viva Q&As
├── evaluate.py                       # Reproducible evaluation script (no retraining)
├── README.md                         # Project documentation
└── train.py                          # Original CNN training script
```

---

## Installation & Usage

### Prerequisites

- **Python 3.10 – 3.13** (verified on Python `3.13.3` with TensorFlow `2.21.0`, Keras `3.15.1`, Streamlit `1.69.0`, OpenCV `4.12.0`, Matplotlib `3.10.3`, Scikit-learn `1.9.0`)
- Note: On native Windows, TensorFlow `>= 2.11` runs on CPU only (GPU requires WSL2 or DirectML).

### 1. Clone the Repository

```bash
git clone https://github.com/Rahul-Kannari/Explainable-Alzheimers-Disease-Detection.git
cd Explainable-Alzheimers-Disease-Detection
```

### 2. Install Dependencies

```bash
pip install -r App/requirements.txt
```

> `App/requirements.txt` uses `opencv-python-headless` so the app installs cleanly on both desktop and headless/cloud environments (Streamlit Community Cloud, Linux servers) without requiring GUI system libraries (`libGL.so.1`). If `opencv-python` is already installed locally, both expose the identical `cv2` module used by the app.

### 3. Run the Streamlit Application

You can launch the app from **either** the repository root or the `App/` directory (`MODEL_PATH` is resolved relative to `streamlit_app.py`):

```bash
streamlit run App/streamlit_app.py
```

### 4. Reproduce Evaluation Metrics *(Optional — requires local `dataset/`)*

Place the dataset under `dataset/train/<class>/` and `dataset/test/<class>/`, then run:

```bash
python evaluate.py
```

### 5. Retrain the Model *(Optional — requires local `dataset/`)*

```bash
python train.py
```

---

## Limitations

1. **Not for Clinical Use:** Predictions are purely experimental and should never substitute professional radiological or neurological evaluation.
2. **Visualization vs. Inference Branch:** OpenCV preprocessing (Gaussian blur + CLAHE) and Otsu/morphological brain segmentation are shown visually for inspection; the CNN classifies the resized RGB image normalized to `[0, 1]`.
3. **Train-Test Overlap in Local Dataset:** Exact MD5 auditing detected **11 duplicate test images (1.38%)** matching **50 copies** inside `dataset/train` (all same-class: Mild & Moderate). Near-duplicate augmented variants from the same underlying subjects may also exist across splits, which can inflate validation/test scores relative to unseen clinical patients.
4. **Coarse Grad-CAM Resolution:** `conv2d_2` produces a `28×28` spatial activation map before upsampling. In subtle cases (especially *Non Demented* vs. *Very Mild Demented*), highlighted contours can occasionally fall near skull edges or background borders.
5. **Single-Modality 2D Slices:** The model analyzes standalone 2D MRI slices without 3D volumetric context, longitudinal progression, clinical scores (e.g., MMSE/CDR), or demographic metadata.
6. **External Validation Needed:** Reported performance reflects the local Kaggle-derived split only; generalization to multi-center hospital scanners and different acquisition protocols has not been tested.

---

## Upstream Attribution, Authorship & Licensing

### Upstream Project Attribution

This project builds upon and adapts the structure of **[HealthCoder — `Nirmit1910/alzheimers-detection`](https://github.com/Nirmit1910/alzheimers-detection)**. Credit to the upstream authors:

- [B. Prithiraj](https://github.com/bprithiraj)
- [Nirmit Gupta](https://github.com/Nirmit1910)
- [Sarit Samyak Rath](https://github.com/SARIT42)

### Redistribution & Licensing Status

| Component | Source / Reference | License / Redistribution Status |
| :--- | :--- | :--- |
| Upstream template / README inspiration | [`Nirmit1910/alzheimers-detection`](https://github.com/Nirmit1910/alzheimers-detection) | **No explicit open-source license found** in the upstream repository. Under default copyright law, downstream users should seek explicit permission from the upstream authors before redistributing upstream-derived code/assets publicly or commercially. |
| Local dataset (44,000 images — *not redistributed in this repo*) | Augmented/balanced 4-class Alzheimer's MRI datasets on Kaggle (e.g., Aryan Singhal's *Alzheimer's Disease Multiclass Images Dataset*, derived from baseline 4-class MRI collections) | Not bundled in Git. Verify licensing directly on the exact Kaggle dataset page before redistribution; related datasets carry differing terms (e.g., `sachinkumar413/alzheimer-mri-dataset`: **CC0 Public Domain**; `uraninjo/augmented-alzheimer-mri-dataset`: **LGPL 3.0**). |
| Trained weights (`App/model.h5`) | Trained locally using `train.py` on the local 44,000-image dataset | Derived from the dataset above; treat redistribution conservatively until source dataset terms and upstream code permissions are confirmed. |
| Application modifications & evaluation scripts (`App/streamlit_app.py`, `evaluate.py`, `assets/*`) | Final college evaluation project — [Rahul Kannari](https://github.com/Rahul-Kannari) | Added OpenCV preprocessing/segmentation, Grad-CAM + contour highlighting, compatibility fixes, and independent model evaluation. |

### References

- Original HealthCoder repository: https://github.com/Nirmit1910/alzheimers-detection
- Grad-CAM paper: Selvaraju et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"*, ICCV 2017.
- Related Kaggle dataset references:
  - https://www.kaggle.com/datasets/sachinkumar413/alzheimer-mri-dataset (CC0, 6,400 images — referenced by original upstream README)
  - https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset (LGPL 3.0)
