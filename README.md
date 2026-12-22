# 🧠 Alzheimer's Disease Detection System

![Python](https://img.shields.io/badge/Python-3.13.3-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.15.1-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)
![CNN v2 Accuracy](https://img.shields.io/badge/CNN%20v2%20Accuracy-94.95%25-10B981)
![Explainability](https://img.shields.io/badge/Explainability-Grad--CAM-0F172A)

A deep learning web application built with **TensorFlow/Keras** and **Streamlit** to classify brain MRI scans into four stages of Alzheimer's disease (`Mild Demented`, `Moderate Demented`, `Non Demented`, `Very Mild Demented`). Features **CNN v2** (default model, **94.95% accuracy** on 6,530 deduplicated test images), **4-class probability scoring**, **Grad-CAM explainability**, **batch classification with CSV export**, and **exploratory CSV analytics**.

> **Medical Disclaimer:** This project is strictly for **educational and research purposes only**. It is **not** a certified medical device, has **not** undergone clinical validation, and must **not** be used for medical diagnosis or patient treatment decisions.

---

## Key Features

- **CNN v2 Default Model (`App/model_v2.keras`):** Trained on the deduplicated, cluster-grouped `dataset_clean/` split using a Google Colab T4 GPU with `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`. Preserved baseline `App/model.h5` remains selectable in the sidebar.
- **Live Evaluation Metrics Dashboard:** Displays verified CNN v2 (or Baseline CNN) Accuracy, Macro Precision/Recall/F1, Macro/Micro ROC-AUC, Test Loss, and Correct/Incorrect counts loaded directly from `assets/v2_evaluation_report.json`.
- **Single MRI Scan Analysis:** Upload `.jpg`, `.jpeg`, or `.png` scans (validated for empty, corrupt, and >15 MB files), view predicted stage + confidence, **all 4 class probabilities** (chart + sorted table), and **Grad-CAM explainability heatmaps** (`conv2d_2`, selectable target class & opacity slider).
- **Batch MRI Classification & CSV Export:** Process multiple scans with a progress bar, summary KPIs, class-count bar chart, thumbnail grid, and one-click **CSV download** (`alzheimers_batch_predictions.csv`).
- **Exploratory CSV Data Analysis:** Inspect tabular CSVs with KPIs, summary statistics, histograms, boxplots (NaN-safe, ID-columns excluded), and correlation heatmaps.

---

## Final CNN v2 Results (`dataset_clean/test/`, n = 6,530)

Verified directly by evaluating `App/model_v2.keras` (and matching `App/model_v2.h5` / `assets/v2_evaluation_report.json`) with `rescale=1./255`:

| Metric | Value |
| :--- | ---: |
| **Test Accuracy** | **94.9464%** (`6,200 / 6,530` correct, `330` incorrect) |
| **Macro Precision** | **95.0920%** |
| **Macro Recall** | **95.2327%** |
| **Macro F1-Score** | **95.1515%** |
| **Macro ROC-AUC (OvR)** | **99.5695%** |
| **Micro ROC-AUC (OvR)** | **99.6788%** |
| **Test Loss (Categorical Cross-Entropy)** | **0.133516** |

### Per-Class Performance (CNN v2)

| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Mild Demented` | `0.9474` | `0.9823` | `0.9645` | `0.9978` | 1,467 |
| `Moderate Demented` | `1.0000` | `0.9980` | `0.9990` | `1.0000` | 1,502 |
| `Non Demented` | `0.9365` | `0.9281` | `0.9323` | `0.9933` | 1,906 |
| `Very Mild Demented` | `0.9198` | `0.9009` | `0.9103` | `0.9915` | 1,655 |
| **Macro Avg** | **`0.9509`** | **`0.9523`** | **`0.9515`** | **`0.9957`** | **6,530** |
| **Weighted Avg** | **`0.9493`** | **`0.9495`** | **`0.9493`** | — | **6,530** |

### Training History (30 Epochs, Colab T4 GPU)
![CNN v2 Training History](assets/v2_training_history.png)

### Confusion Matrix (CNN v2)
![CNN v2 Confusion Matrix](assets/v2_confusion_matrix.png)

### Multi-Class ROC-AUC Curves (CNN v2)
![CNN v2 ROC-AUC Curves](assets/v2_roc_curves.png)

---

## Baseline CNN vs CNN v2 Comparison

> **Important Evaluation Caveat:** These two models were evaluated on **different datasets** and must **not** be treated as a strict apples-to-apples benchmark. Baseline `App/model.h5` was evaluated on the original `dataset/test` (**800 images**), which was used as `validation_data` in `train.py` and contained **11 exact MD5 overlaps** plus perceptual near-duplicates with `dataset/train`. CNN v2 (`App/model_v2.keras`) was trained on `dataset_clean/train` (30,478), validated on `dataset_clean/val` (6,530), and evaluated on the separate `dataset_clean/test` (**6,530 images**, `0` exact MD5 and `0` exact 64-bit dHash overlap with train/val).

| Metric | Baseline CNN (`App/model.h5`) | CNN v2 (`App/model_v2.keras`) |
| :--- | :---: | :---: |
| **Evaluation Split** | Original `dataset/test` *(leaked / val)* | `dataset_clean/test` *(deduplicated)* |
| **Evaluation Images** | 800 | 6,530 |
| **Accuracy** | 90.13% (`721/800`) | **94.95%** (`6,200/6,530`) |
| **Macro Precision** | 90.08% | **95.09%** |
| **Macro Recall** | 90.12% | **95.23%** |
| **Macro F1-Score** | 90.06% | **95.15%** |
| **Macro ROC-AUC (OvR)** | 98.73% | **99.57%** |
| **Micro ROC-AUC (OvR)** | 99.04% | **99.68%** |
| **Loss** | 0.2292 | **0.1335** |
| **Augmentation** | Rotation, zoom, horizontal flip | Rotation, zoom *(no horizontal flip)* |
| **Callbacks & Weighting** | Fixed 15 epochs, unweighted | `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, balanced class weights |

---

## System Architecture

```mermaid
flowchart LR
    RAW["Original dataset/ (44,000 images, untouched)"] --> PREP["prepare_dataset.py: MD5 + 64-bit dHash grouping"]
    PREP --> CLEAN["dataset_clean/ (43,538 unique: 70/15/15)"]
    CLEAN --> COLAB["Colab T4 GPU: train_alzheimers_colab_gpu.ipynb"]
    COLAB --> V2["App/model_v2.keras (Default Model — 94.95%)"]

    USER[User Browser] -->|http://localhost:8503| ST[App/streamlit_app.py]
    V2 --> ST
    V1["App/model.h5 (Preserved Baseline)"] -.selectable.-> ST
    ST --> OUT["Metrics, 4-Class Probs, Grad-CAM, Batch CSV Export & CSV EDA"]
```

### CNN v2 Architecture (`App/model_v2.keras`)

| Layer | Type & Config | Output Shape | Parameters |
| :--- | :--- | :--- | ---: |
| `input_layer_1` | `Input` (`128, 128, 3`) | `(None, 128, 128, 3)` | 0 |
| `random_rotation_1` | `RandomRotation(0.03)` *(train only)* | `(None, 128, 128, 3)` | 0 |
| `random_zoom_1` | `RandomZoom(0.10)` *(train only)* | `(None, 128, 128, 3)` | 0 |
| `conv2d` | `Conv2D(32, 3×3, relu, valid)` | `(None, 126, 126, 32)` | 896 |
| `max_pooling2d` | `MaxPooling2D(2×2)` | `(None, 63, 63, 32)` | 0 |
| `conv2d_1` | `Conv2D(64, 3×3, relu, valid)` | `(None, 61, 61, 64)` | 18,496 |
| `max_pooling2d_1` | `MaxPooling2D(2×2)` | `(None, 30, 30, 64)` | 0 |
| `conv2d_2` | `Conv2D(128, 3×3, relu, valid)` | `(None, 28, 28, 128)` | 73,856 |
| `max_pooling2d_2` | `MaxPooling2D(2×2)` | `(None, 14, 14, 128)` | 0 |
| `flatten` | `Flatten` | `(None, 25088)` | 0 |
| `dense` | `Dense(128, relu)` | `(None, 128)` | 3,211,392 |
| `dropout` | `Dropout(0.5)` | `(None, 128)` | 0 |
| `dense_1` | `Dense(4, softmax)` | `(None, 4)` | 516 |

- **Trainable Parameters:** `3,305,156` (12.61 MB weights; optimizer state adds `6,610,314` params in `.keras` checkpoint)
- **Preprocessing:** `RGB` → `128×128` bilinear resize → `/ 255.0` normalization → `(1, 128, 128, 3)` tensor.
- **Class Mapping (alphabetical):** `0: Mild Demented`, `1: Moderate Demented`, `2: Non Demented`, `3: Very Mild Demented`.

### Grad-CAM Explainability (Baseline Reference Samples)
![Grad-CAM Samples](assets/gradcam_samples.png)

---

## Dataset Details (`dataset_clean/`)

- **Source dataset (`dataset/`, untouched):** `44,000` `.jpg` RGB images (`43,200` train + `800` test).
- **Cleaned dataset (`dataset_clean/`, gitignored):** `43,538` unique images after removing **`462` exact MD5 duplicates** (`451` intra-train + `11` train↔test) and grouping into **`33,839` exact 64-bit dHash clusters**.
- **Verified zero overlap across splits:** `0` MD5 and `0` exact 64-bit dHash collisions between `train`, `val`, and `test`.
- **Patient ID availability:** `0 / 200` sampled images carried EXIF metadata; filenames lack verified subject IDs, so true patient-level grouping is not possible from the source files.

![Cleaned Dataset Split Distribution](assets/dataset_clean_distribution.png)

| Class Folder | Clean Train (70%) | Clean Val (15%) | Clean Test (15%) | Total |
| :--- | ---: | ---: | ---: | ---: |
| `MildDemented` | 6,940 | 1,479 | 1,467 | 9,886 |
| `ModerateDemented` | 6,684 | 1,499 | 1,502 | 9,685 |
| `NonDemented` | 8,988 | 1,890 | 1,906 | 12,784 |
| `VeryMildDemented` | 7,866 | 1,662 | 1,655 | 11,183 |
| **Total** | **30,478** | **6,530** | **6,530** | **43,538** |

---

## Project Structure (GitHub-Tracked vs Local-Only)

```text
alzheimers-detection-main/
├── App/
│   ├── model_v2.keras                  # Primary tracked default CNN v2 model (94.95%)
│   ├── model.h5                        # Preserved baseline CNN (selectable)
│   ├── requirements.txt                # Core dependencies
│   └── streamlit_app.py                # Multi-model Streamlit dashboard
├── assets/
│   ├── batch_size_benchmark.json       # Local CPU tf.data benchmark log
│   ├── classification_metrics.png      # Baseline per-class metrics chart
│   ├── classification_report.txt       # Baseline report
│   ├── confusion_matrix.png            # Baseline confusion matrix
│   ├── dataset_clean_distribution.png  # Cleaned 3-way split chart
│   ├── dataset_distribution.png        # Original split chart
│   ├── evaluation_report.json          # Baseline JSON metrics
│   ├── gradcam_samples.png             # Grad-CAM sample visualization
│   ├── roc_curves.png                  # Baseline ROC-AUC curves
│   ├── v2_classification_report.txt    # CNN v2 classification report
│   ├── v2_confusion_matrix.png         # CNN v2 confusion matrix
│   ├── v2_evaluation_report.json       # CNN v2 JSON metrics (displayed in UI)
│   ├── v2_roc_curves.png               # CNN v2 OvR ROC-AUC curves
│   ├── v2_training_history.json        # CNN v2 30-epoch history JSON
│   └── v2_training_history.png         # CNN v2 accuracy & loss curves
├── notebooks/
│   └── train_alzheimers_colab_gpu.ipynb # Google Colab T4 GPU training notebook
├── .gitignore                          # Excludes datasets, zips, caches, backups, duplicate models
├── evaluate.py                         # Baseline evaluation script
├── prepare_dataset.py                  # Deduplication & cluster-grouped split builder
├── train.py                            # Original training script
├── train_optimized.py                  # Optimized tf.data training & benchmark CLI
└── README.md                           # Project documentation

# Local-only backups (kept on disk, excluded via .gitignore):
# - dataset/, dataset_clean/, dataset_clean.zip
# - model_v2.keras, model_v2.h5 (root duplicates), App/model_v2.h5 (duplicate format)
# - local_backups/App_model_v2_previous_74pct.keras
```

---

## Installation & Execution (Windows PowerShell, No Virtual Environment)

```powershell
# 1. Install dependencies directly into existing Python environment
python -m pip install -r App/requirements.txt

# 2. Launch Streamlit dashboard
python -m streamlit run App/streamlit_app.py
```

Current live instance: **`http://localhost:8503`** *(default Streamlit port for fresh launches is `http://localhost:8501`).*

*(Optional local CPU `tf.data` batch-size benchmark results in `assets/batch_size_benchmark.json`: `batch_size=64` was fastest at `109.4 img/s` on Intel UHD Graphics 620.)*

---

## Limitations

- **No verified patient identifiers:** Exact MD5 and 64-bit dHash grouping eliminated identical/re-encoded leakage, but true subject-level grouping requires original clinical subject IDs (e.g., OASIS/ADNI).
- **Subtle-stage confusion:** `Non Demented` and `Very Mild Demented` remain the hardest pair (107 and 116 misclassifications in CNN v2).
- **Single-modality 2D input:** Resizing slices to `128×128` excludes 3D volume context and clinical metadata (MMSE, CDR, age, genetics).
- **Perceptual cluster collisions:** 905 exact 64-bit dHash clusters spanned multiple class folders due to similar centered axial MRI silhouettes.
- **Not clinically validated:** For educational and research use only.

---

## Attribution, Licensing & Redistribution Notice

- **Upstream Code Attribution:** This repository derives from/adapts concepts from [Nirmit1910/alzheimers-detection](https://github.com/Nirmit1910/alzheimers-detection) (*HealthCoder*, authors B. Prithiraj, Nirmit Gupta, and Sarit Samyak Rath). That GitHub repository contains **no explicit open-source license file** (default copyright applies: all rights reserved). Accordingly, **no incompatible open-source `LICENSE` file has been added**. **Confirm permission with the original authors before publicly redistributing derived upstream code or model weights.**
- **Dataset Redistribution:** `dataset/`, `dataset_clean/`, and `dataset_clean.zip` are excluded via `.gitignore`. Verify source dataset rights before redistributing any images (e.g., Kaggle's `uraninjo/augmented-alzheimer-mri-dataset` lists LGPL-3.0, while other copies vary).
- **Model Files:** Duplicate local copies (`/model_v2.keras`, `/model_v2.h5`, `App/model_v2.h5`, `local_backups/`) are excluded from Git tracking without deleting local backups. Verify training-data redistribution rights before publishing `App/model_v2.keras` or `App/model.h5` publicly.
