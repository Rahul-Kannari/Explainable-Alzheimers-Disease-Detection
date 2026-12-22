"""Project-wide constants preserving the exact verified model mapping."""

from __future__ import annotations

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = APP_DIR.parent
MODEL_PATH = APP_DIR / "model.h5"
ASSETS_DIR = PROJECT_ROOT / "assets"
EVAL_REPORT_JSON = ASSETS_DIR / "evaluation_report.json"
CLASSIFICATION_REPORT_TXT = ASSETS_DIR / "classification_report.txt"
TEST_DATASET_DIR = PROJECT_ROOT / "dataset" / "test"

# Exact alphabetical class index mapping matching train.py flow_from_directory & model.h5
CLASSES: list[str] = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
]
FOLDER_CLASSES: list[str] = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
]

# Consistent accessible category colors across all charts & badges
CLASS_COLORS: dict[str, str] = {
    "Non Demented": "#0D9488",        # Medical teal
    "Very Mild Demented": "#2563EB",  # Royal blue
    "Mild Demented": "#D97706",       # Amber
    "Moderate Demented": "#DC2626",   # Clinical red
}

CLASS_DESCRIPTIONS: dict[str, str] = {
    "Non Demented": "No dementia-related pattern detected by the CNN for this MRI slice.",
    "Very Mild Demented": "Subtle pattern resembling very mild cognitive impairment examples in the dataset.",
    "Mild Demented": "Pattern resembling mild dementia MRI examples in the training distribution.",
    "Moderate Demented": "Pattern resembling moderate dementia MRI examples in the training distribution.",
}

# Upload validation limits
ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"]
MAX_FILE_SIZE_MB = 15
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 4096

# Navigation items (Phase 2 workstation naming)
NAV_ITEMS: list[tuple[str, str]] = [
    ("Dashboard", "layout-dashboard"),
    ("Single MRI Analysis", "scan"),
    ("Batch MRI Analysis", "layers"),
    ("Image Processing Lab", "sliders"),
    ("Explainable AI Studio", "eye"),
    ("Model Performance", "activity"),
    ("About Project", "info"),
]

# Colormap choices for Grad-CAM
GRADCAM_COLORMAPS: list[str] = ["jet", "turbo", "viridis", "inferno", "plasma", "magma"]

# Metadata
PROJECT_TITLE = "NeuroScan AI"
PROJECT_SUBTITLE = "Explainable Alzheimer's Disease Detection"
MODEL_NAME = "3-Block Sequential CNN (App/model.h5)"
REPO_URL = "https://github.com/Rahul-Kannari/Explainable-Alzheimers-Disease-Detection"
UPSTREAM_URL = "https://github.com/Nirmit1910/alzheimers-detection"

MEDICAL_DISCLAIMER = (
    "Academic & Research Prototype: This application is intended strictly for educational "
    "demonstration and research exploration. It is NOT a clinically validated medical device "
    "and must NOT be used for clinical diagnosis, screening, or treatment decisions."
)

CONFIDENCE_DISCLAIMER = (
    "Model confidence is a raw softmax probability score, not a calibrated clinical risk "
    "estimate or probability of disease. Neural networks can be overconfident on ambiguous "
    "or out-of-distribution scans."
)

GRADCAM_DISCLAIMER = (
    "Grad-CAM highlights coarse spatial regions (28×28 upsampled) that mathematically "
    "influenced the CNN score for the selected class. Highlighted regions do NOT directly "
    "identify clinically confirmed damaged or diseased tissue."
)
