"""Dynamic loader for actual evaluation reports and optional real ROC curve computation."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

from utils.constants import (
    CLASSIFICATION_REPORT_TXT,
    CLASSES,
    EVAL_REPORT_JSON,
    FOLDER_CLASSES,
    TEST_DATASET_DIR,
)


@st.cache_data(show_spinner=False)
def load_evaluation_report() -> tuple[dict[str, Any] | None, str | None]:
    if not EVAL_REPORT_JSON.exists():
        return None, "Evaluation report (`assets/evaluation_report.json`) was not found."
    try:
        data = json.loads(EVAL_REPORT_JSON.read_text(encoding="utf-8"))
        return data, None
    except Exception as exc:
        return None, f"Unable to parse evaluation report ({type(exc).__name__})."


@st.cache_data(show_spinner=False)
def load_classification_report_text() -> str | None:
    if not CLASSIFICATION_REPORT_TXT.exists():
        return None
    try:
        return CLASSIFICATION_REPORT_TXT.read_text(encoding="utf-8")
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def compute_live_roc_curves(_model) -> dict[str, Any] | None:
    """Compute exact OvR ROC curve coordinates from dataset/test if available locally."""
    if _model is None or not TEST_DATASET_DIR.exists():
        return None
    try:
        images = []
        labels = []
        valid_exts = {".jpg", ".jpeg", ".png"}
        for idx, folder in enumerate(FOLDER_CLASSES):
            cls_dir = TEST_DATASET_DIR / folder
            if not cls_dir.exists():
                return None
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in valid_exts:
                    with Image.open(p) as im:
                        arr = np.array(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
                    images.append(arr)
                    labels.append(idx)
        if not images:
            return None
        X = np.stack(images, axis=0)
        y_true = np.array(labels, dtype=np.int64)
        y_prob = _model.predict(X, batch_size=32, verbose=0)
        y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
        curves = {}
        for i, name in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            curves[name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": float(auc(fpr, tpr)),
            }
        return curves
    except Exception:
        return None
