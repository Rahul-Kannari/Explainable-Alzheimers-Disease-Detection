"""Export helpers: JSON prediction summary, CSV tables, and research PDF report (fpdf2)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from typing import Any

from utils.constants import (
    CLASSES,
    CONFIDENCE_DISCLAIMER,
    MEDICAL_DISCLAIMER,
    MODEL_NAME,
    PROJECT_TITLE,
)

try:
    from fpdf import FPDF  # fpdf2

    HAS_FPDF = True
except Exception:
    HAS_FPDF = False


def _latin1_safe(text: str) -> str:
    return (
        text.replace("—", "-")
        .replace("–", "-")
        .replace("×", "x")
        .replace("→", "->")
        .replace("•", "-")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


def build_single_summary_json(meta: dict[str, Any], pred: dict[str, Any]) -> bytes:
    payload = {
        "project": PROJECT_TITLE,
        "model": MODEL_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "file_info": {
            "filename": meta.get("name"),
            "format": meta.get("format"),
            "original_size": f"{meta.get('width')}x{meta.get('height')}",
            "mode": meta.get("mode"),
        },
        "prediction": {
            "predicted_class": pred["predicted_label"],
            "predicted_index": pred["predicted_index"],
            "confidence_percent": round(pred["confidence"], 4),
            "inference_time_ms": pred["inference_time_ms"],
            "class_probabilities": {k: round(v, 6) for k, v in pred["probabilities"].items()},
        },
        "disclaimers": {
            "medical": MEDICAL_DISCLAIMER,
            "confidence": CONFIDENCE_DISCLAIMER,
        },
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def build_probabilities_csv(pred: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Class Index", "Class Label", "Probability", "Probability (%)"])
    for i, cls in enumerate(CLASSES):
        p = pred["probabilities"][cls]
        writer.writerow([i, cls, f"{p:.6f}", f"{p * 100:.2f}"])
    return buf.getvalue().encode("utf-8")


def build_batch_csv(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Filename",
            "Dimensions",
            "Predicted Class",
            "Confidence (%)",
            "Inference (ms)",
            "Mild Demented (%)",
            "Moderate Demented (%)",
            "Non Demented (%)",
            "Very Mild Demented (%)",
        ]
    )
    for r in rows:
        probs = r.get("probabilities", {})
        writer.writerow(
            [
                r["filename"],
                r["dimensions"],
                r["predicted_label"],
                f"{r['confidence']:.2f}",
                f"{r['inference_time_ms']:.2f}",
                f"{probs.get('Mild Demented', 0.0) * 100:.2f}",
                f"{probs.get('Moderate Demented', 0.0) * 100:.2f}",
                f"{probs.get('Non Demented', 0.0) * 100:.2f}",
                f"{probs.get('Very Mild Demented', 0.0) * 100:.2f}",
            ]
        )
    return buf.getvalue().encode("utf-8")


def build_batch_summary_json(rows: list[dict[str, Any]], failed: list[dict[str, str]]) -> bytes:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["predicted_label"]] = counts.get(r["predicted_label"], 0) + 1
    payload = {
        "project": PROJECT_TITLE,
        "model": MODEL_NAME,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total_succeeded": len(rows),
            "total_failed": len(failed),
            "class_counts": counts,
        },
        "results": [
            {
                "filename": r["filename"],
                "predicted_class": r["predicted_label"],
                "confidence_percent": round(r["confidence"], 2),
                "inference_time_ms": round(r["inference_time_ms"], 2),
            }
            for r in rows
        ],
        "failed_files": failed,
        "disclaimers": {
            "medical": MEDICAL_DISCLAIMER,
            "confidence": CONFIDENCE_DISCLAIMER,
        },
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def build_single_pdf_report(
    meta: dict[str, Any],
    pred: dict[str, Any],
    eval_accuracy_pct: float | None = None,
) -> bytes | None:
    """Generate a clean research-use PDF summary via fpdf2 (no fabricated patient info)."""
    if not HAS_FPDF:
        return None
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 28, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(14, 7)
    pdf.cell(0, 7, _latin1_safe("Explainable Alzheimer's Disease Detection System"), ln=1)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_x(14)
    pdf.cell(0, 6, _latin1_safe("Research Prototype Analysis Summary (Non-Clinical)"), ln=1)

    pdf.set_text_color(15, 23, 42)
    pdf.set_y(36)

    # Metadata section
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Analysis Metadata", ln=1)
    pdf.set_draw_color(203, 213, 225)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    rows_meta = [
        ("Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("Model Artifact", MODEL_NAME),
        ("Input File", str(meta.get("name", "N/A"))),
        ("Dimensions / Mode", f"{meta.get('width')} x {meta.get('height')} px | {meta.get('mode')} | {meta.get('format')}"),
        ("Inference Time", f"{pred['inference_time_ms']:.2f} ms (CPU)"),
    ]
    if eval_accuracy_pct is not None:
        rows_meta.append(("Model Test Accuracy (n=800)", f"{eval_accuracy_pct:.2f}%"))
    for k, v in rows_meta:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(58, 6, _latin1_safe(f"{k}:"), border=0)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.cell(0, 6, _latin1_safe(v), ln=1)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Model Output Summary", ln=1)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    pdf.set_fill_color(240, 249, 255)
    pdf.set_draw_color(2, 132, 199)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        12,
        _latin1_safe(f"  Predicted Class: {pred['predicted_label']}   |   Confidence: {pred['confidence']:.2f}%"),
        border=1,
        fill=True,
        ln=1,
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_fill_color(241, 245, 249)
    pdf.cell(20, 7, "Index", border=1, fill=True, align="C")
    pdf.cell(85, 7, "Category", border=1, fill=True)
    pdf.cell(42, 7, "Probability", border=1, fill=True, align="R")
    pdf.cell(43, 7, "Percent", border=1, fill=True, align="R", ln=1)

    pdf.set_font("Helvetica", "", 9.5)
    for i, cls in enumerate(CLASSES):
        p = pred["probabilities"][cls]
        pdf.cell(20, 7, str(i), border=1, align="C")
        pdf.cell(85, 7, _latin1_safe(cls), border=1)
        pdf.cell(42, 7, f"{p:.6f}", border=1, align="R")
        pdf.cell(43, 7, f"{p * 100:.2f}%", border=1, align="R", ln=1)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(0, 7, "Important Limitations & Disclaimer", ln=1)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(0, 5, _latin1_safe(MEDICAL_DISCLAIMER))
    pdf.ln(2)
    pdf.multi_cell(0, 5, _latin1_safe(CONFIDENCE_DISCLAIMER))

    return bytes(pdf.output())
