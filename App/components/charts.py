"""Interactive Plotly visualizations styled consistently for Light and Dark themes."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from styles.theme import get_plotly_template_vars
from utils.constants import CLASS_COLORS, CLASSES


def _base_layout(fig: go.Figure, is_dark: bool, title: str = "", height: int = 340, top_margin: int | None = None, right_margin: int = 28) -> go.Figure:
    tv = get_plotly_template_vars(is_dark)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=tv["font_color"], family="Inter, sans-serif"), x=0.01, y=0.96),
        paper_bgcolor=tv["paper_bgcolor"],
        plot_bgcolor=tv["plot_bgcolor"],
        font=dict(color=tv["font_color"], family="Inter, sans-serif", size=12),
        legend=dict(font=dict(color=tv["font_color"], size=11)),
        height=height,
        margin=dict(l=48, r=right_margin, t=top_margin if top_margin is not None else (54 if title else 24), b=48),
        hoverlabel=dict(bgcolor="#0F172A" if is_dark else "#FFFFFF", font_color="#F8FAFC" if is_dark else "#0F172A"),
    )
    fig.update_xaxes(gridcolor=tv["grid_color"], zerolinecolor=tv["grid_color"], tickfont=dict(color=tv["font_color"]), title_font=dict(color=tv["font_color"]))
    fig.update_yaxes(gridcolor=tv["grid_color"], zerolinecolor=tv["grid_color"], tickfont=dict(color=tv["font_color"]), title_font=dict(color=tv["font_color"]))
    return fig


def chart_probability_distribution(probabilities: dict[str, float], is_dark: bool = False) -> go.Figure:
    """Horizontal 4-class softmax probability bar chart (consistent category colors)."""
    display_order = ["Moderate Demented", "Mild Demented", "Very Mild Demented", "Non Demented"]
    vals = [probabilities.get(c, 0.0) * 100.0 for c in display_order]
    colors = [CLASS_COLORS[c] for c in display_order]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=display_order,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}%<extra></extra>",
        )
    )
    _base_layout(fig, is_dark, title="Four-Class Probability Distribution", height=270, right_margin=50)
    fig.update_xaxes(range=[0, 128], title="Softmax Probability (%)")
    fig.update_yaxes(title="")
    return fig


def chart_dataset_distribution(train_counts: dict[str, int], test_counts: dict[str, int], is_dark: bool = False) -> go.Figure:
    """Grouped Train vs. Test dataset distribution loaded directly from evaluation_report.json."""
    mapping = [
        ("Non Demented", "NonDemented"),
        ("Very Mild Demented", "VeryMildDemented"),
        ("Mild Demented", "MildDemented"),
        ("Moderate Demented", "ModerateDemented"),
    ]
    labels = [m[0] for m in mapping]
    train_vals = [int(train_counts.get(m[1], 0)) for m in mapping]
    test_vals = [int(test_counts.get(m[1], 0)) for m in mapping]
    tv = get_plotly_template_vars(is_dark)

    fig = go.Figure(
        data=[
            go.Bar(
                name="Train Split",
                x=labels,
                y=train_vals,
                marker_color=tv["accent"],
                text=[f"{v:,}" for v in train_vals],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Train: %{y:,} images<extra></extra>",
            ),
            go.Bar(
                name="Test Split",
                x=labels,
                y=test_vals,
                marker_color=tv["teal"],
                text=[f"{v:,}" for v in test_vals],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Test: %{y:,} images<extra></extra>",
            ),
        ]
    )
    _base_layout(fig, is_dark, title="Dataset Class Distribution (Train vs. Test)", height=345, top_margin=72)
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=tv["font_color"])))
    fig.update_yaxes(title="Image Count", range=[0, max(train_vals + [100]) * 1.18])
    return fig


def chart_batch_distribution(counts: dict[str, int], is_dark: bool = False) -> go.Figure:
    labels = [c for c in ["Non Demented", "Very Mild Demented", "Mild Demented", "Moderate Demented"] if counts.get(c, 0) > 0]
    vals = [counts[c] for c in labels]
    colors = [CLASS_COLORS[c] for c in labels]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=colors,
            text=vals,
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y} image(s)<extra></extra>",
        )
    )
    _base_layout(fig, is_dark, title="Batch Prediction Class Distribution", height=320)
    fig.update_yaxes(title="Number of Scans", dtick=1, range=[0, max(vals + [1]) * 1.25])
    return fig


def chart_confusion_matrix(cm: list[list[int]], normalized: bool = False, is_dark: bool = False) -> go.Figure:
    arr = np.array(cm, dtype=float)
    if normalized:
        row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
        z = (arr / row_sums) * 100.0
        text = [[f"{z[r, c]:.1f}%<br>({int(arr[r, c])})" for c in range(4)] for r in range(4)]
        cbar_title = "Recall (%)"
        title = "Confusion Matrix — Row-Normalized (%)"
        zmax = 100.0
    else:
        z = arr
        text = [[f"{int(arr[r, c])}" for c in range(4)] for r in range(4)]
        cbar_title = "Count"
        title = "Confusion Matrix — Raw Counts"
        zmax = float(arr.max()) if arr.size else 1.0

    tv = get_plotly_template_vars(is_dark)
    colorscale = tv["colorscale"]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=CLASSES,
            y=CLASSES,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=colorscale,
            zmin=0,
            zmax=zmax,
            colorbar=dict(title=dict(text=cbar_title, font=dict(color=tv["font_color"])), tickfont=dict(color=tv["font_color"])),
            hovertemplate="True: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Value: %{z:.2f}<extra></extra>",
        )
    )
    _base_layout(fig, is_dark, title=title, height=390)
    fig.update_xaxes(title="Predicted Class")
    fig.update_yaxes(title="True Class", autorange="reversed")
    return fig


def chart_per_class_metrics(per_class: dict[str, Any], is_dark: bool = False) -> go.Figure:
    tv = get_plotly_template_vars(is_dark)
    metrics = (
        [("Precision", "precision", "#8B5CF6"), ("Recall", "recall", "#6366F1"), ("F1-Score", "f1_score", "#38BDF8")]
        if is_dark
        else [("Precision", "precision", "#2563EB"), ("Recall", "recall", "#0EA5E9"), ("F1-Score", "f1_score", "#0D9488")]
    )
    fig = go.Figure()
    for label, key, color in metrics:
        vals = [per_class.get(c, {}).get(key, 0.0) * 100.0 for c in CLASSES]
        fig.add_trace(
            go.Bar(
                name=label,
                x=CLASSES,
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.2f}}%<extra></extra>",
            )
        )
    _base_layout(fig, is_dark, title="Per-Class Precision, Recall & F1-Score", height=375, top_margin=72)
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=tv["font_color"])))
    fig.update_yaxes(title="Score (%)", range=[0, 118])
    return fig


def chart_roc_curves(roc_data: dict[str, Any], is_dark: bool = False) -> go.Figure:
    tv = get_plotly_template_vars(is_dark)
    fig = go.Figure()
    for cls in CLASSES:
        entry = roc_data.get(cls)
        if not entry:
            continue
        fig.add_trace(
            go.Scatter(
                x=entry["fpr"],
                y=entry["tpr"],
                mode="lines",
                name=f"{cls} (AUC = {entry['auc']:.4f})",
                line=dict(color=CLASS_COLORS[cls], width=2.4),
                hovertemplate=f"<b>{cls}</b><br>FPR: %{{x:.4f}}<br>TPR: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Chance (AUC = 0.5000)",
            line=dict(color=tv["muted"], width=1.4, dash="dash"),
            hoverinfo="skip",
        )
    )
    _base_layout(fig, is_dark, title="Multi-Class ROC Curves (One-vs-Rest)", height=390)
    fig.update_layout(legend=dict(x=0.45, y=0.04, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(title="False Positive Rate", range=[0, 1])
    fig.update_yaxes(title="True Positive Rate", range=[0, 1.02])
    return fig


def chart_full_vs_dedup(full: dict[str, Any], dedup: dict[str, Any], xcheck: dict[str, Any] | None, is_dark: bool = False) -> go.Figure:
    metric_keys = [
        ("Accuracy", "accuracy"),
        ("Macro Precision", "precision_macro"),
        ("Macro Recall", "recall_macro"),
        ("Macro F1", "f1_macro"),
        ("ROC-AUC (OvR)", "roc_auc_ovr_macro"),
    ]
    labels = [m[0] for m in metric_keys]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"Full Split (n={full['n_samples']})",
            x=labels,
            y=[full[k] * 100 for _, k in metric_keys],
            marker_color="#0284C7",
            hovertemplate="<b>%{x}</b><br>Full: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Deduplicated (n={dedup['n_samples']})",
            x=labels,
            y=[dedup[k] * 100 for _, k in metric_keys],
            marker_color="#0D9488",
            hovertemplate="<b>%{x}</b><br>Dedup: %{y:.2f}%<extra></extra>",
        )
    )
    if xcheck:
        fig.add_trace(
            go.Bar(
                name=f"IDG Nearest Resize (n={xcheck['n_samples']})",
                x=labels,
                y=[xcheck[k] * 100 for _, k in metric_keys],
                marker_color="#64748B",
                hovertemplate="<b>%{x}</b><br>IDG: %{y:.2f}%<extra></extra>",
            )
        )
    tv = get_plotly_template_vars(is_dark)
    _base_layout(fig, is_dark, title="Evaluation Setting Comparison (App vs. Deduplicated vs. ImageDataGenerator)", height=350, top_margin=72)
    fig.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=tv["font_color"])))
    fig.update_yaxes(title="Score (%)", range=[80, 102])
    return fig


def chart_cnn_parameters(layers_info: list[dict[str, Any]], is_dark: bool = False) -> go.Figure:
    """Interactive log-scale bar chart of actual layer parameter counts from model.h5."""
    tv = get_plotly_template_vars(is_dark)
    with_params = [l for l in layers_info if l.get("params", 0) > 0]
    names = [f"{l['name']} ({l['type']})" for l in with_params]
    params = [l["params"] for l in with_params]
    colors = [tv["accent"] if "Conv" in l["type"] else tv["teal"] for l in with_params]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=params,
            marker_color=colors,
            text=[f"{p:,}" for p in params],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Parameters: %{y:,}<extra></extra>",
        )
    )
    _base_layout(fig, is_dark, title="Trainable Parameters per Layer (Log Scale)", height=320)
    fig.update_yaxes(type="log", title="Parameters (log scale)")
    return fig
