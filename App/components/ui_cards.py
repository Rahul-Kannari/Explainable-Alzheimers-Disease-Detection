"""Reusable HTML/Streamlit UI cards, headers, banners, and safe badge helpers."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from utils.constants import CLASS_COLORS, CLASS_DESCRIPTIONS, CONFIDENCE_DISCLAIMER, MEDICAL_DISCLAIMER, MODEL_NAME


def render_page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{html.escape(kicker)}</div>
            <h1 class="page-title">{html.escape(title)}</h1>
            <div class="page-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "", accent: str = "blue") -> None:
    cls = "kpi-card alt" if accent in ("teal", "alt", "indigo") else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_canvas_header(title: str, meta: str = "") -> None:
    st.markdown(
        f"""
        <div class="canvas-header">
            <span>{html.escape(title)}</span>
            <span class="canvas-meta">{html.escape(meta)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_nav_tile(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="nav-tile">
            <div class="nav-tile-title">{html.escape(title)}</div>
            <div class="nav-tile-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="med-card">
            <div class="card-title">{html.escape(title)}</div>
            <div class="card-sub">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner(text: str = MEDICAL_DISCLAIMER) -> None:
    st.markdown(
        f"""
        <div class="disclaimer-banner">
            <strong>Important Notice:</strong> {html.escape(text)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_banner(text: str) -> None:
    st.markdown(
        f"""
        <div class="info-banner">
            {html.escape(text)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(pred: dict[str, Any], filename: str | None = None) -> None:
    label = pred["predicted_label"]
    color = CLASS_COLORS.get(label, "#0284C7")
    desc = CLASS_DESCRIPTIONS.get(label, "")
    file_html = f"<span><strong>File:</strong> {html.escape(filename)}</span>" if filename else ""
    st.markdown(
        f"""
        <div class="result-card" style="border-left-color: {color};">
            <div class="result-label">Predicted Classification</div>
            <div class="result-class" style="color: {color};">{html.escape(label)}</div>
            <div class="card-sub">{html.escape(desc)}</div>
            <div class="result-meta">
                <span><strong>Confidence:</strong> {pred['confidence']:.2f}%</span>
                <span><strong>Inference Time:</strong> {pred['inference_time_ms']:.2f} ms</span>
                <span><strong>Model:</strong> {html.escape(MODEL_NAME)}</span>
                {file_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(CONFIDENCE_DISCLAIMER)


def render_class_badge(label: str) -> str:
    color = CLASS_COLORS.get(label, "#475569")
    return f'<span class="class-badge" style="background-color:{color};">{html.escape(label)}</span>'
