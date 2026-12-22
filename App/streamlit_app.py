"""Entry point for NeuroScan AI — Explainable Alzheimer's Disease Detection (Phase 2 UI)."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st

from styles.theme import inject_theme_css
from utils.constants import NAV_ITEMS, PROJECT_SUBTITLE, PROJECT_TITLE
from utils.model_utils import get_model_summary_info, load_cnn_model
from views.about import render_about_project
from views.batch_analysis import render_batch_analysis
from views.dashboard import render_dashboard
from views.explainable_ai import render_explainable_ai
from views.image_processing import render_image_processing
from views.model_performance import render_model_performance
from views.single_analysis import render_single_analysis

st.set_page_config(
    page_title="NeuroScan AI — Alzheimer's MRI Console",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Persistent session defaults
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"
if "sidebar_nav_radio" not in st.session_state:
    st.session_state["sidebar_nav_radio"] = "Dashboard"
if "pending_nav" in st.session_state:
    target = st.session_state.pop("pending_nav")
    st.session_state["nav_page"] = target
    st.session_state["sidebar_nav_radio"] = target
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True  # Opens in refined violet dark workstation; toggle switches cleanly to minimal blue light
if "analysis_history" not in st.session_state:
    st.session_state["analysis_history"] = []

# Load cached CNN model (App/model.h5 untouched, compile=False)
model, model_err = load_cnn_model()
model_info = get_model_summary_info(model)

# ---------------- SIDEBAR NAVIGATION ----------------
with st.sidebar:
    # Original minimalist neuroscience-inspired emblem SVG
    st.markdown(
        f"""
        <div class="brand-card">
            <div class="brand-icon">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="2.2"/>
                    <path d="M12 3v3.2M12 17.8V21M3 12h3.2M17.8 12H21"/>
                    <path d="M5.6 5.6l2.4 2.4M16 16l2.4 2.4M18.4 5.6L16 8M8 16l-2.4 2.4"/>
                    <circle cx="12" cy="12" r="7.5" stroke-dasharray="2.5 2.5"/>
                </svg>
            </div>
            <div>
                <div class="brand-title">{PROJECT_TITLE}</div>
                <div class="brand-sub">{PROJECT_SUBTITLE}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_labels = [item[0] for item in NAV_ITEMS]
    selected = st.radio(
        "Navigation",
        options=nav_labels,
        label_visibility="collapsed",
        key="sidebar_nav_radio",
    )
    if selected != st.session_state["nav_page"]:
        st.session_state["nav_page"] = selected
        st.rerun()

    st.divider()

    # Theme switch (Dark Violet Workstation <-> Light Minimal Blue Dashboard)
    dark_choice = st.toggle(
        "Dark Workstation Theme",
        value=st.session_state["dark_mode"],
        key="theme_toggle_sidebar",
    )
    if dark_choice != st.session_state["dark_mode"]:
        st.session_state["dark_mode"] = dark_choice
        st.rerun()

    # Compact status indicators
    if model_info.get("available"):
        st.markdown(
            """
            <div class="status-pill">
                <span class="status-dot dot-ok"></span>
                <span>Model Ready &bull; App/model.h5</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"{model_info['trainable_params']:,} params &bull; {model_info['file_size_mb']} MB &bull; CPU")
    else:
        st.markdown(
            """
            <div class="status-pill">
                <span class="status-dot dot-err"></span>
                <span>Model Unavailable</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if model_err:
            st.caption(model_err)

    active_meta = st.session_state.get("shared_meta")
    if active_meta:
        st.caption(f"Active scan: **{active_meta['name'][:22]}**")

    st.divider()
    with st.expander("Session Controls", expanded=False):
        st.caption(f"Analyzed: {len(st.session_state['analysis_history'])} scan(s)")
        if st.button("Clear Session History", width="stretch"):
            st.session_state["analysis_history"] = []
            st.rerun()

    st.caption("Research prototype only — not for clinical diagnosis.")

# Inject active theme CSS
is_dark = st.session_state["dark_mode"]
inject_theme_css(is_dark=is_dark)

# ---------------- ROUTE TO ACTIVE VIEW ----------------
page = st.session_state["nav_page"]
if page == "Dashboard":
    render_dashboard(model, is_dark)
elif page == "Single MRI Analysis":
    render_single_analysis(model, is_dark)
elif page == "Batch MRI Analysis":
    render_batch_analysis(model, is_dark)
elif page == "Image Processing Lab":
    render_image_processing(model, is_dark)
elif page == "Explainable AI Studio":
    render_explainable_ai(model, is_dark)
elif page == "Model Performance":
    render_model_performance(model, is_dark)
elif page == "About Project":
    render_about_project(model, is_dark)
else:
    render_dashboard(model, is_dark)
