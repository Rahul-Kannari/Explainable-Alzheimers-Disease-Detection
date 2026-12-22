"""Entry point for the redesigned Explainable Alzheimer's Disease Detection System."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure sibling packages (styles/, utils/, components/, views/) resolve from ANY launch directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st

from styles.theme import inject_theme_css
from utils.constants import NAV_ITEMS, PROJECT_TITLE
from utils.model_utils import get_model_summary_info, load_cnn_model
from views.about import render_about_project
from views.batch_analysis import render_batch_analysis
from views.dashboard import render_dashboard
from views.explainable_ai import render_explainable_ai
from views.image_processing import render_image_processing
from views.model_performance import render_model_performance
from views.single_analysis import render_single_analysis

st.set_page_config(
    page_title="Alzheimer's MRI Console",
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
    st.session_state["dark_mode"] = False
if "analysis_history" not in st.session_state:
    st.session_state["analysis_history"] = []

# Load cached CNN model (App/model.h5 untouched, compile=False)
model, model_err = load_cnn_model()
model_info = get_model_summary_info(model)

# ---------------- SIDEBAR NAVIGATION ----------------
with st.sidebar:
    # Crisp inline SVG medical brain/scan emblem (minimal, no emoji clutter)
    st.markdown(
        """
        <div class="brand-card">
            <div class="brand-icon">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>
                    <path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>
                    <path d="M12 5v13"/>
                </svg>
            </div>
            <div>
                <div class="brand-title">NeuroScan AI</div>
                <div class="brand-sub">Alzheimer's MRI Console</div>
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

    # Theme toggle
    dark_choice = st.toggle("Dark Mode", value=st.session_state["dark_mode"], key="theme_toggle_sidebar")
    if dark_choice != st.session_state["dark_mode"]:
        st.session_state["dark_mode"] = dark_choice
        st.rerun()

    # Model availability status indicator
    if model_info.get("available"):
        st.markdown(
            f"""
            <div class="status-pill">
                <span class="status-dot dot-ok"></span>
                <span>Model Ready &bull; App/model.h5</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"{model_info['trainable_params']:,} params | {model_info['file_size_mb']} MB | CPU")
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

    st.divider()
    with st.expander("Session Controls", expanded=False):
        st.caption(f"Analyzed this session: {len(st.session_state['analysis_history'])} scan(s)")
        if st.button("Clear Session History", width="stretch"):
            st.session_state["analysis_history"] = []
            st.rerun()

    st.caption("Research prototype only — not for clinical diagnosis.")

# Inject chosen Light/Dark CSS theme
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
elif page == "Image Processing":
    render_image_processing(model, is_dark)
elif page == "Explainable AI":
    render_explainable_ai(model, is_dark)
elif page == "Model Performance":
    render_model_performance(model, is_dark)
elif page == "About Project":
    render_about_project(model, is_dark)
else:
    render_dashboard(model, is_dark)
