"""Interactive Image Processing Lab (visualization only — never alters CNN input pipeline)."""

from __future__ import annotations

import streamlit as st

from components.ui_cards import render_disclaimer_banner, render_info_banner, render_page_header
from utils.constants import ALLOWED_EXTENSIONS
from utils.image_utils import image_to_png_bytes, run_cv_pipeline, validate_and_load_image


def render_image_processing(model, is_dark: bool) -> None:
    render_page_header(
        "Computer Vision Workbench",
        "Interactive Image Processing Lab",
        "Tune Gaussian blur, CLAHE contrast enhancement, Otsu thresholding, and morphological "
        "segmentation parameters interactively to inspect how each OpenCV stage transforms a brain MRI.",
    )

    render_info_banner(
        "Visualization Only: Adjusting sliders below updates ONLY the OpenCV inspection pipeline. "
        "CNN inference in Single/Batch Analysis always preserves the verified RGB → 128×128 → / 255.0 preprocessing."
    )

    # Allow uploading a new image OR reusing the MRI already loaded in Single MRI Analysis
    uploaded = st.file_uploader(
        "Upload an MRI image (or reuse the active scan from Single MRI Analysis)",
        type=ALLOWED_EXTENSIONS,
        key="lab_cv_uploader",
    )
    if uploaded is not None:
        img, meta, err = validate_and_load_image(uploaded)
        if err or img is None or meta is None:
            st.error(err or "Invalid image file.")
            return
        st.session_state["shared_image"] = img
        st.session_state["shared_meta"] = meta
    else:
        img = st.session_state.get("shared_image")
        meta = st.session_state.get("shared_meta")

    if img is None:
        render_info_banner("Upload a JPG, JPEG, or PNG MRI scan above (or analyze one in Single MRI Analysis first) to explore interactive controls.")
        render_disclaimer_banner()
        return

    st.caption(f"Active image: **{meta['name']}** ({meta['width']}×{meta['height']} px)")

    # Parameter controls
    ctrl_col, view_col = st.columns([1.0, 2.55])
    with ctrl_col:
        with st.container(border=True):
            st.markdown("#### OpenCV Parameters")
            g_kernel = st.select_slider("Gaussian Kernel Size", options=[3, 5, 7, 9, 11], value=5)
            clahe_clip = st.slider("CLAHE Clip Limit", min_value=0.5, max_value=8.0, value=2.0, step=0.5)
            clahe_tile = st.select_slider("CLAHE Tile Grid Size", options=[2, 4, 8, 12, 16], value=8)
            m_kernel = st.select_slider("Morphological Kernel Size", options=[3, 5, 7, 9], value=3)
            open_iters = st.slider("Opening Iterations", min_value=0, max_value=5, value=2, step=1)
            erode_iters = st.slider("Extra Erosion Iterations", min_value=0, max_value=5, value=0, step=1)
            dilate_iters = st.slider("Dilation Iterations", min_value=0, max_value=5, value=1, step=1)
            st.caption("Defaults match original App/streamlit_app.py: Gaussian 5×5, CLAHE (2.0, 8×8), Morph 3×3 (Open ×2, Dilate ×1).")

    with view_col:
        cv_res = run_cv_pipeline(
            img,
            gaussian_kernel=g_kernel,
            clahe_clip_limit=clahe_clip,
            clahe_tile_grid=clahe_tile,
            morph_kernel_size=m_kernel,
            open_iterations=open_iters,
            erode_iterations=erode_iters,
            dilate_iterations=dilate_iters,
        )

        # Stats row
        s1, s2, s3 = st.columns(3)
        s1.metric("Computed Otsu Threshold", f"{cv_res['otsu_threshold']:.1f}")
        s2.metric("Foreground Mask Area", f"{cv_res['foreground_pct']:.1f}%")
        s3.metric("Active Kernels", f"G:{g_kernel}×{g_kernel} | M:{m_kernel}×{m_kernel}")

        # Row 1: Preprocessing
        r1 = st.columns(4)
        r1[0].image(cv_res["original"], caption="1. Original RGB", width="stretch")
        r1[1].image(cv_res["grayscale"], caption="2. Grayscale", width="stretch")
        r1[2].image(cv_res["gaussian"], caption=f"3. Gaussian Blur ({g_kernel}×{g_kernel})", width="stretch")
        r1[3].image(cv_res["clahe"], caption=f"4. CLAHE ({clahe_clip}, {clahe_tile}×{clahe_tile})", width="stretch")

        # Row 2: Thresholding, Morphology & Segmentation
        r2 = st.columns(4)
        r2[0].image(cv_res["otsu_mask"], caption=f"5. Otsu Mask (t*={cv_res['otsu_threshold']:.1f})", width="stretch")
        r2[1].image(cv_res["eroded_preview"], caption="6. Erosion Preview", width="stretch")
        r2[2].image(cv_res["dilated_preview"], caption="7. Dilation Preview", width="stretch")
        r2[3].image(cv_res["segmented"], caption="8. Segmented Brain", width="stretch")

        st.image(cv_res["morph_mask"], caption=f"Combined Morphological Mask (Open ×{open_iters}, Erode ×{erode_iters}, Dilate ×{dilate_iters})", width=280)

        st.download_button(
            "Download Segmented Brain (PNG)",
            data=image_to_png_bytes(cv_res["segmented"]),
            file_name=f"{meta['name'].rsplit('.', 1)[0]}_lab_segmented.png",
            mime="image/png",
        )

    render_disclaimer_banner()
