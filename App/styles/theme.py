"""Phase 2 Dual-Theme Design System for NeuroScan AI.

Dark Theme:  Obsidian / near-black medical imaging workstation with violet & indigo accents.
Light Theme: Minimalist soft-white healthcare dashboard with electric blue accents & generous whitespace.
"""

from __future__ import annotations

import streamlit as st


LIGHT_VARS = """
    --bg-main: #F6F8FC;
    --bg-ambient: radial-gradient(circle at 88% 8%, rgba(37, 99, 235, 0.055), transparent 42%);
    --bg-sidebar: #FFFFFF;
    --sidebar-text: #334155;
    --sidebar-heading: #0F172A;
    --sidebar-muted: #64748B;
    --sidebar-border: #E5EBF3;
    --sidebar-hover: #F1F5FD;
    --sidebar-active-bg: #EFF6FF;
    --sidebar-active-border: #BFDBFE;
    --sidebar-active-text: #1D4ED8;
    --card-bg: #FFFFFF;
    --card-elevated: #F8FAFC;
    --card-border: #E5EBF3;
    --card-hover-border: #93C5FD;
    --text-primary: #0B1220;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --accent-primary: #2563EB;
    --accent-secondary: #0EA5E9;
    --accent-strong: #1D4ED8;
    --accent-soft: #EFF6FF;
    --accent-glow: rgba(37, 99, 235, 0.14);
    --canvas-bg: #070A12;
    --canvas-border: #1E293B;
    --canvas-label: #94A3B8;
    --toolbar-bg: #F8FAFC;
    --toolbar-border: #E2E8F0;
    --warn-bg: #FFFBEB;
    --warn-border: #F59E0B;
    --warn-text: #92400E;
    --info-bg: #EFF6FF;
    --info-border: #93C5FD;
    --info-text: #1E40AF;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 14px rgba(15, 23, 42, 0.035);
    --shadow-md: 0 6px 22px rgba(15, 23, 42, 0.075), 0 2px 6px rgba(15, 23, 42, 0.04);
    --hero-bg: #FFFFFF;
    --hero-border: #E2E8F0;
    --hero-text: #0B1220;
    --hero-muted: #475569;
    --hero-tag-bg: #EFF6FF;
    --hero-tag-text: #1D4ED8;
    --input-bg: #FFFFFF;
    --brand-icon-bg: #2563EB;
    --brand-icon-shadow: 0 6px 16px rgba(37, 99, 235, 0.28);
    --status-pill-bg: #F8FAFC;
    --dot-ok: #10B981;
    --dot-err: #EF4444;
    --sidebar-exp-bg: #F8FAFC;
    --sidebar-btn-bg: #F1F5F9;
    --sidebar-btn-text: #0F172A;
    --divider: #E5EBF3;
    --kpi-accent: #2563EB;
    --kpi-accent-2: #0EA5E9;
"""

DARK_VARS = """
    --bg-main: #08090F;
    --bg-ambient:
        radial-gradient(circle at 18% 0%, rgba(124, 58, 237, 0.14), transparent 36%),
        radial-gradient(circle at 92% 16%, rgba(79, 70, 229, 0.12), transparent 34%);
    --bg-sidebar: #0B0C14;
    --sidebar-text: #CBD5E1;
    --sidebar-heading: #F5F3FF;
    --sidebar-muted: #8B93A7;
    --sidebar-border: rgba(139, 92, 246, 0.16);
    --sidebar-hover: rgba(139, 92, 246, 0.08);
    --sidebar-active-bg: rgba(124, 58, 237, 0.22);
    --sidebar-active-border: rgba(167, 139, 250, 0.48);
    --sidebar-active-text: #F5F3FF;
    --card-bg: #10121D;
    --card-elevated: #151827;
    --card-border: rgba(148, 163, 184, 0.14);
    --card-hover-border: rgba(167, 139, 250, 0.42);
    --text-primary: #F1F5F9;
    --text-secondary: #CBD5E1;
    --text-muted: #94A3B8;
    --accent-primary: #8B5CF6;
    --accent-secondary: #6366F1;
    --accent-strong: #A78BFA;
    --accent-soft: rgba(139, 92, 246, 0.16);
    --accent-glow: rgba(139, 92, 246, 0.24);
    --canvas-bg: #05060A;
    --canvas-border: rgba(139, 92, 246, 0.22);
    --canvas-label: #A78BFA;
    --toolbar-bg: #131524;
    --toolbar-border: rgba(139, 92, 246, 0.18);
    --warn-bg: rgba(245, 158, 11, 0.10);
    --warn-border: rgba(245, 158, 11, 0.45);
    --warn-text: #FDE68A;
    --info-bg: rgba(124, 58, 237, 0.12);
    --info-border: rgba(139, 92, 246, 0.42);
    --info-text: #DDD6FE;
    --shadow-sm: 0 2px 10px rgba(0, 0, 0, 0.42);
    --shadow-md: 0 12px 30px rgba(0, 0, 0, 0.56);
    --hero-bg: #111321;
    --hero-border: rgba(139, 92, 246, 0.24);
    --hero-text: #F8FAFC;
    --hero-muted: #CBD5E1;
    --hero-tag-bg: rgba(139, 92, 246, 0.20);
    --hero-tag-text: #DDD6FE;
    --input-bg: #151827;
    --brand-icon-bg: #7C3AED;
    --brand-icon-shadow: 0 6px 20px rgba(124, 58, 237, 0.45);
    --status-pill-bg: rgba(255, 255, 255, 0.035);
    --dot-ok: #34D399;
    --dot-err: #F87171;
    --sidebar-exp-bg: rgba(255, 255, 255, 0.035);
    --sidebar-btn-bg: rgba(139, 92, 246, 0.14);
    --sidebar-btn-text: #F5F3FF;
    --divider: rgba(148, 163, 184, 0.14);
    --kpi-accent: #8B5CF6;
    --kpi-accent-2: #6366F1;
"""


def get_plotly_template_vars(is_dark: bool) -> dict[str, str]:
    if is_dark:
        return {
            "paper_bgcolor": "#10121D",
            "plot_bgcolor": "#10121D",
            "font_color": "#E2E8F0",
            "grid_color": "rgba(148, 163, 184, 0.13)",
            "muted": "#94A3B8",
            "accent": "#8B5CF6",
            "teal": "#6366F1",
            "colorscale": "Purples",
        }
    return {
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font_color": "#0B1220",
        "grid_color": "rgba(15, 23, 42, 0.07)",
        "muted": "#64748B",
        "accent": "#2563EB",
        "teal": "#0EA5E9",
        "colorscale": "Blues",
    }


def inject_theme_css(is_dark: bool = False) -> None:
    css_vars = DARK_VARS if is_dark else LIGHT_VARS
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {{
            {css_vars}
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        .stApp {{
            background-color: var(--bg-main);
            background-image: var(--bg-ambient);
            background-attachment: fixed;
            color: var(--text-primary);
            transition: background-color 0.25s ease, color 0.25s ease;
        }}

        .block-container {{
            padding-top: 1.55rem;
            padding-bottom: 2.8rem;
            max-width: 1420px;
        }}

        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--sidebar-border);
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--sidebar-text);
        }}
        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {{
            color: var(--sidebar-muted) !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: var(--sidebar-border);
            margin: 0.72rem 0;
        }}

        /* Brand card */
        .brand-card {{
            display: flex;
            align-items: center;
            gap: 0.78rem;
            padding: 0.35rem 0.15rem 0.85rem 0.15rem;
            margin-bottom: 0.45rem;
            border-bottom: 1px solid var(--sidebar-border);
        }}
        .brand-icon {{
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: var(--brand-icon-bg);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: var(--brand-icon-shadow);
        }}
        .brand-title {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.02rem;
            font-weight: 800;
            color: var(--sidebar-heading) !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .brand-sub {{
            font-size: 0.70rem;
            color: var(--sidebar-muted) !important;
            font-weight: 500;
            margin-top: 0.12rem;
        }}

        /* Sidebar radio -> clean workstation nav items */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.25rem;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            padding: 0.56rem 0.82rem;
            border-radius: 10px;
            margin: 0;
            cursor: pointer;
            transition: all 0.16s ease;
            border: 1px solid transparent;
            width: 100%;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: var(--sidebar-hover);
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked),
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: var(--sidebar-active-bg);
            border-color: var(--sidebar-active-border);
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-of-type,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"] input[type="radio"] {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: var(--sidebar-active-text) !important;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"] p {{
            font-size: 0.87rem;
            margin: 0;
        }}

        /* Sidebar expander & status pill */
        section[data-testid="stSidebar"] div[data-testid="stExpander"] {{
            background-color: var(--sidebar-exp-bg) !important;
            border: 1px solid var(--sidebar-border) !important;
            border-radius: 10px !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"] details,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {{
            background-color: transparent !important;
            color: var(--sidebar-heading) !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary * {{
            color: var(--sidebar-text) !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            background-color: var(--sidebar-btn-bg) !important;
            color: var(--sidebar-btn-text) !important;
            border: 1px solid var(--sidebar-border) !important;
        }}
        section[data-testid="stSidebar"] .stButton > button p {{
            color: var(--sidebar-btn-text) !important;
        }}
        .status-pill {{
            display: flex;
            align-items: center;
            gap: 0.52rem;
            padding: 0.5rem 0.72rem;
            border-radius: 9px;
            font-size: 0.77rem;
            font-weight: 600;
            margin-top: 0.35rem;
            border: 1px solid var(--sidebar-border);
            background: var(--status-pill-bg);
            color: var(--sidebar-heading);
        }}
        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .dot-ok {{ background: var(--dot-ok); box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22); }}
        .dot-err {{ background: var(--dot-err); box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.22); }}

        /* Page typography */
        h1, h2, h3, h4, p, li, label, span {{
            color: var(--text-primary);
        }}
        .page-header {{
            margin-bottom: 1.25rem;
        }}
        .page-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--accent-primary);
            margin-bottom: 0.3rem;
        }}
        .page-title {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 2.0rem;
            font-weight: 800;
            color: var(--text-primary);
            letter-spacing: -0.03em;
            margin: 0;
            line-height: 1.12;
        }}
        .page-desc {{
            font-size: 0.93rem;
            color: var(--text-secondary);
            margin-top: 0.38rem;
            max-width: 74ch;
            line-height: 1.5;
        }}

        /* Hero card (adapts sharply between airy white Light and obsidian violet Dark) */
        .hero-card {{
            background-color: var(--hero-bg);
            border: 1px solid var(--hero-border);
            border-radius: 18px;
            padding: 1.65rem 1.85rem;
            box-shadow: var(--shadow-md);
            margin-bottom: 0.85rem;
        }}
        .hero-card h2, .hero-card h2 * {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            color: var(--hero-text) !important;
            margin: 0 0 0.5rem 0;
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: -0.028em;
            line-height: 1.18;
        }}
        .hero-card p, .hero-card p * {{
            color: var(--hero-muted) !important;
            margin: 0;
            font-size: 0.92rem;
            line-height: 1.6;
        }}
        .hero-tag {{
            display: inline-block;
            padding: 0.24rem 0.7rem;
            border-radius: 999px;
            background: var(--hero-tag-bg);
            color: var(--hero-tag-text) !important;
            font-size: 0.71rem;
            font-weight: 700;
            margin-bottom: 0.7rem;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        /* Cards */
        .med-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: var(--shadow-sm);
            transition: border-color 0.16s ease, box-shadow 0.16s ease, transform 0.16s ease;
            height: 100%;
        }}
        .med-card:hover {{
            border-color: var(--card-hover-border);
            box-shadow: var(--shadow-md);
        }}
        .card-title {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 0.97rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 0.35rem;
            letter-spacing: -0.01em;
        }}
        .card-sub {{
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.5;
        }}

        /* Workstation MRI Dark Canvas Frame */
        .canvas-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background-color: var(--canvas-bg);
            border: 1px solid var(--canvas-border);
            border-bottom: none;
            border-radius: 14px 14px 0 0;
            padding: 0.5rem 0.85rem;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: var(--canvas-label);
        }}
        .canvas-header span {{
            color: var(--canvas-label) !important;
        }}
        .canvas-header .canvas-meta {{
            color: #94A3B8 !important;
            font-weight: 500;
            text-transform: none;
            letter-spacing: 0;
        }}
        .canvas-box {{
            background-color: var(--canvas-bg);
            border: 1px solid var(--canvas-border);
            border-radius: 14px;
            padding: 0.75rem;
            box-shadow: var(--shadow-md);
        }}

        /* Compact toolbar strip */
        .toolbar-strip {{
            background-color: var(--toolbar-bg);
            border: 1px solid var(--toolbar-border);
            border-radius: 12px;
            padding: 0.55rem 0.9rem;
            margin-bottom: 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--text-secondary);
        }}

        /* KPI cards */
        .kpi-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            padding: 1.0rem 1.1rem;
            box-shadow: var(--shadow-sm);
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
            height: 100%;
            position: relative;
            overflow: hidden;
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: var(--kpi-accent);
        }}
        .kpi-card.alt::before {{
            background: var(--kpi-accent-2);
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-md);
            border-color: var(--card-hover-border);
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.62rem;
            font-weight: 800;
            color: var(--text-primary);
            line-height: 1.12;
            letter-spacing: -0.025em;
        }}
        .kpi-note {{
            font-size: 0.74rem;
            color: var(--text-secondary);
            margin-top: 0.28rem;
        }}

        /* Quick Nav Cards */
        .nav-tile {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            padding: 0.95rem 1.05rem 0.7rem 1.05rem;
            box-shadow: var(--shadow-sm);
            margin-bottom: 0.4rem;
            min-height: 92px;
        }}
        .nav-tile-title {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 0.93rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 0.22rem;
        }}
        .nav-tile-desc {{
            font-size: 0.78rem;
            color: var(--text-secondary);
            line-height: 1.42;
        }}

        /* Prediction Result card */
        .result-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-left: 5px solid var(--accent-primary);
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            box-shadow: var(--shadow-sm);
            margin-bottom: 0.85rem;
        }}
        .result-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-muted);
        }}
        .result-class {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 1.62rem;
            font-weight: 800;
            margin: 0.22rem 0 0.3rem 0;
            letter-spacing: -0.025em;
        }}
        .result-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem 1.3rem;
            margin-top: 0.7rem;
            padding-top: 0.7rem;
            border-top: 1px solid var(--divider);
            font-size: 0.82rem;
            color: var(--text-secondary);
        }}
        .result-meta strong {{
            color: var(--text-primary);
        }}

        /* Banners */
        .disclaimer-banner {{
            background-color: var(--warn-bg);
            border: 1px solid var(--warn-border);
            border-radius: 12px;
            padding: 0.78rem 1.05rem;
            color: var(--warn-text) !important;
            font-size: 0.81rem;
            line-height: 1.48;
            margin-top: 0.85rem;
        }}
        .disclaimer-banner * {{
            color: var(--warn-text) !important;
        }}
        .info-banner {{
            background-color: var(--info-bg);
            border: 1px solid var(--info-border);
            border-radius: 12px;
            padding: 0.72rem 1.02rem;
            color: var(--info-text) !important;
            font-size: 0.82rem;
            line-height: 1.45;
            margin: 0.5rem 0 0.9rem 0;
        }}
        .info-banner * {{
            color: var(--info-text) !important;
        }}

        .class-badge {{
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            color: #FFFFFF !important;
        }}

        /* File uploader dropzone & buttons (crisp in BOTH Light and Dark themes) */
        div[data-testid="stFileUploader"] {{
            background-color: var(--card-bg);
            border: 1.5px dashed var(--accent-primary);
            border-radius: 14px;
            padding: 0.55rem 0.9rem;
        }}
        div[data-testid="stFileUploaderDropzone"],
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: var(--card-elevated) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--card-border) !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stFileUploaderDropzone"] *,
        section[data-testid="stFileUploaderDropzone"] * {{
            color: var(--text-secondary) !important;
        }}
        div[data-testid="stFileUploaderDropzone"] button,
        section[data-testid="stFileUploaderDropzone"] button {{
            background-color: var(--card-bg) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--card-border) !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stFileUploaderDropzone"] button *,
        section[data-testid="stFileUploaderDropzone"] button * {{
            color: var(--text-primary) !important;
        }}
        div[data-testid="stFileUploaderFile"] {{
            background-color: #FFFFFF !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stFileUploaderFile"] *,
        div[data-testid="stFileUploaderFileName"],
        div[data-testid="stFileUploaderFile"] small {{
            color: #0F172A !important;
        }}
        div[data-testid="stFileUploaderFile"] svg {{
            fill: #334155 !important;
        }}
        div[data-testid="stExpander"] {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 12px;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--card-bg);
            border-color: var(--card-border) !important;
            border-radius: 14px !important;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.85rem;
            transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: var(--shadow-sm);
        }}
        .stButton > button[kind="primary"] {{
            background-color: var(--accent-primary);
            border-color: var(--accent-primary);
            color: #FFFFFF;
            box-shadow: 0 4px 14px var(--accent-glow);
        }}
        .stButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="secondary"],
        .stDownloadButton > button {{
            background-color: var(--card-bg);
            color: var(--text-primary);
            border: 1px solid var(--card-border);
        }}
        .stButton > button[kind="secondary"] p,
        .stDownloadButton > button p {{
            color: var(--text-primary) !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {{
            border-color: var(--accent-primary);
        }}

        div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {{
            background-color: var(--input-bg) !important;
            color: var(--text-primary) !important;
            border-color: var(--card-border) !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg,
        div[data-baseweb="input"] input {{
            color: var(--text-primary) !important;
            fill: var(--text-primary) !important;
        }}

        div[data-testid="stMetric"] {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 0.65rem 0.78rem;
            box-shadow: var(--shadow-sm);
        }}
        div[data-testid="stMetricLabel"] p {{
            color: var(--text-muted) !important;
            font-size: 0.76rem !important;
        }}
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {{
            color: var(--text-primary) !important;
            font-size: 1.15rem !important;
            white-space: nowrap !important;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            font-weight: 600;
            font-size: 0.85rem;
            color: var(--text-secondary);
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--accent-primary) !important;
        }}

        div[data-testid="stCaptionContainer"] p {{
            color: var(--text-muted) !important;
            font-size: 0.78rem;
        }}
        div[data-testid="stImage"] img {{
            border-radius: 10px;
            border: 1px solid var(--canvas-border);
        }}

        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 3.4rem;
            }}
            .page-title {{
                font-size: 1.52rem;
            }}
            .hero-card {{
                padding: 1.2rem;
            }}
            .hero-card h2 {{
                font-size: 1.28rem;
            }}
            .kpi-value {{
                font-size: 1.32rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
