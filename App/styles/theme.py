"""Healthcare-inspired Light & Dark theme CSS (Inter typography, navy/blue/teal palette)."""

from __future__ import annotations

import streamlit as st


LIGHT_VARS = """
    --bg-main: #F4F7FB;
    --bg-sidebar: #0B192C;
    --sidebar-text: #E2E8F0;
    --sidebar-muted: #94A3B8;
    --sidebar-border: rgba(148, 163, 184, 0.16);
    --sidebar-active-bg: rgba(14, 165, 233, 0.22);
    --sidebar-active-text: #FFFFFF;
    --card-bg: #FFFFFF;
    --card-elevated: #F8FAFC;
    --card-border: #E2E8F0;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --accent-primary: #0284C7;
    --accent-teal: #0D9488;
    --accent-soft: #E0F2FE;
    --warn-bg: #FFFBEB;
    --warn-border: #F59E0B;
    --warn-text: #92400E;
    --info-bg: #F0F9FF;
    --info-border: #0284C7;
    --info-text: #075985;
    --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 8px 20px rgba(15, 23, 42, 0.08);
    --hero-bg: #0F233D;
    --hero-border: #1E3A5F;
    --hero-text: #F8FAFC;
    --hero-muted: #CBD5E1;
    --input-bg: #FFFFFF;
    --badge-ok-bg: rgba(13, 148, 136, 0.14);
    --badge-ok-text: #0F766E;
    --badge-err-bg: rgba(220, 38, 38, 0.14);
    --badge-err-text: #B91C1C;
"""

DARK_VARS = """
    --bg-main: #07111F;
    --bg-sidebar: #050C17;
    --sidebar-text: #E2E8F0;
    --sidebar-muted: #94A3B8;
    --sidebar-border: rgba(148, 163, 184, 0.14);
    --sidebar-active-bg: rgba(14, 165, 233, 0.24);
    --sidebar-active-text: #FFFFFF;
    --card-bg: #0E1C2F;
    --card-elevated: #13253D;
    --card-border: #1E3552;
    --text-primary: #F1F5F9;
    --text-secondary: #CBD5E1;
    --text-muted: #94A3B8;
    --accent-primary: #38BDF8;
    --accent-teal: #2DD4BF;
    --accent-soft: rgba(56, 189, 248, 0.15);
    --warn-bg: rgba(245, 158, 11, 0.12);
    --warn-border: #F59E0B;
    --warn-text: #FDE68A;
    --info-bg: rgba(14, 165, 233, 0.12);
    --info-border: #38BDF8;
    --info-text: #BAE6FD;
    --shadow-sm: 0 2px 8px rgba(0, 0, 0, 0.32);
    --shadow-md: 0 10px 26px rgba(0, 0, 0, 0.45);
    --hero-bg: #0B192C;
    --hero-border: #1E3A5F;
    --hero-text: #F8FAFC;
    --hero-muted: #CBD5E1;
    --input-bg: #13253D;
    --badge-ok-bg: rgba(45, 212, 191, 0.16);
    --badge-ok-text: #5EEAD4;
    --badge-err-bg: rgba(248, 113, 113, 0.18);
    --badge-err-text: #FCA5A5;
"""


def get_plotly_template_vars(is_dark: bool) -> dict[str, str]:
    if is_dark:
        return {
            "paper_bgcolor": "#0E1C2F",
            "plot_bgcolor": "#0E1C2F",
            "font_color": "#E2E8F0",
            "grid_color": "rgba(148, 163, 184, 0.16)",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "teal": "#2DD4BF",
        }
    return {
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font_color": "#0F172A",
        "grid_color": "rgba(15, 23, 42, 0.08)",
        "muted": "#64748B",
        "accent": "#0284C7",
        "teal": "#0D9488",
    }


def inject_theme_css(is_dark: bool = False) -> None:
    css_vars = DARK_VARS if is_dark else LIGHT_VARS
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            {css_vars}
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        .stApp {{
            background-color: var(--bg-main);
            color: var(--text-primary);
            transition: background-color 0.2s ease, color 0.2s ease;
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        /* Top bar minimal */
        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--sidebar-border);
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--sidebar-text);
        }}
        section[data-testid="stSidebar"] .stCaption {{
            color: var(--sidebar-muted) !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: var(--sidebar-border);
            margin: 0.75rem 0;
        }}

        /* Sidebar brand */
        .brand-card {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.35rem 0.2rem 0.65rem 0.2rem;
            margin-bottom: 0.35rem;
            border-bottom: 1px solid var(--sidebar-border);
        }}
        .brand-icon {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: #0284C7;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 2px 10px rgba(2, 132, 199, 0.35);
        }}
        .brand-title {{
            font-size: 0.96rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }}
        .brand-sub {{
            font-size: 0.72rem;
            color: #94A3B8;
            font-weight: 500;
        }}

        /* Sidebar radio -> clean nav buttons (compatible with Streamlit 1.69 DOM) */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.24rem;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            padding: 0.54rem 0.78rem;
            border-radius: 8px;
            margin: 0;
            cursor: pointer;
            transition: background-color 0.15s ease, color 0.15s ease;
            border: 1px solid transparent;
            width: 100%;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: rgba(255, 255, 255, 0.07);
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked),
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: var(--sidebar-active-bg);
            border-color: rgba(56, 189, 248, 0.45);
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
            font-size: 0.88rem;
            margin: 0;
        }}
        /* Dark sidebar expander fix (prevents white card in Light Mode) */
        section[data-testid="stSidebar"] div[data-testid="stExpander"] {{
            background-color: rgba(255, 255, 255, 0.05) !important;
            border: 1px solid var(--sidebar-border) !important;
            border-radius: 9px !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"] details,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {{
            background-color: transparent !important;
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary * {{
            color: #E2E8F0 !important;
        }}

        /* Status pill in sidebar */
        .status-pill {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.48rem 0.7rem;
            border-radius: 8px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.35rem;
            border: 1px solid var(--sidebar-border);
            background: rgba(255, 255, 255, 0.04);
        }}
        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .dot-ok {{ background: #2DD4BF; box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.2); }}
        .dot-err {{ background: #F87171; box-shadow: 0 0 0 3px rgba(248, 113, 113, 0.2); }}

        /* Page headings & typography */
        h1, h2, h3, h4, p, li, label, span {{
            color: var(--text-primary);
        }}
        .page-header {{
            margin-bottom: 1.15rem;
        }}
        .page-kicker {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--accent-primary);
            margin-bottom: 0.25rem;
        }}
        .page-title {{
            font-size: 1.72rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.2;
        }}
        .page-desc {{
            font-size: 0.92rem;
            color: var(--text-secondary);
            margin-top: 0.3rem;
            max-width: 78ch;
        }}

        /* Hero banner */
        .hero-card {{
            background-color: var(--hero-bg);
            border: 1px solid var(--hero-border);
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: var(--shadow-md);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
            flex-wrap: wrap;
        }}
        .hero-card h2, .hero-card h2 * {{
            color: #F8FAFC !important;
            margin: 0 0 0.45rem 0;
            font-size: 1.38rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}
        .hero-card p, .hero-card p * {{
            color: #CBD5E1 !important;
            margin: 0;
            font-size: 0.9rem;
            line-height: 1.55;
            max-width: 66ch;
        }}
        .hero-tag {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            background: rgba(14, 165, 233, 0.2);
            color: #7DD3FC;
            font-size: 0.72rem;
            font-weight: 600;
            margin-bottom: 0.55rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        /* Standard cards */
        .med-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: var(--shadow-sm);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
            height: 100%;
        }}
        .med-card:hover {{
            box-shadow: var(--shadow-md);
        }}
        .card-title {{
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.35rem;
        }}
        .card-sub {{
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.45;
        }}

        /* KPI cards */
        .kpi-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-top: 3px solid var(--accent-primary);
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: var(--shadow-sm);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            height: 100%;
        }}
        .kpi-card.teal {{ border-top-color: var(--accent-teal); }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-md);
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.52rem;
            font-weight: 700;
            color: var(--text-primary);
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .kpi-note {{
            font-size: 0.74rem;
            color: var(--text-secondary);
            margin-top: 0.25rem;
        }}

        /* Prediction Result card */
        .result-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-left: 5px solid var(--accent-primary);
            border-radius: 12px;
            padding: 1.2rem 1.35rem;
            box-shadow: var(--shadow-sm);
            margin-bottom: 1rem;
        }}
        .result-label {{
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
        }}
        .result-class {{
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0.2rem 0 0.35rem 0;
            letter-spacing: -0.02em;
        }}
        .result-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.85rem 1.4rem;
            margin-top: 0.65rem;
            padding-top: 0.65rem;
            border-top: 1px solid var(--card-border);
            font-size: 0.83rem;
            color: var(--text-secondary);
        }}
        .result-meta strong {{
            color: var(--text-primary);
        }}

        /* Banners */
        .disclaimer-banner {{
            background-color: var(--warn-bg);
            border: 1px solid var(--warn-border);
            border-radius: 10px;
            padding: 0.75rem 1rem;
            color: var(--warn-text) !important;
            font-size: 0.82rem;
            line-height: 1.45;
            margin-top: 0.75rem;
        }}
        .disclaimer-banner * {{
            color: var(--warn-text) !important;
        }}
        .info-banner {{
            background-color: var(--info-bg);
            border: 1px solid var(--info-border);
            border-radius: 10px;
            padding: 0.72rem 1rem;
            color: var(--info-text) !important;
            font-size: 0.82rem;
            line-height: 1.45;
            margin: 0.5rem 0 0.9rem 0;
        }}
        .info-banner * {{
            color: var(--info-text) !important;
        }}

        /* Batch card badge */
        .class-badge {{
            display: inline-block;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            color: #FFFFFF !important;
            letter-spacing: 0.01em;
        }}

        /* Inputs, expanders, tabs, buttons */
        div[data-testid="stFileUploader"] {{
            background-color: var(--card-bg);
            border: 1px dashed var(--accent-primary);
            border-radius: 12px;
            padding: 0.6rem 0.9rem;
        }}
        div[data-testid="stExpander"] {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.86rem;
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: var(--shadow-sm);
        }}
        .stButton > button[kind="primary"] {{
            background-color: #0284C7;
            border-color: #0284C7;
            color: #FFFFFF;
        }}
        .stButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}

        /* Ensure form inputs & secondary buttons have crisp contrast in both Light and Dark mode */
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
        section[data-testid="stSidebar"] .stButton > button {{
            background-color: rgba(255, 255, 255, 0.08);
            color: #F8FAFC !important;
            border: 1px solid var(--sidebar-border);
        }}
        section[data-testid="stSidebar"] .stButton > button p {{
            color: #F8FAFC !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {{
            background-color: var(--input-bg) !important;
            color: var(--text-primary) !important;
            border-color: var(--card-border) !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {{
            color: var(--text-primary) !important;
        }}
        div[data-testid="stMetric"] {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            padding: 0.65rem 0.78rem;
            box-shadow: var(--shadow-sm);
        }}
        div[data-testid="stMetricLabel"] p {{
            color: var(--text-muted) !important;
            font-size: 0.78rem !important;
        }}
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {{
            color: var(--text-primary) !important;
            font-size: 1.18rem !important;
            white-space: nowrap !important;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            font-weight: 600;
            font-size: 0.86rem;
            color: var(--text-secondary);
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--accent-primary) !important;
        }}

        /* Ensure readable captions & table containers */
        div[data-testid="stCaptionContainer"] p {{
            color: var(--text-muted) !important;
            font-size: 0.78rem;
        }}
        div[data-testid="stImage"] img {{
            border-radius: 8px;
            border: 1px solid var(--card-border);
        }}

        /* Responsive adjustments */
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 3.4rem;
            }}
            .page-title {{
                font-size: 1.42rem;
            }}
            .hero-card {{
                padding: 1.15rem;
            }}
            .kpi-value {{
                font-size: 1.28rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
