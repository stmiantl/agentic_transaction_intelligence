"""Centralized CSS for the AML Intelligence Platform.

All custom styling is injected once at app startup via inject_custom_css().
Uses stable data-testid selectors that persist across Streamlit versions.
"""

import streamlit as st

# Color tokens
COLORS = {
    "bg": "#F5F7FA",
    "surface": "#FFFFFF",
    "surface_alt": "#EDF0F5",
    "border": "rgba(0,0,0,0.08)",
    "border_light": "rgba(0,0,0,0.05)",
    "primary": "#2563EB",
    "primary_light": "rgba(37,99,235,0.08)",
    "navy": "#1B2A4A",
    "navy_light": "#2D3F5E",
    "text": "#1E293B",
    "text_secondary": "#64748B",
    "text_muted": "#94A3B8",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "info": "#2563EB",
}


def risk_color(score: float | None) -> str:
    """Return color token for a risk score value."""
    if score is None:
        return COLORS["text_secondary"]
    if score >= 0.7:
        return COLORS["danger"]
    if score >= 0.3:
        return COLORS["warning"]
    return COLORS["success"]


def inject_custom_css():
    """Inject all custom CSS. Call once after st.set_page_config()."""
    st.markdown(_CSS, unsafe_allow_html=True)


_CSS = """
<style>
/* ── Layout ─────────────────────────────────────────────────── */
.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
    max-width: 1600px;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
    backdrop-filter: none;
}

/* ── Sidebar ────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(0,0,0,0.08);
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] h1 {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}

/* Sidebar radio nav styling */
[data-testid="stSidebar"] .stRadio > div {
    gap: 2px;
}
[data-testid="stSidebar"] .stRadio label {
    padding: 0.5rem 0.75rem;
    border-radius: 6px;
    font-size: 0.88rem;
    font-weight: 500;
    transition: background 0.15s ease;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(37, 99, 235, 0.06);
}
[data-testid="stSidebar"] .stRadio label[data-checked="true"] {
    background: rgba(37, 99, 235, 0.10);
}

/* ── Metrics ────────────────────────────────────────────────── */
[data-testid="stMetricLabel"] {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #64748B;
}
[data-testid="stMetricValue"] {
    font-size: 1.5rem;
    font-weight: 700;
}

/* ── Cards / Containers ─────────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 8px;
    border-color: rgba(0,0,0,0.08) !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* ── Section headers ────────────────────────────────────────── */
.section-header {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
    margin-bottom: 0.75rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(0,0,0,0.08);
}

/* ── Tabs ────────────────────────────────────────────────────── */
[data-baseweb="tab"] {
    font-weight: 500;
    font-size: 0.88rem;
}

/* ── Buttons ─────────────────────────────────────────────────── */
[data-testid="stButton"] button {
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.01em;
}

/* ── Dividers ────────────────────────────────────────────────── */
hr {
    border-color: rgba(0,0,0,0.08);
    margin: 0.6rem 0;
}

/* ── Chat panel ──────────────────────────────────────────────── */
.chat-panel-header {
    font-size: 0.88rem;
    font-weight: 600;
    color: #1E293B;
    margin-bottom: 0.5rem;
}
.chat-panel-subtitle {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-bottom: 0.75rem;
}

/* ── Status dots ─────────────────────────────────────────────── */
.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
}
.status-dot.green { background: #059669; }
.status-dot.red { background: #DC2626; }
.status-dot.amber { background: #D97706; }

/* ── Expanders ───────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border-color: rgba(0,0,0,0.08);
    border-radius: 8px;
}

/* ── Hero / App header ───────────────────────────────────────── */
.app-hero {
    padding: 1.25rem 0 0.5rem 0;
}
.hero-overline {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #2563EB;
    margin-bottom: 0.2rem;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    color: #1B2A4A;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 1rem;
    color: #64748B;
    margin-top: 0.35rem;
    font-weight: 400;
}

/* ── Intro card ──────────────────────────────────────────────── */
.intro-card {
    background: #FFFFFF;
    border: 1px solid rgba(0,0,0,0.08);
    border-left: 4px solid #2563EB;
    border-radius: 0 8px 8px 0;
    padding: 1.1rem 1.4rem;
    margin: 0.5rem 0 0.75rem 0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.intro-text {
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.7;
    margin: 0;
}
.intro-disclaimer {
    font-size: 0.8rem;
    color: #94A3B8;
    font-style: italic;
    margin-top: 0.6rem;
    margin-bottom: 0;
}

/* ── Capability strip ────────────────────────────────────────── */
.capability-strip {
    display: flex;
    gap: 0.6rem;
    margin: 0.75rem 0;
    flex-wrap: wrap;
}
.capability-item {
    flex: 1;
    min-width: 135px;
    background: #FFFFFF;
    border: 1px solid rgba(0,0,0,0.06);
    border-radius: 6px;
    padding: 0.7rem 0.85rem;
    border-top: 3px solid #2563EB;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.capability-item-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #1B2A4A;
    margin: 0 0 0.15rem 0;
}
.capability-item-desc {
    font-size: 0.72rem;
    color: #64748B;
    margin: 0;
    line-height: 1.4;
}

/* ── Welcome cards ───────────────────────────────────────────── */
.welcome-card {
    background: #FFFFFF;
    border: 1px solid rgba(0,0,0,0.08);
    border-radius: 8px;
    padding: 1.25rem;
    height: 100%;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    transition: box-shadow 0.15s ease;
}
.welcome-card:hover {
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}
.welcome-card-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #1B2A4A;
    margin-bottom: 0.5rem;
}
.welcome-card-desc {
    font-size: 0.78rem;
    color: #64748B;
    line-height: 1.5;
}

/* ── Sidebar brand ───────────────────────────────────────────── */
.sidebar-brand {
    background: linear-gradient(135deg, #1B2A4A 0%, #2D3F5E 100%);
    border-radius: 8px;
    padding: 1rem 1rem;
    margin-bottom: 0.5rem;
}
.sidebar-brand-overline {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: rgba(255,255,255,0.7);
    margin: 0 0 0.15rem 0;
}
.sidebar-brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 0.15rem 0;
    line-height: 1.3;
}
.sidebar-brand-subtitle {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.55);
    margin: 0;
}
</style>
"""
