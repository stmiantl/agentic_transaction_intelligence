"""Reusable styled metric card components."""

import streamlit as st
from frontend.styles.theme import COLORS


def render_metric_card(label: str, value: str, color: str = COLORS["primary"],
                       sublabel: str = ""):
    """Render a single metric card with colored left border."""
    sub_html = ""
    if sublabel:
        sub_html = (
            f"<p style='margin:0; font-size:0.72rem; color:{COLORS['text_muted']};'>"
            f"{sublabel}</p>"
        )

    st.html(
        f"<div style='"
        f"background:{COLORS['surface']}; "
        f"border-left:4px solid {color}; "
        f"border-radius:0 8px 8px 0; "
        f"padding:0.9rem 1.1rem; "
        f"min-height:72px; "
        f"border:1px solid {COLORS['border']}; "
        f"border-left:4px solid {color};'>"
        f"<p style='margin:0; font-size:0.65rem; color:{COLORS['text_secondary']}; "
        f"text-transform:uppercase; letter-spacing:0.08em;'>{label}</p>"
        f"<p style='margin:3px 0 2px 0; font-size:1.6rem; font-weight:700; "
        f"color:{color}; line-height:1.1;'>{value}</p>"
        f"{sub_html}"
        f"</div>"
    )


def render_metric_strip(metrics: list[dict]):
    """Render a horizontal strip of metric cards.

    Each dict: {label, value, color (optional), sublabel (optional)}.
    """
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            render_metric_card(
                label=m["label"],
                value=str(m["value"]),
                color=m.get("color", COLORS["primary"]),
                sublabel=m.get("sublabel", ""),
            )


def section_header(text: str):
    """Render a styled section header."""
    st.markdown(
        f"<p class='section-header'>{text}</p>",
        unsafe_allow_html=True,
    )
