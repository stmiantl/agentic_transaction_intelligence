"""Compact status bar for the main workspace."""

import streamlit as st
from frontend.styles.theme import COLORS


def render_status_bar(status, fincen_init_status=None):
    """Render a compact single-line status bar at the top of the workspace.

    Parameters
    ----------
    status : SystemStatus
        Overall system readiness.
    fincen_init_status : str or None
        Current FinCEN background init status
        ('checking', 'updating', 'generating', 'ready', 'failed', or None).
    """
    items = []

    # Model
    dot = "green" if status.model_loaded else "red"
    items.append(f"<span class='status-dot {dot}'></span>Model")

    # Dataset
    dot = "green" if status.dataset_ready else "red"
    items.append(f"<span class='status-dot {dot}'></span>Dataset")

    # FinCEN
    if fincen_init_status in ("checking", "updating", "generating"):
        dot = "amber"
        items.append(f"<span class='status-dot {dot}'></span>FinCEN KB (updating)")
    elif fincen_init_status == "failed":
        dot = "red"
        items.append(f"<span class='status-dot {dot}'></span>FinCEN KB")
    else:
        dot = "green" if status.fincen_kb_ready else "amber"
        items.append(f"<span class='status-dot {dot}'></span>FinCEN KB")

    # Last sync
    if status.last_fincen_sync:
        sync_str = status.last_fincen_sync.strftime("%b %d")
        items.append(f"Synced: {sync_str}")

    separator = (
        f"<span style='margin:0 0.6rem; color:{COLORS['border_light']};'>|</span>"
    )
    line = separator.join(items)

    st.markdown(
        f"<div style='font-size:0.72rem; color:{COLORS['text_muted']}; "
        f"padding:0.3rem 0; margin-bottom:0.5rem;'>{line}</div>",
        unsafe_allow_html=True,
    )
