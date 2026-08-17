"""Sidebar navigation and controls."""

import streamlit as st
from frontend.styles.theme import COLORS


_NAV_OPTIONS = {
    "Homepage": None,
    "View Data": "data_browser",
    "Data Insights": "dataset",
    "Risk Intelligence": "risk",
    "Investigation": "investigation",
    "FinCEN Intelligence": "fincen",
}

_NAV_ICONS = {
    "Homepage": ":material/home:",
    "View Data": ":material/table_chart:",
    "Data Insights": ":material/analytics:",
    "Risk Intelligence": ":material/speed:",
    "Investigation": ":material/search:",
    "FinCEN Intelligence": ":material/library_books:",
}


def render_sidebar(service):
    """Render sidebar with navigation, controls, and system status."""

    # Brand
    st.markdown(
        "<div class='sidebar-brand'>"
        "<p class='sidebar-brand-overline'>AML Intelligence</p>"
        "<p class='sidebar-brand-title'>Fraud Investigation Platform</p>"
        "<p class='sidebar-brand-subtitle'>AI-Powered Detection &amp; Analysis</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # Navigation
    st.markdown(
        "<p class='section-header' style='margin-top:0;'>Navigation</p>",
        unsafe_allow_html=True,
    )

    # Map current active_view back to display label
    current_view = st.session_state.get("active_view")
    current_label = None
    for label, key in _NAV_OPTIONS.items():
        if key == current_view:
            current_label = label
            break
    # If active_view is None (welcome/homepage), select Homepage
    if current_view is None:
        current_label = "Homepage"

    selected = st.radio(
        "Navigation",
        options=list(_NAV_OPTIONS.keys()),
        index=list(_NAV_OPTIONS.keys()).index(current_label) if current_label else 0,
        format_func=lambda x: f"{_NAV_ICONS.get(x, '')} {x}",
        label_visibility="collapsed",
        key="sidebar_nav",
    )

    # Update active_view when nav changes
    new_view = _NAV_OPTIONS[selected]
    if st.session_state.get("active_view") != new_view:
        st.session_state.active_view = new_view

    st.divider()

    # Account Controls
    st.markdown(
        "<p class='section-header' style='margin-top:0;'>Account</p>",
        unsafe_allow_html=True,
    )

    account_id = st.text_input(
        "Account ID",
        value=st.session_state.get("current_account_id") or "",
        placeholder="e.g. 800042A10",
        label_visibility="collapsed",
        key="sidebar_account_id",
    ) or ""

    col_risk, col_inv = st.columns(2)
    with col_risk:
        risk_btn = st.button(
            "Risk Intel",
            icon=":material/speed:",
            use_container_width=True,
            type="primary",
            disabled=not account_id.strip(),
        )
    with col_inv:
        investigate_btn = st.button(
            "Investigate",
            icon=":material/search:",
            use_container_width=True,
            type="primary",
            disabled=not account_id.strip(),
        )

    if risk_btn and account_id.strip():
        st.session_state.current_account_id = account_id.strip()
        st.session_state.risk_form_acct = account_id.strip()
        st.session_state.active_view = "risk"
        st.session_state.run_risk_intelligence = True
        st.session_state._submitted_acct = account_id.strip()

    if investigate_btn and account_id.strip():
        st.session_state.current_account_id = account_id.strip()
        st.session_state.inv_form_acct = account_id.strip()
        st.session_state.active_view = "investigation"
        st.session_state.run_investigation = True
        st.session_state._submitted_acct = account_id.strip()

    st.divider()

    # System Status
    st.markdown(
        "<p class='section-header' style='margin-top:0;'>System</p>",
        unsafe_allow_html=True,
    )

    status = service.get_system_status()
    _status_line("Model", status.model_loaded)
    _status_line("Dataset", status.dataset_ready)
    _status_line("FinCEN KB", status.fincen_kb_ready)

    if status.last_fincen_sync:
        sync_str = status.last_fincen_sync.strftime("%b %d, %Y")
        st.caption(f"Last sync: {sync_str}")


def _status_line(label: str, ready: bool):
    """Render a single status indicator line."""
    dot_class = "green" if ready else "red"
    status_text = "Ready" if ready else "Unavailable"
    st.markdown(
        f"<span class='status-dot {dot_class}'></span>"
        f"<span style='font-size:0.8rem; color:{COLORS['text_secondary']};'>"
        f"{label}: {status_text}</span>",
        unsafe_allow_html=True,
    )
