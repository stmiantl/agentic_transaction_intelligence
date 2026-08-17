"""FinCEN intelligence display -- briefing-style layout with refresh control."""

import streamlit as st

from frontend.components.metrics import section_header
from frontend.styles.theme import COLORS


def render_fincen_intelligence(result: dict):
    """Render FinCEN intelligence results in a structured briefing layout."""
    report = result.get("report")
    status = result.get("status")
    error = result.get("error")

    # Header + Refresh
    hdr_left, hdr_right = st.columns([5, 2])
    with hdr_left:
        st.markdown(
            "<p style='font-size:1.1rem; font-weight:700; color:#1B2A4A; "
            "margin-bottom:0;'>FinCEN Intelligence</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p style='font-size:0.75rem; color:{COLORS['text_muted']}; "
            f"margin-top:0;'>Latest regulatory &amp; AML trends</p>",
            unsafe_allow_html=True,
        )
    with hdr_right:
        col_btn, col_ts = st.columns([1, 1])
        with col_btn:
            _fj = st.session_state.get("fincen_init_job")
            _fj_active = _fj and _fj.get("status") in (
                "checking", "updating", "generating",
            )
            if st.button(
                "Updating\u2026" if _fj_active else "Refresh",
                icon=(":material/hourglass_empty:"
                      if _fj_active else ":material/refresh:"),
                key="refresh_fincen_btn",
                use_container_width=True,
                disabled=_fj_active,
            ):
                st.session_state.refresh_fincen = True
                st.rerun()
        with col_ts:
            if status and status.last_successful_sync:
                sync_str = status.last_successful_sync.strftime("%b %d, %Y")
                st.markdown(
                    f"<p style='font-size:0.68rem; color:{COLORS['text_muted']}; "
                    f"margin-top:0.55rem; text-align:right;'>"
                    f"Refreshed {sync_str}</p>",
                    unsafe_allow_html=True,
                )

    # One-shot refresh message
    refresh_msg = st.session_state.pop("fincen_refresh_msg", None)
    if refresh_msg:
        st.info(refresh_msg, icon=":material/check_circle:")

    # Status bar
    if status:
        st.markdown(
            f"<div style='font-size:0.75rem; color:{COLORS['text_secondary']}; "
            f"margin-bottom:0.5rem;'>"
            f"Documents indexed: <b>{status.documents_indexed}</b></div>",
            unsafe_allow_html=True,
        )

    # Error handling
    if error and not report:
        st.error(f"FinCEN intelligence failed: {error}")
        return

    if not report:
        st.info("No FinCEN intelligence available.")
        return

    st.divider()

    # Intelligence Summary
    query_summary = report.get("query_summary", "")
    if query_summary:
        with st.container(border=True):
            section_header("Intelligence Summary")
            st.markdown(f"*{query_summary}*")

    # Trend Insights
    insights = report.get("insights", [])
    if insights:
        st.markdown("")
        section_header("Trend Insights")

        for i, insight in enumerate(insights, 1):
            heading = insight.get("heading", "")
            content = insight.get("content", "")
            sources = insight.get("sources", [])

            with st.container(border=True):
                st.markdown(
                    f"<div style='display:flex; align-items:baseline; gap:0.6rem;'>"
                    f"<span style='background:{COLORS['primary']}; color:white; "
                    f"font-size:0.72rem; font-weight:700; width:22px; height:22px; "
                    f"border-radius:50%; display:inline-flex; align-items:center; "
                    f"justify-content:center; flex-shrink:0;'>{i}</span>"
                    f"<span style='font-weight:600; font-size:0.92rem;'>"
                    f"{heading}</span></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(content)

                if sources:
                    source_parts = []
                    for src in sources:
                        title = src.get("title", "Unknown")
                        date = src.get("date", "n.d.")
                        source_parts.append(f"{title} ({date})")
                    st.caption("Sources: " + " | ".join(source_parts))

    # Typologies + Red Flags
    typologies = report.get("typologies", [])
    red_flags = report.get("red_flags", [])

    if typologies or red_flags:
        st.markdown("")
        col_typ, col_flags = st.columns(2)

        with col_typ:
            if typologies:
                with st.container(border=True):
                    section_header("Typologies")
                    for t in typologies:
                        st.badge(t, color="blue")

        with col_flags:
            if red_flags:
                with st.container(border=True):
                    section_header("Red Flag Indicators")
                    for rf in red_flags:
                        st.markdown(
                            f"<div style='font-size:0.82rem; padding:0.25rem 0; "
                            f"border-left:2px solid {COLORS['danger']}; "
                            f"padding-left:0.6rem; margin-bottom:0.3rem;'>"
                            f"{rf}</div>",
                            unsafe_allow_html=True,
                        )

    # Sources
    all_sources = report.get("sources", [])
    if all_sources:
        st.markdown("")
        with st.expander("Sources Consulted"):
            for s in all_sources:
                topic = s.get("topic", "")
                title = s.get("title", "")
                date = s.get("date", "n.d.")
                url = s.get("url", "")
                st.markdown(f"**[{topic}]** {title} ({date})")
                if url:
                    st.caption(url)

    # Limitations
    limitations = report.get("limitations", "")
    if limitations:
        with st.expander("Limitations"):
            st.caption(limitations)
