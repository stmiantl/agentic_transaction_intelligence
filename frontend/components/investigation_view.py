"""Investigation results display — card-based enterprise layout."""

import streamlit as st

from frontend.components.metrics import render_metric_strip, section_header
from frontend.styles.theme import COLORS, risk_color


def render_investigation(result: dict):
    """Render the investigation results in a structured card layout."""
    final_state = result
    final_report = final_state.get("final_report")
    status = final_state.get("status", "unknown")
    errors = final_state.get("errors", [])

    if not final_report:
        st.error("No investigation report was produced.")
        if errors:
            with st.expander("Errors"):
                for e in errors:
                    st.markdown(f"- {e}")
        return

    # Top metric strip
    risk_score = final_report.get("risk_score")
    model_evidence = final_state.get("model_evidence", {})
    risk_level = (model_evidence.get("risk_level") or "unknown").upper()

    top_drivers = model_evidence.get("top_risk_increasing_drivers", [])
    key_driver = top_drivers[0].get("feature", "N/A") if top_drivers else "N/A"
    n_transactions = model_evidence.get("n_transactions", "N/A")

    score_color = risk_color(risk_score)
    level_color = {
        "HIGH": COLORS["danger"],
        "MEDIUM": COLORS["warning"],
        "LOW": COLORS["success"],
    }.get(risk_level, COLORS["text_secondary"])

    render_metric_strip([
        {
            "label": "Risk Score",
            "value": f"{risk_score:.4f}" if risk_score is not None else "N/A",
            "color": score_color,
            "sublabel": final_report.get("account_id", ""),
        },
        {
            "label": "Risk Level",
            "value": risk_level,
            "color": level_color,
        },
        {
            "label": "Key Driver",
            "value": key_driver,
            "color": COLORS["primary"],
        },
        {
            "label": "Transactions",
            "value": str(n_transactions),
            "color": COLORS["info"],
        },
    ])

    st.markdown("")  # spacer

    # Executive Summary + Model Assessment
    col_summary, col_model = st.columns(2)

    with col_summary:
        with st.container(border=True):
            section_header("Executive Summary")
            summary = final_report.get("executive_summary", "")
            st.markdown(summary if summary else "*No summary available.*")

    with col_model:
        with st.container(border=True):
            section_header("Model Assessment")
            assessment = final_report.get("model_assessment", "")
            st.markdown(assessment if assessment else "*No assessment available.*")

    # SHAP Analysis
    risk_drivers = model_evidence.get("top_risk_increasing_drivers", [])
    mitigating_drivers = model_evidence.get("top_risk_decreasing_drivers", [])

    if risk_drivers or mitigating_drivers:
        with st.container(border=True):
            section_header("SHAP Risk Drivers")

            col_risk, col_mitigate = st.columns(2)

            with col_risk:
                if risk_drivers:
                    st.markdown(
                        f"<p style='font-size:0.75rem; color:{COLORS['danger']}; "
                        f"font-weight:600; margin-bottom:0.4rem;'>"
                        f"RISK INCREASING</p>",
                        unsafe_allow_html=True,
                    )
                    for d in risk_drivers[:8]:
                        feat = d.get("feature", "")
                        val = d.get("shap_value", 0)
                        _shap_bar(feat, val, COLORS["danger"])

            with col_mitigate:
                if mitigating_drivers:
                    st.markdown(
                        f"<p style='font-size:0.75rem; color:{COLORS['success']}; "
                        f"font-weight:600; margin-bottom:0.4rem;'>"
                        f"RISK DECREASING</p>",
                        unsafe_allow_html=True,
                    )
                    for d in mitigating_drivers[:8]:
                        feat = d.get("feature", "")
                        val = d.get("shap_value", 0)
                        _shap_bar(feat, val, COLORS["success"])

    # Investigation Findings
    supporting = final_report.get("supporting_indicators", [])
    mitigating_ind = final_report.get("mitigating_indicators", [])
    review_status = final_report.get("review_status") or "N/A"
    grounding = final_report.get("grounding_score")
    unresolved = final_report.get("unresolved_issues", [])

    col_findings, col_review = st.columns(2)

    with col_findings:
        with st.container(border=True):
            section_header("Investigation Findings")

            if supporting:
                st.markdown(
                    f"**Supporting Indicators** ({len(supporting)})",
                )
                for ind in supporting:
                    indicator_text = ind.get("indicator", "") if isinstance(ind, dict) else str(ind)
                    st.markdown(
                        f"<div style='font-size:0.82rem; padding:0.25rem 0; "
                        f"border-left:2px solid {COLORS['danger']}; "
                        f"padding-left:0.6rem; margin-bottom:0.3rem;'>"
                        f"{indicator_text}</div>",
                        unsafe_allow_html=True,
                    )

            if mitigating_ind:
                st.markdown(
                    f"**Mitigating Indicators** ({len(mitigating_ind)})",
                )
                for ind in mitigating_ind:
                    indicator_text = ind.get("indicator", "") if isinstance(ind, dict) else str(ind)
                    st.markdown(
                        f"<div style='font-size:0.82rem; padding:0.25rem 0; "
                        f"border-left:2px solid {COLORS['success']}; "
                        f"padding-left:0.6rem; margin-bottom:0.3rem;'>"
                        f"{indicator_text}</div>",
                        unsafe_allow_html=True,
                    )

            if not supporting and not mitigating_ind:
                st.caption("No indicators extracted.")

    with col_review:
        with st.container(border=True):
            section_header("Review Assessment")

            # Review status badge
            badge_color = "green" if "approved" in review_status.lower() else "orange"
            st.badge(review_status.replace("_", " ").title(), color=badge_color)

            if grounding is not None:
                st.metric("Grounding Score", f"{grounding}/10")

            if unresolved:
                st.markdown(f"**Unresolved Issues** ({len(unresolved)})")
                for issue in unresolved:
                    st.warning(issue, icon=":material/warning:")

            # Model limitations
            limitations = final_report.get("model_limitations", "")
            if limitations:
                with st.expander("Model Limitations"):
                    st.markdown(limitations)

    # Transaction Observations
    observations = final_report.get("transaction_observations", [])
    typologies = final_report.get("relevant_typologies", [])

    if observations or typologies:
        col_obs, col_typ = st.columns(2)

        with col_obs:
            if observations:
                with st.container(border=True):
                    section_header("Transaction Observations")
                    for obs in observations:
                        st.markdown(f"- {obs}")

        with col_typ:
            if typologies:
                with st.container(border=True):
                    section_header("Relevant Typologies")
                    for t in typologies:
                        st.badge(t, color="blue")

    # Next Steps
    next_steps = final_report.get("recommended_next_steps", [])
    if next_steps:
        with st.container(border=True):
            section_header("Recommended Next Steps")
            for step in next_steps:
                st.markdown(f"- {step}")

    # Full Narrative (collapsible)
    narrative = final_report.get("draft_narrative", "")
    if narrative:
        with st.expander("Full Investigation Narrative"):
            st.markdown(narrative)

    # Errors
    if errors:
        with st.expander("Workflow Notices"):
            for e in errors:
                st.caption(e)


def _shap_bar(feature: str, value: float, color: str):
    """Render a compact SHAP value bar for a feature."""
    abs_val = abs(value)
    # Normalize bar width (cap at 100% for display)
    bar_pct = min(abs_val * 200, 100)
    sign = "+" if value >= 0 else ""

    st.markdown(
        f"<div style='display:flex; align-items:center; margin-bottom:0.3rem; "
        f"font-size:0.78rem;'>"
        f"<span style='width:45%; color:{COLORS['text_secondary']}; "
        f"overflow:hidden; text-overflow:ellipsis; white-space:nowrap;'>"
        f"{feature}</span>"
        f"<span style='width:30%; padding:0 0.4rem;'>"
        f"<div style='background:rgba(0,0,0,0.06); border-radius:2px; "
        f"height:6px; width:100%;'>"
        f"<div style='background:{color}; height:6px; border-radius:2px; "
        f"width:{bar_pct}%;'></div>"
        f"</div></span>"
        f"<span style='width:25%; text-align:right; color:{color}; "
        f"font-family:monospace; font-size:0.75rem;'>"
        f"{sign}{value:.4f}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
