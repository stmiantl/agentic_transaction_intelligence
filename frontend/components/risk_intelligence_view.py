"""Risk Intelligence view — fast model-only risk assessment."""

import streamlit as st

from frontend.components.metrics import render_metric_strip, section_header
from frontend.styles.theme import COLORS, risk_color


def render_risk_intelligence(result: dict):
    """Render the Risk Intelligence view — scores + SHAP, no LLM."""
    error = result.get("error")
    if error:
        st.error(f"Risk intelligence failed: {error}")
        return

    account_id = result.get("account_id", "")
    risk_score = result.get("risk_score")
    risk_level = (result.get("risk_level") or "unknown").upper()
    score_source = result.get("score_source", "")
    n_transactions = result.get("n_transactions", 0)

    score_color = risk_color(risk_score)
    level_color = {
        "HIGH": COLORS["danger"],
        "MEDIUM": COLORS["warning"],
        "LOW": COLORS["success"],
    }.get(risk_level, COLORS["text_secondary"])

    # Metric strip
    render_metric_strip([
        {
            "label": "Risk Score",
            "value": f"{risk_score:.4f}" if risk_score is not None else "N/A",
            "color": score_color,
            "sublabel": account_id,
        },
        {
            "label": "Risk Level",
            "value": risk_level,
            "color": level_color,
        },
        {
            "label": "Score Source",
            "value": score_source.replace("_", " ").title(),
            "color": COLORS["primary"],
        },
        {
            "label": "Transactions",
            "value": str(n_transactions),
            "color": COLORS["info"],
        },
    ])

    st.markdown("")

    # SHAP Drivers
    risk_drivers = result.get("top_risk_drivers", [])
    mitigating_drivers = result.get("top_mitigating_drivers", [])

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
                        _shap_bar(
                            d.get("feature", ""),
                            d.get("shap_value", 0),
                            COLORS["danger"],
                        )

            with col_mitigate:
                if mitigating_drivers:
                    st.markdown(
                        f"<p style='font-size:0.75rem; color:{COLORS['success']}; "
                        f"font-weight:600; margin-bottom:0.4rem;'>"
                        f"RISK DECREASING</p>",
                        unsafe_allow_html=True,
                    )
                    for d in mitigating_drivers[:8]:
                        _shap_bar(
                            d.get("feature", ""),
                            d.get("shap_value", 0),
                            COLORS["success"],
                        )

    # Model performance
    col_details, col_empty = st.columns(2)
    with col_details:
        with st.container(border=True):
            section_header("Model Performance")
            threshold = result.get("decision_threshold")
            vol95 = result.get("test_vol95_pct")
            n_test = result.get("n_test_rows")

            if threshold is not None:
                st.markdown(f"**Decision Threshold:** `{threshold:.4f}`")

            if vol95 is not None:
                st.markdown(f"**95% Suspicious Capture:** "
                            f"`{vol95 * 100:.1f}%` review volume")

            if vol95 is not None and n_test is not None:
                review_count = int(round(vol95 * n_test))
                st.markdown(
                    f"**Transactions Requiring Review:** "
                    f"`{review_count:,}` of `{n_test:,}`",
                )

def _shap_bar(feature: str, value: float, color: str):
    """Render a compact SHAP value bar."""
    abs_val = abs(value)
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
