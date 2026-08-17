"""AML Transaction Intelligence Dashboard -- Dataset Analysis workspace.

Renders a standardized, deterministic AML analytics dashboard.
All visualizations are Plotly charts with the platform's dark theme.
"""

import streamlit as st
import plotly.graph_objects as go

from frontend.styles.charts import CHART_COLORS, apply_chart_theme
from frontend.styles.theme import COLORS


def _fmt_number(n: float, decimals: int = 0) -> str:
    """Format large numbers with K/M/B suffixes."""
    if abs(n) >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if abs(n) >= 10_000:
        return f"{n / 1_000:.1f}K"
    if decimals > 0:
        return f"{n:,.{decimals}f}"
    return f"{n:,.0f}"


def _fmt_currency(n: float) -> str:
    """Format a dollar value with appropriate suffix."""
    if abs(n) >= 1_000_000_000_000:
        return f"${n / 1_000_000_000_000:.1f}T"
    if abs(n) >= 1_000_000_000:
        return f"${n / 1_000_000_000:.1f}B"
    if abs(n) >= 1_000_000:
        return f"${n / 1_000_000:.1f}M"
    return f"${n:,.0f}"


def render_dataset_analysis(analysis: dict):
    """Render the full AML Transaction Intelligence dashboard.

    Parameters
    ----------
    analysis : dict
        Output from compute_dataset_intelligence().
    """
    if analysis is None:
        st.info("Dataset analysis is loading...")
        return

    if analysis.get("error"):
        st.error(f"Dataset analysis failed: {analysis['error']}")
        return

    ov = analysis["overview"]

    # Header + Refresh
    hdr_left, hdr_right = st.columns([5, 2])
    with hdr_left:
        st.markdown(
            "<p style='font-size:1.1rem; font-weight:700; color:#1B2A4A; "
            "margin-bottom:0;'>Dataset Intelligence</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p style='font-size:0.75rem; color:{COLORS['text_muted']}; "
            f"margin-top:0;'>IBM AML Transaction Dataset &middot; "
            f"{ov['date_range_start'][:10]} to {ov['date_range_end'][:10]}</p>",
            unsafe_allow_html=True,
        )
    with hdr_right:
        col_btn, col_ts = st.columns([1, 1])
        with col_btn:
            if st.button(
                "Refresh",
                icon=":material/refresh:",
                key="refresh_dataset_btn",
                use_container_width=True,
            ):
                st.session_state.refresh_dataset = True
                st.rerun()
        with col_ts:
            ts = analysis.get("computed_at", "")
            if ts:
                display_ts = ts[11:19] if len(ts) > 19 else ts
                st.markdown(
                    f"<p style='font-size:0.68rem; color:{COLORS['text_muted']}; "
                    f"margin-top:0.55rem; text-align:right;'>Updated {display_ts}</p>",
                    unsafe_allow_html=True,
                )

    # Section 1: KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Transactions", _fmt_number(ov["total_transactions"]))
    with k2:
        st.metric("Laundering Cases", _fmt_number(ov["laundering_transactions"]))
    with k3:
        st.metric("Laundering Rate", f"{ov['laundering_rate']:.3%}")
    with k4:
        st.metric("Transaction Value", _fmt_currency(ov["total_value"]))

    # Secondary metadata
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.caption(f"Unique accounts: {_fmt_number(ov['unique_accounts'])}")
    with m2:
        st.caption(f"Banks: {_fmt_number(ov['unique_banks'])}")
    with m3:
        st.caption(f"Payment formats: {ov['payment_formats']}")
    with m4:
        st.caption(f"Currencies: {ov['currencies']}")

    st.divider()

    # Section 2: Temporal Analysis + Laundering Rate KPI
    temp = analysis["temporal"]
    t_left, t_right = st.columns([3, 1])

    with t_left:
        with st.container(border=True):
            fig = _chart_temporal_volume(temp)
            st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    with t_right:
        with st.container(border=True):
            rate_pct = ov["laundering_rate"] * 100
            st.markdown(
                f"<div style='text-align:center; padding:1.5rem 0.75rem;'>"
                f"<p style='font-size:0.7rem; font-weight:600; "
                f"text-transform:uppercase; letter-spacing:0.08em; "
                f"color:{COLORS['text_secondary']}; margin:0 0 0.5rem 0;'>"
                f"Laundering Rate</p>"
                f"<p style='font-size:2.2rem; font-weight:800; "
                f"color:{COLORS['danger']}; margin:0 0 0.4rem 0; "
                f"line-height:1;'>{rate_pct:.3f}%</p>"
                f"<p style='font-size:0.72rem; color:{COLORS['text_muted']}; "
                f"margin:0 0 1rem 0;'>"
                f"{_fmt_number(ov['laundering_transactions'])} of "
                f"{_fmt_number(ov['total_transactions'])} transactions</p>"
                f"<div style='border-top:1px solid {COLORS['border']}; "
                f"padding-top:0.75rem;'>"
                f"<p style='font-size:0.68rem; color:{COLORS['text_secondary']}; "
                f"margin:0 0 0.2rem 0;'>Median Amount</p>"
                f"<p style='font-size:0.78rem; margin:0 0 0.6rem 0;'>"
                f"<span style='color:{COLORS['danger']}; font-weight:600;'>"
                f"Laundering: ${ov.get('median_laundering_amount', analysis['amounts']['laundering']['median']):,.0f}"
                f"</span><br/>"
                f"<span style='color:{COLORS['text_muted']};'>"
                f"Normal: ${analysis['amounts']['normal']['median']:,.0f}"
                f"</span></p>"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Section 3 & 4: Payment + Amount
    p_left, p_right = st.columns(2)

    with p_left:
        with st.container(border=True):
            fig = _chart_payment_risk(analysis["payment_formats"])
            st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    with p_right:
        with st.container(border=True):
            fig = _chart_amount_distribution(analysis["amounts"])
            st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    # Section 5 & 6: Currency + Banks
    c_left, c_right = st.columns(2)

    with c_left:
        with st.container(border=True):
            fig = _chart_currency_analysis(analysis["currencies"])
            st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    with c_right:
        with st.container(border=True):
            fig = _chart_bank_risk(analysis["banks"])
            st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    # Section 7: Transaction Corridors
    net = analysis["network"]
    with st.container(border=True):
        fig = _chart_corridors(net)
        st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    # Network summary below the chart
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        st.caption(f"Unique senders: {_fmt_number(net['unique_senders'])}")
    with n2:
        st.caption(f"Unique receivers: {_fmt_number(net['unique_receivers'])}")
    with n3:
        st.caption(
            f"Corridors with laundering: "
            f"{_fmt_number(net['corridors_with_laundering'])}"
        )
    with n4:
        st.caption(
            f"Top-5 corridor concentration: "
            f"{net['top5_corridor_concentration']:.1%}"
        )

    st.divider()

    # Section 8: Key AML Insights
    st.markdown(
        "<p class='section-header'>Key AML Insights</p>",
        unsafe_allow_html=True,
    )
    insights = analysis.get("insights", [])
    if insights:
        for insight in insights:
            st.markdown(
                f"<div style='padding:0.4rem 0 0.4rem 1rem; "
                f"border-left:2px solid {COLORS['primary']}; "
                f"margin-bottom:0.5rem; font-size:0.85rem; "
                f"color:{COLORS['text']};'>{insight}</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No insights generated.")

    # Performance (collapsed)
    timings = analysis.get("timings", {})
    if timings:
        with st.expander("Computation Performance"):
            cols = st.columns(4)
            items = [
                (k, v) for k, v in timings.items() if k != "total"
            ]
            for i, (section, t) in enumerate(items):
                with cols[i % 4]:
                    st.caption(f"{section}: {t:.3f}s")
            st.caption(f"**Total: {timings.get('total', 0):.3f}s**")


# Plotly config

_PLOTLY_CONFIG = {
    "displayModeBar": False,
    "staticPlot": False,
}


# Chart builders


def _chart_temporal_volume(temp: dict) -> go.Figure:
    """Transaction volume over time (daily)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=temp["periods"],
        y=temp["total"],
        name="All Transactions",
        line=dict(color=CHART_COLORS["normal"], width=2),
        hovertemplate="%{x}<br>Total: %{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=temp["periods"],
        y=temp["laundering"],
        name="Laundering",
        marker_color=CHART_COLORS["laundering"],
        opacity=0.7,
        yaxis="y2",
        hovertemplate="%{x}<br>Laundering: %{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title="Transaction Volume Over Time",
        yaxis=dict(title="Total Transactions"),
        yaxis2=dict(
            title="Laundering Count",
            overlaying="y",
            side="right",
            gridcolor="rgba(0,0,0,0)",
        ),
        barmode="overlay",
    )
    return apply_chart_theme(fig)



def _chart_payment_risk(pmt: dict) -> go.Figure:
    """Laundering rate by payment format."""
    data = pmt["data"]
    formats = [d["format"] for d in data]
    rates = [d["laundering_rate"] * 100 for d in data]
    counts = [d["laundering"] for d in data]
    totals = [d["total"] for d in data]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=formats,
        x=rates,
        orientation="h",
        marker_color=CHART_COLORS["laundering"],
        opacity=0.85,
        customdata=list(zip(counts, totals)),
        hovertemplate=(
            "%{y}<br>"
            "Laundering rate: %{x:.3f}%<br>"
            "Laundering txns: %{customdata[0]:,}<br>"
            "Total txns: %{customdata[1]:,}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="Laundering Rate by Payment Format",
        xaxis=dict(title="Laundering Rate (%)"),
        yaxis=dict(autorange="reversed"),
    )
    return apply_chart_theme(fig)


def _chart_amount_distribution(amounts: dict) -> go.Figure:
    """Transaction amount distribution (log scale) -- class-normalized percentages."""
    hist = amounts["histogram"]
    if not hist.get("bin_centers"):
        fig = go.Figure()
        fig.add_annotation(text="No amount data available", showarrow=False)
        return apply_chart_theme(fig)

    bin_centers = hist["bin_centers"]
    normal_counts = hist["normal_counts"]
    laundering_counts = hist["laundering_counts"]

    # Normalize each class independently to sum to 100%
    normal_total = sum(normal_counts) or 1
    laundering_total = sum(laundering_counts) or 1
    normal_pct = [c / normal_total * 100 for c in normal_counts]
    laundering_pct = [c / laundering_total * 100 for c in laundering_counts]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bin_centers,
        y=normal_pct,
        name="Normal",
        line=dict(color=CHART_COLORS["normal"], width=2),
        fill="tozeroy",
        fillcolor="rgba(74,144,217,0.12)",
        hovertemplate="Amount: $%{x:,.0f}<br>%{y:.2f}% of Normal<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=bin_centers,
        y=laundering_pct,
        name="Laundering",
        line=dict(color=CHART_COLORS["laundering"], width=2),
        fill="tozeroy",
        fillcolor="rgba(220,38,38,0.12)",
        hovertemplate="Amount: $%{x:,.0f}<br>%{y:.2f}% of Laundering<extra></extra>",
    ))
    fig.update_layout(
        title="Transaction Amount Distribution",
        xaxis=dict(type="log", title="Amount ($, log scale)"),
        yaxis=dict(title="Percentage of Transactions (%)"),
    )
    return apply_chart_theme(fig)


def _chart_currency_analysis(curr: dict) -> go.Figure:
    """Currency analysis -- top currencies by volume with laundering rate."""
    data = curr["currencies"][:10]
    names = [d["currency"] for d in data]
    totals = [d["total"] for d in data]
    laund = [d["laundering"] for d in data]
    rates = [d["rate"] * 100 for d in data]

    short_names = [n[:12] if len(n) > 12 else n for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=short_names,
        y=totals,
        name="Total Transactions",
        marker_color=CHART_COLORS["normal"],
        opacity=0.7,
        customdata=list(zip(names, laund, rates)),
        hovertemplate=(
            "%{customdata[0]}<br>"
            "Total: %{y:,}<br>"
            "Laundering: %{customdata[1]:,}<br>"
            "Rate: %{customdata[2]:.3f}%<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=short_names,
        y=rates,
        name="Laundering Rate (%)",
        yaxis="y2",
        line=dict(color=CHART_COLORS["laundering"], width=2),
        mode="lines+markers",
        marker=dict(size=6),
        hovertemplate="%{x}<br>Rate: %{y:.3f}%<extra></extra>",
    ))
    fig.update_layout(
        title="Top Currencies: Volume & Laundering Rate",
        yaxis=dict(title="Transaction Count"),
        yaxis2=dict(
            title="Laundering Rate (%)",
            overlaying="y",
            side="right",
            gridcolor="rgba(0,0,0,0)",
        ),
        barmode="group",
    )
    return apply_chart_theme(fig, height=360)


def _chart_bank_risk(banks: dict) -> go.Figure:
    """Banks with highest laundering activity (qualified by min volume)."""
    data = banks["top_by_laundering_rate"][:10]
    if not data:
        fig = go.Figure()
        fig.add_annotation(text="No qualifying banks", showarrow=False)
        return apply_chart_theme(fig)

    labels = [f"Bank {d['bank']}" for d in data]
    rates = [d["rate"] * 100 for d in data]
    laund_counts = [d["laundering"] for d in data]
    totals = [d["total"] for d in data]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels,
        x=rates,
        orientation="h",
        marker_color=CHART_COLORS["laundering"],
        opacity=0.85,
        customdata=list(zip(laund_counts, totals)),
        hovertemplate=(
            "%{y}<br>"
            "Laundering rate: %{x:.2f}%<br>"
            "Laundering txns: %{customdata[0]:,}<br>"
            "Total txns: %{customdata[1]:,}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=f"Highest Laundering Rate Banks (min {banks['min_threshold']} txns)",
        xaxis=dict(title="Laundering Rate (%)"),
        yaxis=dict(autorange="reversed"),
    )
    return apply_chart_theme(fig, height=360)


def _chart_corridors(net: dict) -> go.Figure:
    """Top suspicious bank-to-bank corridors -- horizontal bar chart."""
    corridors = net["top_corridors"]
    if not corridors:
        fig = go.Figure()
        fig.add_annotation(
            text="No corridors with laundering activity", showarrow=False,
        )
        return apply_chart_theme(fig, height=380)

    labels = [f"{c['from_bank']} \u2192 {c['to_bank']}" for c in corridors]
    laundering = [c["laundering"] for c in corridors]
    rates = [c["rate"] for c in corridors]
    totals = [c["total"] for c in corridors]

    max_rate = max(rates) if rates else 1
    colors = [
        f"rgba(220,38,38,{0.3 + 0.7 * (r / max_rate)})"
        for r in rates
    ]

    fig = go.Figure(go.Bar(
        x=laundering,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        customdata=list(zip(totals, [f"{r:.2%}" for r in rates])),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Laundering: %{x:,}<br>"
            "Total: %{customdata[0]:,}<br>"
            "Rate: %{customdata[1]}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=f"Top {len(corridors)} High-Risk Transaction Corridors",
        xaxis=dict(title="Laundering Transactions"),
        yaxis=dict(autorange="reversed"),
    )
    return apply_chart_theme(fig, height=380)
