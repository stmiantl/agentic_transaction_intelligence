"""Centralized Plotly chart theme for the AML Intelligence Platform.

All dashboard charts share this theme for visual consistency.
Import apply_chart_theme() and CHART_COLORS in any view that creates charts.
"""

CHART_COLORS = {
    "normal": "#4A90D9",
    "laundering": "#DC2626",
    "accent": "#059669",
    "warning": "#D97706",
    "muted": "#94A3B8",
    "surface": "#E2E8F0",
    "grid": "rgba(0,0,0,0.06)",
    "text": "#1E293B",
    "text_secondary": "#64748B",
}

CATEGORY_PALETTE = [
    "#4A90D9", "#059669", "#D97706", "#DC2626", "#7C3AED",
    "#DB2777", "#0891B2", "#65A30D", "#EA580C", "#4F46E5",
]


def apply_chart_theme(fig, height=340):
    """Apply the standard AML platform theme to a Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            color=CHART_COLORS["text"],
            size=12,
        ),
        title=dict(
            font=dict(size=14, color=CHART_COLORS["text"]),
            x=0,
            xanchor="left",
            y=0.98,
        ),
        margin=dict(l=55, r=15, t=35, b=40),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=CHART_COLORS["text_secondary"]),
            borderwidth=0,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font=dict(color=CHART_COLORS["text"], size=12),
            bordercolor=CHART_COLORS["grid"],
        ),
    )
    fig.update_xaxes(
        gridcolor=CHART_COLORS["grid"],
        zerolinecolor=CHART_COLORS["grid"],
        tickfont=dict(size=10, color=CHART_COLORS["text_secondary"]),
        title_font=dict(size=11, color=CHART_COLORS["text_secondary"]),
    )
    fig.update_yaxes(
        gridcolor=CHART_COLORS["grid"],
        zerolinecolor=CHART_COLORS["grid"],
        tickfont=dict(size=10, color=CHART_COLORS["text_secondary"]),
        title_font=dict(size=11, color=CHART_COLORS["text_secondary"]),
    )
    return fig
