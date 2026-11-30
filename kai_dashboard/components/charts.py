"""Reusable chart rendering with the KAI chart theme.

Charts render prepared Plotly figures. The component applies the Dark
Industrial chart tokens and shows an explicit empty state when no figure or no
data exists. It never generates synthetic series.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from kai_dashboard.components.emptystate import empty_state
from kai_dashboard.config.theme import COLOR_TOKENS, DESIGN_TOKENS

__all__ = ["CHART_COLORWAY", "apply_kai_layout", "plotly_chart"]

#: Approved categorical sequence for KAI charts.
CHART_COLORWAY: tuple[str, ...] = (
    COLOR_TOKENS.accent_cyan,
    COLOR_TOKENS.accent_blue,
    COLOR_TOKENS.success,
    COLOR_TOKENS.warning,
    COLOR_TOKENS.critical,
    COLOR_TOKENS.text_muted,
    COLOR_TOKENS.text_primary,
)

_FONT_FAMILY = DESIGN_TOKENS.typography.font_family


def apply_kai_layout(figure: go.Figure, *, height: int | None = None) -> go.Figure:
    """Return a copy of ``figure`` styled with the KAI chart theme.

    The returned figure is rendered with ``theme=None`` so these token-based
    values are not replaced by Streamlit's own layout defaults.
    """

    themed = go.Figure(figure)
    themed.update_layout(
        template=None,
        height=height,
        colorway=list(CHART_COLORWAY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": _FONT_FAMILY, "size": 12, "color": COLOR_TOKENS.text_primary},
        title={
            "font": {"size": 14, "color": COLOR_TOKENS.text_primary},
            "x": 0,
            "xanchor": "left",
        },
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": COLOR_TOKENS.text_muted, "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
        },
        hoverlabel={
            "bgcolor": COLOR_TOKENS.surface_elevated,
            "bordercolor": COLOR_TOKENS.border,
            "font": {"color": COLOR_TOKENS.text_primary, "size": 12},
        },
    )
    themed.update_xaxes(
        gridcolor=COLOR_TOKENS.border,
        zerolinecolor=COLOR_TOKENS.border,
        linecolor=COLOR_TOKENS.border,
        tickfont={"color": COLOR_TOKENS.text_muted, "size": 11},
        title_font={"color": COLOR_TOKENS.text_muted, "size": 12},
    )
    themed.update_yaxes(
        gridcolor=COLOR_TOKENS.border,
        zerolinecolor=COLOR_TOKENS.border,
        linecolor=COLOR_TOKENS.border,
        tickfont={"color": COLOR_TOKENS.text_muted, "size": 11},
        title_font={"color": COLOR_TOKENS.text_muted, "size": 12},
    )
    return themed


def plotly_chart(
    figure: go.Figure | None,
    *,
    height: int | None = None,
    key: str | None = None,
    config: dict[str, Any] | None = None,
    empty_title: str = "No chart data available",
    empty_description: str = (
        "Charts appear when an upstream data source provides series for the "
        "selected time range."
    ),
    empty_tone: str = "neutral",
) -> bool:
    """Render a Plotly figure with the KAI theme, or an empty state.

    Args:
        figure: Prepared Plotly figure, or ``None`` when no data exists.
        height: Optional chart height in pixels.
        key: Optional stable widget key.
        config: Optional Plotly configuration dictionary.
        empty_title: Heading used when there is no figure or no data.
        empty_description: Explanation of why the chart is empty.
        empty_tone: Semantic tone for the empty state.

    Returns:
        ``True`` when a chart was rendered, ``False`` when an empty state was
        rendered instead.
    """

    if figure is None or not getattr(figure, "data", None):
        empty_state(empty_title, empty_description, tone=empty_tone)
        return False

    st.plotly_chart(
        apply_kai_layout(figure, height=height),
        width="stretch",
        theme=None,
        key=key,
        config=config,
        alt="Chart",
    )
    return True
