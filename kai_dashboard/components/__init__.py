"""Reusable KAI dashboard components.

Presentation only: every component receives prepared values and data through
function arguments. No component queries a database, calls an API, reads a
camera, computes business metrics, or applies event rules.

Public API::

    kpi_card, kpi_row
    status_indicator, status_row, badge_color_for_tone
    panel
    data_table, selectable_table
    plotly_chart, apply_kai_layout
    empty_state
    mock_data_notice, candidate_status_label, candidate_status_tone
    build_candidate_frame, build_decision_frame, render_candidate_detail
    render_component_showcase
"""

from __future__ import annotations

from kai_dashboard.components.charts import CHART_COLORWAY, apply_kai_layout, plotly_chart
from kai_dashboard.components.emptystate import empty_state
from kai_dashboard.components.kpi import UNAVAILABLE_VALUE, KpiCard, kpi_card, kpi_row
from kai_dashboard.components.mockdata import (
    CANDIDATE_TABLE_COLUMNS,
    MOCK_DATA_LABEL,
    MOCK_DATA_NOTE,
    MOCK_DATA_STATUS_LABEL,
    STATUS_LEGEND,
    build_candidate_frame,
    build_decision_frame,
    candidate_status_label,
    candidate_status_tone,
    mock_data_notice,
    render_candidate_detail,
)
from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.components.panels import panel
from kai_dashboard.components.showcase import (
    SHOWCASE_KPI_CARDS,
    SHOWCASE_LABEL,
    empty_event_table_frame,
    render_component_showcase,
)
from kai_dashboard.components.status import (
    badge_color_for_tone,
    status_indicator,
    status_row,
)
from kai_dashboard.components.tables import data_table, selectable_table

__all__ = [
    "CANDIDATE_TABLE_COLUMNS",
    "CHART_COLORWAY",
    "KpiCard",
    "MOCK_DATA_LABEL",
    "MOCK_DATA_NOTE",
    "MOCK_DATA_STATUS_LABEL",
    "SHOWCASE_KPI_CARDS",
    "SHOWCASE_LABEL",
    "STATUS_LEGEND",
    "UNAVAILABLE_VALUE",
    "apply_kai_layout",
    "badge_color_for_tone",
    "build_candidate_frame",
    "build_decision_frame",
    "candidate_status_label",
    "candidate_status_tone",
    "data_table",
    "empty_event_table_frame",
    "empty_state",
    "kpi_card",
    "kpi_row",
    "mock_data_notice",
    "panel",
    "plotly_chart",
    "render_candidate_detail",
    "render_component_showcase",
    "render_page_header",
    "render_standard_section",
    "selectable_table",
    "status_indicator",
    "status_row",
]
