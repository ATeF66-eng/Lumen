"""Reusable Lumen dashboard components.

Presentation only: every component receives prepared values and data through
function arguments. No component queries a database, calls an API, reads a
camera, computes business metrics, or applies event rules.

Public API::

    kpi_card, kpi_row
    status_indicator, status_row, badge_color_for_tone
    panel
    data_table, selectable_table
    empty_state
    render_page_header, render_standard_section
"""

from __future__ import annotations

from lumen.dashboard.components.emptystate import empty_state
from lumen.dashboard.components.kpi import UNAVAILABLE_VALUE, KpiCard, kpi_card, kpi_row
from lumen.dashboard.components.page import (
    PAGE_UNAVAILABLE_LABEL,
    render_page_header,
    render_standard_section,
)
from lumen.dashboard.components.panels import panel
from lumen.dashboard.components.status import (
    badge_color_for_tone,
    status_indicator,
    status_row,
)
from lumen.dashboard.components.tables import data_table, selectable_table

__all__ = [
    "KpiCard",
    "PAGE_UNAVAILABLE_LABEL",
    "UNAVAILABLE_VALUE",
    "badge_color_for_tone",
    "data_table",
    "empty_state",
    "kpi_card",
    "kpi_row",
    "panel",
    "render_page_header",
    "render_standard_section",
    "selectable_table",
    "status_indicator",
    "status_row",
]
