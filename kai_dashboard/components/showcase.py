"""Component showcase.

A design review surface for the reusable component library. Everything here is
illustrative UI: no camera data, no detections, no tracks, no event records, no
analytics, and no service statistics. Values are explicit unavailable
placeholders so the preview can never be mistaken for an operational view.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from kai_dashboard.components.charts import plotly_chart
from kai_dashboard.components.emptystate import empty_state
from kai_dashboard.components.kpi import KpiCard, kpi_row
from kai_dashboard.components.panels import panel
from kai_dashboard.components.status import status_row
from kai_dashboard.components.tables import data_table

__all__ = [
    "SHOWCASE_KPI_CARDS",
    "SHOWCASE_LABEL",
    "empty_event_table_frame",
    "render_component_showcase",
]

SHOWCASE_LABEL: str = "Reusable Component Preview — Illustrative UI Only"

#: KPI definitions used by the showcase. Every value is ``None`` on purpose:
#: M1.3 has no data source, so no measurement is shown.
SHOWCASE_KPI_CARDS: tuple[KpiCard, ...] = (
    KpiCard(
        label="Connected cameras",
        value=None,
        unavailable_reason="No camera data source is connected in M1.3.",
    ),
    KpiCard(
        label="Temporary tracks",
        value=None,
        unavailable_reason="Detection and tracking are not implemented yet.",
    ),
    KpiCard(
        label="Pending event candidates",
        value=None,
        unavailable_reason="The event engine is not implemented yet.",
    ),
    KpiCard(
        label="Reviewed events",
        value=None,
        unavailable_reason="No event records exist yet.",
    ),
)

#: Event table schema. Columns only; the frame intentionally has zero rows.
EVENT_TABLE_COLUMNS: tuple[str, ...] = (
    "Event ID",
    "Camera",
    "Zone",
    "Rule",
    "Review status",
)


def empty_event_table_frame() -> pd.DataFrame:
    """Return an empty event table with the agreed review columns."""

    return pd.DataFrame(columns=list(EVENT_TABLE_COLUMNS))


def _section(title: str, note: str) -> None:
    st.markdown(f"#### {title}")
    st.caption(note)


def _render_kpi_section() -> None:
    _section(
        "KPI cards",
        "Cards receive display-ready values from an upstream service. No service is "
        "connected in M1.3, so every card shows the unavailable placeholder.",
    )
    kpi_row(SHOWCASE_KPI_CARDS)


def _render_status_section() -> None:
    _section(
        "Status indicators",
        "Every indicator pairs a semantic tone with a written label, so status never "
        "depends on color alone.",
    )
    status_row(
        (
            ("Component library available", "success"),
            ("Design tokens loaded", "success"),
            ("Foundation preview", "foundation"),
            ("Camera ingestion not connected", "warning"),
            ("Event engine not connected", "warning"),
            ("Backend services not connected", "neutral"),
        )
    )
    st.caption(
        "M1.3 delivers navigation and operational page shells. No live services "
        "are connected."
    )


def _render_panel_section() -> None:
    _section(
        "Panels",
        "Panels are bordered, labeled regions. Page modules compose their body content.",
    )
    left, right = st.columns(2, gap="medium")
    with left:
        with panel(
            "Operator review queue",
            eyebrow="Panel component",
            description="Grouping for event candidates that need a human decision.",
        ) as body:
            body.caption(
                "Review panels will show candidate evidence, the triggering rule, and "
                "the reviewer's decision once the event engine exists."
            )
    with right:
        with panel(
            "Camera coverage",
            eyebrow="Panel component",
            description="Grouping for camera inventory and connection state.",
        ) as body:
            body.caption(
                "Coverage panels will list authorized cameras and their connection "
                "state once camera ingestion exists."
            )


def _render_table_section() -> None:
    _section(
        "Data tables",
        "Tables render prepared records. An empty table shows an explicit empty state "
        "instead of a blank grid.",
    )
    with panel(
        "Event candidates",
        description="Candidate events awaiting review. No records exist in M1.3.",
    ):
        data_table(
            empty_event_table_frame(),
            empty_title="No event candidates",
            empty_description=(
                "Candidate events appear here after detection, zone rules, and the "
                "event engine are implemented and a human reviewer opens the queue."
            ),
            empty_tone="neutral",
        )


def _render_chart_section() -> None:
    _section(
        "Charts",
        "Charts apply KAI chart tokens and show an explicit empty state when no series "
        "is available.",
    )
    with panel(
        "Activity timeline",
        description="Illustrative placement only. No analytics series exists yet.",
    ):
        plotly_chart(
            None,
            empty_title="No activity series",
            empty_description=(
                "A timeline appears once an activity data source is connected and "
                "records events over a defined time range. No series is generated "
                "for this preview."
            ),
            empty_tone="neutral",
        )


def _render_empty_state_section() -> None:
    _section(
        "Empty states",
        "Empty states name the missing data source and what would populate the area.",
    )
    columns = st.columns(3, gap="medium")
    with columns[0]:
        empty_state(
            "Camera metadata unavailable",
            "Camera inventory appears here once the camera inventory service is "
            "connected and authorized cameras are registered.",
            tone="neutral",
        )
    with columns[1]:
        empty_state(
            "Tracking not connected",
            "Temporary track references appear here once the detection and tracking "
            "service is connected.",
            tone="warning",
        )
    with columns[2]:
        empty_state(
            "Evidence storage not configured",
            "Evidence references appear here once object storage is available.",
            tone="info",
        )


def render_component_showcase() -> None:
    """Render the complete reusable component preview."""

    st.divider()
    st.subheader(SHOWCASE_LABEL)
    st.caption(
        "This section demonstrates component behavior and layout only. It contains no "
        "camera feeds, no detections, no track counts, and no event records. Every "
        "operational value is an explicit unavailable placeholder."
    )

    _render_kpi_section()
    _render_status_section()
    _render_panel_section()
    _render_table_section()
    _render_chart_section()
    _render_empty_state_section()
