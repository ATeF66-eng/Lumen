"""Overview page.

Operational summary computed from the repository. The only implementation in
this milestone is the deterministic Mock Data repository, so every figure is
labeled Mock Data. When the repository holds no records, the page falls back to
the unavailable placeholders and empty states used by the other page shells.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
import streamlit as st

from kai_dashboard.components.kpi import KpiCard, kpi_row
from kai_dashboard.components.mockdata import (
    MOCK_DATA_LABEL,
    MOCK_DATA_STATUS_LABEL,
    build_candidate_frame,
    mock_data_notice,
)
from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.components.panels import panel
from kai_dashboard.components.tables import data_table
from kai_dashboard.config.pages import PAGES
from kai_dashboard.data.mock_dataset import Camera, EventCandidate, Zone
from kai_dashboard.services.repository import DashboardRepository
from kai_dashboard.services.session import get_repository

__all__ = [
    "PAGE",
    "build_candidate_frame",
    "build_kpi_cards",
    "render",
    "render_with_repository",
]

SLUG = "overview"
PAGE = next(page for page in PAGES if page.slug == SLUG)

_NO_SOURCE = "No upstream service is connected in this milestone."

#: Number of candidates shown in the recent-candidates table.
RECENT_CANDIDATE_LIMIT = 5

_RECENT_TABLE_KEY = "overview-recent-candidates"


def build_kpi_cards(
    cameras: Sequence[Camera],
    zones: Sequence[Zone],
    candidates: Sequence[EventCandidate],
) -> tuple[KpiCard, ...]:
    """Build the Overview KPI row from repository records.

    Counts are computed from supplied records only. Nothing is estimated, and
    every caption says the source is the mock dataset.
    """

    online_cameras = sum(
        1 for camera in cameras if camera.connection_state == "online"
    )
    pending = sum(1 for candidate in candidates if candidate.status == "pending")
    reviewed = sum(1 for candidate in candidates if candidate.status != "pending")

    return (
        KpiCard(
            label="Connected cameras",
            value=online_cameras,
            context=(
                f"Mock dataset: {online_cameras} of {len(cameras)} cameras report "
                "online."
            ),
        ),
        KpiCard(
            label="Active zones",
            value=len(zones),
            context=f"Mock dataset: {len(zones)} zones configured.",
        ),
        KpiCard(
            label="Event candidates awaiting review",
            value=pending,
            context=(
                f"Mock dataset: {pending} of {len(candidates)} candidates have no "
                "reviewer decision yet."
            ),
        ),
        KpiCard(
            label="Reviewed events",
            value=reviewed,
            context=(
                f"Mock dataset: {reviewed} candidates carry a named reviewer "
                "decision."
            ),
        ),
    )


def _recent_candidates(candidates: Sequence[EventCandidate]) -> tuple[EventCandidate, ...]:
    """Return the newest candidates first, limited to the table size."""

    newest_first = sorted(
        candidates, key=lambda candidate: candidate.timestamp, reverse=True
    )
    return tuple(newest_first[:RECENT_CANDIDATE_LIMIT])


def _render_without_data() -> None:
    """Render the original unavailable placeholders when the store is empty."""

    kpi_row(
        (
            KpiCard(
                label="Connected cameras",
                value=None,
                unavailable_reason=f"Camera inventory service not connected. {_NO_SOURCE}",
            ),
            KpiCard(
                label="Active zones",
                value=None,
                unavailable_reason=f"Zone profile configuration not connected. {_NO_SOURCE}",
            ),
            KpiCard(
                label="Event candidates awaiting review",
                value=None,
                unavailable_reason=f"Event engine not connected. {_NO_SOURCE}",
            ),
            KpiCard(
                label="Reviewed events",
                value=None,
                unavailable_reason=f"Human review workflow not connected. {_NO_SOURCE}",
            ),
        )
    )

    render_standard_section(
        "Operational summary",
        "Aggregated site status once camera, zone, and event sources report.",
        empty_title="No operational summary available",
        empty_message=(
            "This summary is populated by the camera inventory, zone configuration, "
            "and event engine services once they exist. Nothing is estimated or "
            "simulated here."
        ),
    )
    render_standard_section(
        "Recent activity",
        "A chronological view of recorded operational activity.",
        empty_title="No recent activity",
        empty_message=(
            "Activity entries appear once an event engine records candidates and a "
            "reviewer acts on them. No activity is fabricated for this preview."
        ),
    )


def render_with_repository(repository: DashboardRepository) -> None:
    """Render the Overview page from ``repository`` records."""

    cameras = repository.list_cameras()
    zones = repository.list_zones()
    candidates = repository.list_candidates()

    if not cameras and not zones and not candidates:
        render_page_header(PAGE)
        _render_without_data()
        return

    render_page_header(
        PAGE,
        status_label=MOCK_DATA_STATUS_LABEL,
        status_tone="warning",
    )
    mock_data_notice(
        f"Summary figures come from the deterministic {MOCK_DATA_LABEL} dataset in "
        "kai_dashboard/data. No live camera or upstream service is connected."
    )

    kpi_row(build_kpi_cards(cameras, zones, candidates))

    recent = _recent_candidates(candidates)
    frame: pd.DataFrame = build_candidate_frame(recent, cameras, zones)

    with panel(
        "Recent event candidates",
        description=(
            "The newest rule-generated candidates in the mock dataset. A candidate "
            "is a suggestion until a named reviewer records a decision."
        ),
    ) as body:
        with body:
            data_table(
                frame,
                key=_RECENT_TABLE_KEY,
                height=260,
                empty_title="No event candidates",
                empty_description=(
                    "Candidates appear once the repository holds records. No value is "
                    "estimated for this preview."
                ),
            )
            st.caption(
                "Newest first, limited to five rows. Open Events & Review to inspect "
                "a candidate and record a decision."
            )


def render() -> None:
    """Render the Overview page using the session repository."""

    render_with_repository(get_repository())
