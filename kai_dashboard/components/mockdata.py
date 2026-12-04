"""Labeled Mock Data presentation for camera, zone, and candidate records.

Presentation only: this module receives prepared records and never queries a
repository, a camera, or a network. Every page that renders these records must
call :func:`mock_data_notice` first, so simulated values can never be mistaken
for a live observation.
"""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any, Sequence

import pandas as pd
import streamlit as st

from kai_dashboard.components.panels import panel
from kai_dashboard.components.status import status_indicator
from kai_dashboard.config.theme import STATUS_TONES

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kai_dashboard.data.mock_dataset import Camera, EventCandidate, Zone

__all__ = [
    "CANDIDATE_TABLE_COLUMNS",
    "DECISION_TABLE_COLUMNS",
    "MOCK_DATA_LABEL",
    "MOCK_DATA_NOTE",
    "MOCK_DATA_STATUS_LABEL",
    "STATUS_LEGEND",
    "build_candidate_frame",
    "build_decision_frame",
    "candidate_column_config",
    "candidate_status_label",
    "candidate_status_tone",
    "mock_data_notice",
    "render_candidate_detail",
]

#: The exact label every simulated region must carry.
MOCK_DATA_LABEL: str = "Mock Data"

#: What the label means, in one sentence.
MOCK_DATA_NOTE: str = (
    "Simulated records for interface development — not a camera observation, "
    "a factory measurement, or a connected service."
)

#: Page-header status text for a page that renders Mock Data only.
MOCK_DATA_STATUS_LABEL: str = (
    "Mock Data - simulated records, no live source connected"
)

#: Columns of the candidate table, in display order. The frame is what the
#: ``st.dataframe`` toolbar exports as CSV, so it carries the source label and
#: the recorded decision fields alongside the observation fields.
CANDIDATE_TABLE_COLUMNS: tuple[str, ...] = (
    "Event",
    "Rule",
    "Camera",
    "Zone",
    "Timestamp",
    "Confidence",
    "Track reference",
    "Status",
    "Data source",
    "Reviewer",
    "Decision time",
    "Rationale",
)

#: Columns of the recorded-decision table, in display order.
DECISION_TABLE_COLUMNS: tuple[str, ...] = (
    "Event",
    "Rule",
    "Decision",
    "Reviewer",
    "Decision time",
    "Rationale",
)

#: Explains the status tone mapping in text, so color is never the only cue.
STATUS_LEGEND: str = (
    "Status is always written out as text, with a supporting tone: "
    "Pending review (warning), Confirmed by reviewer (success), "
    "Dismissed by reviewer (neutral)."
)

_STATUS_PRESENTATION: dict[str, tuple[str, str]] = {
    "pending": ("Pending review", "warning"),
    "confirmed": ("Confirmed by reviewer", "success"),
    "dismissed": ("Dismissed by reviewer", "neutral"),
}


def _status_entry(status: str) -> tuple[str, str]:
    """Return the (label, tone) pair for ``status``.

    Raises:
        ValueError: if the status is not part of the review workflow.
    """

    try:
        return _STATUS_PRESENTATION[status]
    except KeyError:
        raise ValueError(
            f"Unknown candidate status {status!r}. "
            f"Expected one of: {', '.join(sorted(_STATUS_PRESENTATION))}."
        ) from None


def candidate_status_label(status: str) -> str:
    """Return the readable status text for ``status``."""

    return _status_entry(status)[0]


def candidate_status_tone(status: str) -> str:
    """Return the approved KAI tone for ``status``."""

    tone = _status_entry(status)[1]
    if tone not in STATUS_TONES:  # pragma: no cover - guarded by the mapping
        raise ValueError(f"Status tone {tone!r} is not an approved KAI tone.")
    return tone


def mock_data_notice() -> None:
    """Render the one short sentence explaining the Mock Data label.

    The page header already carries the single Mock Data badge
    (:data:`MOCK_DATA_STATUS_LABEL`). This notice adds only the explanatory
    sentence, so the label is never duplicated in a second panel or badge.
    """

    st.caption(MOCK_DATA_NOTE)


def _format_timestamp(value: str) -> str:
    """Render an ISO-8601 UTC timestamp for display."""

    return value.replace("T", " ")


def _format_confidence(value: float) -> str:
    """Render a rule confidence with two decimals."""

    return f"{value:.2f}"


def _name_for(ref: str, lookup: dict[str, str]) -> str:
    """Resolve a camera or zone reference, falling back to the raw reference."""

    return lookup.get(ref, ref)


def build_candidate_frame(
    candidates: Sequence[EventCandidate],
    cameras: Sequence[Camera],
    zones: Sequence[Zone],
) -> pd.DataFrame:
    """Build the display table for ``candidates``, preserving input order."""

    camera_names = {camera.camera_id: camera.name for camera in cameras}
    zone_names = {zone.zone_id: zone.name for zone in zones}

    rows = [
        {
            "Event": candidate.event_id,
            "Rule": candidate.rule_name,
            "Camera": _name_for(candidate.camera_ref, camera_names),
            "Zone": _name_for(candidate.zone_ref, zone_names),
            "Timestamp": _format_timestamp(candidate.timestamp),
            "Confidence": round(candidate.confidence, 2),
            "Track reference": candidate.track_ref,
            "Status": candidate_status_label(candidate.status),
            "Data source": MOCK_DATA_LABEL,
            "Reviewer": candidate.reviewer or "",
            "Decision time": _format_timestamp(candidate.decision_time or ""),
            "Rationale": candidate.rationale or "",
        }
        for candidate in candidates
    ]
    return pd.DataFrame(rows, columns=list(CANDIDATE_TABLE_COLUMNS))


def candidate_column_config() -> dict[str, Any]:
    """Return explicit column widths for the candidate table.

    Every column in :data:`CANDIDATE_TABLE_COLUMNS` remains visible; explicit
    widths keep status labels such as ``"Confirmed by reviewer"`` and
    ``"Dismissed by reviewer"`` from being clipped mid-word.
    """

    return {
        "Event": st.column_config.TextColumn("Event", width=96),
        "Rule": st.column_config.TextColumn("Rule", width=230),
        "Camera": st.column_config.TextColumn("Camera", width=185),
        "Zone": st.column_config.TextColumn("Zone", width=140),
        "Timestamp": st.column_config.TextColumn("Timestamp", width=175),
        "Confidence": st.column_config.NumberColumn("Confidence", width=105),
        "Track reference": st.column_config.TextColumn("Track reference", width=130),
        "Status": st.column_config.TextColumn("Status", width=205),
        "Data source": st.column_config.TextColumn("Data source", width=115),
        "Reviewer": st.column_config.TextColumn("Reviewer", width=120),
        "Decision time": st.column_config.TextColumn("Decision time", width=175),
        "Rationale": st.column_config.TextColumn("Rationale", width=360),
    }


def build_decision_frame(candidates: Sequence[EventCandidate]) -> pd.DataFrame:
    """Build the recorded-decision table for already reviewed candidates."""

    rows = [
        {
            "Event": candidate.event_id,
            "Rule": candidate.rule_name,
            "Decision": candidate_status_label(candidate.status),
            "Reviewer": candidate.reviewer or "",
            "Decision time": _format_timestamp(candidate.decision_time or ""),
            "Rationale": candidate.rationale or "",
        }
        for candidate in candidates
        if candidate.status != "pending"
    ]
    return pd.DataFrame(rows, columns=list(DECISION_TABLE_COLUMNS))


def render_candidate_detail(
    candidate: EventCandidate,
    *,
    cameras: Sequence[Camera],
    zones: Sequence[Zone],
) -> None:
    """Render the detail panel for one candidate.

    Every value is HTML-escaped before it reaches markdown, so record text can
    never inject markup into the page.
    """

    camera_names = {camera.camera_id: camera.name for camera in cameras}
    zone_names = {zone.zone_id: zone.name for zone in zones}

    with panel(
        "Triggering rule detail",
        description=(
            "The rule, camera reference, timestamp, and confidence behind the "
            "selected candidate."
        ),
    ):
        status_indicator(
            candidate_status_label(candidate.status),
            tone=candidate_status_tone(candidate.status),
        )
        rows: tuple[tuple[str, str], ...] = (
            ("Rule", candidate.rule_name),
            (
                "Camera",
                f"{candidate.camera_ref} - "
                f"{_name_for(candidate.camera_ref, camera_names)}",
            ),
            (
                "Zone",
                f"{candidate.zone_ref} - {_name_for(candidate.zone_ref, zone_names)}",
            ),
            ("Timestamp", _format_timestamp(candidate.timestamp)),
            ("Confidence", _format_confidence(candidate.confidence)),
            (
                "Track reference",
                f"{candidate.track_ref} (temporary and camera-scoped; "
                "never an employee identity)",
            ),
            ("Evidence", candidate.evidence_ref),
        )
        st.markdown(
            "\n".join(
                f"- **{escape(label)}:** {escape(value)}" for label, value in rows
            )
        )

        if candidate.status != "pending":
            st.caption(
                f"Recorded by {escape(candidate.reviewer or '')} at "
                f"{escape(_format_timestamp(candidate.decision_time or ''))}."
            )
            st.markdown(f"**Rationale:** {escape(candidate.rationale or '')}")
