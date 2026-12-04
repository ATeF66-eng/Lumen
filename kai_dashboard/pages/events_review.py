"""Events & Review page.

Rule-generated event candidates and the human review decision that follows. The
candidates are deterministic Mock Data, labeled as such, so the page can be
reviewed end to end before an event engine exists.

A candidate is never a confirmed violation before a named human decision exists,
and the page records a reviewer's decision rather than making one. Decisions are
kept in ``st.session_state`` for the current session only.
"""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from kai_dashboard.components.emptystate import empty_state
from kai_dashboard.components.mockdata import (
    MOCK_DATA_LABEL,
    MOCK_DATA_STATUS_LABEL,
    STATUS_LEGEND,
    build_candidate_frame,
    build_decision_frame,
    candidate_column_config,
    candidate_status_label,
    mock_data_notice,
    render_candidate_detail,
)
from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.components.panels import panel
from kai_dashboard.components.tables import data_table, selectable_table
from kai_dashboard.config.pages import PAGES
from kai_dashboard.data.mock_dataset import EventCandidate
from kai_dashboard.services.repository import (
    DashboardRepository,
    Decision,
    DecisionValidationError,
    validate_decision_input,
)
from kai_dashboard.services.session import get_repository

__all__ = [
    "HUMAN_CONFIRMATION_NOTE",
    "PAGE",
    "REVIEW_NOTICE",
    "REVIEW_RECORD_NOTE",
    "SELECT_PROMPT_CAPTION",
    "render",
    "render_with_repository",
]

SLUG = "events-review"
PAGE = next(page for page in PAGES if page.slug == SLUG)

#: Required wording: a candidate is a suggestion, not a confirmed violation.
HUMAN_CONFIRMATION_NOTE: str = (
    "Event candidates are rule-generated suggestions. A human reviewer must "
    "confirm or dismiss each one; none is a confirmed violation."
)

#: Required wording: the page records a reviewer's decision, it does not make one.
REVIEW_RECORD_NOTE: str = (
    "Every event candidate requires human confirmation. This page records a "
    "reviewer's decision; it does not make one."
)

#: One notice carrying both required statements, in their original wording.
REVIEW_NOTICE: str = f"{HUMAN_CONFIRMATION_NOTE} {REVIEW_RECORD_NOTE}"

#: Prompt shown directly above the candidate queue.
SELECT_PROMPT_CAPTION: str = "Select a pending candidate to open the review form."

_QUEUE_KEY = "events-review-queue"
_DECISIONS_KEY = "events-review-decisions"
_DECISION_WIDGET_KEY = "events-review-decision"
_REVIEWER_KEY = "events-review-reviewer"
_RATIONALE_KEY = "events-review-rationale"
_SUBMIT_KEY = "events-review-submit"
_FLASH_KEY = "events-review-flash"

_CONFIRM_OPTION = "Confirm candidate"
_DISMISS_OPTION = "Dismiss candidate"


def _reviewed(candidates: Sequence[EventCandidate]) -> tuple[EventCandidate, ...]:
    """Return the candidates that carry a recorded decision."""

    return tuple(
        candidate for candidate in candidates if candidate.status != "pending"
    )


def _render_queue(
    candidates: Sequence[EventCandidate],
    repository: DashboardRepository,
) -> str | None:
    """Render the selectable candidate queue and return the selected id."""

    queue = tuple(reversed(candidates))
    cameras = repository.list_cameras()
    zones = repository.list_zones()

    with panel(
        "Candidate queue",
        description=(
            "Candidates produced by configurable zone and workstation rules, "
            "newest first. Select a row to inspect its detail."
        ),
    ) as body:
        with body:
            st.caption(SELECT_PROMPT_CAPTION)
            selected_id = selectable_table(
                build_candidate_frame(queue, cameras, zones),
                row_ids=[candidate.event_id for candidate in queue],
                key=_QUEUE_KEY,
                columns=candidate_column_config(),
                height=280,
                empty_title="No event candidates",
                empty_description=(
                    "Candidates appear once the repository holds records. No "
                    "candidate is generated for this preview."
                ),
            )
            st.caption(STATUS_LEGEND)

    return selected_id


def _render_detail_panel(
    repository: DashboardRepository,
    selected_id: str | None,
) -> None:
    """Render the selected candidate detail, or a labeled empty state."""

    selected = repository.get_candidate(selected_id) if selected_id else None

    if selected is None:
        with panel(
            "Triggering rule detail",
            description=(
                "The rule, camera reference, timestamp, and confidence behind the "
                "selected candidate."
            ),
        ) as body:
            with body:
                empty_state(
                    "No candidate selected",
                    "Select a row in the candidate queue to inspect its triggering "
                    "rule, camera and zone references, timestamp, confidence, track "
                    "reference, and evidence placeholder. No detail is shown until a "
                    "record is selected.",
                )
        return

    render_candidate_detail(
        selected,
        cameras=repository.list_cameras(),
        zones=repository.list_zones(),
    )


def _render_decision_form(
    repository: DashboardRepository,
    selected: EventCandidate | None,
) -> None:
    """Render the review form and record a validated decision."""

    with panel(
        "Reviewer decision record",
        description=(
            "Confirm or dismiss the selected candidate. A decision requires a "
            "named reviewer and a rationale."
        ),
    ) as body:
        with body:
            if selected is None:
                empty_state(
                    "No candidate selected",
                    "Select a candidate row before recording a decision. A decision "
                    "is never recorded without a named reviewer and a rationale.",
                )
                return

            if selected.status != "pending":
                st.caption(
                    f"{selected.event_id} already carries a recorded decision. "
                    "Select a pending candidate to record a new one."
                )
                return

            choice = st.radio(
                "Reviewer decision",
                (_CONFIRM_OPTION, _DISMISS_OPTION),
                horizontal=True,
                key=_DECISION_WIDGET_KEY,
            )
            reviewer = st.text_input(
                "Reviewer name",
                key=_REVIEWER_KEY,
                placeholder="Required before a decision is recorded",
            )
            rationale = st.text_area(
                "Decision rationale",
                key=_RATIONALE_KEY,
                placeholder="Required before a decision is recorded",
            )

            if not st.button(
                "Record decision",
                type="primary",
                key=_SUBMIT_KEY,
            ):
                st.caption(
                    "Nothing is recorded until the button is pressed with both "
                    "fields filled in. The decision time is captured automatically."
                )
                return

            problems = validate_decision_input(reviewer, rationale)
            if problems:
                for problem in problems:
                    st.error(problem, icon=":material/error:")
                return

            decision: Decision = (
                "confirmed" if choice == _CONFIRM_OPTION else "dismissed"
            )
            try:
                updated = repository.record_decision(
                    selected.event_id,
                    decision=decision,
                    reviewer=reviewer,
                    rationale=rationale,
                )
            except DecisionValidationError as error:
                st.error(str(error), icon=":material/error:")
                return

            st.session_state[_FLASH_KEY] = (
                f"{updated.event_id}: {candidate_status_label(updated.status)} - "
                f"recorded by {updated.reviewer} at {updated.decision_time}."
            )
            st.rerun()


def _render_decision_log(
    candidates: Sequence[EventCandidate],
) -> None:
    """Render the decisions recorded in this session."""

    with panel(
        "Recorded decisions",
        description=(
            "Candidates that carry a named reviewer decision in this session."
        ),
    ) as body:
        with body:
            data_table(
                build_decision_frame(_reviewed(candidates)),
                key=_DECISIONS_KEY,
                height=220,
                empty_title="No decisions recorded",
                empty_description=(
                    "No reviewer decision is recorded in this session yet. A "
                    "decision appears here once a reviewer confirms or dismisses a "
                    "candidate; nothing is pre-filled from a service or a database."
                ),
            )


def render_with_repository(repository: DashboardRepository) -> None:
    """Render the Events & Review page from ``repository`` records."""

    candidates = repository.list_candidates()

    if not candidates:
        render_page_header(PAGE)
        st.info(REVIEW_NOTICE, icon=":material/fact_check:")
        render_standard_section(
            "Candidate queue",
            "Candidates produced by configurable zone and workstation rules.",
            empty_title="No event candidates",
            empty_message=(
                "Candidates appear once the event engine applies approved rules to "
                "detection and zone data. No candidate is generated for this preview."
            ),
        )
        render_standard_section(
            "Triggering rule detail",
            "The rule, camera reference, timestamp, and confidence behind a candidate.",
            empty_title="No candidate selected",
            empty_message=(
                "Selecting a candidate will show its triggering rule and supporting "
                "references. Evidence storage and the rule engine are not connected yet."
            ),
        )
        render_standard_section(
            "Reviewer decision record",
            "The reviewer, decision, timestamp, and rationale attached to a reviewed "
            "candidate.",
            empty_title="No decisions recorded",
            empty_message=(
                "Decision records appear once the review workflow and audit storage "
                "exist. Nothing is pre-filled, and no candidate is marked confirmed or "
                "dismissed without a named reviewer."
            ),
        )
        return

    render_page_header(
        PAGE,
        status_label=MOCK_DATA_STATUS_LABEL,
        status_tone="warning",
    )

    flash = st.session_state.pop(_FLASH_KEY, None)
    if flash:
        st.success(flash)

    mock_data_notice()

    st.info(REVIEW_NOTICE, icon=":material/fact_check:")

    selected_id = _render_queue(candidates, repository)
    selected = repository.get_candidate(selected_id) if selected_id else None

    _render_detail_panel(repository, selected_id)
    _render_decision_form(repository, selected)
    _render_decision_log(candidates)


def render() -> None:
    """Render the Events & Review page using the session repository."""

    render_with_repository(get_repository())
