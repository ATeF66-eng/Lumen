"""Overview and Events & Review workflow tests.

These tests exercise the two Mock Data pages through the production page
composition (``app.render_page``), so the shell, the repository, and the review
workflow are verified as the operator actually sees them.
"""

from __future__ import annotations

import textwrap

import pytest
from streamlit.testing.v1 import AppTest

from kai_dashboard.components.mockdata import (
    MOCK_DATA_LABEL,
    MOCK_DATA_STATUS_LABEL,
    STATUS_LEGEND,
    candidate_status_label,
)
from kai_dashboard.data.mock_dataset import build_mock_dataset
from kai_dashboard.pages.events_review import SELECT_PROMPT_CAPTION
from kai_dashboard.services.repository import (
    RATIONALE_REQUIRED_MESSAGE,
    REVIEWER_REQUIRED_MESSAGE,
)

#: The selectable queue key owned by the Events & Review page.
QUEUE_KEY = "events-review-queue"

_PAGE_HARNESS = """
import streamlit as st

from app import render_page
from kai_dashboard.config.pages import PAGES
from kai_dashboard.config.settings import get_settings
from kai_dashboard.data.mock_dataset import MockDataset
from kai_dashboard.services.mock_repository import InMemoryMockRepository
from kai_dashboard.services.session import SESSION_KEY

if {empty_repository!r}:
    st.session_state[SESSION_KEY] = InMemoryMockRepository(MockDataset((), (), ()))

page = next(candidate for candidate in PAGES if candidate.slug == {slug!r})
render_page(page, get_settings())
"""


def _run_page(slug: str, *, empty_repository: bool = False) -> AppTest:
    source = textwrap.dedent(_PAGE_HARNESS).strip().format(
        slug=slug, empty_repository=empty_repository
    ) + "\n"
    compile(source, "<review-harness>", "exec")
    return AppTest.from_string(source).run(timeout=90)


def _select_candidate(at: AppTest, event_id: str) -> AppTest:
    """Select ``event_id`` in the candidate queue and rerun the page."""

    queue = list(reversed(build_mock_dataset().candidates))
    row = next(index for index, c in enumerate(queue) if c.event_id == event_id)
    at.session_state[QUEUE_KEY] = {"selection": {"rows": [row], "columns": []}}
    at.run()
    return at


def _queue_status(at: AppTest, event_id: str) -> str:
    """Return the status text the queue shows for ``event_id``."""

    frame = at.dataframe[0].value
    match = frame.loc[frame["Event"] == event_id, "Status"]
    assert len(match) == 1, f"{event_id} must appear exactly once in the queue"
    return str(match.iloc[0])


def _decision_rows(at: AppTest) -> list[dict]:
    return at.dataframe[1].value.to_dict("records")


def _assert_single_mock_data_badge(at: AppTest) -> None:
    """The page carries exactly one Mock Data badge: the header status label."""

    badges = [
        element.value for element in at.markdown if MOCK_DATA_LABEL in element.value
    ]
    assert len(badges) == 1, badges
    assert MOCK_DATA_STATUS_LABEL in badges[0]


def _assert_no_mock_data_badge(at: AppTest) -> None:
    assert not any(MOCK_DATA_LABEL in element.value for element in at.markdown)


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def test_overview_labels_mock_data_and_shows_repository_counts() -> None:
    at = _run_page("overview")
    dataset = build_mock_dataset()

    assert not at.exception, [str(exception.value) for exception in at.exception]
    _assert_single_mock_data_badge(at)

    values = {metric.label: metric.value for metric in list(at.metric)[:4]}
    assert values["Connected cameras"] == str(
        sum(1 for camera in dataset.cameras if camera.connection_state == "online")
    )
    assert values["Active zones"] == str(len(dataset.zones))
    assert values["Event candidates awaiting review"] == str(
        sum(1 for candidate in dataset.candidates if candidate.status == "pending")
    )
    assert values["Reviewed events"] == str(
        sum(1 for candidate in dataset.candidates if candidate.status != "pending")
    )

    frame = at.dataframe[0].value
    assert not frame.empty
    assert set(frame["Event"]) <= {c.event_id for c in dataset.candidates}


def test_overview_falls_back_to_unavailable_placeholders() -> None:
    at = _run_page("overview", empty_repository=True)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    _assert_no_mock_data_badge(at)
    assert {metric.value for metric in at.metric} <= {"—"}
    assert len(at.dataframe) == 0
    html = " ".join(element.value for element in at.html)
    assert "No operational summary available" in html


# --------------------------------------------------------------------------- #
# Events & Review: labeling and queue
# --------------------------------------------------------------------------- #
def test_events_review_labels_mock_data() -> None:
    at = _run_page("events-review")

    assert not at.exception, [str(exception.value) for exception in at.exception]
    _assert_single_mock_data_badge(at)
    captions = " ".join(caption.value for caption in at.caption)
    assert "not a camera observation" in captions


def test_select_prompt_shows_only_when_repository_has_candidates() -> None:
    at = _run_page("events-review")
    captions = " ".join(caption.value for caption in at.caption)
    assert SELECT_PROMPT_CAPTION in captions

    empty = _run_page("events-review", empty_repository=True)
    empty_captions = " ".join(caption.value for caption in empty.caption)
    assert SELECT_PROMPT_CAPTION not in empty_captions


def test_events_review_keeps_both_required_notices() -> None:
    at = _run_page("events-review")
    notices = " ".join(info.value for info in at.info)

    assert "none is a confirmed violation" in notices
    assert "records a reviewer's decision; it does not make one" in notices


def test_queue_status_is_always_written_as_text() -> None:
    at = _run_page("events-review")
    dataset = build_mock_dataset()

    frame = at.dataframe[0].value
    assert len(frame) == len(dataset.candidates)
    allowed = {candidate_status_label(status) for status in ("pending", "confirmed", "dismissed")}
    assert set(frame["Status"]) <= allowed
    assert all(value.strip() for value in frame["Status"])

    captions = " ".join(caption.value for caption in at.caption)
    assert STATUS_LEGEND in captions


def test_candidate_queue_exposes_source_and_decision_columns() -> None:
    """The rendered queue frame — what the CSV export serializes — carries the
    data-source label and the decision columns."""

    at = _run_page("events-review")
    frame = at.dataframe[0].value

    assert set(frame["Data source"]) == {MOCK_DATA_LABEL}
    for column in ("Reviewer", "Decision time", "Rationale"):
        assert column in frame.columns
    pending = frame[frame["Status"] == "Pending review"]
    for column in ("Reviewer", "Decision time", "Rationale"):
        assert set(pending[column]) == {""}


def test_events_review_falls_back_to_empty_states() -> None:
    at = _run_page("events-review", empty_repository=True)

    _assert_no_mock_data_badge(at)
    assert len(at.dataframe) == 0
    html = " ".join(element.value for element in at.html)
    assert "No event candidates" in html
    assert "No decisions recorded" in html


# --------------------------------------------------------------------------- #
# Events & Review: selection and detail
# --------------------------------------------------------------------------- #
def test_selecting_a_pending_candidate_shows_its_detail() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1009")
    candidate = next(
        c for c in build_mock_dataset().candidates if c.event_id == "EV-1009"
    )
    detail = "\n".join(element.value for element in at.markdown)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    assert f"**Rule:** {candidate.rule_name}" in detail
    assert candidate.camera_ref in detail
    assert candidate.zone_ref in detail
    assert candidate.timestamp.replace("T", " ") in detail
    assert f"**Confidence:** {candidate.confidence:.2f}" in detail
    assert candidate.track_ref in detail
    assert "never an employee identity" in detail
    assert candidate.evidence_ref in detail
    assert [button.label for button in at.button] == ["Record decision"]


def test_selecting_a_reviewed_candidate_shows_the_recorded_decision() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1007")
    detail = "\n".join(element.value for element in at.markdown)
    captions = " ".join(caption.value for caption in at.caption)

    assert "**Rationale:**" in detail
    assert "scheduled maintenance escort" in detail
    assert "Reviewer A" in captions
    # A reviewed candidate cannot be reviewed a second time from the form.
    assert not at.button


# --------------------------------------------------------------------------- #
# Events & Review: decision validation
# --------------------------------------------------------------------------- #
def test_empty_reviewer_is_rejected() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1009")
    at.text_area[0].input("Checked the clip twice.")
    at.button[0].click().run()

    errors = [error.value for error in at.error]
    assert REVIEWER_REQUIRED_MESSAGE in errors
    assert _queue_status(at, "EV-1009") == "Pending review"
    assert len(_decision_rows(at)) == 2


def test_empty_rationale_is_rejected() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1009")
    at.text_input[0].input("A. Reviewer")
    at.button[0].click().run()

    errors = [error.value for error in at.error]
    assert RATIONALE_REQUIRED_MESSAGE in errors
    assert _queue_status(at, "EV-1009") == "Pending review"
    assert len(_decision_rows(at)) == 2


def test_valid_decision_is_recorded_with_reviewer_and_time() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1009")
    at.text_input[0].input("A. Reviewer")
    at.text_area[0].input("Checked the clip and confirmed the zone entry.")
    at.button[0].click().run()

    assert not at.exception, [str(exception.value) for exception in at.exception]
    successes = " ".join(message.value for message in at.success)
    assert "EV-1009" in successes
    assert "recorded by A. Reviewer at" in successes

    assert _queue_status(at, "EV-1009") == "Confirmed by reviewer"

    decisions = _decision_rows(at)
    assert len(decisions) == 3
    recorded = next(row for row in decisions if row["Event"] == "EV-1009")
    assert recorded["Reviewer"] == "A. Reviewer"
    assert recorded["Rationale"] == "Checked the clip and confirmed the zone entry."
    assert recorded["Decision time"].endswith("Z")

    detail = "\n".join(element.value for element in at.markdown)
    assert "Confirmed by reviewer" in detail


def test_dismissal_is_recorded_as_dismissed() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1008")
    at.radio[0].set_value("Dismiss candidate")
    at.text_input[0].input("M. Reviewer")
    at.text_area[0].input("Reflection on the door surface triggered the rule.")
    at.button[0].click().run()

    assert _queue_status(at, "EV-1008") == "Dismissed by reviewer"
    recorded = next(row for row in _decision_rows(at) if row["Event"] == "EV-1008")
    assert recorded["Decision"] == "Dismissed by reviewer"


def test_decisions_are_kept_in_the_session_only() -> None:
    at = _select_candidate(_run_page("events-review"), "EV-1009")
    at.text_input[0].input("A. Reviewer")
    at.text_area[0].input("Checked the clip and confirmed the zone entry.")
    at.button[0].click().run()
    assert _queue_status(at, "EV-1009") == "Confirmed by reviewer"

    # A new session starts from the deterministic dataset again.
    fresh = _run_page("events-review")
    assert _queue_status(fresh, "EV-1009") == "Pending review"
    assert len(_decision_rows(fresh)) == 2


@pytest.mark.parametrize("slug", ["overview", "events-review"])
def test_mock_pages_keep_the_foundation_notice(slug: str) -> None:
    at = _run_page(slug)

    # The foundation notice is one compact caption line, not an st.info callout.
    assert any("No live camera feeds" in caption.value for caption in at.caption)
