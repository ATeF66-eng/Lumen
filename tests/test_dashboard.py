"""Dashboard helpers and a Streamlit AppTest smoke test for the review flow."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.data import (
    artifact_path,
    event_label,
    event_time_label,
    format_confidence,
    frame_latency_summary,
    review_counts,
    run_processing_fps,
    safe_artifact,
)
from lumen.demo import DemoResult, run_demo
from lumen.schemas import ReviewStatus
from lumen.storage import Repository, StoredRun
from tests.helpers import UTC_START, make_event, make_manifest, seed_run

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"
DEMO_CONFIG = ROOT / "configs" / "demo.yaml"


def test_formatting_keeps_missing_values_explicit() -> None:
    event = make_event(track_id=None, start_timestamp=None, confidence=None)

    assert format_confidence(None) == "n/a"
    assert format_confidence(0.876) == "0.88"
    assert event_time_label(event) == "video 0.0s"
    assert "no track" in event_label(event)


def test_safe_artifact_rejects_traversal_and_absolute_paths(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    clip = run_dir / "clips" / "event.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"video")

    assert safe_artifact(run_dir, "clips/event.mp4") == clip.resolve()
    assert safe_artifact(run_dir, None) is None
    assert safe_artifact(run_dir, "clips/missing.mp4") is None
    assert safe_artifact(run_dir, "../outside.mp4") is None
    assert safe_artifact(run_dir, str(clip.resolve())) is None

    stored = StoredRun(manifest=make_manifest(), output_dir=run_dir)
    assert artifact_path(stored, "clips/event.mp4") == clip.resolve()


def test_frame_latency_summary_skips_invalid_records(tmp_path: Path) -> None:
    frames = tmp_path / "frames.jsonl"
    lines = [
        '{"processing_ms": 1}',
        '{"processing_ms": 2}',
        '{"processing_ms": 3}',
        '{"processing_ms": 4}',
        '{"processing_ms": 5}',
        '{"processing_ms": 6}',
        '{"processing_ms": 7}',
        '{"processing_ms": 8}',
        '{"processing_ms": 9}',
        '{"processing_ms": 10}',
        "not json",
        '{"processing_ms": null}',
        '{"processing_ms": true}',
    ]
    frames.write_text("\n".join(lines), encoding="utf-8")

    summary = frame_latency_summary(frames)
    assert summary.frame_count == 10
    assert summary.p50_ms == pytest.approx(5.0)
    assert summary.p95_ms == pytest.approx(10.0)
    assert frame_latency_summary(None).frame_count == 0
    assert frame_latency_summary(tmp_path / "missing.jsonl").p95_ms is None


def test_run_processing_fps_uses_manifest_elapsed_time() -> None:
    stored = StoredRun(manifest=make_manifest(), output_dir=Path("."))

    assert run_processing_fps(stored) == pytest.approx(5.0)


def test_review_counts_are_scoped_to_a_run(repository: Repository, tmp_path: Path) -> None:
    seed_run(
        repository,
        tmp_path / "run-1",
        [
            make_event(event_id="pending"),
            make_event(
                event_id="confirmed",
                review_status=ReviewStatus.CONFIRMED,
                reviewed_at=UTC_START + timedelta(minutes=1),
            ),
        ],
    )

    counts = review_counts(repository, run_id="run-1")
    assert counts[ReviewStatus.PENDING] == 1
    assert counts[ReviewStatus.CONFIRMED] == 1
    assert counts[ReviewStatus.DISMISSED] == 0
    assert review_counts(repository, run_id="missing")[ReviewStatus.PENDING] == 0


def _element_with_key(elements: Any, key: str) -> Any:
    return next(element for element in elements if element.key == key)


def _review_note_element(at: AppTest, event_id: str) -> Any:
    return next(
        element
        for element in at.text_area
        if element.key.startswith(f"review_note_{event_id}_")
    )


def _open_demo_dashboard(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AppTest, str, DemoResult]:
    result = run_demo(
        config_path=DEMO_CONFIG,
        output_dir=tmp_path / "demo",
        repository=repository,
    )
    events, total = repository.list_events()
    assert total == 3
    assert all(event.review_status is ReviewStatus.PENDING for event in events)

    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    return at, events[0].event_id, result


def test_dashboard_smoke_and_human_review(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, event_id, result = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        assert not at.exception
        assert at.title[0].value == "Lumen review"
        selector = _element_with_key(at.selectbox, "event_selector")
        assert selector.value == event_id

        status_filter = _element_with_key(at.selectbox, "status_filter")
        status_filter.select("pending").run(timeout=60)
        assert not at.exception

        note = "Person remained inside the zone."
        _review_note_element(at, event_id).set_value(note).run(
            timeout=60
        )
        assert not at.exception
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_status is ReviewStatus.CONFIRMED
    assert reviewed.review_note == note
    audit = repository.list_audit(event_id)
    assert len(audit) == 1
    assert audit[0].actor == "local"
    assert audit[0].note == note
    assert audit[0].previous_value is not None
    assert audit[0].previous_value["review_status"] == "pending"
    assert audit[0].new_value is not None
    assert audit[0].new_value["review_status"] == "confirmed"
    assert audit[0].new_value["review_note"] == note
    assert result.run.event_count == 3


@pytest.mark.parametrize(
    ("status", "button_key", "note"),
    [
        (ReviewStatus.DISMISSED, "review_dismissed", "Reflection, not a person."),
        (ReviewStatus.UNCERTAIN, "review_uncertain", "Evidence is inconclusive."),
    ],
)
def test_review_rationale_is_required_and_recorded(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    status: ReviewStatus,
    button_key: str,
    note: str,
) -> None:
    try:
        at, event_id, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        assert not at.exception

        _review_note_element(at, event_id).set_value(note).run(
            timeout=60
        )
        assert not at.exception
        _element_with_key(at.button, button_key).click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_status is status
    assert reviewed.review_note == note

    audit = repository.list_audit(event_id)
    assert len(audit) == 1
    assert audit[0].actor == "local"
    assert audit[0].note == note
    assert audit[0].previous_value is not None
    assert audit[0].previous_value["review_status"] == "pending"
    assert audit[0].new_value is not None
    assert audit[0].new_value["review_status"] == status.value
    assert audit[0].new_value["review_note"] == note


@pytest.mark.parametrize(
    ("button_key", "status"),
    [
        pytest.param("review_confirmed", ReviewStatus.CONFIRMED, id="confirm"),
        pytest.param("review_dismissed", ReviewStatus.DISMISSED, id="dismiss"),
        pytest.param("review_uncertain", ReviewStatus.UNCERTAIN, id="uncertain"),
    ],
)
@pytest.mark.parametrize(
    "note",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="spaces"),
        pytest.param("\t\n", id="tabs-newlines"),
        pytest.param(" \t\n\r ", id="whitespace-combination"),
    ],
)
def test_blank_rationale_does_not_record_a_decision(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    button_key: str,
    status: ReviewStatus,
    note: str,
) -> None:
    del status
    try:
        at, event_id, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        assert not at.exception

        note_area = _review_note_element(at, event_id)
        note_area.set_value(note).run(timeout=60)
        assert not at.exception
        assert note_area.value == note

        _element_with_key(at.button, button_key).click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    assert any(
        "submission rejected" in error.value.lower()
        and "non-empty rationale" in error.value.lower()
        for error in at.error
    )
    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_status is ReviewStatus.PENDING
    assert reviewed.review_note is None
    assert repository.list_audit(event_id) == []


def test_existing_review_is_unchanged_when_correction_has_blank_rationale(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, event_id, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        assert not at.exception

        previous_note = "Original reviewed rationale."
        repository.review_event(
            event_id,
            ReviewStatus.CONFIRMED,
            note=previous_note,
            actor="local",
        )
        at.run(timeout=60)
        assert not at.exception

        previous = repository.get_event(event_id)
        assert previous is not None
        previous_audit = repository.list_audit(event_id)
        assert len(previous_audit) == 1

        _review_note_element(at, event_id).set_value(" \n\t ").run(timeout=60)
        assert not at.exception
        _element_with_key(at.button, "review_dismissed").click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    assert any("existing review remains unchanged" in error.value.lower() for error in at.error)
    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_status is previous.review_status
    assert reviewed.review_note == previous.review_note
    assert reviewed.reviewed_at == previous.reviewed_at
    assert repository.list_audit(event_id) == previous_audit


def test_padded_rationale_is_trimmed_and_widget_displays_stored_value(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    padded_note = "  Person remained inside the zone.  "
    trimmed_note = padded_note.strip()

    try:
        at, event_id, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        assert not at.exception

        note_area = _review_note_element(at, event_id)
        assert note_area.max_chars == 2000
        note_area.set_value(padded_note).run(timeout=60)
        assert not at.exception
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception

        authoritative_area = _review_note_element(at, event_id)
        assert authoritative_area.value == trimmed_note
    finally:
        get_settings.cache_clear()

    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_note == trimmed_note
    audit = repository.list_audit(event_id)
    assert len(audit) == 1
    assert audit[0].note == trimmed_note
    assert audit[0].new_value is not None
    assert audit[0].new_value["review_note"] == trimmed_note


def test_dashboard_review_note_respects_api_character_limit(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, event_id, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        note_area = _review_note_element(at, event_id)
        assert note_area.max_chars == 2000

        note_area.set_value("x" * 2000).run(timeout=60)
        assert not at.exception
        assert len(note_area.value) == 2000

        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_note == "x" * 2000
