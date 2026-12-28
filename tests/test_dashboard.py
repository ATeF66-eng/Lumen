"""Dashboard helpers, multipage navigation, and AppTest verification."""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from lumen.auth import AuthService
from lumen.config import get_settings
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.data import (
    OVERVIEW_REVIEW_TARGET_KEY,
    RunLocationNames,
    artifact_path,
    discover_workstation_configs,
    discover_zone_configs,
    event_display_title,
    event_label,
    event_location_label,
    event_time_label,
    format_confidence,
    frame_latency_summary,
    load_detections,
    load_movement_features,
    redact_database_url,
    review_counts,
    run_label,
    run_location_names,
    run_processing_fps,
    safe_artifact,
)
from lumen.dashboard.registry import EXPECTED_PAGE_COUNT, PAGES, validate_pages
from lumen.demo import DemoResult, run_demo
from lumen.schemas import DismissalReason, EventType, ModelInfo, ReviewStatus, TimestampSource
from lumen.storage import Repository, StoredRun
from tests.helpers import UTC_START, make_event, make_manifest, seed_run

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "src" / "lumen" / "dashboard"
APP_PATH = DASHBOARD_DIR / "app.py"
DEMO_CONFIG = ROOT / "configs" / "demo.yaml"


def test_formatting_keeps_missing_values_explicit() -> None:
    event = make_event(track_id=None, start_timestamp=None, confidence=None)

    assert format_confidence(None) == "n/a"
    assert format_confidence(0.876) == "0.88"
    assert event_time_label(event) == "video 0.0s"
    assert "no track" in event_label(event)


def test_observation_titles_and_location_fallbacks() -> None:
    for event_type, label in (
        (EventType.UNEXPECTED_ABSENCE, "Unexpected workstation absence"),
        (EventType.POSSIBLE_PHONE_USE, "Possible phone use"),
        (EventType.ZONE_ENTRY, "Zone entry observation"),
    ):
        assert event_display_title(event_type) == label

    names = RunLocationNames({"zone-a": "Snapshot zone"}, {"station-a": "Snapshot station"})
    event = make_event(zone_id="zone-a").model_copy(update={"workstation_id": "station-a"})
    for updates, expected in (
        (
            {"params": {"zone_name": " Recorded zone ", "workstation_name": "Recorded station"}},
            "Recorded zone",
        ),
        (
            {"params": {"zone_name": " ", "workstation_name": "Assembly station A"}},
            "Assembly station A",
        ),
        ({"params": {"zone_name": 1}}, "Snapshot zone"),
        ({"zone_id": None, "params": {}}, "Snapshot station"),
        (
            {"zone_id": "unknown", "workstation_id": "unknown", "params": {}},
            "Location not recorded",
        ),
        ({"zone_id": None, "workstation_id": None, "params": {}}, "Location not recorded"),
        (
            {"zone_id": None, "workstation_id": None, "params": {"scope": "camera_wide"}},
            "Camera-wide",
        ),
    ):
        assert event_location_label(event.model_copy(update=updates), names) == expected


def test_location_resolution_uses_only_matching_run_snapshots(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    manifest = make_manifest()
    config = yaml.safe_load(DEMO_CONFIG.read_text())
    config["context"]["zones_file"] = "zones.yaml"
    config["context"]["workstation_files"] = ["station.yaml", "../current.yaml"]
    (output / "config.yaml").write_text(yaml.safe_dump(config))
    zone = {
        "id": "zone-a",
        "name": "Snapshot zone",
        "camera_id": manifest.camera_id,
        "kind": "restricted",
        "resolution": [100, 100],
        "polygon": [[0, 0], [20, 0], [20, 20]],
    }
    zones = {"camera_id": manifest.camera_id, "resolution": [100, 100], "zones": [zone]}
    (output / "zones.yaml").write_text(yaml.safe_dump(zones))
    profile = {
        "id": "station-a",
        "name": "Snapshot station",
        "camera_id": manifest.camera_id,
        "zone_ids": ["zone-a"],
    }
    (output / "station.yaml").write_text(yaml.safe_dump(profile))
    (tmp_path / "current.yaml").write_text(yaml.safe_dump({**profile, "id": "current"}))
    run = StoredRun(manifest=manifest, output_dir=output)
    assert run_location_names(run) == RunLocationNames(
        {"zone-a": "Snapshot zone"}, {"station-a": "Snapshot station"}
    )
    (output / "zones.yaml").write_text(yaml.safe_dump({**zones, "camera_id": "other"}))
    assert run_location_names(run).zones == {}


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


def test_registry_defines_eight_valid_pages_and_modules() -> None:
    assert validate_pages(PAGES) == ()
    assert len(PAGES) == EXPECTED_PAGE_COUNT == 8
    assert [page.title for page in PAGES] == [
        "Overview",
        "Live Monitoring",
        "Detection & Tracking",
        "Events & Review",
        "Zones & Workstations",
        "Analytics & Reports",
        "System Health",
        "Settings & Access",
    ]
    for page in PAGES:
        assert (DASHBOARD_DIR / "app_pages" / f"{page.module_name}.py").is_file()


def test_redact_database_url_hides_credentials() -> None:
    assert redact_database_url("sqlite:///./lumen.db") == "sqlite:///./lumen.db"
    redacted = redact_database_url("postgresql+psycopg://lumen:super-secret@db.internal:5432/lumen")
    assert redacted == "postgresql+psycopg://db.internal:5432/lumen"
    assert "super-secret" not in redacted
    assert "lumen:@" not in redacted
    assert "lumen:***@" not in redacted
    assert redact_database_url("sqlite:///lumen.db?token=sentinel") == "sqlite:///lumen.db"
    semi = redact_database_url("postgresql://user:pass@localhost/lumen;PWD=secret")
    assert semi == "postgresql://localhost/lumen"
    assert all(secret not in semi for secret in ("user", "pass", "PWD", "secret"))


def test_run_label_redacts_network_urls_and_respects_privacy_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_model = ModelInfo(name="yolo11n.pt", version=None, backend="ultralytics", device="cpu")
    rtsp_manifest = make_manifest().model_copy(
        update={
            "video_path": "rtsp://user:pass@cam/stream?token=sentinel",
            "models": [real_model],
            "timestamp_source": TimestampSource.CLI,
        }
    )
    rtsp_run = StoredRun(manifest=rtsp_manifest, output_dir=tmp_path)
    file_manifest = make_manifest().model_copy(
        update={
            "video_path": "/recordings/shift_secret.mp4",
            "models": [real_model],
            "timestamp_source": TimestampSource.CLI,
        }
    )
    file_run = StoredRun(manifest=file_manifest, output_dir=tmp_path)

    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "1")
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    get_settings.cache_clear()
    try:
        unlocked_rtsp = run_label(rtsp_run)
        assert "sentinel" not in unlocked_rtsp
        assert "user" not in unlocked_rtsp
        assert "pass" not in unlocked_rtsp
        assert "stream?token" not in unlocked_rtsp
        assert "stream://redacted" in unlocked_rtsp
        assert "shift_secret.mp4" in run_label(file_run)

        monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
        get_settings.cache_clear()
        locked_rtsp = run_label(rtsp_run)
        assert "sentinel" not in locked_rtsp
        assert "stream://redacted" not in locked_rtsp
        assert "Recorded ML analysis" in locked_rtsp
        locked_file = run_label(file_run)
        assert "shift_secret.mp4" not in locked_file
        assert "Recorded ML analysis" in locked_file
    finally:
        get_settings.cache_clear()


def test_load_detections_and_features_skip_invalid_lines(tmp_path: Path) -> None:
    det_path = tmp_path / "detections.jsonl"
    det_path.write_text(
        "\n".join(
            [
                '{"class_id":0,"class_name":"person","bbox":[1,2,10,20],"confidence":0.9,"track_id":1,"model":{"name":"m"},"run_id":"r1","camera_id":"c1","frame_index":0,"video_time_s":0.0,"timestamp":"2026-01-01T08:00:00Z","timestamp_source":"synthetic"}',
                "corrupt json",
                '{"bad":"schema"}',
            ]
        ),
        encoding="utf-8",
    )
    detections, det_total = load_detections(det_path)
    assert det_total == 1
    assert detections[0].class_name == "person"

    feat_path = tmp_path / "features.jsonl"
    feat_path.write_text(
        "\n".join(
            [
                '{"run_id":"r1","camera_id":"c1","track_id":1,"window_start_frame":0,"window_end_frame":4,"window_start_video_time_s":0.0,"window_end_video_time_s":1.0,"start_timestamp":"2026-01-01T08:00:00Z","end_timestamp":"2026-01-01T08:00:01Z","timestamp_source":"synthetic","frame_count":5,"pose_frame_count":5,"posture":"standing"}',
                "not json",
            ]
        ),
        encoding="utf-8",
    )
    features, feat_total = load_movement_features(feat_path)
    assert feat_total == 1
    assert features[0].posture.value == "standing"


def test_discover_zone_and_workstation_configs_reads_workspace_configs() -> None:
    zones, zone_errors = discover_zone_configs([], repo_root=ROOT)
    workstations, ws_errors = discover_workstation_configs([], repo_root=ROOT)

    assert zone_errors == []
    assert ws_errors == []
    assert any(zfile.camera_id == "demo-cam" for _, zfile in zones)
    assert any(profile.id == "station_a" for _, profile in workstations)


def test_repository_list_recent_audit_returns_newest_first_and_filters(
    repository: Repository,
    tmp_path: Path,
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event(event_id="e1")])
    repository.review_event("e1", ReviewStatus.CONFIRMED, note="First check.", actor="local")
    repository.review_event("e1", ReviewStatus.UNCERTAIN, note="Re-evaluating.", actor="local")
    repository.purge(365, dry_run=False, actor="local")

    all_entries = repository.list_recent_audit(limit=10)
    assert [entry.action for entry in all_entries] == ["purge", "review", "review"]
    assert all_entries[1].note == "Re-evaluating."

    only_reviews = repository.list_recent_audit(limit=10, action="review")
    assert len(only_reviews) == 2
    assert all(entry.action == "review" for entry in only_reviews)


def _element_with_key(elements: Any, key: str) -> Any:
    return next(element for element in elements if element.key == key)


def _review_note_element(at: AppTest, event_id: str) -> Any:
    return next(
        element
        for element in at.text_area
        if element.key.startswith(f"review_note_{event_id}_")
    )


def _dismissal_reason_element(at: AppTest, event_id: str) -> Any:
    return next(
        element for element in at.selectbox
        if (element.key or "").startswith(f"review_reason_{event_id}_")
    )


def test_dismissal_reason_is_the_note_when_none_is_written(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, event_id, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        _dismissal_reason_element(at, event_id).set_value(DismissalReason.PERSON_MISSED).run(timeout=60)
        _element_with_key(at.button, "review_dismissed").click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()
    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_note == "Person there, not detected"


def _open_demo_dashboard(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    *,
    page_path: str | None = "app_pages/events_review.py",
) -> tuple[AppTest, str, DemoResult]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    result = run_demo(
        config_path=DEMO_CONFIG,
        output_dir=tmp_path / "demo",
        repository=repository,
    )
    events, total = repository.list_events()
    assert total == 3
    assert all(event.review_status is ReviewStatus.PENDING for event in events)

    at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    if page_path is not None:
        at = at.switch_page(page_path).run(timeout=60)
        if page_path == "app_pages/events_review.py":
            at.selectbox(key="run_selector").select(result.run.run_id).run(timeout=60)
    return at, events[0].event_id, result


def test_dashboard_smoke_and_human_review(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, event_id, result = _open_demo_dashboard(tmp_path, repository, monkeypatch)
        assert not at.exception
        html = " ".join(element.value for element in at.html)
        assert "Events &amp; Review" in html

        selector = _element_with_key(at.selectbox, "event_selector")
        assert selector.value == event_id

        status_filter = _element_with_key(at.selectbox, "status_filter")
        assert status_filter.value == "pending"
        events, _ = repository.list_events()
        next_event_id = events[1].event_id

        note = "Person remained inside the zone."
        _review_note_element(at, event_id).set_value(note).run(timeout=60)
        assert not at.exception
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
        assert _element_with_key(at.selectbox, "event_selector").value == next_event_id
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

        _review_note_element(at, event_id).set_value(note).run(timeout=60)
        assert not at.exception
        reason = None
        if status is ReviewStatus.DISMISSED:
            _element_with_key(at.button, button_key).click().run(timeout=60)
            assert any("what was wrong" in error.value for error in at.error)
            assert repository.list_audit(event_id) == []
            reason = DismissalReason.PERSON_MISSED
            _dismissal_reason_element(at, event_id).set_value(reason).run(timeout=60)
        _element_with_key(at.button, button_key).click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.dismissal_reason is reason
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
        _element_with_key(at.selectbox, "status_filter").select("all").run(timeout=60)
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
        _element_with_key(at.selectbox, "status_filter").select("all").run(timeout=60)

        note_area = _review_note_element(at, event_id)
        assert "2000 characters after trimming" in note_area.help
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
        note_area.set_value("x" * 2001).run(timeout=60)
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
        assert "2000 characters" in at.error[0].value
        assert repository.list_audit(event_id) == []
        assert _element_with_key(at.selectbox, "event_selector").value == event_id

        _review_note_element(at, event_id).set_value(" " + "x" * 2000 + " ").run(timeout=60)
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
    finally:
        get_settings.cache_clear()

    reviewed = repository.get_event(event_id)
    assert reviewed is not None
    assert reviewed.review_note == "x" * 2000


def test_review_queue_paginates_and_returns_to_last_available_page(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [make_event(event_id=f"event-{index:02}") for index in range(51)]
    seed_run(repository, tmp_path / "run", events, recorded_ml=True)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at.switch_page("app_pages/events_review.py").run(timeout=60)
        assert not at.exception
        assert len(at.table[0].value) == 50
        assert next(button for button in at.button if button.label == "Previous page").disabled

        next(button for button in at.button if button.label == "Next page").click().run(timeout=60)
        assert at.session_state["events_review_offset"] == 50
        _element_with_key(at.selectbox, "status_filter").select("all").run(timeout=60)
        assert at.session_state["events_review_offset"] == 0
        assert len(at.table[0].value) == 50
        _element_with_key(at.selectbox, "status_filter").select("pending").run(timeout=60)
        next(button for button in at.button if button.label == "Next page").click().run(timeout=60)
        assert not at.exception
        assert len(at.table[0].value) == 1
        assert next(button for button in at.button if button.label == "Next page").disabled
        assert _element_with_key(at.selectbox, "event_selector").value == "event-50"

        _review_note_element(at, "event-50").set_value("Candidate verified.").run(timeout=60)
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
        assert len(at.table[0].value) == 50
        assert _element_with_key(at.selectbox, "event_selector").value == "event-49"
    finally:
        get_settings.cache_clear()


def test_overview_and_events_review_render_brand_kit_and_kpis(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, _, _ = _open_demo_dashboard(tmp_path, repository, monkeypatch, page_path=None)
        assert not at.exception

        overview_html = " ".join(element.value for element in at.html)
        assert 'class="kai-hero"' not in overview_html
        assert "data:image/png;base64," in overview_html
        assert "Overview" in overview_html
        assert overview_html.count("<h1") == 1
        assert "kai-footer" in overview_html
        assert "No recorded ML analyses available" in " ".join(element.value for element in at.subheader)

        markdown_text = " ".join(element.value for element in at.markdown)
        assert "--lumen-blue" in markdown_text
        assert "--kai-color-background" in markdown_text
        assert "Database: ok" in markdown_text

        assert {metric.label: metric.value for metric in at.metric} == {
            "Pending review": "0",
            "Reviewed outcomes": "0",
            "Recorded video sources analyzed": "0",
        }
        assert _element_with_key(at.button, "overview_review_cta").label == "Open Events & Review"
        assert not at.table
        assert at.expander[0].label == "Recent analyses"

        at = at.switch_page("app_pages/events_review.py").run(timeout=60)
        assert at.selectbox(key="run_selector").value is None
        at.selectbox(key="run_selector").select("demo").run(timeout=60)
        assert not at.exception
        assert "Illustrative workflow scenario" in at.warning[0].value
        events_html = " ".join(element.value for element in at.html)
        assert "Events &amp; Review" in events_html
        assert "triggering-rule-detail" in events_html
        assert "No review actions yet" in events_html

        assert {metric.label: metric.value for metric in at.metric} == {
            "Pending review": "3",
            "Reviewed outcomes": "0",
            "Run candidates": "3",
        }
        assert len(at.dataframe) == 0
        assert len(at.table[0].value) == 3
        assert at.table[0].value["Observation"].str.startswith("▸ ").sum() == 1
        assert "Observed at 2026-01-01" in " ".join(element.value for element in at.markdown)
        assert all(
            expander.label != "Technical & pipeline details" for expander in at.expander
        )

        page_elements = list(at.main)
        queue = next(heading for heading in at.subheader if heading.value == "Candidate events")
        evidence_clip = next(
            element for element in at.caption
            if element.value == "Sign in with a Lumen account to view this evidence."
        )
        assert not at.get("video")
        summary = next(metric for metric in at.metric if metric.label == "Run candidates")
        header = next(element for element in at.html if "Events &amp; Review" in element.value)
        assert page_elements.index(header) < page_elements.index(
            _element_with_key(at.selectbox, "run_selector")
        )
        assert page_elements.index(summary) < page_elements.index(queue)
        assert page_elements.index(queue) < page_elements.index(evidence_clip)
    finally:
        get_settings.cache_clear()


def test_overview_handoff_resets_filters_and_selects_exact_observation(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_run(repository, tmp_path / "other", [make_event(event_id="other")])
    linked = [
        make_event(event_id=event_id, run_id="linked", event_type=event_type, zone_id=zone_id)
        for event_id, event_type, zone_id in (
            ("first", EventType.ZONE_ENTRY, "line-a"),
            ("target", EventType.POSSIBLE_PHONE_USE, "line-b"),
        )
    ]
    seed_run(repository, tmp_path / "linked", linked, run_id="linked")
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at.session_state[OVERVIEW_REVIEW_TARGET_KEY] = ("linked", "target")
        at.session_state["type_filter"] = "unexpected_absence"
        at.session_state["status_filter"] = "dismissed"
        at.session_state["zone_filter"] = "line-b"
        at.session_state["events_review_offset"] = 50
        at.switch_page("app_pages/events_review.py").run(timeout=60)
        assert not at.exception
        assert _element_with_key(at.selectbox, "run_selector").value == "linked"
        assert at.session_state["run_selector_selection"] == "linked"
        assert _element_with_key(at.selectbox, "event_selector").value == "target"
        assert _element_with_key(at.selectbox, "status_filter").value == "pending"
        assert _element_with_key(at.selectbox, "type_filter").value == "all"
        assert _element_with_key(at.selectbox, "zone_filter").value == "all"
        assert at.session_state["events_review_offset"] == 0
        assert (
            at.table[0].value["Observation"].str.startswith("▸ Possible phone use").sum() == 1
        )
        assert {metric.label: metric.value for metric in at.metric}["Run candidates"] == "2"

        _element_with_key(at.selectbox, "event_selector").select("first").run(timeout=60)
        assert (
            at.table[0].value["Observation"].str.startswith("▸ Zone entry observation").sum()
            == 1
        )
        _element_with_key(at.selectbox, "zone_filter").select("line-b").run(timeout=60)
        assert len(at.table[0].value) == 1
        assert _element_with_key(at.selectbox, "event_selector").value == "target"
        _element_with_key(at.selectbox, "zone_filter").select("all").run(timeout=60)
        _element_with_key(at.selectbox, "type_filter").select("possible_phone_use").run(timeout=60)
        assert _element_with_key(at.selectbox, "event_selector").value == "target"
        assert len(at.table[0].value) == 1
    finally:
        get_settings.cache_clear()


def test_overview_filters_preview_and_counts_once_across_runs(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_run(repository, tmp_path / "run-a", [make_event(event_id="reviewed")], recorded_ml=True)
    seed_run(
        repository,
        tmp_path / "run-b",
        [make_event(event_id="pending", run_id="run-b", camera_id="camera-b")],
        run_id="run-b",
        camera_id="camera-b",
        recorded_ml=True,
    )
    repository.review_event("reviewed", ReviewStatus.UNCERTAIN, note="Evidence obscured.")
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    list_events = Repository.list_events
    aggregate = Repository.review_counts_by_type
    calls = []

    def record_preview(self, filters):
        calls.append(("preview", filters.run_id, filters.review_status))
        return list_events(self, filters)

    def record_counts(self, *, run_id=None):
        calls.append(("aggregate", run_id))
        return aggregate(self, run_id=run_id)

    monkeypatch.setattr(Repository, "list_events", record_preview)
    monkeypatch.setattr(Repository, "review_counts_by_type", record_counts)
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not at.exception
        assert [row["Camera"] for row in at.table[0].value.to_dict("records")] == ["camera-b"]
        assert {metric.label: metric.value for metric in at.metric} == {
            "Pending review": "1",
            "Reviewed outcomes": "1",
            "Recorded video sources analyzed": "2",
        }
        assert calls == [
            ("aggregate", "run-1"), ("aggregate", "run-b"),
            ("preview", "run-1", ReviewStatus.PENDING),
            ("preview", "run-b", ReviewStatus.PENDING),
        ]

        repository.review_event("pending", ReviewStatus.DISMISSED, note="Reviewed second camera.")
        at.run(timeout=60)
        assert not at.exception
        assert _element_with_key(at.button, "overview_review_cta").label == "Open Events & Review"
        assert not at.table
        assert len(at.dataframe) == 1
    finally:
        get_settings.cache_clear()


def test_all_eight_pages_render_with_demo_data_and_empty_repository(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        empty_at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not empty_at.exception
        assert "No runs recorded" in " ".join(element.value for element in empty_at.html)

        for page in PAGES[1:]:
            empty_at = empty_at.switch_page(f"app_pages/{page.module_name}.py").run(timeout=60)
            assert not empty_at.exception, f"{page.slug} failed on empty repo: {empty_at.exception}"

        at, _, _ = _open_demo_dashboard(
            tmp_path, repository, monkeypatch, page_path=None
        )
        assert not at.exception

        expected_snippets = {
            "live_monitoring": ("Live feed unavailable",),
            "detection_tracking": ("Detection &amp; Tracking",),
            "events_review": ("Events &amp; Review",),
            "zones_workstations": ("Zones &amp; Workstations",),
            "analytics_reports": ("Analytics &amp; Reports",),
            "system_health": ("System Health", "Live camera connection telemetry unavailable"),
            "settings_access": ("Settings &amp; Access", "Access roles not configured"),
        }
        for module_name, snippets in expected_snippets.items():
            at = at.switch_page(f"app_pages/{module_name}.py").run(timeout=60)
            assert not at.exception, f"{module_name} raised exception: {at.exception}"
            rendered_text = " ".join(
                [
                    *(element.value for element in at.html),
                    *(element.value for element in at.subheader),
                    *(element.value for element in at.caption),
                    *(element.value for element in at.info),
                ]
            )
            for snippet in snippets:
                assert snippet in rendered_text, f"{module_name} missing expected text: {snippet}"

        at = at.switch_page("app_pages/events_review.py").run(timeout=60)
        at.selectbox(key="run_selector").select("demo").run(timeout=60)
        _element_with_key(at.selectbox, "status_filter").select("confirmed").run(timeout=60)
        assert not at.exception
        assert "No events match the current filters" in " ".join(el.value for el in at.html)
        assert any(metric.label == "Run candidates" for metric in at.metric)
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("enabled", [False, True])
def test_system_health_distinguishes_ingestion_configuration_from_camera_connectivity(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setenv("LUMEN_LIVE_INGESTION_ENABLED", str(enabled).lower())
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/system_health.py").run(timeout=60)
        assert not at.exception
        rendered = " ".join(element.value for element in (*at.html, *at.markdown))
        state = "configured" if enabled else "disabled"
        assert f"Live event ingestion: {state}" in rendered
        assert "Worker and camera reachability are unmonitored here." in rendered
        assert "offline Phase 1" not in rendered
    finally:
        get_settings.cache_clear()


def test_repository_outage_shows_generic_error(
    monkeypatch: pytest.MonkeyPatch, repository: Repository
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()

    def fail_ping(self: Repository) -> None:
        raise RuntimeError("internal database diagnostic")

    monkeypatch.setattr(Repository, "ping", fail_ping)
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not at.exception
        assert [item.value for item in at.error] == [
            "Database unavailable. Check the dashboard repository connection."
        ]
        assert not at.metric
    finally:
        get_settings.cache_clear()


def test_dashboard_modules_have_no_kai_mock_or_plotly_and_use_navigation() -> None:
    forbidden = {"kai_dashboard", "mock_dataset", "mock_repository", "plotly"}
    for py_file in sorted(DASHBOARD_DIR.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        assert "use_container_width" not in source, f"{py_file} uses deprecated use_container_width"
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), f"{py_file} imports forbidden module(s): {imported & forbidden}"

    app_source = APP_PATH.read_text(encoding="utf-8")
    assert "st.navigation" in app_source
    assert "st.Page" in app_source


def test_analytics_exports_training_images_or_says_why_not(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_DEVELOPMENT_REVIEW_EXPORT", "1")
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.setenv(
        "LUMEN_AUTH_SECRET",
        "dashboard-analytics-export-test-secret-at-least-32-chars",
    )
    clear_auth_context_cache()
    from lumen.dashboard.runtime import _open_repository

    _open_repository.clear()
    get_settings.cache_clear()
    try:
        auth_service = AuthService(repository.database, get_settings())
        admin = auth_service.bootstrap_admin(username="admin", password="AdminPassword!123")
        run_demo(
            config_path=DEMO_CONFIG,
            output_dir=tmp_path / "demo",
            repository=repository,
        )
        events, total = repository.list_events()
        assert total == 3
        event_id = events[0].event_id

        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at.text_input(key="lumen_auth_username_input").input("admin")
        at.text_input(key="lumen_auth_password_input").input("AdminPassword!123")
        at = at.button(key="lumen_auth_sign_in_btn").click().run(timeout=60)
        at = at.switch_page("app_pages/analytics_reports.py").run(timeout=60)
        repository.review_event(event_id, ReviewStatus.CONFIRMED, note="Correct.")
        _element_with_key(at.button, "analytics_export_training").click().run(timeout=60)
        assert not at.exception
        assert not at.error
        assert any("no training images yet" in item.value for item in at.info)
        audit_events = auth_service.audit.list_events(
            action="reviews.export_requested", outcome="success",
        )
        assert len(audit_events) == 1
        assert audit_events[0].actor_user_id == admin.user_id
    finally:
        clear_auth_context_cache()
        _open_repository.clear()
        get_settings.cache_clear()


@pytest.mark.parametrize(
    ("role_name", "flag"),
    [
        ("engineer", "1"),
        ("admin", "0"),
    ],
)
def test_analytics_review_export_hidden_for_non_admin_and_when_disabled(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    role_name: str,
    flag: str,
) -> None:
    from lumen.auth.rbac import Role

    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_DEVELOPMENT_REVIEW_EXPORT", flag)
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.setenv(
        "LUMEN_AUTH_SECRET",
        "dashboard-analytics-export-test-secret-at-least-32-chars",
    )
    clear_auth_context_cache()
    from lumen.dashboard.runtime import _open_repository

    _open_repository.clear()
    get_settings.cache_clear()
    try:
        auth_service = AuthService(repository.database, get_settings())
        admin = auth_service.bootstrap_admin(username="admin", password="AdminPassword!123")
        username, password = "admin", "AdminPassword!123"
        if role_name != "admin":
            from lumen.auth.context import AuthContext
            from lumen.auth.rbac import permissions_for_role

            actor = AuthContext(
                user_id=admin.user_id,
                username=admin.username,
                display_name=admin.display_name,
                role=Role.ADMIN,
                permissions=permissions_for_role(Role.ADMIN),
                auth_method="session",
                actor_label="admin",
            )
            auth_service.create_user(
                username="engineer",
                password="EngineerPassword!123",
                display_name="Engineer",
                role=Role.ENGINEER,
                actor=actor,
            )
            username, password = "engineer", "EngineerPassword!123"
        run_demo(config_path=DEMO_CONFIG, output_dir=tmp_path / "demo", repository=repository)

        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at.text_input(key="lumen_auth_username_input").input(username)
        at.text_input(key="lumen_auth_password_input").input(password)
        at = at.button(key="lumen_auth_sign_in_btn").click().run(timeout=60)
        at = at.switch_page("app_pages/analytics_reports.py").run(timeout=60)
        assert not at.exception
        assert not any(
            getattr(button, "key", None) == "analytics_export_training" for button in at.button
        )
    finally:
        clear_auth_context_cache()
        _open_repository.clear()
        get_settings.cache_clear()
