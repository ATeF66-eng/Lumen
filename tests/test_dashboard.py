"""Dashboard helpers, multipage navigation, and AppTest verification."""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.data import (
    artifact_path,
    discover_workstation_configs,
    discover_zone_configs,
    event_label,
    event_time_label,
    format_confidence,
    frame_latency_summary,
    load_detections,
    load_movement_features,
    redact_database_url,
    review_counts,
    run_processing_fps,
    safe_artifact,
)
from lumen.dashboard.registry import EXPECTED_PAGE_COUNT, PAGES, validate_pages
from lumen.demo import DemoResult, run_demo
from lumen.schemas import ReviewStatus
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
    assert "super-secret" not in redacted
    assert "lumen:***@" in redacted
    assert "db.internal:5432/lumen" in redacted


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


def _open_demo_dashboard(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    *,
    page_path: str | None = "app_pages/events_review.py",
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
    if page_path is not None:
        at = at.switch_page(page_path).run(timeout=60)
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


def test_review_queue_paginates_and_returns_to_last_available_page(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [make_event(event_id=f"event-{index:02}") for index in range(51)]
    seed_run(repository, tmp_path / "run", events)
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at.switch_page("app_pages/events_review.py").run(timeout=60)
        assert not at.exception
        assert len(at.dataframe[0].value) == 50
        assert next(button for button in at.button if button.label == "Previous page").disabled

        next(button for button in at.button if button.label == "Next page").click().run(timeout=60)
        assert not at.exception
        assert len(at.dataframe[0].value) == 1
        assert next(button for button in at.button if button.label == "Next page").disabled
        assert _element_with_key(at.selectbox, "event_selector").value == "event-50"

        _review_note_element(at, "event-50").set_value("Candidate verified.").run(timeout=60)
        _element_with_key(at.button, "review_confirmed").click().run(timeout=60)
        assert not at.exception
        assert len(at.dataframe[0].value) == 50
        assert _element_with_key(at.selectbox, "event_selector").value == "event-49"
    finally:
        get_settings.cache_clear()


def test_overview_and_events_review_render_brand_kit_and_kpis(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    try:
        at, _, _ = _open_demo_dashboard(
            tmp_path, repository, monkeypatch, page_path=None
        )
        assert not at.exception

        overview_html = " ".join(element.value for element in at.html)
        assert "kai-hero" in overview_html
        assert "data:image/png;base64," in overview_html
        assert "Lumen Human Intelligence Engine" in overview_html
        assert "Overview" in overview_html
        assert "kai-footer" in overview_html

        markdown_text = " ".join(element.value for element in at.markdown)
        assert "--lumen-blue" in markdown_text
        assert "--kai-color-background" in markdown_text
        assert "Database: ok" in markdown_text

        overview_metrics = [metric.label for metric in at.metric]
        for expected in (
            "Recorded runs",
            "Cameras observed",
            "Pending candidates",
            "Reviewed outcomes",
        ):
            assert expected in overview_metrics
        assert len(at.dataframe) == 2

        at = at.switch_page("app_pages/events_review.py").run(timeout=60)
        assert not at.exception
        events_html = " ".join(element.value for element in at.html)
        assert "Events &amp; Review" in events_html
        assert "triggering-rule-detail" in events_html
        assert "No review actions yet" in events_html

        review_metrics = [metric.label for metric in at.metric]
        for expected in (
            "Run candidates",
            "Pending review",
            "Reviewed outcomes",
            "Run throughput",
            "Confidence",
            "Temporary track",
            "Zone",
            "Start time",
        ):
            assert expected in review_metrics
        assert len(at.dataframe) == 1
        assert len(at.dataframe[0].value) == 3

        page_elements = list(at.main)
        queue = next(heading for heading in at.subheader if heading.value == "Candidate events")
        evidence_clip = at.get("video")[0]
        summary = next(metric for metric in at.metric if metric.label == "Run candidates")
        assert page_elements.index(queue) < page_elements.index(evidence_clip)
        assert page_elements.index(evidence_clip) < page_elements.index(summary)
    finally:
        get_settings.cache_clear()


def test_all_eight_pages_render_with_demo_data_and_empty_repository(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        empty_at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not empty_at.exception
        assert "No runs yet" in " ".join(element.value for element in empty_at.html)

        for page in PAGES[1:]:
            empty_at = empty_at.switch_page(f"app_pages/{page.module_name}.py").run(timeout=60)
            assert not empty_at.exception, f"{page.slug} failed on empty repo: {empty_at.exception}"

        at, _, _ = _open_demo_dashboard(
            tmp_path, repository, monkeypatch, page_path=None
        )
        assert not at.exception

        expected_snippets = {
            "live_monitoring": ("Live RTSP ingestion not connected",),
            "detection_tracking": ("Detection &amp; Tracking", "detections.jsonl"),
            "events_review": ("Events &amp; Review", "triggering-rule-detail"),
            "zones_workstations": ("Zones &amp; Workstations", "Browser zone editing unavailable"),
            "analytics_reports": ("Analytics &amp; Reports", "Report archive not connected"),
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
                ]
            )
            for snippet in snippets:
                assert snippet in rendered_text, f"{module_name} missing expected text: {snippet}"

        at = at.switch_page("app_pages/events_review.py").run(timeout=60)
        _element_with_key(at.selectbox, "status_filter").select("confirmed").run(timeout=60)
        assert not at.exception
        assert "No events match the current filters" in " ".join(el.value for el in at.html)
        assert any(metric.label == "Run candidates" for metric in at.metric)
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
