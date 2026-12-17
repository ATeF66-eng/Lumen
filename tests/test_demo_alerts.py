"""Tests for D2 Demo Mode Alert Center, bilingual EN/AR templates, and clip review."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.demo_data import (
    events_up_to_clock,
    load_demo_wall_tiles,
    newly_triggered_events,
)
from lumen.dashboard.registry import DEMO_PAGES, validate_demo_pages
from lumen.demo import DEMO_START_TIME, format_alert_message, seed_demo_manifest, severity_for_event
from lumen.schemas import EventType, ReviewStatus
from lumen.storage import Repository
from tests.helpers import make_event

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


@pytest.mark.parametrize("event_type", list(EventType))
def test_bilingual_templates_frame_all_event_types_as_candidates(event_type: EventType) -> None:
    event = make_event(event_id=f"ev-{event_type.value}", event_type=event_type).model_copy(
        update={
            "params": {"missing_items": ["helmet", "vest"]},
            "start_timestamp": DEMO_START_TIME + timedelta(seconds=5),
            "end_timestamp": DEMO_START_TIME + timedelta(seconds=8),
        }
    )

    msg_en = format_alert_message(
        event,
        display_name="Assembly Bench 01",
        area="Assembly Hall A",
        language="en",
    )
    assert not msg_en.rtl
    assert "candidate for review" in msg_en.disclaimer.lower()
    assert msg_en.severity == severity_for_event(event_type)
    assert "Assembly Bench 01" in msg_en.body

    msg_ar = format_alert_message(
        event,
        display_name="Assembly Bench 01",
        area="Assembly Hall A",
        language="ar",
    )
    assert msg_ar.rtl
    assert "مرشح للمراجعة البشرية" in msg_ar.title
    assert "مرشح للمراجعة البشرية" in msg_ar.disclaimer
    assert "Assembly Hall A" in msg_ar.body


def test_validate_demo_pages_includes_alert_center() -> None:
    assert validate_demo_pages(DEMO_PAGES) == ()
    assert any(page.slug == "demo-alert-center" for page in DEMO_PAGES)


def test_newly_triggered_and_clock_window_filtering(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        manifest_path = tmp_path / "demo.yaml"
        manifest_path.write_text(
            yaml.safe_dump(
                {
                    "demo_id": "alert-clock",
                    "timeline_start": "2026-12-05T08:00:00Z",
                    "loop_duration_s": 25.0,
                    "cameras": [
                        {
                            "id": "cam_1",
                            "display_name": "Bay 1",
                            "area": "North Hall",
                            "video_path": "missing_1.mp4",
                            "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                            "loop_length_s": 24.0,
                            "offset_s": 0.0,
                        },
                        {
                            "id": "cam_2",
                            "display_name": "Bay 2",
                            "area": "South Hall",
                            "video_path": "missing_2.mp4",
                            "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                            "loop_length_s": 24.0,
                            "offset_s": 5.0,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        seed_dir = tmp_path / "seed"
        seed_demo_manifest(
            manifest_path=manifest_path,
            output_dir=seed_dir,
            fallback_synthetic=True,
            repository=repository,
        )
        _, tiles = load_demo_wall_tiles(repository, session_path=seed_dir / "demo_session.json")

        early = events_up_to_clock(tiles, 5.0)
        assert early
        assert all(item.clock_start_s <= 5.0 for item in early)

        seen: set[str] = set()
        first_wave = newly_triggered_events(tiles, seen_event_ids=seen, clock_s=5.0)
        assert len(first_wave) == len(early)
        seen.update(item.event.event_id for item in first_wave)

        second_wave = newly_triggered_events(tiles, seen_event_ids=seen, clock_s=24.0)
        assert second_wave
        assert all(item.clock_start_s > 5.0 for item in second_wave)
    finally:
        get_settings.cache_clear()


def test_alert_center_apptest_empty_and_human_review_flow(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setattr(
        "lumen.dashboard.app_pages.demo_alert_center.DEFAULT_DEMO_SESSION_PATH",
        tmp_path / "missing_session.json",
    )
    get_settings.cache_clear()
    try:
        empty_at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        empty_at = empty_at.switch_page("app_pages/demo_alert_center.py").run(timeout=60)
        assert not empty_at.exception
        assert "No replay scenarios available" in " ".join(el.value for el in empty_at.html)

        manifest_path = tmp_path / "demo.yaml"
        manifest_path.write_text(
            yaml.safe_dump(
                {
                    "demo_id": "alert-ui",
                    "timeline_start": "2026-12-05T08:00:00Z",
                    "loop_duration_s": 24.0,
                    "cameras": [
                        {
                            "id": "cam_1",
                            "display_name": "Bay 1",
                            "area": "North Hall",
                            "video_path": "missing_1.mp4",
                            "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                            "loop_length_s": 24.0,
                            "offset_s": 0.0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        seed_dir = tmp_path / "seed_ui"
        seed_demo_manifest(
            manifest_path=manifest_path,
            output_dir=seed_dir,
            fallback_synthetic=True,
            repository=repository,
        )
        monkeypatch.setattr(
            "lumen.dashboard.app_pages.demo_alert_center.DEFAULT_DEMO_SESSION_PATH",
            seed_dir / "demo_session.json",
        )

        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/demo_alert_center.py").run(timeout=60)
        assert not at.exception
        assert at.slider[0].value == pytest.approx(0.0)
        assert len(at.toast) == 0
        assert "No alerts at this clock time" in " ".join(el.value for el in at.html)

        end_btn = next(b for b in at.button if b.key == "demo_alert_end_btn")
        at = end_btn.click().run(timeout=60)
        assert not at.exception
        html_text = " ".join(el.value for el in at.html)
        assert "Candidate for review" in html_text
        assert "مرشح للمراجعة البشرية" in html_text

        # Blank rationale is rejected without mutating repository.
        confirm_btn = next(b for b in at.button if b.key == "demo_review_confirmed")
        at = confirm_btn.click().run(timeout=60)
        assert not at.exception
        assert any("rationale" in err.value.lower() for err in at.error)

        note_box = next(t for t in at.text_area if t.key.startswith("demo_alert_note_"))
        event_id = note_box.key.removeprefix("demo_alert_note_").rsplit("_", 1)[0]
        at = note_box.set_value("Confirmed phone candidate in Bay 1.").run(timeout=60)
        confirm_btn = next(b for b in at.button if b.key == "demo_review_confirmed")
        at = confirm_btn.click().run(timeout=60)
        assert not at.exception

        updated = repository.get_event(event_id)
        assert updated is not None
        assert updated.review_status is ReviewStatus.CONFIRMED
        assert updated.review_note == "Confirmed phone candidate in Bay 1."
        assert len(repository.list_audit(event_id)) == 1
    finally:
        get_settings.cache_clear()


def test_alert_center_clock_progression_dedup_and_filters_apptest(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "demo.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "demo_id": "alert-progress",
                "timeline_start": "2026-12-05T08:00:00Z",
                "loop_duration_s": 25.0,
                "cameras": [
                    {
                        "id": "cam01",
                        "display_name": "Assembly Bench 01",
                        "area": "Assembly Hall A",
                        "video_path": "missing_1.mp4",
                        "config_path": str((ROOT / "demo" / "configs" / "cam01_phone_ppe.yaml").resolve()),
                        "zones_file": str((ROOT / "demo" / "zones" / "cam01.yaml").resolve()),
                        "loop_length_s": 20.0,
                        "offset_s": 0.0,
                        "max_frames": 200,
                    },
                    {
                        "id": "cam02",
                        "display_name": "Work Zone Floor",
                        "area": "Machining Bay B",
                        "video_path": "missing_2.mp4",
                        "config_path": str((ROOT / "demo" / "configs" / "cam02_workzone.yaml").resolve()),
                        "zones_file": str((ROOT / "demo" / "zones" / "cam02.yaml").resolve()),
                        "loop_length_s": 20.0,
                        "offset_s": 4.0,
                        "max_frames": 200,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    seed_dir = tmp_path / "seed_progress"
    seed_demo_manifest(
        manifest_path=manifest_path,
        output_dir=seed_dir,
        force_synthetic=True,
        repository=repository,
    )
    monkeypatch.setattr(
        "lumen.dashboard.demo_data.DEFAULT_DEMO_SESSION_PATH",
        seed_dir / "demo_session.json",
    )
    monkeypatch.setattr(
        "lumen.dashboard.app_pages.demo_alert_center.DEFAULT_DEMO_SESSION_PATH",
        seed_dir / "demo_session.json",
    )
    monkeypatch.setattr(
        "lumen.dashboard.app_pages.demo_camera_wall.DEFAULT_DEMO_SESSION_PATH",
        seed_dir / "demo_session.json",
    )
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/demo_alert_center.py").run(timeout=60)
        assert not at.exception
        assert at.slider[0].value == pytest.approx(0.0)
        assert len(at.toast) == 0

        # +2.0s -> still before cam01 zone_entry (+3.4s)
        at = next(b for b in at.button if b.key == "demo_alert_step_btn").click().run(timeout=60)
        assert at.slider[0].value == pytest.approx(2.0)
        assert len(at.toast) == 0

        # +4.0s -> cam01 zone_entry (+3.4s) fires one toast
        at = next(b for b in at.button if b.key == "demo_alert_step_btn").click().run(timeout=60)
        assert at.slider[0].value == pytest.approx(4.0)
        assert len(at.toast) == 1
        assert "Assembly Bench 01: Zone entry observation" in at.toast[0].value

        # Rerun via language filter change must not duplicate the toast
        lang_box = next(s for s in at.selectbox if s.key == "demo_alert_language")
        at = lang_box.set_value("en").run(timeout=60)
        assert len(at.toast) == 0

        # Navigating away and back preserves deduplication across navigation
        at = at.switch_page("app_pages/demo_camera_wall.py").run(timeout=60)
        assert not at.exception
        at = at.switch_page("app_pages/demo_alert_center.py").run(timeout=60)
        assert not at.exception
        assert len(at.toast) == 0
        at = next(b for b in at.button if b.key == "demo_alert_step_btn").click().run(timeout=60)
        at = next(b for b in at.button if b.key == "demo_alert_step_btn").click().run(timeout=60)
        assert at.slider[0].value == pytest.approx(4.0)
        assert len(at.toast) == 0

        # End of loop triggers remaining events (including HIGH restricted_zone_entry)
        at = next(b for b in at.button if b.key == "demo_alert_end_btn").click().run(timeout=60)
        assert at.slider[0].value == pytest.approx(25.0)
        assert any("[HIGH]" in t.value and "Restricted zone entry" in t.value for t in at.toast)

        # Severity filter isolates high-severity restricted_zone_entry
        sev_box = next(s for s in at.selectbox if s.key == "demo_alert_severity_filter")
        at = sev_box.set_value("high").run(timeout=60)
        assert not at.exception
        assert any("Candidate feed (1)" in el.value for el in at.subheader)
        assert any("Restricted zone entry" in el.value for el in at.subheader)

        # Reset 0s clears clock and seen IDs for loop replay
        at = next(b for b in at.button if b.key == "demo_alert_reset_btn").click().run(timeout=60)
        assert at.slider[0].value == pytest.approx(0.0)
        assert len(at.toast) == 0
        assert len(at.session_state["demo_alert_seen_ids"]) == 0
    finally:
        get_settings.cache_clear()
