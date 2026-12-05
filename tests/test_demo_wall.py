"""Tests for D1 Demo Mode Camera Wall timeline, Range media server, HTML builder, and AppTest."""

from __future__ import annotations

import urllib.request
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.demo_data import (
    format_demo_clock,
    load_demo_wall_tiles,
    resolve_local_video_time,
    severity_for_event,
    tile_state_at_clock,
)
from lumen.dashboard.demo_wall_component import build_camera_wall_html
from lumen.dashboard.media import LocalMediaServer
from lumen.dashboard.registry import DEMO_PAGES, validate_demo_pages
from lumen.demo import DEMO_START_TIME, seed_demo_manifest
from lumen.schemas import EventType, FrameResult
from lumen.storage import Repository
from tests.helpers import make_event, make_manifest, seed_run

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


def test_demo_pages_registry_is_valid() -> None:
    assert validate_demo_pages(DEMO_PAGES) == ()
    assert any(page.slug == "demo-camera-wall" for page in DEMO_PAGES)
    for page in DEMO_PAGES:
        assert (ROOT / "src" / "lumen" / "dashboard" / "app_pages" / f"{page.module_name}.py").is_file()


def test_severity_and_clock_mapping_helpers() -> None:
    assert severity_for_event(EventType.RESTRICTED_ZONE_ENTRY) == "high"
    assert severity_for_event(EventType.POSSIBLE_PHONE_USE) == "medium"
    assert severity_for_event(EventType.ZONE_ENTRY) == "low"

    assert resolve_local_video_time(2.0, offset_s=4.0, loop_length_s=10.0) is None
    assert resolve_local_video_time(6.5, offset_s=4.0, loop_length_s=10.0) == pytest.approx(2.5)
    assert resolve_local_video_time(16.5, offset_s=4.0, loop_length_s=10.0, loop=True) == pytest.approx(
        2.5
    )


def test_tile_state_at_clock_tracks_people_and_events(
    repository: Repository, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-wall"
    events = [
        make_event(
            event_id="ev-zone",
            run_id="run-wall",
            camera_id="cam_wall",
            event_type=EventType.ZONE_ENTRY,
            start_timestamp=DEMO_START_TIME + timedelta(seconds=5),
            duration_s=3.0,
        ).model_copy(update={"start_video_time_s": 2.0, "end_video_time_s": 5.0}),
        make_event(
            event_id="ev-restr",
            run_id="run-wall",
            camera_id="cam_wall",
            event_type=EventType.RESTRICTED_ZONE_ENTRY,
            start_timestamp=DEMO_START_TIME + timedelta(seconds=9),
            duration_s=2.0,
        ).model_copy(update={"start_video_time_s": 6.0, "end_video_time_s": 8.0}),
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    frames_file = run_dir / "frames.jsonl"
    frames_file.write_text(
        "\n".join(
            [
                '{"run_id":"run-wall","camera_id":"cam_wall","frame_index":0,"video_time_s":0.0,"timestamp":"2026-01-01T08:00:00Z","timestamp_source":"synthetic","detections":[{"class_id":0,"class_name":"person","bbox":[1,2,10,20],"confidence":0.9,"model":{"name":"m"}}]}',
                '{"run_id":"run-wall","camera_id":"cam_wall","frame_index":1,"video_time_s":6.0,"timestamp":"2026-01-01T08:00:06Z","timestamp_source":"synthetic","detections":[{"class_id":0,"class_name":"person","bbox":[1,2,10,20],"confidence":0.9,"model":{"name":"m"}},{"class_id":0,"class_name":"person","bbox":[20,2,30,20],"confidence":0.9,"model":{"name":"m"}}]}',
            ]
        ),
        encoding="utf-8",
    )
    manifest = make_manifest(run_id="run-wall", camera_id="cam_wall").model_copy(
        update={"outputs": {"frames": "frames.jsonl"}}
    )
    repository.save_run(manifest, run_dir, events=events)
    assert FrameResult.model_validate_json(frames_file.read_text(encoding="utf-8").splitlines()[0])

    _, tiles = load_demo_wall_tiles(repository, session_path=tmp_path / "missing.json", max_tiles=4)
    assert len(tiles) == 1
    tile = tiles[0]
    from dataclasses import replace

    shifted = replace(tile, offset_s=3.0, loop_length_s=10.0)
    pre = tile_state_at_clock(shifted, 1.0)
    assert not pre.active
    assert pre.people_count == 0
    assert "Starts at +3.0s" in pre.status_label

    mid = tile_state_at_clock(shifted, 6.0)  # local 3.0s -> ev-zone active
    assert mid.active
    assert mid.people_count == 1
    assert mid.status_tone == "warning"
    assert mid.last_event is not None and mid.last_event.event.event_id == "ev-zone"

    high = tile_state_at_clock(shifted, 10.0)  # local 7.0s -> ev-restr active
    assert high.people_count == 2
    assert high.status_tone == "critical"
    assert "Restricted" in high.status_label


def test_local_media_server_supports_range_requests(tmp_path: Path) -> None:
    clip = tmp_path / "sample.mp4"
    payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    clip.write_bytes(payload)

    server = LocalMediaServer()
    try:
        url = server.register(clip)
        with urllib.request.urlopen(url) as full_resp:
            assert full_resp.status == 200
            assert full_resp.read() == payload

        req = urllib.request.Request(url, headers={"Range": "bytes=4-9"})
        with urllib.request.urlopen(req) as partial_resp:
            assert partial_resp.status == 206
            assert partial_resp.headers["Content-Range"] == f"bytes 4-9/{len(payload)}"
            assert partial_resp.read() == b"456789"
    finally:
        server.close()


def test_camera_wall_html_and_apptest_render_seeded_runs(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "demo.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "demo_id": "wall-demo",
                "timeline_start": "2026-12-05T08:00:00Z",
                "loop_duration_s": 25.0,
                "cameras": [
                    {
                        "id": "cam_1",
                        "display_name": "Bay 1",
                        "area": "North Hall",
                        "video_path": "missing_1.mp4",
                        "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                        "loop_length_s": 12.0,
                        "offset_s": 0.0,
                        "max_frames": 30,
                    },
                    {
                        "id": "cam_2",
                        "display_name": "Bay 2",
                        "area": "South Hall",
                        "video_path": "missing_2.mp4",
                        "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                        "loop_length_s": 12.0,
                        "offset_s": 3.0,
                        "max_frames": 30,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    seed_dir = tmp_path / "demo_seed"
    session = seed_demo_manifest(
        manifest_path=manifest_path,
        output_dir=seed_dir,
        fallback_synthetic=True,
        repository=repository,
    )
    session_file = seed_dir / "demo_session.json"
    _, tiles = load_demo_wall_tiles(repository, session_path=session_file, max_tiles=6)
    assert len(tiles) == 2
    assert "UTC (+2.5s)" in format_demo_clock(session, 2.5)

    html_doc = build_camera_wall_html(
        tiles,
        {tile.run_id: f"http://127.0.0.1:9999/media/{tile.camera_id}.mp4" for tile in tiles},
        timeline_start=session.timeline_start,
        loop_duration_s=session.loop_duration_s,
    )
    assert "SIMULATED / DEMO REPLAY" in html_doc
    assert "DEMO REPLAY" in html_doc
    assert "Bay 1" in html_doc and "Bay 2" in html_doc
    assert 'id="playBtn"' in html_doc and 'id="scrubber"' in html_doc

    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setattr(
        "lumen.dashboard.app_pages.demo_camera_wall.DEFAULT_DEMO_SESSION_PATH",
        session_file,
    )
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/demo_camera_wall.py").run(timeout=60)
        assert not at.exception
        rendered_text = " ".join(
            [
                *(el.value for el in at.html),
                *(el.value for el in at.markdown),
                *(el.value for el in at.caption),
            ]
        )
        assert "SIMULATED / DEMO REPLAY" in rendered_text
        assert "Camera Wall" in rendered_text
        assert len(at.dataframe) >= 1
        iframe_html = " ".join(
            getattr(getattr(element, "proto", None), "srcdoc", "") or ""
            for element in at.get("iframe")
        )
        # Normal local mode keeps the explicit loopback Range media server.
        assert "http://127.0.0.1:" in iframe_html
        assert "https://" not in iframe_html
    finally:
        get_settings.cache_clear()


def test_camera_wall_apptest_empty_repository(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setattr(
        "lumen.dashboard.app_pages.demo_camera_wall.DEFAULT_DEMO_SESSION_PATH",
        tmp_path / "missing_session.json",
    )
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/demo_camera_wall.py").run(timeout=60)
        assert not at.exception
        rendered_html = " ".join(el.value for el in at.html)
        assert "No Demo Mode runs seeded yet" in rendered_html
    finally:
        get_settings.cache_clear()


def test_wall_loader_can_disable_repository_fallback(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(
        repository,
        tmp_path / "run-wall",
        [
            make_event(
                event_id="ev-fallback",
                run_id="run-wall",
                camera_id="cam_wall",
            )
        ],
        run_id="run-wall",
        camera_id="cam_wall",
    )

    _, fallback_tiles = load_demo_wall_tiles(
        repository,
        session_path=tmp_path / "missing_session.json",
        max_tiles=4,
    )
    assert len(fallback_tiles) == 1

    _, public_tiles = load_demo_wall_tiles(
        repository,
        session_path=tmp_path / "missing_session.json",
        max_tiles=4,
        allow_repository_fallback=False,
    )
    assert public_tiles == []
