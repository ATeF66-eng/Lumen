"""Tests for browser Draw Zones helpers, canvas component mounting, and AppTest flow."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.context.zones import ZoneError, read_zones_file, write_zones_file
from lumen.dashboard import (
    upload_runner,
)
from lumen.dashboard.registry import TOOL_PAGES, validate_demo_pages
from lumen.dashboard.zone_editor import (
    build_zones_file_from_raw,
    extract_first_frame_png_b64,
    next_zone_id_and_name,
    render_zones_preview_rgb,
    safe_zone_output_path,
    zones_to_serializable,
)
from lumen.schemas import Zone, ZoneKind
from lumen.storage import Repository

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"
DRAW_ZONES_PATH = APP_PATH.parent / "app_pages" / "draw_zones.py"



@pytest.fixture(autouse=True)
def _local_development_media(monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_RECORDED_CALIBRATION", "1")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_RAW_UPLOAD", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_draw_zones_registry_and_frame_extraction(synthetic_video: Path, tmp_path: Path) -> None:
    assert validate_demo_pages(TOOL_PAGES) == ()
    assert any(page.slug == "draw-zones" for page in TOOL_PAGES)

    b64, width, height = extract_first_frame_png_b64(synthetic_video)
    assert (width, height) == (320, 240)
    raw = base64.b64decode(b64)
    assert raw.startswith(b"\x89PNG")

    safe_path = safe_zone_output_path("cam 01", out_dir=tmp_path, filename="../../evil_cam")
    assert safe_path.parent == tmp_path.resolve()
    assert safe_path.name == "evil_cam.yaml"


def test_build_zones_file_from_raw_validates_and_renders(
    synthetic_video: Path, tmp_path: Path
) -> None:
    zones_file = build_zones_file_from_raw(
        camera_id="cam_test",
        resolution=(320, 240),
        raw_zones=[
            {
                "id": "zone_1",
                "name": "Zone 1",
                "kind": "work_area",
                "emit_entry": True,
                "polygon": [[20.0, 20.0], [180.0, 20.0], [180.0, 200.0], [20.0, 200.0]],
            },
            {
                "id": "restricted_1",
                "name": "Restricted 1",
                "kind": "restricted",
                "emit_entry": False,
                "polygon": [[200.0, 40.0], [300.0, 40.0], [300.0, 220.0], [200.0, 220.0]],
            },
        ],
    )
    assert len(zones_file.zones) == 2
    assert zones_file.zones[1].kind is ZoneKind.RESTRICTED
    assert next_zone_id_and_name(zones_file.zones, ZoneKind.RESTRICTED) == (
        "restricted_2",
        "Restricted 2",
    )

    out_yaml = tmp_path / "cam_test.yaml"
    write_zones_file(out_yaml, zones_file)
    reloaded = read_zones_file(out_yaml)
    assert reloaded == zones_file

    preview = render_zones_preview_rgb(synthetic_video, reloaded.zones)
    assert preview.shape == (240, 320, 3)

    # Self-intersecting polygon is rejected cleanly.
    with pytest.raises(ZoneError):
        build_zones_file_from_raw(
            camera_id="cam_test",
            resolution=(320, 240),
            raw_zones=[
                {
                    "id": "bad",
                    "kind": "work_area",
                    "polygon": [[10.0, 10.0], [100.0, 100.0], [100.0, 10.0], [10.0, 100.0]],
                }
            ],
        )


def test_draw_zones_apptest_mounts_canvas_and_saves_yaml(
    synthetic_video: Path,
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()

    saved_dest = tmp_path / "configs" / "zones" / "cam_ui.yaml"
    saved_dest.parent.mkdir(parents=True, exist_ok=True)
    seed_zones = zones_to_serializable(
        [
            Zone(
                id="zone_1",
                name="Zone 1",
                camera_id="cam_ui",
                resolution=(320, 240),
                polygon=[(20.0, 20.0), (140.0, 20.0), (140.0, 180.0), (20.0, 180.0)],
                kind=ZoneKind.WORK_AREA,
            )
        ]
    )

    monkeypatch.setattr(
        "lumen.dashboard.zone_editor.discover_source_videos",
        lambda *_args, **_kwargs: [],
    )
    try:
        empty_at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        empty_at = empty_at.switch_page("app_pages/draw_zones.py").run(timeout=60)
        assert not empty_at.exception
        assert "No video selected" in " ".join(el.value for el in empty_at.html)

        monkeypatch.setattr(
            "lumen.dashboard.upload_runner.get_settings",
            lambda: get_settings().model_copy(update={"output_dir": tmp_path}),
        )
        raw_root = upload_runner.default_uploads_dir()
        raw_root.mkdir(mode=0o700)
        lab_upload = raw_root / "sample.avi"
        lab_upload.write_bytes(synthetic_video.read_bytes())
        monkeypatch.setattr(
            "lumen.dashboard.zone_editor.safe_zone_output_path",
            lambda *_args, **_kwargs: saved_dest,
        )
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at.session_state["draw_zones_upload_path"] = str(lab_upload)
        at = at.switch_page("app_pages/draw_zones.py").run(timeout=60)
        assert not at.exception
        assert any(el.label == "Save Zones YAML" for el in at.button)

        cam_input = next(t for t in at.text_input if t.key == "draw_zones_camera_id")
        at = cam_input.set_value("cam_ui").run(timeout=60)
        at.session_state["draw_zones_seed_zones"] = seed_zones
        at = at.run(timeout=60)
        save_btn = next(b for b in at.button if b.key == "draw_zones_save_btn")
        at = save_btn.click().run(timeout=60)
        assert not at.exception
        assert saved_dest.is_file()
        written = read_zones_file(saved_dest)
        assert written.camera_id == "cam_ui"
        assert written.resolution == (320, 240)
        assert len(written.zones) == 1
    finally:
        get_settings.cache_clear()
