"""Tests for browser Draw Zones helpers, canvas component mounting, and AppTest flow."""

from __future__ import annotations

import base64
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.context.zones import ZoneError, read_zones_file, write_zones_file
from lumen.dashboard import (
    auth,
    upload_runner,
    usb_panel,
    usb_session,
    zone_canvas_component,
    zone_editor,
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
from lumen.ingestion import usb_camera
from lumen.ingestion.usb_camera import CameraDevice
from lumen.schemas import Zone, ZoneKind
from lumen.storage import Repository

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"
DRAW_ZONES_PATH = APP_PATH.parent / "app_pages" / "draw_zones.py"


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


def test_uploads_are_offered_wherever_the_outputs_are(
    synthetic_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page stores an upload in the folder of the settings, so it has to look for it there too."""
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "elsewhere"))
    get_settings.cache_clear()
    stored = upload_runner.persist_uploaded_file(
        "gate.mp4", synthetic_video.read_bytes(), uploads_dir=upload_runner.default_uploads_dir())
    assert stored.path.resolve() in zone_editor.discover_source_videos(tmp_path / "project")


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
            "lumen.dashboard.zone_editor.discover_source_videos",
            lambda *_args, **_kwargs: [synthetic_video],
        )
        monkeypatch.setattr(
            "lumen.dashboard.zone_editor.safe_zone_output_path",
            lambda *_args, **_kwargs: saved_dest,
        )
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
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


def test_calibration_countdown_opens_camera_before_waiting_and_uses_a_new_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = CameraDevice("Test USB camera", "countdown-test")
    warmup_frame = np.zeros((540, 960, 3), dtype=np.uint8)
    fresh_frame = np.ones_like(warmup_frame)
    steps = []

    def wait(after, timeout):
        steps.append(("wait", after, timeout))
        image = warmup_frame if after == 0 else fresh_frame
        return after + 1, SimpleNamespace(image=image)

    @contextmanager
    def simulated_capture(selected_device, _stop):
        assert selected_device == device
        steps.append("open")
        yield SimpleNamespace(frames=SimpleNamespace(wait=wait))
        steps.append("close")

    monkeypatch.setattr(usb_session, "UsbCapture", simulated_capture)
    monkeypatch.setattr(usb_session, "sleep", lambda seconds: steps.append(("sleep", seconds)))

    result = usb_session.CameraSession().capture_calibration_frame(
        _cli_actor(), device, on_countdown=steps.append,
    )
    assert result is fresh_frame
    assert steps == [
        "open", 5, ("sleep", 1), 4, ("sleep", 1), 3, ("sleep", 1), 2, ("sleep", 1),
        1, ("sleep", 1), 0, ("wait", 0, 0), ("wait", 1, 6), "close",
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="The Windows camera editor uses DirectShow")
def test_draw_zones_keeps_the_captured_frame_across_page_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = CameraDevice("Test USB camera", "native-test")
    zones_dir = tmp_path / "configs" / "zones"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    monkeypatch.setenv("LUMEN_DASHBOARD_USB_CAMERA", "true")
    monkeypatch.setattr(auth, "require_dashboard_access", lambda *args, **kwargs: _cli_actor())
    monkeypatch.setattr(auth, "get_dashboard_auth_service", lambda: None)
    monkeypatch.setattr(usb_camera, "list_cameras", lambda: (device,))
    monkeypatch.setattr(upload_runner, "find_repo_root", lambda: tmp_path)
    monkeypatch.setattr(zone_editor, "discover_source_videos", lambda _root: [])
    monkeypatch.setattr(
        zone_editor,
        "safe_zone_output_path",
        lambda camera_id, filename: zones_dir / f"{camera_id}.yaml",
    )
    captures = []

    def capture(_account, selected_device, *, on_countdown):
        captures.append(selected_device)
        for seconds_left in range(5, -1, -1):
            on_countdown(seconds_left)
        return np.zeros((540, 960, 3), dtype=np.uint8)

    monkeypatch.setattr(
        usb_panel, "_camera_run", lambda: SimpleNamespace(capture_calibration_frame=capture),
    )

    def canvas(**kwargs):
        assert (kwargs["native_w"], kwargs["native_h"]) == (960, 540)
        return {"zones_payload": json.dumps([{
            "id": "restricted_1",
            "name": "Restricted 1",
            "kind": "restricted",
            "polygon": [[75, 380], [330, 380], [330, 530], [75, 530]],
        }])}

    monkeypatch.setattr(zone_canvas_component, "mount_zone_drawer", canvas)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(DRAW_ZONES_PATH)).run()
        at.radio[0].set_value("Live camera").run()
        at.selectbox(key="draw_zones_windows_camera").set_value(device).run()
        at.button(key="draw_zones_capture_frame").click().run()
        assert captures == [device]
        assert not at.exception
        at.run()
        assert not at.exception
        assert any("Frame captured at 960 × 540" in alert.value for alert in at.success)
        at.button(key="draw_zones_save_btn").click().run()
        assert not at.exception
        assert captures == [device]
        saved = read_zones_file(zones_dir / f"{device.camera_id}.yaml")
        assert saved.camera_id == device.camera_id
        assert saved.resolution == (960, 540)
        assert saved.zones[0].kind is ZoneKind.RESTRICTED
    finally:
        get_settings.cache_clear()
