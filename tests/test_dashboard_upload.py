"""Tests for dashboard Upload & Run page, helpers, and repository clear_all."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.registry import TOOL_PAGES, validate_demo_pages
from lumen.dashboard.upload_runner import (
    discover_presets,
    discover_run_configs,
    discover_zone_catalog,
    execute_uploaded_run,
    prepare_uploaded_config,
    probe_uploaded_video,
    sanitize_upload_filename,
)
from lumen.demo import build_detection_script
from lumen.perception.fake import FakeDetector
from lumen.storage import Repository
from tests.helpers import make_event, seed_run

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


def test_tool_pages_registry_and_upload_filename_sanitization() -> None:
    assert validate_demo_pages(TOOL_PAGES) == ()
    assert any(page.slug == "upload-run" for page in TOOL_PAGES)
    assert sanitize_upload_filename("../../etc/passwd.exe") == "passwd.mp4"
    assert sanitize_upload_filename("factory/gm 3 clip.mp4") == "gm_3_clip.mp4"
    assert sanitize_upload_filename("clip.avi") == "clip.avi"


def test_discover_configs_and_prepare_auto_skips_mismatched_zones() -> None:
    configs = discover_run_configs(ROOT)
    assert any(p.name == "default.yaml" for p in configs)
    presets = discover_presets(ROOT)
    assert {"fast", "balanced", "accurate"} <= set(presets)
    zones = discover_zone_catalog(ROOT)
    assert any(z.camera_id == "demo-cam" for _, z in zones)

    loaded, notes = prepare_uploaded_config(
        ROOT / "configs" / "demo.yaml",
        camera_id="upload_cam",
        video_resolution=(1280, 720),
        auto_match_resolution=True,
        head_blur=True,
        use_fake_backend=True,
        repo_root=ROOT,
    )
    assert loaded.config.camera.id == "upload_cam"
    assert loaded.config.camera.resolution == (1280, 720)
    assert loaded.zones is None
    assert any("Skipped zones" in note for note in notes)
    assert loaded.config.output.write_db is True
    assert loaded.config.output.annotated_video is True


def test_execute_uploaded_run_persists_and_clear_all_resets_db(
    synthetic_video: Path, repository: Repository, tmp_path: Path
) -> None:
    meta = probe_uploaded_video(synthetic_video)
    assert (meta.width, meta.height) == (320, 240)

    loaded, _ = prepare_uploaded_config(
        ROOT / "configs" / "demo.yaml",
        camera_id="up_cam",
        zones_choice="__none__",
        video_resolution=(meta.width, meta.height),
        use_fake_backend=True,
        repo_root=ROOT,
    )
    result = execute_uploaded_run(
        video_path=synthetic_video,
        loaded_config=loaded,
        repository=repository,
        max_frames=10,
        output_dir=tmp_path / "up_run",
        use_fake_backend=True,
        detector=FakeDetector(build_detection_script()),
    )
    assert result.processed_frames == 10
    assert (tmp_path / "up_run" / "annotated.mp4").is_file()
    assert len(repository.list_runs()) == 1

    deleted = repository.clear_all()
    assert deleted == 1
    assert repository.list_runs() == []
    assert repository.list_events()[1] == 0


def test_upload_run_apptest_renders_and_clears_database(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_run(repository, tmp_path / "seed-1", [make_event()])
    assert len(repository.list_runs()) == 1

    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setattr(
        "lumen.dashboard.demo_data.DEFAULT_DEMO_SESSION_PATH",
        tmp_path / "missing_demo_session.json",
    )
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/upload_run.py").run(timeout=60)
        assert not at.exception
        html_text = " ".join(el.value for el in at.html)
        assert "Upload &amp; Run" in html_text or "Upload & Run" in html_text

        chk = next(c for c in at.checkbox if c.key == "upload_confirm_clear_db")
        at = chk.check().run(timeout=60)
        btn = next(b for b in at.button if b.key == "upload_clear_db_btn")
        at = btn.click().run(timeout=60)
        assert not at.exception
        assert repository.list_runs() == []
    finally:
        get_settings.cache_clear()
