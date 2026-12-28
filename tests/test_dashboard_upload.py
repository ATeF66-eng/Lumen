"""Tests for dashboard Upload & Run page, helpers, and repository clear_all."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import ConfigError, get_settings, load_config
from lumen.dashboard.pipeline_config import WINDOWS_SAFETY_CONFIG
from lumen.dashboard.registry import TOOL_PAGES, validate_demo_pages
from lumen.dashboard.upload_runner import (
    AUTO_UPLOAD_PRESET,
    default_uploads_dir,
    discover_presets,
    discover_run_configs,
    discover_zone_catalog,
    estimated_upload_samples,
    execute_uploaded_run,
    head_blur_toggle_allowed,
    prepare_uploaded_config,
    probe_uploaded_video,
    sanitize_upload_filename,
)
from lumen.dashboard.usb_camera import _bind_usb_camera, _live_config
from lumen.demo import build_detection_script
from lumen.events.coverage import resolve_run_scope
from lumen.ingestion.usb_camera import CameraDevice
from lumen.ingestion.video import VideoReader
from lumen.perception.fake import FakeDetector
from lumen.pipeline.preflight import configured_capabilities
from lumen.schemas import TimestampSource
from lumen.storage import Repository
from tests.helpers import make_event, seed_run

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"



@pytest.fixture(autouse=True)
def _local_development_media(monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_RAW_UPLOAD", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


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


def test_prepare_uploaded_config_hash_tracks_selected_zones() -> None:
    no_zones, _ = prepare_uploaded_config(
        ROOT / "configs" / "demo.yaml",
        camera_id="hash_cam",
        zones_choice="__none__",
        auto_match_resolution=False,
        head_blur=True,
        repo_root=ROOT,
    )
    demo_zones, _ = prepare_uploaded_config(
        ROOT / "configs" / "demo.yaml",
        camera_id="hash_cam",
        zones_choice=str(ROOT / "configs" / "zones" / "demo.yaml"),
        auto_match_resolution=False,
        head_blur=True,
        repo_root=ROOT,
    )
    assert no_zones.zones is None
    assert demo_zones.zones is not None
    assert demo_zones.zones.camera_id == "hash_cam"
    assert no_zones.config_hash != demo_zones.config_hash


def test_upload_artifact_dir_follows_output_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert default_uploads_dir() == tmp_path.with_name(f"{tmp_path.name}-raw-development")
    finally:
        get_settings.cache_clear()


def test_head_blur_toggle_can_be_locked_for_hosted_deployments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", raising=False)
    assert head_blur_toggle_allowed() is True
    for value in ("0", "false", "NO", "off"):
        monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", value)
        assert head_blur_toggle_allowed() is False
    for value in ("1", "true", "yes", "on"):
        monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", value)
        assert head_blur_toggle_allowed() is True


def test_automatic_default_upload_uses_occlusion_weights_and_disables_local_blur(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "models").mkdir()
    person = tmp_path / "models" / "person_yolo11s_v2.pt"
    for weights in (person, tmp_path / "yolo11n.pt", tmp_path / "yolo11n-pose.pt"):
        weights.touch()
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    monkeypatch.setenv("LUMEN_USB_MODEL_ROOT", str(tmp_path))
    monkeypatch.delenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", raising=False)
    get_settings.cache_clear()
    try:
        config_path = ROOT / "configs" / "default.yaml"
        loaded, _ = prepare_uploaded_config(config_path, preset_name=AUTO_UPLOAD_PRESET, repo_root=ROOT)
        assert loaded.config.perception.detector.model == str(person)
        assert loaded.config.perception.phone_detection.class_names == ["cell phone"]
        blur = loaded.config.evidence.head_blur
        assert not (blur.enabled or blur.apply_to_annotated_video or blur.apply_to_evidence)

        monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
        locked, _ = prepare_uploaded_config(config_path, head_blur=False, repo_root=ROOT)
        blur = locked.config.evidence.head_blur
        assert blur.enabled and blur.apply_to_annotated_video and blur.apply_to_evidence
        assert locked.config.perception.detector.model == "yolo11n.pt"
    finally:
        get_settings.cache_clear()


def test_windows_upload_and_live_share_the_full_safety_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "checkout"
    configs = checkout / "configs"
    configs.mkdir(parents=True)
    path = configs / WINDOWS_SAFETY_CONFIG
    path.write_bytes((ROOT / "configs" / WINDOWS_SAFETY_CONFIG).read_bytes())
    (configs / "default.yaml").touch()
    monkeypatch.setattr("lumen.dashboard.usb_camera._CONFIGS", configs)
    checkpoints = {
        "detector": "models/person_yolo11s_v2.pt",
        "pose": "yolo11n-pose.pt",
        "phone_detection": "models/fpi_phone_yolo11s_v7.pt",
        "ppe": "models/ppe_yolo11s.pt",
        "person_check": "models/yolo11s.pt",
    }
    (tmp_path / "models").mkdir()
    for weight in checkpoints.values():
        (tmp_path / weight).touch()
    monkeypatch.setenv("LUMEN_DASHBOARD_USB_CAMERA", "true")
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    monkeypatch.setenv("LUMEN_USB_MODEL_ROOT", str(tmp_path))
    get_settings.cache_clear()
    try:
        assert discover_run_configs(checkout)[0] == path
        uploaded, _ = prepare_uploaded_config(path, repo_root=checkout)
        live = _live_config()
        assert uploaded.config.perception == live.config.perception
        assert uploaded.config.events == live.config.events
        assert uploaded.config.output.person_only_overlay
        assert live.config.output.person_only_overlay
        assert live.config.output.draw_unconfirmed_phones
        for name, weight in checkpoints.items():
            assert getattr(uploaded.config.perception, name).model == str(tmp_path / weight)
        assert uploaded.config.perception.detector.imgsz == 1024
        assert uploaded.config.perception.ppe.enabled
        assert {rule.value for rule in uploaded.config.events.required_rules} == {
            "possible_phone_use", "possible_missing_ppe",
        }
        assert uploaded.config.events.restricted_zone_entry.enabled
        assert uploaded.config.events.inactivity_candidate.enabled
        assert uploaded.config.events.unexpected_absence.enabled

        (tmp_path / checkpoints["ppe"]).unlink()
        with pytest.raises(ConfigError, match="Missing PPE checkpoint"):
            prepare_uploaded_config(path, repo_root=checkout)
    finally:
        get_settings.cache_clear()


def test_usb_geometry_and_workstation_are_bound_to_the_selected_device(tmp_path: Path) -> None:
    device = CameraDevice("Bench camera", "test-bench")
    camera_id = device.camera_id
    cfg_path = tmp_path / WINDOWS_SAFETY_CONFIG
    cfg_path.write_bytes((ROOT / "configs" / WINDOWS_SAFETY_CONFIG).read_bytes())
    for directory in ("zones", "workstations"):
        (tmp_path / directory).mkdir()
    (tmp_path / "zones" / f"{camera_id}.yaml").write_text(json.dumps({
        "camera_id": camera_id,
        "resolution": [960, 540],
        "zones": [{
            "id": "bench", "name": "Bench", "camera_id": camera_id, "resolution": [960, 540],
            "polygon": [[80, 360], [600, 360], [600, 530], [80, 530]], "kind": "restricted",
        }],
    }), encoding="utf-8")
    (tmp_path / "workstations" / f"{camera_id}.yaml").write_text(json.dumps({
        "id": "bench-a", "name": "Bench A", "camera_id": camera_id, "zone_ids": ["bench"],
        "expected_occupancy": [{"days": ["mon"], "start_time": "06:00", "end_time": "18:00"}],
    }), encoding="utf-8")

    base = load_config(cfg_path)
    bound = _bind_usb_camera(base, device, (960, 540))
    assert bound.zones is not None and bound.zones.camera_id == camera_id
    assert bound.workstations[0].zone_ids == ["bench"]
    assert bound.config.camera.resolution == (960, 540)
    assert bound.config_hash != base.config_hash
    caps = configured_capabilities(bound.config, has_phone_override=False, has_ppe_override=False)
    scope = resolve_run_scope(bound, (960, 540), TimestampSource.CLI, caps)
    assert {"restricted_zone_entry", "unexpected_absence", "inactivity_candidate"} <= {
        item.rule_id.value for item in scope.records if item.readiness == "ready"
    }
    wrong_resolution = _bind_usb_camera(base, device, (1280, 720))
    wrong_scope = resolve_run_scope(wrong_resolution, (1280, 720), TimestampSource.CLI, caps)
    assert wrong_scope.zones is None

    other = _bind_usb_camera(base, CameraDevice("Other", "unconfigured"), (960, 540))
    assert other.zones is None
    assert other.workstations == ()


def test_upload_progress_budget_matches_video_sampling(synthetic_video: Path) -> None:
    metadata = probe_uploaded_video(synthetic_video)
    for target_fps, limit in ((2, None), (5, 3), (30, None)):
        with VideoReader(synthetic_video) as reader:
            samples = list(reader.iter_sampled(target_fps, max_frames=limit))
        assert estimated_upload_samples(metadata, target_fps, limit) == len(samples)


def test_execute_uploaded_run_persists_and_clear_all_resets_db(
    synthetic_video: Path,
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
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
    finally:
        get_settings.cache_clear()


def test_upload_run_apptest_renders_and_clears_database(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_run(repository, tmp_path / "seed-1", [make_event()])
    assert len(repository.list_runs()) == 1

    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    monkeypatch.setenv("LUMEN_DASHBOARD_USB_CAMERA", "true")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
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
        pipeline = next(box for box in at.selectbox if box.key == "upload_config_select")
        assert Path(pipeline.value).name == WINDOWS_SAFETY_CONFIG
        assert all(box.key != "upload_preset_select" for box in at.selectbox)

        chk = next(c for c in at.checkbox if c.key == "upload_confirm_clear_db")
        at = chk.check().run(timeout=60)
        btn = next(b for b in at.button if b.key == "upload_clear_db_btn")
        at = btn.click().run(timeout=60)
        assert not at.exception
        assert repository.list_runs() == []
    finally:
        get_settings.cache_clear()
