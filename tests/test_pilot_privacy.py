"""Synthetic coverage for the pending pilot's privacy gates."""

from dataclasses import replace
from pathlib import Path
from threading import Event as StopEvent
from unittest.mock import Mock

import cv2
import httpx2 as httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.middleware import Middleware
from typer.testing import CliRunner

from lumen.alerts import AlertError, Telegram, telegram
from lumen.api.app import create_app
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role, permissions_for_role
from lumen.auth.service import AuthenticationError, AuthService
from lumen.cli import app as cli_app
from lumen.config import ConfigError, HeadBlurConfig, Settings, get_settings, load_config
from lumen.dashboard import live_media, upload_runner, zone_editor
from lumen.dashboard.assistant import Assistant, AssistantError
from lumen.dashboard.evidence_media import RetiredEvidenceVideoMiddleware
from lumen.dashboard.usb_session import CameraSession
from lumen.eval.review_training import export_review_training
from lumen.evidence.blur import blur_heads
from lumen.ingestion import stream
from lumen.ingestion.live import CameraCapture
from lumen.ingestion.usb_camera import CameraDevice, UsbCapture
from lumen.ingestion.video import VideoError
from lumen.perception.fake import FakeDetector
from lumen.pipeline import run
from lumen.pipeline.manifest import relative_display_path
from lumen.pipeline.preflight import validate_media_preflight
from lumen.schemas import Detection, DetectionRecord, Event, ModelInfo, RunManifest, RunStatus
from tests.helpers import make_event, make_manifest

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
IDENTIFIER = "W-12547"


def user(role=Role.ADMIN):
    return AuthContext(
        user_id=None, username="test-account", display_name="Test account",
        role=role, permissions=permissions_for_role(role), auth_method="session",
        actor_label="test-account",
    )


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "local")
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "1")
    for flag in (
        "DEVELOPMENT_EXTERNAL_TRANSFER", "DEVELOPMENT_RECORDED_CALIBRATION",
        "DEVELOPMENT_REVIEW_EXPORT", "DEVELOPMENT_RAW_UPLOAD",
    ):
        monkeypatch.delenv(f"LUMEN_{flag}", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_candidate_is_explicit_and_passes_locked_synthetic_preflight(monkeypatch):
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
    candidate = load_config(CONFIGS / "pilot_candidate.yaml").config
    general = load_config(CONFIGS / "final_config.yaml").config
    assert candidate.pilot_candidate
    assert candidate.evidence.head_blur.kernel == 31
    assert not general.pilot_candidate
    assert not general.evidence.head_blur.enabled
    assert candidate.perception.detector == general.perception.detector
    validate_media_preflight(candidate, synthetic_input=True)
    with pytest.raises(ConfigError, match="collection is disabled"):
        validate_media_preflight(candidate)


@pytest.mark.parametrize("field,value", [
    ("enabled", False),
    ("apply_to_annotated_video", False),
    ("apply_to_evidence", False),
    ("kernel", 1),
    ("kernel", 2),
])
def test_stream_privacy_preflight_happens_before_decoder(config_path, field, value, monkeypatch):
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
    loaded = load_config(config_path)
    setattr(loaded.config.evidence.head_blur, field, value)
    factory = Mock(side_effect=AssertionError("decoder opened"))
    with pytest.raises(ConfigError, match="effective head blur"):
        stream.run_stream(
            source="rtsp://test.invalid/synthetic", camera_id="cam01",
            loaded_config=loaded, capture_factory=factory,
        )
    factory.assert_not_called()


def test_raw_inputs_close_before_storage_or_decoder(tmp_path, config_path, monkeypatch):
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
    decoder = Mock(side_effect=AssertionError("decoder opened"))
    monkeypatch.setattr(run, "VideoReader", decoder)
    monkeypatch.setattr(zone_editor, "VideoReader", decoder)
    loaded = load_config(config_path)
    with pytest.raises(ConfigError, match="collection is disabled"):
        run.run_ingestion(
            video_path=tmp_path / "raw.mp4", camera_id="cam01", loaded_config=loaded,
            output_dir=tmp_path / "run",
        )
    with pytest.raises(ConfigError, match="Raw uploads"):
        upload_runner.persist_uploaded_file("raw.mp4", b"synthetic", uploads_dir=tmp_path / "raw")
    with pytest.raises(ConfigError, match="Recorded calibration"):
        zone_editor.extract_first_frame_png_b64(tmp_path / "raw.mp4")
    decoder.assert_not_called()
    assert not (tmp_path / "run").exists()
    assert not (tmp_path / "raw").exists()


def test_locked_native_devices_stop_before_ffmpeg_or_v4l2(monkeypatch, tmp_path):
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
    linux = CameraCapture(Path("/dev/video999"), StopEvent(), tmp_path / "locks")
    windows = UsbCapture(CameraDevice("Synthetic", "test"), StopEvent())
    for capture in (linux, windows):
        with pytest.raises(VideoError, match="capture is disabled"):
            capture.__enter__()
    assert not (tmp_path / "locks").exists()


def test_locked_historical_clip_and_browser_upload_are_unavailable(repository, tmp_path, monkeypatch):
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
    clip = tmp_path / "clips" / "old.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"synthetic historical placeholder")
    repository.save_run(
        make_manifest(), tmp_path,
        events=[make_event(clip_path="clips/old.mp4")],
    )
    settings = Settings(
        _env_file=None, demo_mode="normal", api_key="synthetic-api-key", output_dir=tmp_path,
        database_url=repository.database_url,
    )
    app = create_app(settings=settings, repository=repository)
    with TestClient(app) as client:
        headers = {"X-API-Key": "synthetic-api-key"}
        response = client.get("/runs", headers=headers)
        assert response.status_code == 200
        assert response.json()[0]["video_path"] == "recording://withheld"
        clip_id = repository.get_clip("event-1").clip_id
        assert client.get(f"/clips/{clip_id}", headers=headers).status_code == 404
    dashboard = Starlette(middleware=[Middleware(RetiredEvidenceVideoMiddleware)])
    with TestClient(dashboard) as browser:
        assert browser.put("/_stcore/upload_file/session/file", content=b"raw").status_code == 404
        assert browser.get("/media/old-calibration.png").status_code == 401
    assert clip.read_bytes() == b"synthetic historical placeholder"


def test_legacy_upload_cannot_be_served_as_a_clip(repository, tmp_path):
    uploads = tmp_path / "uploads"
    path = uploads / "original.mp4"
    uploads.mkdir()
    path.write_bytes(b"synthetic original placeholder")
    repository.save_run(
        make_manifest(), uploads,
        events=[make_event(clip_path=path.name)],
    )
    settings = Settings(
        _env_file=None, demo_mode="normal", api_key="synthetic-api-key",
        output_dir=tmp_path, database_url=repository.database_url,
    )
    assert settings.is_raw_upload_path(path)
    assert settings.is_raw_upload_path(settings.development_upload_dir / path.name)
    app = create_app(settings=settings, repository=repository)
    clip_id = repository.get_clip("event-1").clip_id
    with TestClient(app) as client:
        headers = {"X-API-Key": "synthetic-api-key"}
        assert client.get(f"/clips/{clip_id}", headers=headers).status_code == 404
    assert path.read_bytes() == b"synthetic original placeholder"


def test_custodian_scope_and_revocation_keep_calibration_closed(repository, tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, demo_mode="normal", auth_enabled=True,
        auth_secret="synthetic-only-session-secret" * 2,
    )
    service = AuthService(repository.database, settings)
    monkeypatch.setattr("lumen.dashboard.auth.get_dashboard_auth_service", lambda: service)
    assigned = CameraDevice("Synthetic first camera", "cam01")
    unassigned = CameraDevice("Synthetic second camera", "cam02")
    created = service.create_user(
        username="custodian", display_name="Synthetic Custodian",
        password="Synthetic-test-password-42!", role=Role.RAW_CUSTODIAN,
        actor=user(),
    )
    service.set_camera_grants(created.user_id, [assigned.camera_id], actor=user())
    session = service.authenticate_password(
        identifier="custodian", password="Synthetic-test-password-42!", auth_method="dashboard",
    )
    account = service.validate_session_token(session.token)
    assert account.can(Permission.RAW_MEDIA_READ)
    assert account.can_access_camera(assigned.camera_id)
    assert not account.can_access_camera(unassigned.camera_id)
    camera = CameraSession()
    for role in (Role.VIEWER, Role.REVIEWER, Role.ENGINEER, Role.ADMIN):
        assert Permission.RAW_MEDIA_READ not in permissions_for_role(role)
        with pytest.raises(PermissionError, match="requires raw_media:read"):
            camera.capture_calibration_frame(user(role), assigned)
    with pytest.raises(PermissionError, match="Camera access denied"):
        camera.capture_calibration_frame(account, unassigned)
    with pytest.raises(PermissionError, match="pending owner approval"):
        camera.capture_calibration_frame(account, assigned)
    audits = service.audit.list_events(action="raw.calibration", actor_user_id=created.user_id)
    assert {entry.target_id for entry in audits} == {assigned.camera_id, unassigned.camera_id}
    assert all(entry.outcome == "denied" for entry in audits)
    service.set_camera_grants(created.user_id, [], actor=user())
    assert not service.validate_session_token(session.token).can_access_camera(assigned.camera_id)
    service.revoke_session_by_id(account.session_id, actor=user())
    with pytest.raises(AuthenticationError):
        service.validate_session_token(session.token)
    with pytest.raises(PermissionError, match="Review exports are disabled"):
        export_review_training(repository, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_cli_review_export_requires_a_current_named_export_scope(repository, tmp_path, monkeypatch):
    monkeypatch.setenv("LUMEN_DEVELOPMENT_REVIEW_EXPORT", "1")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    service = AuthService(repository.database, get_settings())
    admin = service.create_user(
        username="lab-exporter", display_name="Synthetic Lab Exporter",
        password="Only-a-synthetic-password-42", role=Role.ADMIN, actor=user(),
    )
    actor = replace(user(), user_id=admin.user_id)
    _, read_key = service.create_api_key(
        user_id=admin.user_id, name="read only", actor=actor, scopes=[Permission.RUNS_READ],
    )
    export_record, export_key = service.create_api_key(
        user_id=admin.user_id, name="review export", actor=actor, scopes=[Permission.REVIEW_EXPORT],
    )
    destination = tmp_path / "export"
    command = ["data", "export-reviews", "--out", str(destination)]
    runner = CliRunner()
    for key in ("", read_key):
        monkeypatch.setenv("LUMEN_REVIEW_EXPORT_API_KEY", key)
        assert runner.invoke(cli_app, command).exit_code == 1
    assert not service.audit.list_events(action="reviews.export_requested")
    monkeypatch.setenv("LUMEN_REVIEW_EXPORT_API_KEY", export_key)
    result = runner.invoke(cli_app, command)
    assert result.exit_code == 0, result.output
    events = service.audit.list_events(action="reviews.export_requested")
    assert len(events) == 1 and events[0].actor_user_id == admin.user_id
    service.revoke_api_key(export_record.key_id, actor=actor)
    assert runner.invoke(cli_app, command).exit_code == 1
    assert not destination.exists()


def _synthetic_config(tmp_path, payload, camera_id):
    payload["pilot_candidate"] = True
    payload["camera"]["id"] = camera_id
    payload["output"]["annotated_video"] = True
    payload["ingestion"]["max_inference_width"] = 0
    zones = tmp_path / f"{camera_id}-zones.yaml"
    zones.write_text(yaml.safe_dump({
        "camera_id": camera_id, "resolution": [320, 240], "zones": [{
            "id": "assembly", "name": "Assembly", "camera_id": camera_id,
            "resolution": [320, 240], "kind": "station",
            "polygon": [[0, 190], [120, 190], [120, 240], [0, 240]],
        }],
    }))
    payload["context"]["zones_file"] = zones.name
    config = tmp_path / f"{camera_id}.yaml"
    config.write_text(yaml.safe_dump(payload))
    return load_config(config)


def test_two_cameras_publish_both_blurred_sinks_without_linkable_tag(
    tmp_path, config_copy, synthetic_video, monkeypatch,
):
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0")
    registry = Mock(side_effect=AssertionError("tag registry opened"))
    monkeypatch.setattr(run, "_registered_tags", registry)
    original = cv2.GaussianBlur
    applied = Mock(side_effect=original)
    monkeypatch.setattr(cv2, "GaussianBlur", applied)
    for camera in ("cam01", "cam02"):
        loaded = _synthetic_config(tmp_path, config_copy, camera)
        detector = FakeDetector({i: [Detection(
            class_name="person", class_id=0, confidence=0.95, bbox=(38, 135, 65, 215),
            worker_id=IDENTIFIER, model=ModelInfo(name="synthetic", backend="fake"),
        )] for i in range(30)})
        frames = Mock()
        before = applied.call_count
        result = run.run_ingestion(
            video_path=synthetic_video, camera_id=camera, loaded_config=loaded,
            output_dir=tmp_path / camera, probe_container=False, synthetic_input=True,
            worker_tags={7: IDENTIFIER}, detector=detector, on_frame=frames,
        )
        assert frames.call_count == result.processed_frames
        assert applied.call_count - before > result.processed_frames
        assert all(
            DetectionRecord.model_validate_json(line).worker_id is None
            for line in result.detections_path.read_text().splitlines()
        )
        events = [Event.model_validate_json(line) for line in result.events_path.read_text().splitlines()]
        assert events and all(event.worker is None for event in events)
        for event in events:
            assert event.evidence.keyframe_paths
            assert not event.evidence.training_frames
            for image in event.evidence.keyframe_paths:
                assert cv2.imread(str(result.output_dir / image)) is not None
        for video in ("annotated.mp4", events[0].evidence.clip_path):
            reader = cv2.VideoCapture(str(result.output_dir / video))
            try:
                assert reader.read()[0]
            finally:
                reader.release()
        assert IDENTIFIER not in (result.output_dir / "frames.jsonl").read_text()
    registry.assert_not_called()


def test_blur_failure_does_not_publish_current_frame(
    config_copy, tmp_path, synthetic_video, monkeypatch,
):
    loaded = _synthetic_config(tmp_path, config_copy, "cam01")
    publish = Mock()
    monkeypatch.setattr(cv2, "GaussianBlur", Mock(side_effect=RuntimeError("synthetic blur failure")))
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="synthetic blur failure"):
        run.run_ingestion(
            video_path=synthetic_video, camera_id="cam01", loaded_config=loaded,
            output_dir=output, probe_container=False, synthetic_input=True, on_frame=publish,
        )
    publish.assert_not_called()
    assert not list(output.glob("keyframes/*"))
    assert RunManifest.model_validate_json((output / "manifest.json").read_bytes()).status == RunStatus.FAILED


def test_detector_miss_is_distinct_from_blur_failure():
    image = np.random.default_rng(14).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    assert np.array_equal(blur_heads(image, [], HeadBlurConfig()), image)


def test_disabled_transports_never_receive_credentials_or_payload(repository, monkeypatch):
    settings = Settings(
        _env_file=None, demo_mode="normal", assistant_api_key="test-assistant",
        telegram_bot_token="test-telegram", live_stream_upstream_token="synthetic-stream-token",
        live_stream_upstream_url="https://worker.invalid/a/synthetic-signed-url",
        dashboard_live_stream_enabled=True,
    )
    never = Mock(side_effect=AssertionError("transport called"))
    transport = httpx.MockTransport(never)
    assistant = Assistant(settings, repository, user(), transport=transport)
    with pytest.raises(AssistantError, match="disabled"):
        assistant.ask("worker-id and original-name.mp4", [{"role": "user", "content": "review text"}])
    with pytest.raises(AlertError, match="disabled"):
        Telegram("test-telegram", transport=transport, settings=settings).send(7, "site and camera identifiers")
    assert telegram(settings) is None
    monkeypatch.setattr(live_media, "get_settings", lambda: settings)
    assert live_media.live_delivery_health() is None
    url = "rtsp://user:password@camera.invalid/token/in/path?ticket=secret"
    monkeypatch.setattr(stream.cv2, "VideoCapture", never)
    with pytest.raises(ConfigError, match="Native network decoding is disabled") as denied:
        stream.StreamReader(url)
    assert url not in str(denied.value)
    assert relative_display_path(url) == "stream://redacted"
    never.assert_not_called()


def test_network_metadata_errors_are_redacted_and_release_capture():
    url = "rtsp://user:synthetic-password@camera.invalid/signed/path"
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = RuntimeError(f"native metadata error for {url}")
    with pytest.raises(VideoError, match="^cannot read network stream metadata$") as denied:
        stream.StreamReader(url, capture_factory=lambda _: capture)
    assert url not in str(denied.value)
    capture.release.assert_called_once()
