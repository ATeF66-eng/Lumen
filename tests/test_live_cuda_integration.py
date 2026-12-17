"""Opt-in real-model replay through live pipeline callbacks and isolated API storage."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from lumen.api import create_app
from lumen.auth import AuthService, Role
from lumen.auth.rbac import Permission
from lumen.cli_auth import _cli_actor
from lumen.config import Settings, get_settings, with_config
from lumen.evidence.blur import blur_heads
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.video import VideoReader
from lumen.live_worker import LiveApi, _configuration
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    EventStatus,
    EventType,
    RunStatus,
    TimestampSource,
    Zone,
    ZonesFile,
    utcnow,
)


def test_cuda_replay_finalizes_genuine_zone_events_and_evidence(repository, tmp_path, monkeypatch):
    """Use the Ultralytics solutions_ci_demo.mp4 sample and its test polygon."""
    footage = os.getenv("LUMEN_TEST_LIVE_CUDA_VIDEO")
    if not footage:
        pytest.skip("set LUMEN_TEST_LIVE_CUDA_VIDEO to solutions_ci_demo.mp4")
    import torch

    assert torch.cuda.is_available()
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    settings = Settings(
        demo_mode="normal", live_ingestion_enabled=True, auth_enabled=True,
        auth_secret="isolated-cuda-test-signing-secret-0001",
        database_url=repository.database_url, output_dir=tmp_path / "api-output",
    )
    auth = AuthService(repository.database, settings)
    auth.bootstrap_admin(username="admin", password="AdminPassword!123")
    engineer = auth.create_user(username="engineer", password="EngineerPassword!123", role=Role.ENGINEER)
    worker_key, key = auth.create_api_key(
        user_id=engineer.user_id, name="camera", actor=_cli_actor(), scopes=[Permission.RUNS_WRITE],
    )
    settings = settings.model_copy(update={"live_worker_camera_keys": {worker_key.key_id: "cam01"}})
    app = create_app(settings=settings, repository=repository, auth_service=auth)
    client = TestClient(app, headers={"X-API-Key": key})
    camera_id = "cam01"
    source = f"live://camera/{camera_id}"
    config = _configuration(
        Path("configs/default.yaml"),
        Path(os.getenv("LUMEN_TEST_LIVE_WEIGHTS", Path.home() / ".cache/lumen/models")),
        "cuda:0",
    )
    input_config = config.config
    dimensions = (640, 360)
    config = with_config(config, input_config.model_copy(update={
        "camera": input_config.camera.model_copy(update={"resolution": dimensions}),
        "evidence": input_config.evidence.model_copy(update={"pre_roll_s": 0.25, "post_roll_s": 0.25}),
        "ingestion": input_config.ingestion.model_copy(update={"target_fps": 15.0}),
    }), zones=ZonesFile(
        camera_id=camera_id, resolution=dimensions, zones=[
            Zone(
                id="test-area", name="Isolated integration area", camera_id=camera_id,
                resolution=dimensions, polygon=[(0, 0), (390, 0), (390, 359), (0, 359)],
            ),
        ],
    ))
    run_id = f"live_{uuid4().hex}"
    scratch = tmp_path / "worker-output"
    api = LiveApi(client, scratch)
    delivered = []
    confirmed_blur = False
    rendered_frames = 0
    track_ids: set[int] = set()

    class ReplayReader(VideoReader):
        @property
        def metadata(self):
            return replace(super().metadata, path=source)

        def iter_sampled(self, **kwargs):
            for sample in super().iter_sampled(**kwargs):
                self.original = sample.original
                yield sample

    try:
        with ReplayReader(Path(footage)) as reader:
            def frame(image, result):
                nonlocal confirmed_blur, rendered_frames
                rendered_frames += 1
                track_ids.update(d.track_id for d in result.detections
                                 if d.class_name == "person" and d.track_id is not None)
                if track_ids and not confirmed_blur:
                    blurred = blur_heads(
                        reader.original, result.detections, config.config.evidence.head_blur,
                        result.keypoints,
                    )
                    changed = np.any(reader.original != blurred, axis=2)
                    confirmed_blur = bool(np.any(changed & np.all(blurred == image, axis=2)))
                    ok, jpeg = cv2.imencode(".jpg", image)
                    assert ok and cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape == (360, 640, 3)

            def persist(event):
                assert repository.get_run(run_id).manifest.status == RunStatus.RUNNING
                api.event(event)
                assert repository.get_event(event.event_id) == event
                delivered.append((event, rendered_frames))

            result = run_ingestion(
                video_path=source, camera_id=camera_id, loaded_config=config, reader=reader,
                output_dir=scratch, run_id=run_id,
                timestamp_anchor=TimestampAnchor(utcnow(), TimestampSource.CLI),
                on_frame=frame, on_running=api.start, on_live_event=persist,
            )
        api.finish()
        assert track_ids and confirmed_blur and result.processed_frames > 20
        assert any(
            event.event_status == EventStatus.CLOSED and frame_count < result.processed_frames - 1
            for event, frame_count in delivered
        )
        assert {event.event_type for event, _ in delivered} == {EventType.ZONE_ENTRY}
        clips = []
        for event, _ in delivered:
            clip = repository.get_clip(event.event_id)
            if clip is None:
                assert event.evidence.notes and event.evidence.clip_path is None
            else:
                clips.append(clip)
                assert repository.resolve_clip_path(clip).is_file()
        assert clips
        manifest = repository.get_run(run_id).manifest
        assert manifest.status == RunStatus.COMPLETED and manifest.device == "cuda:0"

        monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
        monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(settings.output_dir))
        monkeypatch.setenv("LUMEN_AUTH_ENABLED", "true")
        monkeypatch.setenv("LUMEN_AUTH_SECRET", settings.auth_secret.get_secret_value())
        get_settings.cache_clear()
        app_path = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
        dashboard = AppTest.from_file(str(app_path), default_timeout=20).run()
        dashboard.text_input(key="lumen_auth_username_input").input("engineer")
        dashboard.text_input(key="lumen_auth_password_input").input("EngineerPassword!123")
        dashboard.button(key="lumen_auth_sign_in_btn").click().run()
        dashboard.switch_page("app_pages/live_monitoring.py").run()
        assert not dashboard.exception
        recent = repository.recent_live_events()
        candidate = next(event for event in recent if event.evidence.clip_path is not None)
        assert any(
            all(text in item.value for text in ("cam01", "Pending review", "Evidence available"))
            for item in dashboard.caption
        )
        dashboard.button(key=f"live_alert_{candidate.event_id}").click().run()
        assert not dashboard.exception
        assert dashboard.selectbox(key="event_selector").value == candidate.event_id
    finally:
        get_settings.cache_clear()
