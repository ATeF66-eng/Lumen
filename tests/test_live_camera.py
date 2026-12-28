"""Bounded capture timing, genuine event delivery contracts, and media authorization."""

from __future__ import annotations

import asyncio
import errno
import subprocess
from argparse import ArgumentTypeError
from base64 import b64encode
from datetime import timedelta
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import httpx2 as httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from starlette.applications import Starlette
from streamlit.testing.v1 import AppTest

from lumen.api import create_app
from lumen.auth import AuthService, Role
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.cli_auth import _cli_actor
from lumen.config import Settings
from lumen.dashboard import live_media
from lumen.dashboard.app_pages import live_monitoring
from lumen.evidence.writer import AnnotationWriter
from lumen.ingestion.live import CapturedFrame, LatestFrameBuffer, LiveReader
from lumen.live_stream import CONTENT_TYPE, mjpeg_frames
from lumen.live_worker import EventDelivery, _configuration, _live_target_fps
from lumen.schemas import ModelInfo, ReviewStatus, RunStatus, TimestampSource
from lumen.storage import StorageError
from lumen.storage.models import LiveEventReceiptRow
from tests.helpers import make_event, make_manifest


@pytest.mark.parametrize("rate", ["0", "-1", "121", "nan", "inf", "invalid"])
def test_live_target_fps_rejects_invalid_rates(rate):
    with pytest.raises(ArgumentTypeError):
        _live_target_fps(rate)


@pytest.mark.parametrize("rate", ["6", "10", "12"])
def test_live_target_fps_only_overrides_live_ingestion(rate, tmp_path):
    for name in ("yolo11n.pt", "yolo11n-pose.pt"):
        (tmp_path / name).touch()
    path = Path("configs/default.yaml")
    baseline = _configuration(path, tmp_path, "cuda:0")
    trial = _configuration(path, tmp_path, "cuda:0", live_target_fps=_live_target_fps(rate))

    assert baseline.config.ingestion.target_fps == 5
    expected = baseline.config.model_dump()
    expected["ingestion"]["target_fps"] = float(rate)
    assert trial.config.model_dump() == expected
    assert trial.config_hash != baseline.config_hash


def test_latest_frame_overwrites_and_wakes_independent_readers():
    buffer = LatestFrameBuffer[int]()
    buffer.publish(1)
    buffer.publish(2)
    assert buffer.wait(0, 0) == (2, 2)
    assert buffer.wait(1, 0) == (2, 2)

    started = ThreadEvent()
    result = []

    def wait():
        started.set()
        result.append(buffer.wait(2, 5))

    reader = Thread(target=wait)
    reader.start()
    assert started.wait(1)
    buffer.close()
    reader.join(1)
    assert not reader.is_alive()
    assert result == [None]
    buffer.publish(3)
    assert buffer.wait(0, 0) is None


def test_live_timestamps_follow_capture_clock():
    camera = SimpleNamespace(stop=ThreadEvent(), frames=LatestFrameBuffer())
    image = np.zeros((24, 32, 3), np.uint8)
    start = monotonic() - 0.5
    frame = CapturedFrame(image, start, 30, 1)
    camera.frames.publish(frame)
    reader = LiveReader(camera, (1, frame), "live://camera/cam01")
    samples = reader.iter_sampled(10, 16, 2)
    first = next(samples)
    camera.frames.publish(CapturedFrame(image, start + 0.19, 30, 1))
    camera.frames.publish(CapturedFrame(image, start + 0.31, 30, 1))
    last = next(samples)
    assert first.video_time_s == 0
    assert last.video_time_s == pytest.approx(0.31)
    assert last.inference_size == (16, 12)
    assert list(samples) == []
    assert reader.termination_reason == "processing_limit"


def test_live_api_requires_scoped_credential_and_persists_incrementally(repository, tmp_path, monkeypatch):
    settings = Settings(
        demo_mode="normal", live_ingestion_enabled=True, auth_enabled=True,
        auth_secret="test-signing-secret-with-enough-characters",
        database_url=repository.database_url, output_dir=tmp_path / "media",
    )
    auth = AuthService(repository.database, settings)
    auth.bootstrap_admin(username="admin", password="AdminPassword!123")
    engineer = auth.create_user(username="engineer", password="EngineerPassword!123", role=Role.ENGINEER)
    viewer = auth.create_user(username="viewer", password="ViewerPassword!123", role=Role.VIEWER)
    key_record, write_key = auth.create_api_key(
        user_id=engineer.user_id, name="camera", actor=_cli_actor(), scopes=[Permission.RUNS_WRITE],
    )
    _, read_key = auth.create_api_key(user_id=viewer.user_id, name="view", actor=_cli_actor())
    second_record, second_key = auth.create_api_key(
        user_id=engineer.user_id, name="second camera key", actor=_cli_actor(),
        scopes=[Permission.RUNS_WRITE],
    )
    settings = settings.model_copy(update={"live_worker_camera_keys": {
        key_record.key_id: "cam01", second_record.key_id: "cam01",
    }})
    app = create_app(settings=settings, repository=repository, auth_service=auth)
    client = TestClient(app)
    headers = {"X-API-Key": write_key}
    run_id = "live_" + "1" * 32
    event_id = f"evt_{run_id}_0001"
    start = f"/live/runs/{run_id}/start"
    events = f"/live/runs/{run_id}/events"
    finish = f"/live/runs/{run_id}/finish"
    model = ModelInfo(name="yolo11n.pt", backend="ultralytics", device="cuda:0", version="test")
    manifest = make_manifest(run_id=run_id, status=RunStatus.RUNNING).model_copy(update={
        "video_path": "live://camera/cam01", "device": "cuda:0", "models": [model],
        "processed_frames": 0, "timestamp_source": TimestampSource.CLI,
    })
    body = manifest.model_dump(mode="json")
    assert client.post("/runs", headers=headers, json=body).status_code == 403
    assert client.get("/auth/me", headers=headers).status_code == 403
    assert repository.get_run(run_id) is None
    assert client.put(start, json=body).status_code == 401
    assert client.put(start, headers={"X-API-Key": read_key}, json=body).status_code == 403
    off = create_app(settings=settings.model_copy(update={"live_ingestion_enabled": False}),
                     repository=repository, auth_service=auth)
    assert TestClient(off).put(start, headers=headers, json=body).status_code == 404
    assert client.put(start, headers=headers, json=body).status_code == 204
    assert client.put(start, headers=headers, json=body).status_code == 204
    other = {"X-API-Key": second_key}
    assert client.put(start, headers=other, json=body).status_code == 409
    assert client.put(start, headers=headers, json={
        **body, "camera_id": "cam02", "video_path": "live://camera/cam02",
    }).status_code == 422
    assert repository.get_run(run_id).manifest.status == RunStatus.RUNNING

    # Repeat start to exercise the duplicate-run lookups as well as the initial save.
    for endpoint, method, request_body, error_type in (
        (start, "save_run", body, StorageError),
        (start, "get_run", body, SQLAlchemyError),
        (start, "live_run_key", body, StorageError),
        (events, "live_run_key", {}, SQLAlchemyError),
        (finish, "finish_live_run", {**body, "status": "completed"}, StorageError),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(repository, method, Mock(side_effect=error_type("sentinel_db")))
            response = client.put(endpoint, headers=headers, json=request_body)
        assert response.status_code == 503
        assert response.json() == {"detail": "live event persistence unavailable"}
        assert response.headers["X-Request-ID"]

    clip = f"clips/{event_id}.mp4"
    keyframe = f"keyframes/{event_id}_start.jpg"
    image = np.zeros((32, 48, 3), np.uint8)
    local_clip = tmp_path / "test.mp4"
    with AnnotationWriter(local_clip, (48, 32), 5) as writer:
        writer.write(image)
    ok, jpeg = cv2.imencode(".jpg", image)
    assert ok

    event = make_event(
        event_id=event_id, run_id=run_id, clip_path=clip, keyframe_paths=(keyframe,),
    )
    event = event.model_copy(update={
        "model_info": [model], "timestamp_source": TimestampSource.CLI,
        "evidence": event.evidence.model_copy(update={"frame_count": 1}),
    })
    payload = {
        "event": event.model_dump(mode="json"),
        "files": {clip: b64encode(local_clip.read_bytes()).decode(),
                  keyframe: b64encode(jpeg.tobytes()).decode()},
    }
    training = {"training_frames": [{"path": "training/frame.jpg", "frame_index": 0}]}
    assert client.put(events, headers=headers, json={
        "event": {**payload["event"], "evidence": training}, "files": {},
    }).status_code == 422
    broken = {**payload, "files": {**payload["files"], clip: "c29tZXRoaW5n"}}
    assert client.put(events, headers=headers, json=broken).status_code == 422
    # A corrupt file with an MP4 signature reaches ffprobe and produces stderr.
    corrupt_mp4 = b64encode(b"\x00\x00\x00\x14ftypisom").decode()
    response = client.put(events, headers=headers, json={
        **payload, "files": {**payload["files"], clip: corrupt_mp4},
    })
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid live event or evidence content"}
    for invalid_jpeg in (b"invalid", b"invalid\xff\xd9"):
        broken["files"] = {**payload["files"], keyframe: b64encode(invalid_jpeg).decode()}
        assert client.put(events, headers=headers, json=broken).status_code == 422
    broken["event"] = {**payload["event"], "evidence": {"clip_path": "../bad.mp4"}}
    assert client.put(events, headers=headers, json=broken).status_code == 422
    broken["event"] = {**payload["event"], "model_info": [model.model_copy(
        update={"backend": "fake"},
    ).model_dump(mode="json")]}
    assert client.put(events, headers=headers, json=broken).status_code == 422
    assert repository.get_event(event_id) is None

    assert client.put(events, headers=other, json=payload).status_code == 409
    for field, value in (
        ("camera_id", "cam02"), ("run_id", "live_" + "2" * 32),
        ("start_timestamp", "2026-05-01T07:59:59Z"),
    ):
        assert client.put(events, headers=headers, json={
            **payload, "event": {**payload["event"], field: value},
        }).status_code in {409, 422}

    run_subprocess = subprocess.run
    for tool, error, status_code in (
        ("ffprobe", FileNotFoundError(2, "internal launch diagnostic", "/internal/bin/ffprobe"), 503),
        ("ffmpeg", FileNotFoundError(2, "internal launch diagnostic", "/internal/bin/ffmpeg"), 503),
        ("ffprobe", subprocess.TimeoutExpired("ffprobe", 5), 503),
        ("ffmpeg", subprocess.TimeoutExpired("ffmpeg", 12), 503),
        ("ffmpeg", subprocess.CalledProcessError(1, "ffmpeg"), 422),
    ):
        intercepted: list[str] = []

        def fail_binary(args, *, binary=tool, failure=error, seen=intercepted, **kwargs):
            if args[0] == binary:
                seen.append(args[0])
                raise failure
            return run_subprocess(args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", fail_binary)
            response = client.put(events, headers=headers, json=payload)
        assert intercepted == [tool]
        assert response.status_code == status_code
        detail = (
            "live evidence validation unavailable" if status_code == 503
            else "invalid live event or evidence content"
        )
        assert response.json() == {"detail": detail}
        assert repository.get_event(event_id) is None
        with repository.database.session() as session:
            assert session.get(LiveEventReceiptRow, event_id) is None
        assert not (settings.output_dir / run_id / clip).exists()

    for stdout in (
        b'null',
        b'{"streams":null,"format":{}}',
        b'{"streams":[null],"format":{}}',
        b'{"streams":[{}],"format":null}',
        b'{"streams":[{"width":null}],"format":{}}',
    ):
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", Mock(return_value=SimpleNamespace(stdout=stdout)))
            response = client.put(events, headers=headers, json=payload)
        assert response.status_code == 422
        assert response.json() == {"detail": "invalid live event or evidence content"}

    for operation, failure in (
        ("lumen.api.live.TemporaryDirectory", PermissionError("sentinel_directory")),
        ("pathlib.Path.write_bytes", OSError(errno.ENOSPC, "sentinel_disk")),
        ("lumen.storage.secure_files.os.replace", PermissionError("sentinel_publish")),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(operation, Mock(side_effect=failure))
            response = client.put(events, headers=headers, json=payload)
        assert response.status_code == 503
        assert response.json() == {"detail": "live evidence storage unavailable"}
        assert repository.get_event(event_id) is None
        assert not (settings.output_dir / run_id / clip).exists()

    def fail(event, output_dir, key_id, digest, publish):
        publication = publish()
        if publication is not None:
            publication.rollback()
            publication.close()
        raise StorageError("temporary commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(repository, "append_live_event", fail)
        assert client.put(events, headers=headers, json=payload).status_code == 503
    assert repository.recent_live_events() == []
    assert client.put(events, headers=headers, json=payload).status_code == 204
    assert repository.get_event(event_id) == event
    assert repository.recent_live_events() == [event]
    stored_clip_path = repository.resolve_clip_path(repository.get_clip(event_id))
    assert stored_clip_path.is_file()
    _, other_jpeg = cv2.imencode(".jpg", np.full_like(image, 127))
    assert client.put(events, headers=headers, json={
        **payload,
        "files": {**payload["files"], keyframe: b64encode(other_jpeg.tobytes()).decode()},
    }).status_code == 409
    repository.review_event(event_id, review_status=ReviewStatus.CONFIRMED, note="Verified",
                            actor="reviewer")
    assert client.put(events, headers=headers, json=payload).status_code == 204
    body.update(status="completed", processed_frames=25)
    assert client.put(finish, headers=other, json=body).status_code == 409
    assert client.put(finish, headers=headers, json=body).status_code == 204
    assert client.put(events, headers=headers, json=payload).status_code == 204
    assert [item.review_status for item in repository.recent_live_events()] == [ReviewStatus.CONFIRMED]
    assert repository.get_run(run_id).manifest.status == RunStatus.COMPLETED
    assert repository.get_event(event_id).review_status == ReviewStatus.CONFIRMED
    assert len(repository.list_audit(event_id)) == 1

    repository.save_run(make_manifest(run_id="demo", camera_id="demo-only"), tmp_path / "demo", events=[
        make_event(event_id="synthetic", run_id="demo", camera_id="demo-only"),
    ])
    monkeypatch.setattr(live_monitoring, "enforce_dashboard_auth", lambda: AuthContext(
        user_id=engineer.user_id, username="engineer", display_name="Engineer", role=Role.ENGINEER,
        permissions=frozenset({Permission.EVENTS_READ}), auth_method="session", actor_label="test",
    ))
    monkeypatch.setattr(live_monitoring.st, "switch_page", lambda path: None)
    app_test = AppTest.from_string(
        "from lumen.dashboard.app_pages.live_monitoring import render_live_alerts\n"
        "from lumen.storage import Repository\n"
        f"render_live_alerts(Repository.from_url({repository.database_url!r}))\n"
    ).run()
    assert not app_test.exception
    assert len(app_test.button) == 1
    caption, = [item.value for item in app_test.caption if "severity" in item.value]
    assert "cam01" in caption and "Confirmed" in caption and "Evidence available" in caption
    assert "demo-only" not in caption
    app_test.button(key=f"live_alert_{event_id}").click().run()
    assert app_test.session_state["overview_review_target"] == (run_id, event_id)
    assert len(app_test.button) == 1

    repository.purge(older_than_days=1, now=event.start_timestamp + timedelta(days=2))
    assert not stored_clip_path.exists()
    assert client.put(events, headers=headers, json=payload).status_code == 204
    assert repository.get_event(event_id) is None
    assert repository.recent_live_events() == []
    assert not stored_clip_path.exists()


def test_live_event_commit_failure_removes_published_evidence(repository, tmp_path, monkeypatch):
    from contextlib import contextmanager

    initial = make_manifest(status=RunStatus.RUNNING).model_copy(
        update={"timestamp_source": TimestampSource.CLI},
    )
    event = make_event().model_copy(update={
        "timestamp_source": TimestampSource.CLI, "model_info": initial.models,
    })
    repository.save_run(initial, tmp_path, live_key_id="camera-key")
    original_transaction = repository.database.write_session
    clip = tmp_path / "staged-evidence.mp4"

    @contextmanager
    def failed_commit():
        with original_transaction() as session:
            yield session
            raise StorageError("simulated database commit failure")

    def publish():
        import os

        from lumen.storage.secure_files import PublishedEntry, PublishedEvidence

        clip.write_bytes(b"test clip")
        dir_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        info = os.lstat(clip.name, dir_fd=dir_fd)
        return PublishedEvidence(
            [PublishedEntry(dir_fd, clip.name, info.st_dev, info.st_ino, info.st_size)],
            [dir_fd],
        )

    monkeypatch.setattr(repository.database, "write_session", failed_commit)
    with pytest.raises(StorageError, match="simulated database commit failure"):
        repository.append_live_event(event, tmp_path, "camera-key", "digest", publish)
    assert repository.get_event(event.event_id) is None
    assert not clip.exists()


def test_recorded_live_frames_keep_capture_time_when_inference_skips():
    from lumen.evidence.writer import LiveRecordingTimeline

    recorded = []
    timeline = LiveRecordingTimeline(10, recorded.append)
    for stamp, value in ((0.0, 1), (0.1, 2), (0.3, 3), (0.31, 4), (0.5, 5)):
        timeline.write(np.full((1, 1, 3), value, np.uint8), stamp)
    assert [int(frame[0, 0, 0]) for frame in recorded] == [1, 2, 2, 3, 3, 5]


def test_delivery_replays_journal_after_restart(tmp_path):
    segment = tmp_path / "run-recovery"
    segment.mkdir()
    initial = make_manifest(status=RunStatus.RUNNING)
    calls = []

    class Client:
        available = False

        def put(self, path, **kwargs):
            calls.append(path.rsplit("/", 1)[-1])
            return SimpleNamespace(status_code=204 if self.available else 503)

    client = Client()
    with EventDelivery(client, tmp_path) as delivery:
        delivery.register(segment, initial)
        delivery.enqueue(segment, make_event(event_id="evt-retry"))
        deadline = monotonic() + 3
        while delivery.health()["delivery"] != "retrying" and monotonic() < deadline:
            sleep(0.02)
        assert delivery.health() == {"delivery": "retrying", "pending": 1}
    assert list((segment / ".delivery").glob("event-*.json"))

    client.available = True
    calls.clear()
    with EventDelivery(client, tmp_path):
        deadline = monotonic() + 4
        while segment.exists() and monotonic() < deadline:
            sleep(0.02)
    assert not segment.exists()
    assert calls == ["start", "events", "finish"]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_live_media_proof_default_off_reconnect_and_disconnect(monkeypatch, anyio_backend):
    settings = Settings(demo_mode="normal")
    monkeypatch.setattr(live_media, "get_settings", lambda: settings)
    monkeypatch.setattr(live_media, "media_session_status", lambda _, **kw: 204)
    route = live_media.enable_live_media_route()
    assert live_media.issue_live_media("session-token") is None
    settings = settings.model_copy(update={
        "dashboard_live_stream_enabled": True,
        "development_external_transfer": True,
        "live_stream_upstream_url": "http://worker/video",
        "live_stream_upstream_token": Settings(
            live_stream_upstream_token="test-token",
        ).live_stream_upstream_token,
    })
    url, proof = live_media.issue_live_media("session-token")
    app = Starlette(routes=[route])
    real_client = httpx.AsyncClient
    released = set()
    connections = []

    class Upstream(httpx.AsyncByteStream):
        def __init__(self, data):
            self.data = data

        async def __aiter__(self):
            yield self.data
            if self.data == b"reconnected":
                await asyncio.Future()

        async def aclose(self):
            released.add(self.data)

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-token"
        data = b"reconnected" if connections else b"initial"
        connections.append(data)
        return httpx.Response(200, headers={"content-type": CONTENT_TYPE}, stream=Upstream(data))

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(
        transport=httpx.MockTransport(respond), **kw,
    ))
    async with real_client(
        transport=httpx.ASGITransport(app=app), base_url="https://dashboard.test",
    ) as client:
        assert (await client.get(url)).status_code == 401
        assert (await client.head(url)).status_code == 401
        assert (await client.get(url, headers={"Range": "bytes=0-15"})).status_code == 401
        monkeypatch.setattr(live_media, "media_session_status", lambda _, **kw: 403)
        headers = {"Authorization": f"Bearer {proof}"}
        assert (await client.post(url, headers=headers)).status_code == 403
        monkeypatch.setattr(live_media, "media_session_status", lambda _, **kw: 204)
        exchange = await client.post(url, headers=headers)
        assert exchange.status_code == 204
        assert "HttpOnly" in exchange.headers["set-cookie"]
        assert (await client.head(url)).status_code == 204
        monkeypatch.setattr(live_media, "media_session_status", lambda _, **kw: 401)
        assert (await client.head(url)).status_code == 401
        assert (await client.get(url, headers={"Range": "bytes=0-15"})).status_code == 401
        monkeypatch.setattr(live_media, "media_session_status", lambda _, **kw: 204)

    sent = asyncio.Event()

    async def send(message):
        if message.get("body") == b"reconnected":
            sent.set()

    async def receive():
        await sent.wait()
        return {"type": "http.disconnect"}

    from starlette.types import Scope

    scope: Scope = {
        "type": "http", "method": "GET", "scheme": "https", "path": url,
        "headers": [(b"cookie", f"lumen_live_stream={proof}".encode())],
        "query_string": b"", "server": ("dashboard.test", 443),
        "asgi": {"version": "3.0", "spec_version": "2.3"},
    }
    await asyncio.wait_for(app(scope, receive, send), 2)
    assert connections == [b"initial", b"reconnected"]
    assert released == set(connections)


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_configured_live_media_reports_failed_upstream_with_ingestion_off(monkeypatch, anyio_backend):
    settings = Settings(
        demo_mode="normal", dashboard_live_stream_enabled=True,
        live_stream_upstream_url="http://worker/video", live_stream_upstream_token="test-token",
        live_ingestion_enabled=False, development_external_transfer=True,
    )
    monkeypatch.setattr(live_media, "get_settings", lambda: settings)
    monkeypatch.setattr(live_media, "media_session_status", lambda _, **kw: 204)
    app = Starlette(routes=[live_media.enable_live_media_route()])
    url, proof = live_media.issue_live_media("session-token")
    real_client = httpx.AsyncClient

    def offline(request):
        assert request.headers["Authorization"] == "Bearer test-token"
        raise httpx.ConnectError("worker is offline")

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(
        transport=httpx.MockTransport(offline), **kw,
    ))
    async with real_client(
        transport=httpx.ASGITransport(app=app), base_url="https://dashboard.test",
    ) as browser:
        exchange = await browser.post(url, headers={"Authorization": f"Bearer {proof}"})
        assert exchange.status_code == 204
        assert (await browser.get(url)).status_code == 502
        assert (await browser.get(url, headers={"Range": "bytes=0-15"})).status_code == 502


def test_origin_generator_skips_frames_when_client_lags():
    async def consume():
        frames = LatestFrameBuffer[bytes]()
        generator = mjpeg_frames(frames)
        frames.publish(b"first")
        assert b"first" in await anext(generator)
        frames.publish(b"obsolete")
        frames.publish(b"newest")
        assert b"newest" in await anext(generator)
        frames.close()
        assert [chunk async for chunk in generator] == []

    asyncio.run(consume())
