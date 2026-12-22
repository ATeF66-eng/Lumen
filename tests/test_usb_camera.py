"""Windows camera runs, live-rate settings, engines and browser streaming."""

import base64
from concurrent.futures import Future
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from lumen.config import load_config
from lumen.dashboard import usb_camera, usb_media
from lumen.dashboard.usb_session import CameraSession
from lumen.ingestion.usb_camera import CameraDevice
from lumen.perception.tensorrt import engine_path, use_engine


class _Capture:
    def __init__(self, device, stop):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.mark.parametrize("ending", ["stopped", "disconnected"])
def test_live_run_saves_intervals_until_it_ends(monkeypatch, ending):
    models = SimpleNamespace(person=object(), pose=object(), phone=object(), ppe=object())
    monkeypatch.setattr(usb_camera, "UsbCapture", _Capture)
    monkeypatch.setattr(usb_camera, "_bind_usb_camera", lambda loaded, *_: loaded)
    monkeypatch.setattr(usb_camera.CameraRun, "_warm", lambda self: None)
    run = usb_camera.CameraRun(lambda: None)
    run._warm_models = Future()
    run._warm_models.set_result((object(), models))
    calls = []

    def next_reader(*_, **__):
        if ending == "disconnected" and len(calls) == 3:
            return None
        return SimpleNamespace(
            max_duration_s=None,
            started_at=datetime.now(UTC),
            metadata=SimpleNamespace(width=960, height=540),
        )

    def save(**kwargs):
        assert kwargs["reader"].max_duration_s == usb_camera.SAVE_INTERVAL_SECONDS
        assert kwargs["detector"] is models.person
        calls.append(kwargs["reader"])
        if ending == "stopped" and len(calls) == 3:
            run.stop()
        return SimpleNamespace(processed_frames=10, event_count=1)

    monkeypatch.setattr(usb_camera, "wait_for_live_reader", next_reader)
    monkeypatch.setattr(usb_camera, "run_ingestion", save)
    run.start(CameraDevice("camera", "camera-1"))
    run._worker.join(timeout=10)

    assert not run.running
    assert len(calls) == len({id(reader) for reader in calls}) == 3
    assert run.status.endswith("Results saved · 30 samples · 3 alerts")
    assert run.status.startswith("The camera stopped") is (ending == "disconnected")


def test_live_rate_keeps_rule_timing_in_seconds():
    base = load_config(usb_camera._CONFIGS / "windows_usb.yaml")
    live = usb_camera._at_live_fps(base).config
    before = base.config
    scale = live.ingestion.target_fps / before.ingestion.target_fps
    assert live.ingestion.target_fps == usb_camera.LIVE_FPS == 15
    phone, phone_before = live.perception.phone_detection, before.perception.phone_detection
    assert (phone_before.confirmation_hits, phone.confirmation_hits) == (3, 8)
    assert phone.confirmation_window == phone_before.confirmation_window * scale
    assert phone.owner_memory_frames == phone_before.owner_memory_frames * scale
    ppe, ppe_before = live.events.possible_missing_ppe, before.events.possible_missing_ppe
    assert ppe.hysteresis_frames == ppe_before.hysteresis_frames * scale
    assert live.events.possible_phone_use.hysteresis_frames is None
    assert live.perception.tracker.tracker_yaml == "bytetrack_15fps.yaml"
    assert before.ingestion.target_fps == 5, "uploads keep the configured rate"


def _backend(checkpoint, version):
    return SimpleNamespace(
        checkpoint=checkpoint, uses_cuda=True, device="cuda:0",
        model_info=SimpleNamespace(version=version),
    )


def test_engine_belongs_to_one_checkpoint_and_failures_keep_pytorch(tmp_path):
    first = _backend(tmp_path / "phone.pt", "sha256:aaaaaaaaaaaa")
    second = _backend(tmp_path / "phone.pt", "sha256:bbbbbbbbbbbb")
    assert engine_path(first, (512, 512)) != engine_path(second, (512, 512))
    assert not use_engine(first, (512, 512))
    path = engine_path(first, (512, 512))
    path.parent.mkdir()
    path.write_bytes(b"not an engine")
    assert not use_engine(first, (512, 512))


def test_camera_stream_requires_a_current_authorized_session(monkeypatch):
    settings = SimpleNamespace(
        is_public_demo=False, dashboard_usb_camera=True, session_ttl_seconds=60
    )
    status = {"value": 204}
    monkeypatch.setattr(usb_media, "get_settings", lambda: settings)
    monkeypatch.setattr(usb_media, "_grants", {})
    monkeypatch.setattr(usb_media, "media_session_status", lambda *_, **__: status["value"])
    camera = CameraSession()
    client = TestClient(
        Starlette(routes=[usb_media.enable_usb_media_route()]), base_url="https://testserver"
    )
    url, proof = usb_media.issue_usb_media("session", camera)
    assert client.get(url).status_code == 401
    assert client.post(url, headers={"Authorization": f"Bearer {'0' * 64}"}).status_code == 401
    assert client.post(url, headers={"Authorization": f"Bearer {proof}"}).status_code == 204

    camera.frames.publish(base64.b64encode(b"jpeg-bytes").decode())
    original = camera.frames.wait

    def one_frame(after, timeout):
        item = original(after, timeout)
        camera.frames.close()
        return item

    monkeypatch.setattr(camera.frames, "wait", one_frame)
    response = client.get(url)
    assert response.headers["content-type"] == usb_media.CONTENT_TYPE
    assert b"jpeg-bytes" in response.content

    status["value"] = 403
    assert client.get(url).status_code == 403
    settings.is_public_demo = True
    assert client.get(url).status_code == 404
    assert usb_media.issue_usb_media("session", camera) is None
