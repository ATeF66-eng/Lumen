"""Windows camera runs, sampling rates, engines and browser streaming."""

import base64
from concurrent.futures import Future
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from lumen.config import load_config
from lumen.dashboard import usb_camera, usb_media
from lumen.dashboard.pipeline_config import WINDOWS_SAFETY_CONFIG, at_source_fps
from lumen.dashboard.usb_session import CameraSession
from lumen.events import EventKey, OpenedEvent
from lumen.ingestion.usb_camera import CameraDevice
from lumen.perception.tensorrt import engine_path, use_engine
from lumen.schemas import EventType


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
    run._warm_models.set_result((load_config(usb_camera._CONFIGS / WINDOWS_SAFETY_CONFIG), models))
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


def test_live_events_send_an_alert_with_the_camera_name(monkeypatch):
    models = SimpleNamespace(person=object(), pose=object(), phone=object(), ppe=object())
    monkeypatch.setattr(usb_camera, "UsbCapture", _Capture)
    monkeypatch.setattr(usb_camera, "_bind_usb_camera", lambda loaded, *_: loaded)
    monkeypatch.setattr(usb_camera.CameraRun, "_warm", lambda self: None)
    run = usb_camera.CameraRun(lambda: None)
    run._warm_models = Future()
    run._warm_models.set_result((load_config(usb_camera._CONFIGS / WINDOWS_SAFETY_CONFIG), models))
    alerts, flushed = [], []
    run._alerts = type("Sender", (), {
        "__call__": lambda self, alert: alerts.append(alert),
        "flush": lambda self, timeout: flushed.append(timeout),
    })()

    def save(**kwargs):
        kwargs["on_event_opened"](OpenedEvent(
            event_id="evt-1", key=EventKey(rule_id="possible_missing_ppe", track_id=4),
            event_type=EventType.POSSIBLE_MISSING_PPE, start_video_time_s=1.0,
            params={"missing_items": ["helmet"]},
        ))
        run.stop()
        return SimpleNamespace(processed_frames=10, event_count=1)

    monkeypatch.setattr(usb_camera, "wait_for_live_reader", lambda *_, **__: SimpleNamespace(
        max_duration_s=None, started_at=datetime.now(UTC),
        metadata=SimpleNamespace(width=960, height=540),
    ))
    monkeypatch.setattr(usb_camera, "run_ingestion", save)
    run.start(CameraDevice("Line 1", "camera-1"))
    run._worker.join(timeout=10)

    assert [(item.camera_name, item.missing_items) for item in alerts] == [("Line 1", ("helmet",))]
    assert flushed


def test_slow_videos_keep_rule_timing_in_seconds():
    base = load_config(usb_camera._CONFIGS / WINDOWS_SAFETY_CONFIG)
    assert base.config.ingestion.target_fps == 15
    assert at_source_fps(base, 24) is base
    assert at_source_fps(base, 0) is base, "unknown rates keep the configured settings"

    slow = at_source_fps(base, 5).config
    assert slow.ingestion.target_fps == 5
    assert slow.perception.tracker.tracker_yaml == "bytetrack.yaml"
    phone = slow.perception.phone_detection
    assert (phone.confirmation_hits, phone.confirmation_window) == (3, 5)
    assert phone.owner_memory_frames == 30
    assert slow.perception.features.min_frames == 3
    assert slow.events.zone_entry.debounce_frames == 3
    assert slow.events.possible_missing_ppe.debounce_gap_frames == 2
    assert slow.events.possible_missing_ppe.hysteresis_frames == 3
    assert slow.events.possible_phone_use.hysteresis_frames is None


def test_model_inputs_follow_the_source_shape():
    config = load_config(usb_camera._CONFIGS / WINDOWS_SAFETY_CONFIG).config
    live = usb_camera.live_input_shapes(config)
    assert live["person"] == (576, 1024) and live["pose"] == (384, 640)
    assert usb_camera.live_input_shapes(config, (3840, 2160)) == live
    portrait = usb_camera.live_input_shapes(config, (1080, 1920))
    assert portrait["person"] == (1024, 576)
    assert portrait["phone"] == live["phone"] == (512, 512)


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
        is_public_demo=False, dashboard_usb_camera=True, session_ttl_seconds=60, privacy_locked=False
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
