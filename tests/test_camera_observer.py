"""Watching running cameras: no waiting, no pictures on disk, and honest history."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import Future
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from lumen.camera import observer as observer_module
from lumen.camera.health import Availability, HealthCondition, HealthLimits
from lumen.camera.history import (
    CameraHealthReader,
    HealthHistory,
    HealthRecorder,
    export_json,
    history_path,
    import_json,
)
from lumen.camera.observer import CameraHealthObserver, watch_camera
from lumen.config import get_settings, load_config
from lumen.dashboard import guest_camera, guest_runtime, guest_worker, usb_camera
from lumen.events import EventKey, OpenedEvent
from lumen.ingestion import stream
from lumen.ingestion.latest_frame import LatestFrameBuffer
from lumen.ingestion.live import CapturedFrame
from lumen.ingestion.usb_camera import CameraDevice
from lumen.live_worker import origin_app
from lumen.schemas import EventType
from tests.test_camera_health import Camera, view

MONTH = timedelta(days=30)
FAST = HealthLimits(
    sample_interval_s=0.05, max_load=1, picture_after_s=0.3, picture_clear_s=0.3, stale_after_s=0.4,
    lost_after_s=0.8, recovered_after_s=0.2, warmup_s=0.3, moved_after_s=1,
)


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setenv("LUMEN_CAMERA_HEALTH_MONITORING", "true")
    get_settings.cache_clear()
    yield history_path(get_settings())
    get_settings.cache_clear()


def until(ready, seconds: float = 10):
    end = monotonic() + seconds
    while monotonic() < end:
        if answer := ready():
            return answer
        sleep(0.01)
    pytest.fail("this took too long")


class Recorded:
    """A camera on a fake clock whose health is written after every second."""

    def __init__(self, path: Path, camera_id: str = "cam01", **options) -> None:
        self.camera, self.history = Camera(**options), HealthHistory(path)
        self.camera.monitor.camera_id = camera_id
        self.recorder = self.start(camera_id)
        self.reader = CameraHealthReader([self.history], None, clock=self.wall)

    def wall(self) -> datetime:
        return self.camera.monitor._wall_clock()

    def start(self, camera_id: str) -> HealthRecorder:
        return HealthRecorder(
            self.history, camera_id, "usb", label="Line 1", kind="usb", retention=MONTH, clock=self.wall
        )

    def run(self, picture=None, seconds: int = 1, analysis="producing", end_reason=None) -> None:
        for _ in range(seconds):
            self.camera.send(picture, 1)
            self.recorder.record(self.camera.monitor.snapshot(), analysis, None, end_reason=end_reason)

    def everything(self):
        return self.wall() - MONTH, self.wall() + timedelta(seconds=1)


# ---------- History ----------


def test_changes_are_written_once_and_unknown_is_not_news(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=20)
    dark = np.full((720, 1280, 3), 8, np.uint8)
    recorded.run(dark, 15)
    recorded.run(seconds=20)
    changes = recorded.reader.transitions(*recorded.everything())
    light = [(item.previous, item.state) for item in reversed(changes) if item.subject == "dark"]
    assert light == [(None, "active"), ("active", "inactive")]
    assert [item.state for item in reversed(changes) if item.subject == "availability"] == ["online"]
    # While it is dark, sharpness is unknown. That alone is no entry.
    assert not [item for item in changes if item.subject == "soft"]
    assert len(changes) < 12


def test_measured_time_is_told_apart_from_outages_and_gaps(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=20)
    for _ in range(10):  # The camera is silent, but somebody watches.
        recorded.camera.now += 1
        recorded.recorder.record(recorded.camera.monitor.snapshot(), "silent", None)
    recorded.camera.now += 600  # The computer slept. Nobody watched.
    recorded.run(seconds=10)
    totals: dict[tuple[str, str], float] = {}
    for item in recorded.reader.intervals(*recorded.everything()):
        assert item.seconds < 60
        totals[item.kind, item.state] = totals.get((item.kind, item.state), 0) + item.seconds
    assert totals["camera", "arriving"] == pytest.approx(19 + 5 + 9, abs=2)
    assert totals["camera", "not_arriving"] == pytest.approx(5, abs=2)
    assert totals["analysis", "silent"] == pytest.approx(9, abs=2)
    watched = sum(value for (kind, _), value in totals.items() if kind == "camera")
    assert watched < 45


def test_intervals_are_cut_to_the_asked_time(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=30)
    now = recorded.wall()
    (item,) = recorded.reader.intervals(now - timedelta(seconds=10), now - timedelta(seconds=4), kind="camera")
    assert item.seconds == 6
    with pytest.raises(ValueError, match="before"):
        recorded.reader.intervals(now, now)
    with pytest.raises(ValueError, match="timezone"):
        recorded.reader.intervals(datetime(2026, 1, 1), now)


def test_old_values_are_never_live_after_a_restart(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=20)
    (state,) = recorded.reader.current()
    assert (state.monitoring, state.is_live) == ("live", True)
    recorded.camera.now += 25  # The process crashed: nothing is written, and nothing said goodbye.
    (state,) = recorded.reader.current()
    assert (state.monitoring, state.is_live) == ("missing", False)
    assert state.snapshot.availability is Availability.ONLINE  # What was last known.

    # A new process for the same camera replaces the old state, and does not continue its findings.
    recorded.recorder = recorded.start("cam01")
    recorded.run(seconds=1)
    (state,) = recorded.reader.current()
    assert state.monitoring == "live"
    recorded.run(seconds=1, end_reason="stopped")
    recorded.camera.now += 9999
    assert recorded.reader.current()[0].monitoring == "stopped"


@pytest.mark.parametrize("reason", ["failed", "source_ended"])
def test_an_unplanned_end_is_not_called_a_stop(tmp_path, reason) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=2, end_reason=reason)
    assert recorded.reader.current()[0].monitoring == "missing"


def test_a_time_in_the_future_is_not_live(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=2)
    recorded.camera.now -= 100
    assert recorded.reader.current()[0].monitoring == "missing"


def test_retention(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=70)
    old = recorded.wall()
    recorded.camera.now += 40 * 86400
    recorded.recorder = recorded.start("cam01")
    recorded.run(seconds=3)
    rows = recorded.history.export(old - timedelta(days=1), recorded.wall())
    assert {row["session_id"] for table in rows.values() for row in table} == {recorded.recorder._names[0]}
    assert len(rows["sessions"]) == 1


def test_the_file_stays_small(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=300)
    rows = recorded.history.export(*recorded.everything())
    assert len(rows["samples"]) <= 7 * 6  # One row per measurement and minute.
    assert len(rows["intervals"]) <= 6
    assert (tmp_path / "h.db").stat().st_size < 150_000


def test_a_broken_file_is_reported_once_and_made_up_for(tmp_path, caplog) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a folder", encoding="utf-8")
    recorded = Recorded(blocked / "h.db")
    recorded.run(seconds=5)
    assert len([item for item in caplog.records if "cannot be saved" in item.message]) == 1
    blocked.unlink()
    recorded.run(seconds=1)
    assert recorded.reader.current()[0].is_live
    assert [item.subject for item in recorded.reader.transitions(*recorded.everything())]


def test_a_newer_or_damaged_file_is_left_alone(tmp_path) -> None:
    path = tmp_path / "h.db"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 9")
    connection.close()
    recorded = Recorded(path)
    recorded.run(seconds=1)
    assert recorded.reader.current() == []
    path.write_bytes(b"this is not a database at all" * 50)
    assert recorded.reader.current() == []


def test_reading_creates_nothing(tmp_path) -> None:
    reader = CameraHealthReader([HealthHistory(tmp_path / "none" / "h.db")], None)
    assert reader.current() == []
    assert list(tmp_path.iterdir()) == []


# ---------- Scope ----------


def test_other_cameras_do_not_exist_for_a_limited_reader(tmp_path) -> None:
    path = tmp_path / "h.db"
    for name in ("cam-a", "cam-b"):
        recorded = Recorded(path, name)
        recorded.run(seconds=20)
        recorded.run(lambda n: view(60, 25, noise=n), 25)
    window = recorded.everything()
    limited = CameraHealthReader([recorded.history], frozenset({"cam-a"}), clock=recorded.wall)
    assert {item.camera_id for item in limited.current()} == {"cam-a"}
    assert {item.camera_id for item in limited.transitions(*window)} == {"cam-a"}
    assert {item.camera_id for item in limited.intervals(*window)} == {"cam-a"}
    assert {item.camera_id for item in limited.geometry_warnings()} == {"cam-a"}
    assert limited.transitions(*window, camera_id="cam-b") == []
    assert limited.intervals(*window, camera_id="cam-b") == []
    assert limited.samples(*window, camera_id="cam-b", metric="brightness") == []
    assert limited.samples(*window, camera_id="cam-a", metric="brightness")
    nobody = CameraHealthReader([recorded.history], frozenset(), clock=recorded.wall)
    assert nobody.current() == nobody.transitions(*window) == nobody.geometry_warnings() == []
    everybody = CameraHealthReader([recorded.history], None, clock=recorded.wall)
    assert len(everybody.current()) == 2


def test_a_limit_counts_only_visible_rows(tmp_path) -> None:
    path = tmp_path / "h.db"
    first = Recorded(path, "cam-a")
    first.run(seconds=3)
    second = Recorded(path, "cam-b")
    second.camera.now = first.camera.now + 1
    second.run(seconds=20)
    second.run(np.full((720, 1280, 3), 8, np.uint8), 10)
    limited = CameraHealthReader([first.history], frozenset({"cam-a"}), clock=second.wall)
    assert len(limited.transitions(*second.everything(), limit=2)) == 2


def test_geometry_warnings_for_other_modules(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=20)
    assert recorded.reader.geometry_warnings() == []
    recorded.run(lambda n: view(60, 25, noise=n), 25)
    (warning,) = recorded.reader.geometry_warnings()
    assert (warning.camera_id, warning.status.value, warning.live) == ("cam01", "moved", True)
    assert warning.trusted_until < recorded.wall() - timedelta(seconds=20)
    recorded.camera.now += 100
    assert not recorded.reader.geometry_warnings()[0].live


# ---------- The observer ----------


def capture(buffer: LatestFrameBuffer, picture, stop: Event, fps: float = 30) -> Thread:
    """Fill a buffer like a camera does."""

    def work() -> None:
        number = 0
        while not stop.wait(1 / fps):
            number += 1
            image = picture(number) if callable(picture) else picture
            if image is not None:
                buffer.publish(CapturedFrame(image, monotonic(), fps, 0))

    thread = Thread(target=work, daemon=True)
    thread.start()
    return thread


def test_it_reads_along_without_taking_pictures_away(tmp_path) -> None:
    frames, stop = LatestFrameBuffer(), Event()
    with CameraHealthObserver(
        "cam01", "usb", path=tmp_path / "h.db", retention=MONTH, frames=frames, expected_fps=30, tick_s=0.05,
        stopped=stop.is_set,
    ) as health:
        capture(frames, lambda n: view(noise=n % 50 + 1), stop)
        cursor = seen = 0
        end = monotonic() + 6
        while monotonic() < end:
            item = frames.wait(cursor, 0.5)
            cursor, seen = item[0], seen + 1
            health.analysed(monotonic() - item[1].captured_at)
        snapshot = health.monitor.snapshot()
        stop.set()
    assert seen >= 0.9 * cursor  # Detection got its pictures.
    # The rate counts every arrival, also those replaced while this thread measured.
    assert snapshot.metric("arrival_rate").value == pytest.approx(cursor / 6, rel=0.12)
    assert snapshot.metric("capture_to_processed").value < 50
    (state,) = CameraHealthReader([HealthHistory(tmp_path / "h.db")], None).current()
    assert (state.monitoring, state.analysis) == ("stopped", "producing")


def test_silence_and_a_reconnect_are_noticed(tmp_path) -> None:
    frames, stop = LatestFrameBuffer(), Event()
    with CameraHealthObserver(
        "cam01", "usb", path=tmp_path / "h.db", retention=MONTH, frames=frames, limits=FAST, tick_s=0.05,
    ) as health:
        thread = capture(frames, lambda n: view(noise=n % 50 + 1), stop)
        until(lambda: health.monitor.snapshot().availability is Availability.ONLINE)
        stop.set()
        thread.join()
        until(lambda: health.monitor.snapshot().availability is Availability.LOST)
        until(lambda: health._recorder._states.get("availability") == "lost")
        again = Event()
        capture(frames, lambda n: view(noise=n % 50 + 1), again)
        until(lambda: health.monitor.snapshot().availability is Availability.ONLINE)
        assert health.monitor.snapshot().generation == 1
        until(lambda: health._recorder._states.get("availability") == "online")
        again.set()
    reader = CameraHealthReader([HealthHistory(tmp_path / "h.db")], None)
    now = datetime.now(UTC)
    states = [item.state for item in reader.transitions(now - MONTH, now + MONTH) if item.subject == "availability"]
    assert "lost" in states
    assert states[0] == "online"


def test_a_slow_or_broken_observer_never_holds_the_camera(tmp_path, monkeypatch, caplog) -> None:
    frames = LatestFrameBuffer()
    release = Event()
    health = CameraHealthObserver("cam01", "usb", path=tmp_path / "h.db", retention=MONTH, frames=frames, tick_s=0.05)
    monkeypatch.setattr(health.monitor, "_measure", lambda *_: release.wait(20))
    with health:
        began = monotonic()
        for _ in range(200):
            frames.publish(CapturedFrame(view(), monotonic(), 30, 0))
            health.analysed(0.1)
        assert monotonic() - began < 2
        release.set()

    broken = CameraHealthObserver("cam02", "usb", path=tmp_path / "h.db", retention=MONTH, frames=frames, tick_s=0.05)
    monkeypatch.setattr(broken.monitor, "observe", lambda *_: 1 / 0)
    with broken:
        frames.publish(CapturedFrame(view(), monotonic(), 30, 0))
        until(lambda: "camera health stopped" in caplog.text)
        broken.analysed(0.1)


@pytest.mark.parametrize("variable", ["LUMEN_CAMERA_HEALTH_MONITORING", "LUMEN_DEMO_MODE"])
def test_it_can_be_turned_off_and_never_runs_in_the_demo(site, monkeypatch, variable) -> None:
    monkeypatch.setenv(variable, "public" if variable.endswith("MODE") else "false")
    get_settings.cache_clear()
    with watch_camera("cam01", "usb", capture=None) as health:
        health.offer(view())
        health.analysed(0.1)
    assert not isinstance(health, CameraHealthObserver)
    assert not site.exists()


# ---------- The camera sources ----------


class FakeUsb:
    """The Windows camera without a camera."""

    opened = 0

    def __init__(self, device, stop) -> None:
        type(self).opened += 1
        self.frames, self.stop, self._done = LatestFrameBuffer(), stop, Event()

    def __enter__(self):
        capture(self.frames, np.full((540, 960, 3), 8, np.uint8), self._done)
        return self

    def __exit__(self, *_) -> None:
        self._done.set()


def test_usb_a_warning_neither_hides_events_nor_sends_messages(site, monkeypatch) -> None:
    models = SimpleNamespace(person=1, pose=2, phone=3, ppe=4)
    FakeUsb.opened = 0
    monkeypatch.setattr(usb_camera, "UsbCapture", FakeUsb)
    monkeypatch.setattr(usb_camera, "_bind_usb_camera", lambda loaded, *_: loaded)
    monkeypatch.setattr(usb_camera.CameraRun, "_warm", lambda self: None)
    monkeypatch.setattr(
        observer_module, "CameraHealthObserver", partial(CameraHealthObserver, limits=FAST, tick_s=0.05)
    )
    run = usb_camera.CameraRun(lambda: None)
    run._warm_models = Future()
    run._warm_models.set_result((object(), models))
    alerts = []
    run._alerts = type("Sender", (), {
        "__call__": lambda self, alert: alerts.append(alert), "flush": lambda self, timeout: None,
    })()
    reader = CameraHealthReader([HealthHistory(site)], None)
    seen = []

    def ingest(**values):
        assert values["detector"] == 1
        until(lambda: any("dark" in item.snapshot.active for item in reader.current()))
        seen.extend(reader.current())
        assert alerts == []  # The finding itself sends nothing.
        for number in range(3):
            values["on_event_opened"](OpenedEvent(
                event_id=f"e{number}", key=EventKey(rule_id="possible_phone_use", track_id=number),
                event_type=EventType.POSSIBLE_PHONE_USE, start_video_time_s=1.0, params={},
            ))
            values["on_progress"](number, 0.0)
        run.stop()
        return SimpleNamespace(processed_frames=3, event_count=3)

    monkeypatch.setattr(usb_camera, "run_ingestion", ingest)
    device = CameraDevice("Line 1", "camera-1")
    run.start(device)
    run.wait()
    assert run.status == "Results saved · 3 samples · 3 alerts"
    assert len(alerts) == 3  # Every event was reported, although the picture was dark.
    assert FakeUsb.opened == 1
    assert (seen[0].camera_id, seen[0].label, seen[0].is_live) == (device.camera_id, "Line 1", True)
    (state,) = reader.current()
    assert (state.monitoring, state.analysis) == ("stopped", "producing")
    assert sorted(item.name for item in site.parent.iterdir()) == ["health.db"]


def test_a_network_stream_hides_its_address_and_shows_a_reconnect(site, monkeypatch) -> None:
    address = "rtsp://admin:hidden-word@10.0.0.9/stream"
    pictures = [view(noise=n) for n in range(1, 13)]

    class Capture:
        left = [pictures[:6], pictures[6:]]

        def __init__(self, source) -> None:
            self.pictures = self.left.pop(0) if self.left else []

        def isOpened(self):  # noqa: N802
            return bool(self.pictures)

        def get(self, _):
            return 0

        def read(self):
            return (True, self.pictures.pop(0)) if self.pictures else (False, None)

        def release(self):
            pass

    monkeypatch.setattr(stream.StreamReader, "_read_metadata", lambda self: SimpleNamespace(
        path=self.source, width=1280, height=720, fps=10.0, frame_count=0, duration_s=0.0,
    ))
    offered = []
    real = CameraHealthObserver.offer
    monkeypatch.setattr(
        CameraHealthObserver, "offer", lambda self, image, link: (offered.append(link), real(self, image, link))
    )

    def ingest(**values):
        for number, _ in enumerate(values["reader"].iter_sampled(10, 0), start=1):
            values["on_progress"](number, 0.0)
        return SimpleNamespace(processed_frames=12)

    monkeypatch.setattr("lumen.pipeline.run.run_ingestion", ingest)
    loaded = load_config(Path("configs/fake.yaml"))
    stream.run_stream(
        source=address, camera_id="cam01", loaded_config=loaded, capture_factory=Capture,
        reconnect_backoff_s=0,
    )
    assert offered == [0] * 6 + [1] * 6
    (state,) = CameraHealthReader([HealthHistory(site)], None).current()
    assert (state.source_id, state.label, state.analysis) == ("network", loaded.config.camera.name, "producing")
    assert state.monitoring == "missing"  # The stream ended by itself.
    assert b"hidden-word" not in site.read_bytes()


def test_a_file_is_a_recording_and_is_not_watched(site, monkeypatch, tmp_path, synthetic_video) -> None:
    monkeypatch.setattr("lumen.pipeline.run.run_ingestion", lambda **values: SimpleNamespace(processed_frames=1))
    stream.run_stream(
        source=synthetic_video, camera_id="cam01", loaded_config=load_config(Path("configs/fake.yaml")),
    )
    assert not site.exists()


def test_the_worker_route(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    token = "worker-value-for-tests-only-0123456789"
    recorded.camera.monitor._wall_clock = lambda: datetime.now(UTC)
    recorded.run(seconds=20)
    client = TestClient(origin_app(LatestFrameBuffer(), token, health=recorded.history))
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/camera-health").status_code == 401
    assert client.get("/camera-health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    for bad in ("0", "-1", "9999", "x"):
        assert client.get(f"/camera-health?hours={bad}", headers=headers).status_code == 400
    answer = client.get("/camera-health?hours=24", headers=headers)
    assert answer.headers["cache-control"] == "no-store"
    copy = CameraHealthReader([import_json(answer.text)], None)
    assert copy.current()[0].camera_id == "cam01"
    assert CameraHealthReader([import_json(answer.text)], frozenset({"other"})).current() == []
    assert TestClient(origin_app(LatestFrameBuffer(), token)).get("/camera-health", headers=headers).status_code == 404


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"version": 9, "rows": {}}', '{"version": 1, "rows": {"sessions": [{}]}}'])
def test_a_strange_answer_is_refused(text) -> None:
    with pytest.raises(ValueError):
        import_json(text)


def test_nothing_that_is_stored_is_a_picture_or_a_person(tmp_path) -> None:
    recorded = Recorded(tmp_path / "h.db")
    recorded.run(seconds=70)
    rows = json.loads(export_json(recorded.history, *recorded.everything()))["rows"]
    names = {name for table in rows.values() for row in table for name in row}
    assert names == {
        "session_id", "camera_id", "source_id", "label", "kind", "started_at", "updated_at", "ended_at",
        "end_reason", "analysis", "last_result_at", "snapshot", "at", "subject", "previous", "state", "reason",
        "severity", "start_at", "end_at", "metric", "value", "unit", "samples",
    }
    assert max(len(str(value)) for table in rows.values() for row in table for value in row.values()) < 6000


def test_visitor_cameras_are_never_watched() -> None:
    for module in (guest_worker, guest_camera, guest_runtime):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "camera.observer" not in source
        assert "camera.history" not in source
        assert "watch_camera" not in source


def test_conditions_and_history_use_the_same_names() -> None:
    assert not {item.value for item in HealthCondition} & {"availability", "geometry", "analysis"}
