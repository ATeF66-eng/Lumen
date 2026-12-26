"""Visitor detection in its own process: nothing stored, nothing mixed, and always stoppable.

These tests run the real process and the real pipeline. Only the four models are small stand-ins.
"""

from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
from PIL import Image

from lumen.config import get_settings, load_config
from lumen.dashboard import guest_runtime, guest_worker
from lumen.dashboard import inference_resources as resources
from lumen.dashboard.guest_protocol import jpeg_size, read_message, write_message
from lumen.dashboard.guest_runtime import GuestRuntime
from lumen.dashboard.usb_camera import _CONFIGS
from lumen.perception.base import InferencePass, PerceptionError
from lumen.pipeline.run import run_ingestion
from lumen.schemas import EventType

FAKE = Path(__file__).parent / "fixtures" / "guest_worker_fake.py"
LIMITS = {"max_side": 1920, "max_pixels": 2_073_600}


def jpeg(value: int = 90, width: int = 320, height: int = 240) -> bytes:
    image = np.full((height, width, 3), value, np.uint8)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A separate installation: own output folder, own temporary folder, and test models."""
    outputs, temporary = tmp_path / "outputs", tmp_path / "temporary"
    outputs.mkdir()
    temporary.mkdir()
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_OUTPUT_DIR": str(outputs),
        "LUMEN_DATABASE_URL": f"sqlite:///{(tmp_path / 'site.db').as_posix()}",
        "LUMEN_TELEGRAM_BOT_TOKEN": "", "TMP": str(temporary), "TEMP": str(temporary),
        "TMPDIR": str(temporary),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(guest_runtime, "COMMAND", (sys.executable, str(FAKE)))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def stop(runtime: GuestRuntime) -> None:
    runtime.close()
    until(lambda: (runtime.tick(keep_shared=False), runtime.processes == 0)[1])


def until(ready, seconds: float = 40.0):
    end = monotonic() + seconds
    while monotonic() < end:
        if answer := ready():
            return answer
        sleep(0.02)
    pytest.fail("this took too long")


class Browser:
    """Send one kind of picture and collect the results."""

    def __init__(self, camera, people: int) -> None:
        self.camera, self.people, self.results = camera, people, []
        self.frame, self.open = camera.last_frame, True
        self.picture = jpeg(people * 20)
        self.thread = Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self) -> None:
        while self.open and self.camera.running:
            self.frame += 1
            self.camera.submit(self.picture, self.frame, "medium")
            result = self.camera.take(0.1)
            if result is not None:
                self.results.append(result)

    def stop(self) -> None:
        self.open = False
        self.thread.join(5)


def files(folder: Path) -> list[str]:
    return sorted(
        item.relative_to(folder).as_posix() for item in folder.rglob("*")
        if item.is_file() and item.suffix != ".lock"
    )


@pytest.mark.parametrize("mode", ["isolated", "shared"])
def test_a_whole_turn_writes_no_file_and_no_database(site, mode) -> None:
    runtime = GuestRuntime(places=1, shared_idle_seconds=0)
    camera = runtime.start(mode)
    browser = Browser(camera, 3)
    until(lambda: len(browser.results) > 15)
    browser.stop()
    result = browser.results[-1]
    assert (result.objects, result.classes) == (3, {"Person": 3})
    assert cv2.imdecode(np.frombuffer(result.jpeg, np.uint8), 1).shape == (240, 320, 3)
    assert camera.status == "detecting"
    frames = [item.frame for item in browser.results]
    assert frames == sorted(set(frames))  # Newest first, and nothing twice.
    camera.close()
    assert camera.take(0) is None
    assert camera.events == []
    stop(runtime)
    assert runtime.failures == {}
    assert runtime.stop_seconds < guest_runtime.STOP_SECONDS
    assert files(site) == []


def test_shared_visitors_never_get_each_others_results(site) -> None:
    runtime = GuestRuntime(places=3, shared_idle_seconds=60)
    browsers = [Browser(runtime.start("shared"), people) for people in (1, 4, 7)]
    until(lambda: all(len(item.results) > 25 for item in browsers))
    assert runtime.processes == 1  # One set of models for all of them.
    leaving, *staying = browsers
    leaving.stop()
    leaving.camera.close()
    counts = [len(item.results) for item in staying]
    until(lambda: all(len(item.results) > count + 10 for item, count in zip(staying, counts, strict=True)))
    # Somebody new gets the free place and starts from nothing.
    newcomer = Browser(runtime.start("shared"), 9)
    until(lambda: len(newcomer.results) > 10)
    for browser in [*browsers, newcomer]:
        browser.stop()
        assert {item.objects for item in browser.results} == {browser.people}
        pixel = cv2.imdecode(np.frombuffer(browser.results[-1].jpeg, np.uint8), 1)[200, 319, 0]
        assert abs(int(pixel) - browser.people * 20) < 6
    # Each has a fair share of the results.
    assert min(counts) > max(counts) / 3
    assert runtime.processes == 1
    stop(runtime)
    assert files(site) == []


def test_unused_shared_models_are_unloaded(site) -> None:
    runtime = GuestRuntime(places=1, shared_idle_seconds=0.3)
    camera = runtime.start("shared")
    until(lambda: camera.status == "warming")
    camera.close()
    runtime.tick(keep_shared=True)
    assert runtime.shared_loaded
    # The next visitor soon after uses the loaded models.
    second = runtime.start("shared")
    runtime.tick(keep_shared=True)
    assert runtime.processes == 1
    second.close()
    until(lambda: (runtime.tick(keep_shared=True), not runtime.shared_loaded)[1])
    until(lambda: (runtime.tick(keep_shared=True), runtime.processes == 0)[1])


def test_a_crash_ends_the_turn_and_the_next_one_works(site, monkeypatch) -> None:
    monkeypatch.setenv("GUEST_TEST", "crash")
    runtime = GuestRuntime(places=1, shared_idle_seconds=0)
    bad = Browser(runtime.start("isolated"), 9)
    until(lambda: not bad.camera.running)
    until(lambda: bad.camera.gone)
    runtime.tick(keep_shared=False)
    assert runtime.failures == {"worker": 1}
    good = Browser(runtime.start("isolated"), 2)
    until(lambda: good.results)
    good.stop()
    stop(runtime)


def test_shared_detection_falls_back_after_two_failures(site, monkeypatch) -> None:
    monkeypatch.setenv("GUEST_TEST", "memory")
    runtime = GuestRuntime(places=1, shared_idle_seconds=60)
    for _ in range(2):
        assert runtime.mode("shared") == "shared"
        camera = runtime.start("shared")
        until(lambda camera=camera: camera.process.gone)
        runtime.tick(keep_shared=True)
    assert runtime.failures == {"memory": 2}
    assert "out of memory" in runtime.last_problem  # For administrators only.
    assert runtime.mode("shared") == "isolated"
    monkeypatch.setenv("GUEST_TEST", "")
    browser = Browser(runtime.start("shared"), 2)
    until(lambda: browser.results)
    browser.stop()
    stop(runtime)


def test_one_failing_visitor_does_not_stop_the_others(site, monkeypatch) -> None:
    monkeypatch.setenv("GUEST_TEST", "error")
    runtime = GuestRuntime(places=2, shared_idle_seconds=60)
    good, bad = Browser(runtime.start("shared"), 2), Browser(runtime.start("shared"), 9)
    until(lambda: not bad.camera.running)
    count = len(good.results)
    until(lambda: len(good.results) > count + 5)
    good.stop()
    runtime.tick(keep_shared=True)
    assert runtime.failures == {"worker": 1}
    stop(runtime)


def test_stopping_works_while_the_models_load(site, monkeypatch) -> None:
    monkeypatch.setenv("GUEST_TEST", "slow")
    runtime = GuestRuntime(places=1, shared_idle_seconds=0)
    camera = runtime.start("isolated")
    camera.submit(jpeg(), 1, "low")
    camera.close()
    until(lambda: camera.gone, 10)
    stop(runtime)


def test_a_process_that_does_not_stop_is_ended(site, monkeypatch) -> None:
    monkeypatch.setenv("GUEST_TEST", "hang")
    monkeypatch.setattr(guest_runtime, "STOP_SECONDS", 1.0)
    runtime = GuestRuntime(places=1, shared_idle_seconds=0)
    camera = runtime.start("isolated")
    until(lambda: camera.process.load_seconds is not None)
    began = monotonic()
    camera.close()
    assert monotonic() - began < 0.5  # Nobody waits for it.
    until(lambda: camera.gone, 5)
    with resources.training_slot(3):  # Its memory and its lock are free.
        pass
    stop(runtime)


def test_training_waits_until_every_visitor_process_is_gone(site) -> None:
    runtime = GuestRuntime(places=1, shared_idle_seconds=0)
    camera = runtime.start("isolated")
    until(lambda: camera.status == "warming")
    with pytest.raises(resources.ResourceBusy, match="did not stop"), resources.training_slot(0.5):
        pass
    camera.close()
    with resources.training_slot(10):
        # The lock is free only after the process with the models is gone.
        until(lambda: camera.gone, 3)
        # Nobody can start while training runs, from any program on this computer.
        blocked = runtime.start("isolated")
        until(lambda: blocked.gone)
        runtime.tick(keep_shared=False)
        assert runtime.last_failure == "busy"
    again = runtime.start("isolated")
    until(lambda: again.status == "warming")
    stop(runtime)


# ---------- The pipeline without storage ----------


def test_the_pipeline_refuses_to_promise_what_it_does_not_keep(site) -> None:
    private = guest_worker.private_config(load_config(_CONFIGS / "final_config.yaml"))
    for change in ("write_db", "write_jsonl", "annotated_video"):
        config = private.config.model_copy(deep=True)
        setattr(config.output, change, True)
        with pytest.raises(ValueError, match="ephemeral"):
            run_ingestion(
                video_path="live://camera/guest-camera", camera_id="guest-camera", ephemeral=True,
                loaded_config=guest_worker.with_config(private, config),
            )
    with pytest.raises(ValueError, match="ephemeral"):
        run_ingestion(
            video_path="live://camera/guest-camera", camera_id="guest-camera", ephemeral=True,
            loaded_config=private, output_dir=site / "somewhere",
        )
    assert files(site) == []


def test_private_settings() -> None:
    config = guest_worker.private_config(load_config(_CONFIGS / "final_config.yaml")).config
    output = config.output
    assert not (output.write_db or output.write_jsonl or output.annotated_video)
    assert not config.perception.worker_id.enabled
    assert config.context.zones_file is None
    # The same models and detections as for the site: nothing is switched off to look faster.
    site = load_config(_CONFIGS / "final_config.yaml").config
    assert config.perception.detector == site.perception.detector
    assert config.perception.ppe == site.perception.ppe
    assert config.perception.phone_detection == site.perception.phone_detection


def test_the_worker_never_mentions_alerts_or_storage() -> None:
    source = Path(guest_worker.__file__).read_text(encoding="utf-8")
    for word in ("AlertSender", "Repository", "imwrite", "TemporaryDirectory", "open(\""):
        assert word not in source


# ---------- Pictures ----------


def test_pictures_are_checked_before_they_are_opened(monkeypatch) -> None:
    upright = guest_worker.decode_picture(jpeg(200, 270, 480), **LIMITS)
    assert upright.shape == (480, 270, 3)  # Neither turned, cut, nor stretched.
    png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(png, "PNG")
    monkeypatch.setattr(guest_worker.cv2, "imdecode", lambda *_: pytest.fail("opened a bad picture"))
    for bad in (b"", b"\xff\xd8broken", png.getvalue(), jpeg(9, 4000, 40), jpeg(9, 1900, 1900), jpeg(9, 8, 8)):
        assert guest_worker.decode_picture(bad, **LIMITS) is None


def test_the_header_reader_agrees_with_a_real_decoder() -> None:
    for width, height in ((320, 240), (540, 960), (1920, 1080), (33, 47)):
        assert jpeg_size(jpeg(50, width, height)) == (width, height)
    progressive = io.BytesIO()
    Image.new("RGB", (70, 50)).save(progressive, "JPEG", progressive=True, exif=b"Exif\0\0" + bytes(40))
    assert jpeg_size(progressive.getvalue()) == (70, 50)
    whole = jpeg()
    for bad in (b"", b"\xff\xd8", b"\xff\xd8\xff\xe0\0\0", whole[:20], b"\x89PNG" + whole, b"\xff\xd8" + bytes(50)):
        assert jpeg_size(bad) is None
    generator = np.random.default_rng(1)
    for _ in range(500):  # Noise never raises.
        jpeg_size(b"\xff\xd8\xff" + generator.bytes(40))


def test_a_new_picture_shape_starts_tracking_again() -> None:
    capture = guest_worker.BrowserCapture(Event())
    wide, high = np.zeros((90, 160, 3), np.uint8), np.zeros((160, 90, 3), np.uint8)
    generations = []
    for number, image in enumerate((wide, wide, high, wide), start=1):
        capture.feed(image, number, 70)
        _, frame = capture.frames.wait(0, 0)
        generations.append(frame.generation)
        assert capture.frames.taken.number == number
    assert generations == [1, 1, 2, 3]


def test_messages_survive_and_oversized_ones_do_not() -> None:
    stream = io.BytesIO()
    write_message(stream, {"do": "picture", "text": "نص"}, b"\0\1\2")
    write_message(stream, {"do": "close"})
    stream.seek(0)
    assert read_message(stream) == ({"do": "picture", "text": "نص"}, b"\0\1\2")
    assert read_message(stream) == ({"do": "close"}, b"")
    assert read_message(stream) is None
    with pytest.raises(ValueError):
        read_message(io.BytesIO(struct.pack(">I", 2**31)))
    head = json.dumps({}).encode()
    with pytest.raises(ValueError):
        read_message(io.BytesIO(struct.pack(">I", len(head)) + head + struct.pack(">I", 2**31)))


# ---------- Sharing models ----------


class Model:
    """Remembers its last call, like the real libraries do, and notices parallel use."""

    def __init__(self) -> None:
        self.busy, self.order = False, []
        self.last_inference_pass = InferencePass(False, False)

    classes = ("person",)

    def detect(self, frame, *, frame_index, camera_id):
        assert not self.busy
        self.busy = True
        self.last_inference_pass = InferencePass(True, bool(frame_index % 2))
        sleep(0.001)
        self.order.append(camera_id)
        self.busy = False
        return [frame_index]


def test_shared_calls_take_turns_and_keep_their_own_state() -> None:
    model, turns, wrong = Model(), guest_worker.FairTurns(), []

    def visitor(name: str, parity: int) -> None:
        view = guest_worker.SharedModel(model, turns, name)
        for number in range(40):
            index = number * 2 + parity
            if view.detect(None, frame_index=index, camera_id=name) != [index]:
                wrong.append("answer")
            if view.last_inference_pass.usable != bool(parity):
                wrong.append("state")

    threads = [Thread(target=visitor, args=item) for item in (("a", 0), ("b", 1), ("c", 1))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []
    assert guest_worker.SharedModel(model, turns, "a").classes == ("person",)
    # Nobody waits longer than the others need for one call each.
    middle = model.order[6:90]
    assert all(len(set(middle[start:start + 4])) >= 2 for start in range(len(middle) - 4))
    turns.close()
    with pytest.raises(PerceptionError):
        turns.call("a", lambda: None)


def test_separate_trackers_do_not_share_numbers() -> None:
    """Shared detection depends on this property of the installed tracking library."""
    from lumen.perception.factory import build_tracker
    from lumen.perception.fake import FAKE_DETECTOR_MODEL
    from lumen.schemas import Detection

    config = load_config(_CONFIGS / "final_config.yaml").config.perception.tracker

    def person(left: float) -> Detection:
        return Detection(
            class_id=0, class_name="person", confidence=0.9, model=FAKE_DETECTOR_MODEL,
            bbox=(left, 50, left + 60, 250),
        )

    image = np.zeros((480, 640, 3), np.uint8)
    first = build_tracker(config)
    ids = {item.track_id for item in first.update([person(20), person(200)], frame=image, video_time_s=0)}
    second = build_tracker(config)
    second.update([person(400)], frame=image, video_time_s=0)
    more = first.update([person(20), person(200), person(420)], frame=image, video_time_s=0.1)
    more = first.update([person(20), person(200), person(420)], frame=image, video_time_s=0.2)
    found = [item.track_id for item in more]
    assert len(found) == len(set(found)) == 3
    assert ids <= set(found)


def test_failures_are_named_without_details() -> None:
    assert guest_worker.failure_code(RuntimeError("CUDA out of memory")) == "memory"
    assert guest_worker.failure_code(RuntimeError("CUDA error: device lost")) == "gpu"
    assert guest_worker.failure_code(PerceptionError("could not load C:/secret/model.pt")) == "models"
    assert guest_worker.failure_code(ZeroDivisionError()) == "worker"


def test_events_reach_only_the_visitor(site) -> None:
    from lumen.events import EventKey, OpenedEvent

    sent = []
    turn = guest_worker.GuestTurn("1", lambda meta, payload=b"": sent.append(meta), lambda: None, **LIMITS)
    turn._opened(OpenedEvent(
        event_id="e1", key=EventKey(rule_id="possible_missing_ppe", track_id=1),
        event_type=EventType.POSSIBLE_MISSING_PPE, start_video_time_s=1.0,
        params={"missing_items": ["vest"]},
    ))
    assert sent[-1]["events"] == [{"id": "e1", "text": "Possible missing PPE: vest"}]
    assert files(site) == []
