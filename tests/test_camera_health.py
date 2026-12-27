"""Camera health with a clock the test controls. Pictures are made here; no camera is opened."""

from __future__ import annotations

import builtins
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from lumen.camera import health
from lumen.camera.check import check_video
from lumen.camera.health import (
    Availability,
    CameraHealthMonitor,
    CameraHealthRegistry,
    CameraHealthSnapshot,
    FrameTiming,
    GeometryStatus,
    HealthCondition,
    HealthLimits,
    Severity,
)
from lumen.camera.viewpoint import view_offset

C = HealthCondition
FIXTURE = Path(__file__).parent / "fixtures" / "camera_health_snapshot.json"
START = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)


def scene(seed: int = 7, width: int = 1280, height: int = 720) -> np.ndarray:
    """A picture larger than the view, so the view can move without empty borders."""
    generator = np.random.default_rng(seed)
    image = np.full((height + 400, width + 400, 3), 110, np.uint8)
    for _ in range(260):
        x, y = int(generator.integers(0, width + 340)), int(generator.integers(0, height + 340))
        w, h = (int(value) for value in generator.integers(20, 120, 2))
        color = tuple(int(value) for value in generator.integers(20, 235, 3))
        cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
    return image


SCENE = scene()


def view(dx: int = 0, dy: int = 0, *, noise: int = 1, image: np.ndarray = SCENE) -> np.ndarray:
    picture = image[200 + dy:920 + dy, 200 + dx:1480 + dx].copy()
    if noise:
        # Every camera picture differs a little from the last one.
        picture[::3, ::3, 0] ^= np.random.default_rng(noise).integers(0, 2, (240, 427), np.uint8)
    return picture


class Camera:
    """Feed a monitor, one picture per second unless told otherwise."""

    def __init__(self, **options) -> None:
        self.now, self.number = 100.0, 0
        self.monitor = CameraHealthMonitor(
            "cam01", "usb", clock=lambda: self.now,
            wall_clock=lambda: START + timedelta(seconds=self.now), **options,
        )

    def send(self, picture=None, seconds: float = 1, *, step: float = 1, counter=True, **timing):
        """Send ``picture`` (or what it returns for each step) for some seconds."""
        for _ in range(round(seconds / step)):
            self.now += step
            self.number += 1
            image = picture(self.number) if callable(picture) else picture
            self.monitor.observe(
                view(noise=self.number) if image is None and picture is None else image,
                FrameTiming(sequence=self.number if counter else None, **timing),
            )
        return self.monitor.snapshot()

    def wait(self, seconds: float):
        self.now += seconds
        return self.monitor.snapshot()

    def ready(self):
        snapshot = self.send(seconds=20)
        assert snapshot.geometry.status is GeometryStatus.STEADY
        return snapshot


def state(snapshot: CameraHealthSnapshot, condition: HealthCondition) -> str:
    return snapshot.condition(condition).state


# ---------- The normal case ----------


def test_a_healthy_camera() -> None:
    camera = Camera(expected_fps=1)
    snapshot = camera.ready()
    assert (snapshot.availability, snapshot.severity, snapshot.active) == (Availability.ONLINE, Severity.OK, ())
    assert {item.state for item in snapshot.conditions} == {"inactive"}
    assert snapshot.geometry.reference_origin == "session"
    assert not snapshot.geometry.warning
    brightness = snapshot.metric("brightness")
    assert (brightness.unit, brightness.samples) == ("level_0_255", 20)
    assert 60 < brightness.value < 195
    assert snapshot.metric("arrival_rate").value == pytest.approx(1.0, abs=0.15)
    assert snapshot.metric("missing_pictures").value == 0
    assert snapshot.last_frame_at == START + timedelta(seconds=camera.now)


def test_nothing_is_claimed_before_there_is_evidence() -> None:
    camera = Camera()
    first = camera.monitor.snapshot()
    assert (first.availability, first.severity) == (Availability.WAITING, Severity.UNKNOWN)
    assert {item.state for item in first.conditions} == {"unknown"}
    assert all(item.value is None and item.reason for item in first.metrics)
    warming = camera.send(seconds=3)
    assert warming.severity is Severity.UNKNOWN
    assert (warming.geometry.status, warming.geometry.reason) == (GeometryStatus.NO_REFERENCE, "warming_up")
    assert not warming.geometry.warning
    assert state(warming, C.SOFT) == "unknown"


def test_a_camera_that_never_sends_anything() -> None:
    camera = Camera()
    assert camera.wait(4).availability is Availability.WAITING
    snapshot = camera.wait(2)
    assert (snapshot.availability, snapshot.severity) == (Availability.LOST, Severity.CRITICAL)
    assert snapshot.condition(C.STREAM_LOST).reason == "no_picture_arrived_yet"


# ---------- Still, frozen, slow, or gone ----------


def test_a_still_scene_is_not_a_lost_stream() -> None:
    still = Camera()
    snapshot = still.send(view(noise=0), 40)
    assert snapshot.availability is Availability.ONLINE
    assert state(snapshot, C.STREAM_LOST) == "inactive"
    # Identical but counted by the camera: nobody can tell a still scene from a repeated picture.
    freeze = snapshot.condition(C.POSSIBLE_FREEZE)
    assert (freeze.state, freeze.reason) == ("unknown", "identical_but_counting")

    gone = Camera()
    gone.send(view(noise=0), 30)
    snapshot = gone.wait(6)
    assert snapshot.availability is Availability.LOST
    assert snapshot.active == (C.STREAM_LOST,)
    assert snapshot.condition(C.POSSIBLE_FREEZE).reason == "stream_lost"


def test_identical_pictures_without_a_counter_may_be_a_freeze() -> None:
    camera = Camera()
    camera.send(seconds=20, counter=False)
    frozen = view(noise=999)
    assert state(camera.send(frozen, 9, counter=False), C.POSSIBLE_FREEZE) == "inactive"
    snapshot = camera.send(frozen, 6, counter=False)
    assert state(snapshot, C.POSSIBLE_FREEZE) == "active"
    assert snapshot.availability is Availability.ONLINE
    # A repeated picture does not prove that the camera still points there.
    assert snapshot.geometry.trusted_until < snapshot.last_sample_at - timedelta(seconds=10)
    assert state(camera.send(seconds=1, counter=False), C.POSSIBLE_FREEZE) == "inactive"


def test_low_rate_needs_an_expectation() -> None:
    assert Camera().send(seconds=20).condition(C.LOW_RATE).reason == "expected_rate_unknown"
    camera = Camera(expected_fps=10)
    assert state(camera.send(seconds=15, step=0.1), C.LOW_RATE) == "inactive"
    slow = camera.send(seconds=20, step=0.5)
    assert state(slow, C.LOW_RATE) == "active"
    assert slow.metric("arrival_rate").value == pytest.approx(2, abs=0.3)
    assert state(camera.send(seconds=20, step=0.1), C.LOW_RATE) == "inactive"
    # Silence is not a low rate. It has its own condition.
    assert state(camera.wait(3), C.LOW_RATE) == "unknown"


def test_loss_recovery_and_forgotten_samples() -> None:
    camera = Camera()
    before = camera.ready()
    assert camera.wait(3).availability is Availability.STALE
    assert camera.wait(3).availability is Availability.LOST
    camera.wait(60)
    dark = np.full((720, 1280, 3), 8, np.uint8)
    back = camera.send(dark, 1)
    assert back.generation == before.generation + 1
    assert back.availability is Availability.RECOVERING
    assert back.metric("brightness").samples == 1
    assert back.metric("brightness").value == 8
    assert state(back, C.DARK) == "unknown"
    assert state(back, C.STREAM_LOST) == "active"
    recovered = camera.send(seconds=5)
    assert (recovered.availability, state(recovered, C.STREAM_LOST)) == (Availability.ONLINE, "inactive")


def test_a_new_connection_resets_without_a_silence() -> None:
    camera = Camera()
    camera.send(seconds=20, connection=1)
    snapshot = camera.send(seconds=1, connection=2)
    assert (snapshot.generation, snapshot.metric("brightness").samples) == (1, 1)
    assert snapshot.geometry.reference_id == "session-0"


# ---------- Light and detail ----------


def test_darkness_starts_late_and_ends_only_after_recovery() -> None:
    camera = Camera()
    camera.ready()
    dark = lambda number: view(noise=number) // 8  # noqa: E731
    assert state(camera.send(dark, 4), C.DARK) == "inactive"
    snapshot = camera.send(dark, 6)
    assert state(snapshot, C.DARK) == "active"
    assert snapshot.severity is Severity.WARNING
    # In the dark, nobody can judge sharpness, or whether something covers the view.
    assert snapshot.condition(C.SOFT).reason == "too_dark_to_tell"
    assert snapshot.condition(C.SUSPECTED_OBSTRUCTION).state == "unknown"
    assert state(camera.send(seconds=1), C.DARK) == "active"
    assert state(camera.send(dark, 6), C.DARK) == "active"
    # Between the two limits, nothing changes.
    twilight = np.clip(view(noise=0).astype(int) - view(noise=0).mean() + 55, 0, 255).astype(np.uint8)
    assert 50 < cv2.cvtColor(twilight, cv2.COLOR_BGR2GRAY).mean() < 60
    assert state(camera.send(twilight, 20), C.DARK) == "active"
    assert state(camera.send(seconds=12), C.DARK) == "inactive"


def test_losing_the_stream_does_not_clear_darkness() -> None:
    camera = Camera()
    camera.send(np.full((720, 1280, 3), 8, np.uint8), 15)
    assert state(camera.monitor.snapshot(), C.DARK) == "active"
    snapshot = camera.wait(10)
    assert snapshot.condition(C.DARK).state == "unknown"
    assert snapshot.condition(C.DARK).reason == "stream_lost"


def test_a_single_flash_changes_nothing() -> None:
    camera = Camera()
    camera.ready()
    white = np.full((720, 1280, 3), 255, np.uint8)
    assert state(camera.send(white, 1), C.OVEREXPOSED) == "inactive"
    camera.send(seconds=5)
    assert state(camera.send(white, 12), C.OVEREXPOSED) == "active"
    assert state(camera.send(seconds=12), C.OVEREXPOSED) == "inactive"


def test_softness_is_measured_but_never_explained() -> None:
    camera = Camera()
    camera.ready()
    snapshot = camera.send(lambda number: cv2.GaussianBlur(view(noise=number), (0, 0), 6), 12)
    soft = snapshot.condition(C.SOFT)
    assert (soft.state, soft.severity, soft.reason) == ("active", Severity.NOTICE, "less_detail_than_reference")
    assert "dirt" not in snapshot.model_dump_json()
    assert state(camera.send(seconds=15), C.SOFT) == "inactive"


def test_a_plain_scene_is_not_called_soft() -> None:
    plain = np.full((720, 1280, 3), 128, np.uint8)
    snapshot = Camera().send(plain, 30)
    assert snapshot.condition(C.SOFT).state == "unknown"
    assert snapshot.geometry.status is GeometryStatus.NO_REFERENCE


def test_something_in_front_of_part_of_the_view() -> None:
    camera = Camera()
    camera.ready()

    def covered(number: int) -> np.ndarray:
        picture = view(noise=number)
        picture[:, :760] = 120
        return picture

    snapshot = camera.send(covered, 12)
    assert state(snapshot, C.SUSPECTED_OBSTRUCTION) == "active"
    assert snapshot.condition(C.SOFT).reason == "part_of_the_view_lost_detail"
    assert state(camera.send(seconds=12), C.SUSPECTED_OBSTRUCTION) == "inactive"


def test_all_detail_gone_has_no_known_cause() -> None:
    camera = Camera()
    camera.ready()
    snapshot = camera.send(lambda n: np.full((720, 1280, 3), 120 + n % 2, np.uint8), 12)
    obstruction = snapshot.condition(C.SUSPECTED_OBSTRUCTION)
    assert (obstruction.state, obstruction.reason) == ("unknown", "detail_lost_everywhere")
    assert snapshot.condition(C.SOFT).reason == "detail_lost_everywhere"
    assert state(snapshot, C.SOFT) == "active"
    assert (snapshot.geometry.status, snapshot.geometry.warning) == (GeometryStatus.UNVERIFIED, True)


# ---------- Viewpoint ----------


def test_shaking_and_a_lasting_move_are_different() -> None:
    shaken = Camera()
    before = shaken.ready()
    snapshot = shaken.send(lambda n: view(*((22, 0), (-20, 8), (4, -18))[n % 3], noise=n), 25)
    assert state(snapshot, C.SHAKING) == "active"
    assert state(snapshot, C.VIEW_CHANGED) == "inactive"
    assert snapshot.geometry.status is GeometryStatus.UNSTEADY
    assert snapshot.geometry.trusted_until <= before.last_sample_at + timedelta(seconds=2)
    calm = shaken.send(seconds=20)
    assert (calm.active, calm.geometry.status) == ((), GeometryStatus.STEADY)

    pushed = Camera()
    before = pushed.ready()
    early = pushed.send(lambda n: view(60, 25, noise=n), 5)
    assert state(early, C.VIEW_CHANGED) == "inactive"
    assert (early.geometry.status, early.geometry.warning) == (GeometryStatus.UNSTEADY, False)
    snapshot = pushed.send(lambda n: view(60, 25, noise=n), 20)
    assert state(snapshot, C.VIEW_CHANGED) == "active"
    assert state(snapshot, C.SHAKING) == "inactive"
    assert (snapshot.geometry.status, snapshot.geometry.warning) == (GeometryStatus.MOVED, True)
    assert snapshot.geometry.trusted_until == before.last_sample_at
    offset = snapshot.metric("view_offset")
    assert offset.unit == "px"


def test_a_new_position_is_never_accepted_automatically() -> None:
    camera = Camera()
    trusted = camera.ready().geometry
    moved = camera.send(lambda n: view(60, 25, noise=n), 600, step=4)
    assert moved.geometry.status is GeometryStatus.MOVED
    assert moved.geometry.reference_id == trusted.reference_id
    # Neither a reconnect nor darkness puts the camera back.
    camera.wait(30)
    assert camera.send(lambda n: view(60, 25, noise=n), 5).geometry.status is GeometryStatus.MOVED
    assert camera.send(np.full((720, 1280, 3), 5, np.uint8), 30).geometry.status is GeometryStatus.MOVED
    # A person can approve it.
    camera.monitor.set_reference(view(60, 25), "approved-2")
    approved = camera.send(lambda n: view(60, 25, noise=n), 10).geometry
    assert (approved.status, approved.reference_origin) == (GeometryStatus.STEADY, "approved")
    assert approved.trusted_from > moved.generated_at


def test_a_move_is_noticed_when_load_makes_samples_rare() -> None:
    camera = Camera(limits=HealthLimits(sample_interval_s=9, sample_expires_s=30))
    camera.send(seconds=120)
    assert camera.monitor.snapshot().geometry.status is GeometryStatus.STEADY
    moved = camera.send(lambda n: view(60, 25, noise=n), 60)
    assert (moved.geometry.status, state(moved, C.SHAKING)) == (GeometryStatus.MOVED, "inactive")


def test_a_camera_that_is_put_back_is_trusted_again() -> None:
    camera = Camera()
    camera.ready()
    moved = camera.send(lambda n: view(60, 25, noise=n), 25)
    back = camera.send(seconds=15)
    assert (back.geometry.status, back.active) == (GeometryStatus.STEADY, ())
    assert back.geometry.trusted_from > moved.generated_at


def test_a_different_place_cannot_be_compared() -> None:
    camera = Camera()
    camera.ready()
    other = scene(99)
    snapshot = camera.send(lambda n: view(noise=n, image=other), 20)
    assert snapshot.geometry.status is GeometryStatus.UNVERIFIED
    assert snapshot.geometry.warning
    assert snapshot.geometry.reason == "reference_not_found_in_picture"
    assert state(snapshot, C.VIEW_CHANGED) == "inactive"  # Likely, but not proven.


def test_people_in_the_view_are_not_a_camera_move() -> None:
    camera = Camera()
    camera.ready()

    def busy(number: int) -> np.ndarray:
        picture = view(noise=number)
        for person in range(4):
            left = (number * 40 + person * 300) % 1100
            picture[250:690, left:left + 120] = 40 + 45 * person
        return picture

    snapshot = camera.send(busy, 30)
    assert snapshot.geometry.status is GeometryStatus.STEADY
    assert C.SHAKING not in snapshot.active
    assert C.VIEW_CHANGED not in snapshot.active


def test_weaker_light_is_not_a_camera_move() -> None:
    camera = Camera()
    camera.ready()
    snapshot = camera.send(lambda n: (view(noise=n) * 0.55).astype(np.uint8), 20)
    assert snapshot.geometry.status is GeometryStatus.STEADY


def test_another_picture_size_cannot_be_compared() -> None:
    camera = Camera()
    camera.ready()
    snapshot = camera.send(lambda n: cv2.resize(view(noise=n), (640, 360)), 15)
    assert (snapshot.geometry.status, snapshot.geometry.reason) == (
        GeometryStatus.UNVERIFIED, "picture_size_changed",
    )
    assert snapshot.condition(C.SOFT).reason == "picture_size_changed"


def test_a_camera_that_is_meant_to_move() -> None:
    snapshot = Camera(expected_static=False).send(lambda n: view(n * 7 % 90, noise=n), 30)
    assert snapshot.geometry.status is GeometryStatus.NOT_APPLICABLE
    assert not snapshot.geometry.warning
    assert snapshot.condition(C.VIEW_CHANGED).reason == "camera_is_expected_to_move"


@pytest.mark.parametrize("shift", [(0, 0), (3, 2), (40, 15), (150, 60)])
def test_the_offset_is_right_and_proven(shift) -> None:
    gray = [cv2.cvtColor(view(*at)[::2, ::2], cv2.COLOR_BGR2GRAY) for at in ((0, 0), shift)]
    offset = view_offset(*gray)
    assert (offset.dx, offset.dy) == (
        pytest.approx(-shift[0] / 2, abs=0.6), pytest.approx(-shift[1] / 2, abs=0.6),
    )
    assert view_offset(gray[0], cv2.cvtColor(view(image=scene(5))[::2, ::2], cv2.COLOR_BGR2GRAY)) is None


# ---------- Clocks and counters ----------


def test_delays_need_an_aligned_clock() -> None:
    camera = Camera()
    snapshot = camera.send(seconds=5, captured_at=99_999.0)
    assert snapshot.metric("capture_to_arrival").reason == "no_aligned_capture_time"

    camera = Camera()
    for _ in range(5):
        camera.now += 1
        timing = FrameTiming(captured_at=camera.now - 0.2, aligned=True)
        camera.monitor.observe(view(noise=int(camera.now)), timing)
        camera.now += 0.1
        camera.monitor.processed(timing)
    snapshot = camera.monitor.snapshot()
    assert snapshot.metric("capture_to_arrival").value == pytest.approx(200)
    assert snapshot.metric("capture_to_processed").value == pytest.approx(300)
    assert snapshot.metric("capture_to_processed").samples == 5
    assert Camera().send(seconds=3).metric("capture_to_processed").value is None


@pytest.mark.parametrize(("jump", "reason"), [
    (-5.0, "capture_time_went_back"), (50.0, "capture_time_in_the_future"),
])
def test_capture_times_that_make_no_sense(jump, reason) -> None:
    camera = Camera()
    for offset in (0, 0, 0, jump, 0, 0):
        camera.now += 1
        camera.monitor.observe(
            view(noise=int(camera.now)), FrameTiming(captured_at=camera.now - 0.1 + offset, aligned=True)
        )
    snapshot = camera.monitor.snapshot()
    assert snapshot.metric("capture_to_arrival").value is None
    assert snapshot.metric("capture_to_arrival").reason == reason
    assert snapshot.availability is Availability.ONLINE


def test_the_own_clock_going_back_is_survived() -> None:
    camera = Camera()
    camera.ready()
    camera.now -= 50
    snapshot = camera.monitor.snapshot()
    assert snapshot.availability is Availability.ONLINE
    assert snapshot.metric("frame_age").value == 0
    assert camera.send(seconds=60).availability is Availability.ONLINE


def test_missing_pictures_need_a_camera_counter() -> None:
    camera = Camera()
    for number in (1, 2, 5, 6, 9):
        camera.now += 1
        camera.monitor.observe(view(noise=number), FrameTiming(sequence=number))
    missing = camera.monitor.snapshot().metric("missing_pictures")
    assert (missing.value, missing.samples) == (pytest.approx(4 / 9, abs=1e-4), 9)
    camera.now += 1
    camera.monitor.observe(view(), FrameTiming(sequence=2))
    assert camera.monitor.snapshot().metric("missing_pictures").reason == "source_counter_went_back"
    assert Camera().send(seconds=5, counter=False).metric("missing_pictures").reason == "no_source_counter"


# ---------- Bad input, load, and several cameras ----------


@pytest.mark.parametrize("bad", [
    None, np.zeros((0, 0, 3), np.uint8), np.zeros((4, 4, 3), np.uint8), np.zeros((720, 1280, 3)),
    np.zeros((720, 1280, 2), np.uint8), np.zeros(9, np.uint8), "text",
], ids=["none", "empty", "tiny", "floats", "channels", "flat", "text"])
def test_unusable_pictures_count_as_arrivals_only(bad) -> None:
    camera = Camera()
    for _ in range(20):
        camera.now += 1
        assert not camera.monitor.observe(bad)
    snapshot = camera.monitor.snapshot()
    assert snapshot.availability is Availability.ONLINE
    assert snapshot.metric("brightness").reason == "no_valid_picture"
    assert snapshot.severity is Severity.UNKNOWN
    camera.now += 1
    assert camera.monitor.observe(view())


def test_findings_expire_when_only_unusable_pictures_arrive() -> None:
    camera = Camera()
    camera.send(np.full((720, 1280, 3), 8, np.uint8), 15)
    snapshot = camera.send(np.zeros((4, 4, 3), np.uint8), 20)
    assert snapshot.condition(C.DARK).reason == "no_recent_sample"
    assert snapshot.availability is Availability.ONLINE


def test_gray_and_transparent_pictures_work() -> None:
    for code in (cv2.COLOR_BGR2GRAY, cv2.COLOR_BGR2BGRA):
        snapshot = Camera().send(lambda n, code=code: cv2.cvtColor(view(noise=n), code), 15)
        assert snapshot.geometry.status is GeometryStatus.STEADY


def test_only_some_pictures_are_measured() -> None:
    camera = Camera()
    measured = 0
    for number in range(300):
        camera.now += 1 / 30
        measured += camera.monitor.observe(view(noise=number + 1))
    assert 9 <= measured <= 11
    snapshot = camera.monitor.snapshot()
    assert snapshot.metric("arrival_rate").value == pytest.approx(30, abs=1.5)
    assert snapshot.metric("brightness").samples == measured


def test_expensive_measuring_happens_less_often() -> None:
    cost = iter(range(10_000))
    camera = Camera(cost_clock=lambda: next(cost) * 0.2)  # Every measurement seems to take 0.2 s.
    measured = 0
    for number in range(40):
        camera.now += 1
        measured += camera.monitor.observe(view(noise=number + 1))
    assert measured == 10  # 0.2 s of every 4 s is 5%.


def costing(seconds) -> dict:
    """Let every measurement seem to take that long. ``seconds`` can be a list; its last entry goes on."""
    costs, at, calls = list(seconds) if isinstance(seconds, list) else [seconds], [0.0], [0]

    def clock() -> float:
        calls[0] += 1
        if calls[0] % 2 == 0:
            at[0] += costs.pop(0) if len(costs) > 1 else costs[0]
        return at[0]

    return {"cost_clock": clock}


@pytest.mark.parametrize("cost", [0.001, 0.08, 0.2, 0.6, 1.5, 4.0])
@pytest.mark.parametrize(("picture", "condition"), [(255, C.OVEREXPOSED), (8, C.DARK)])
def test_bad_light_is_found_after_the_same_time_on_every_device(cost, picture, condition) -> None:
    camera = Camera(**costing(cost))
    camera.send(seconds=30)
    assert state(camera.monitor.snapshot(), condition) == "inactive"
    bad = np.full((720, 1280, 3), picture, np.uint8)
    # Three of five looks, and then the five seconds a finding has to last.
    assert state(camera.send(bad, 7), condition) == "inactive"
    assert state(camera.send(bad, 2), condition) == "active"
    assert state(camera.send(seconds=7), condition) == "active"
    assert state(camera.send(seconds=2), condition) == "inactive"


def test_one_slow_measurement_does_not_delay_the_next_ones() -> None:
    """The first one can take a second, because OpenCV gets ready. So can one while another program starts."""
    camera = Camera(**costing([1.0, 0.02, 0.02, 0.02, 0.02, 0.9, 0.02]))
    measured = []
    for number in range(30):
        camera.now += 1
        measured.append(camera.monitor.observe(view(noise=number + 1)))
    assert measured[1:4] == [False] * 3 and all(measured[4:])


def test_findings_do_not_flicker_on_a_slow_device() -> None:
    camera = Camera(**costing(1.5))
    camera.send(seconds=200)
    soft, seen = lambda number: cv2.GaussianBlur(view(noise=number), (0, 0), 6), set()
    camera.send(soft, 200)
    for _ in range(100):
        snapshot = camera.send(soft, 1)
        seen.add((state(snapshot, C.SOFT), snapshot.condition(C.SOFT).reason))
    assert seen == {("active", "less_detail_than_reference")}
    # When measuring really stops, the answer is unknown again, and light is still judged.
    camera.monitor._measure = lambda *_: None
    snapshot = camera.send(soft, 120)
    assert snapshot.condition(C.SOFT).reason == "no_recent_sample" and state(snapshot, C.DARK) == "inactive"


def test_looking_at_the_light_measures_the_same_brightness() -> None:
    from lumen.camera.quality import measure_gray

    for picture in (view(), view(120, 60), cv2.cvtColor(view(), cv2.COLOR_BGR2GRAY), cv2.cvtColor(view(), cv2.COLOR_BGR2BGRA)):
        camera = Camera()
        camera.monitor._look_at_light(picture, 101.0)
        gray = picture if picture.ndim == 2 else cv2.cvtColor(picture[..., :3], cv2.COLOR_BGR2GRAY)
        assert camera.monitor._light[-1][1] == pytest.approx(measure_gray(gray).brightness, abs=3)
    for wrong in (None, np.zeros((720, 1280, 3)), np.zeros((8, 8, 3), np.uint8), "x"):
        camera = Camera()
        camera.monitor._look_at_light(wrong, 101.0)
        assert not camera.monitor._light


def test_a_busy_monitor_only_counts(monkeypatch) -> None:
    camera = Camera()
    inside, leave = Event(), Event()
    real = camera.monitor._measure

    def slow(*values):
        inside.set()
        assert leave.wait(10)
        return real(*values)

    monkeypatch.setattr(camera.monitor, "_measure", slow)
    camera.now += 1
    thread = Thread(target=camera.monitor.observe, args=(view(),))
    thread.start()
    assert inside.wait(10)
    for _ in range(5):
        camera.now += 1
        assert not camera.monitor.observe(view())
    assert camera.monitor.snapshot().availability is Availability.ONLINE  # Reading does not wait either.
    # A reconnect during the measurement makes its result worthless.
    camera.monitor.observe(view(), FrameTiming(connection=1))
    camera.monitor.observe(view(), FrameTiming(connection=2))
    leave.set()
    thread.join(10)
    assert camera.monitor.snapshot().metric("brightness").samples == 0


def test_memory_stays_bounded() -> None:
    camera = Camera(limits=HealthLimits(window_s=20))
    camera.send(seconds=400)
    monitor = camera.monitor
    for values, most in (
        (monitor._samples, 21), (monitor._buckets, 41), (monitor._offsets, 64), (monitor._costs, 120),
        (monitor._arrival_delays, 120), (monitor._processing_delays, 120),
    ):
        assert len(values) <= most == values.maxlen
    # One small gray reference is the only picture that is kept.
    assert monitor._reference.gray.shape == (360, 640)
    assert monitor._candidate is None
    assert not any(isinstance(value, np.ndarray) for sample in monitor._samples for value in vars(sample).values())


def test_two_cameras_in_parallel_do_not_mix() -> None:
    clock = SimpleNamespace(now=0.0)
    registry = CameraHealthRegistry(clock=lambda: clock.now)
    bright, dark = registry.watch("cam01", "usb"), registry.watch("cam02", "usb")
    pictures = {bright: view(noise=0), dark: np.full((720, 1280, 3), 8, np.uint8)}
    for _ in range(15):
        clock.now += 1
        threads = [Thread(target=item.observe, args=(picture,)) for item, picture in pictures.items()]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    first, second = registry.snapshots(camera_scope=None)
    assert (first.camera_id, state(first, C.DARK)) == ("cam01", "inactive")
    assert (second.camera_id, state(second, C.DARK)) == ("cam02", "active")
    assert first.metric("brightness").samples == second.metric("brightness").samples == 15


# ---------- Registry and contract ----------


def test_the_registry_is_bounded_scoped_and_watches_silence() -> None:
    clock = SimpleNamespace(now=0.0)
    registry = CameraHealthRegistry(max_cameras=2, forget_after_s=100, clock=lambda: clock.now)
    monitor = registry.watch("cam01", "usb")
    assert registry.watch("cam01", "usb") is monitor
    registry.watch("cam02", "usb")
    with pytest.raises(ValueError, match="at most 2"):
        registry.watch("cam03", "usb")
    assert [item.camera_id for item in registry.snapshots(camera_scope=frozenset({"cam02"}))] == ["cam02"]
    assert registry.snapshots(camera_scope=frozenset()) == []
    with pytest.raises(TypeError):
        registry.snapshots()
    clock.now = 10
    registry.tick()  # No picture ever arrived.
    assert {item.availability for item in registry.snapshots(camera_scope=None)} == {Availability.LOST}
    clock.now = 60
    monitor.observe(view())
    clock.now = 120
    assert registry.watch("cam03", "usb").camera_id == "cam03"  # cam02 was silent for too long.
    registry.unwatch("cam01", "usb")
    assert [item.camera_id for item in registry.snapshots(camera_scope=None)] == ["cam03"]


def test_no_picture_reaches_the_disk(monkeypatch, tmp_path) -> None:
    def refuse(*args, **_):
        pytest.fail(f"wrote a file: {args[0]}")

    monkeypatch.chdir(tmp_path)
    camera = Camera()
    real = builtins.open
    monkeypatch.setattr(
        builtins, "open",
        lambda file, mode="r", *a, **k: real(file, mode, *a, **k) if set(mode) <= set("rbt") else refuse(file),
    )
    for name in ("imwrite", "VideoWriter"):
        monkeypatch.setattr(cv2, name, refuse)
    for name in ("save", "savez", "savez_compressed"):
        monkeypatch.setattr(np, name, refuse)
    camera.ready()
    camera.send(lambda n: view(60, 25, noise=n), 20)
    camera.wait(20)
    assert list(tmp_path.iterdir()) == []


def test_snapshots_hold_no_picture_and_survive_json() -> None:
    camera = Camera(expected_fps=1)
    camera.ready()
    snapshot = camera.send(lambda n: view(60, 25, noise=n), 25)
    text = snapshot.model_dump_json()
    assert len(text) < 6000
    assert CameraHealthSnapshot.model_validate_json(text) == snapshot
    with pytest.raises(ValidationError):
        snapshot.severity = Severity.OK


def test_the_fixture_for_later_modules_matches_the_contract() -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    snapshots = [CameraHealthSnapshot.model_validate(item) for item in data["snapshots"]]
    assert {item.schema_version for item in snapshots} == {health.HEALTH_SCHEMA_VERSION}
    assert [item.geometry.status for item in snapshots] == [
        GeometryStatus.STEADY, GeometryStatus.MOVED, GeometryStatus.UNVERIFIED,
    ]
    assert snapshots[2].availability is Availability.LOST
    fresh = Camera(expected_fps=1).ready()
    for item in snapshots:
        assert [entry.condition for entry in item.conditions] == [entry.condition for entry in fresh.conditions]
        assert [(entry.name, entry.unit) for entry in item.metrics] == [
            (entry.name, entry.unit) for entry in fresh.metrics
        ]


@pytest.mark.parametrize("values", [
    {"camera_id": ""}, {"source_id": "rtsp://user:secret@camera/stream"}, {"expected_fps": 0},
])
def test_wrong_names_and_rates_are_refused(values) -> None:
    with pytest.raises(ValueError) as error:
        CameraHealthMonitor(**{"camera_id": "cam01", "source_id": "usb", **values})
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("values", [
    {"window_s": 0}, {"max_load": 2}, {"stale_after_s": 9}, {"low_rate_share": 0.9},
    {"sample_interval_s": 0.001}, {"moved_after_s": float("nan")},
])
def test_wrong_limits_are_refused(values) -> None:
    with pytest.raises(ValueError):
        HealthLimits(**values)


def test_an_empty_reference_is_refused() -> None:
    monitor = Camera().monitor
    for picture in (np.zeros((720, 1280, 3), np.uint8), None):
        with pytest.raises(ValueError, match="too little detail"):
            monitor.set_reference(picture, "x")
    with pytest.raises(ValueError, match="reference_id"):
        monitor.set_reference(view(), " ")


def test_numbers_agree_with_the_camera_check(static_pattern_video: Path) -> None:
    check = check_video(static_pattern_video, target_fps=10, max_frames=5)
    camera = Camera()
    capture = cv2.VideoCapture(str(static_pattern_video))
    for _ in range(5):
        _, picture = capture.read()
        camera.send(picture, 1)
    capture.release()
    snapshot = camera.monitor.snapshot()
    assert snapshot.metric("brightness").value == pytest.approx(check.brightness, abs=0.5)
    assert snapshot.metric("contrast").value == pytest.approx(check.contrast, abs=0.5)
    assert snapshot.metric("sharpness").value == pytest.approx(check.laplacian_variance, rel=0.02)
