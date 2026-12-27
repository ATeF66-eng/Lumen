"""Watch the health of running cameras: light, sharpness, arrival of pictures, and viewpoint.

A :class:`CameraHealthMonitor` belongs to one camera and source. Call :meth:`~CameraHealthMonitor.observe`
for every picture that arrives; it measures only some of them. Call :meth:`~CameraHealthMonitor.tick`
from time to time, because a camera that is silent sends nothing that could report the silence.

Three clocks are kept apart:

* *arrival*: when a picture reached Lumen, by the monitor's own clock. Always known.
* *capture*: when the camera took it. Used only when the source says it is on the same clock.
* *processing*: when somebody finished with it. Known only through :meth:`~CameraHealthMonitor.processed`.

Everything here is advice. It never hides, delays, or changes a safety event (D-039), never accepts a new
camera position by itself, and never writes a picture to disk. ``docs/CAMERA_HEALTH.md`` has the details.
"""

from __future__ import annotations

import re
import zlib
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from math import ceil, hypot
from statistics import median
from threading import Lock
from time import monotonic, perf_counter
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from lumen.camera.motion import _analysis_gray, _to_gray
from lumen.camera.quality import (
    BRIGHT_BRIGHTNESS,
    DARK_BRIGHTNESS,
    LOW_BLUR_VARIANCE,
    LOW_CONTRAST,
    PictureQuality,
    cell_contrast,
    measure_gray,
)
from lumen.camera.viewpoint import ViewOffset, has_enough_detail, view_offset
from lumen.schemas import LumenModel, utcnow

HEALTH_SCHEMA_VERSION = "1.0"
_ANALYSIS_WIDTH = 640
_SHARPNESS_WIDTH = 1920
_BUCKET_S = 0.25
#: A label, never an address: stream addresses can contain passwords.
_SOURCE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"


# ---------- What consumers read ----------


class Availability(StrEnum):
    """Whether pictures arrive."""

    WAITING = "waiting"
    ONLINE = "online"
    STALE = "stale"
    LOST = "lost"
    #: Pictures arrive again, but not yet for long enough to call it stable.
    RECOVERING = "recovering"


class Severity(StrEnum):
    """How much a finding matters. ``unknown`` means there was not enough evidence."""

    OK = "ok"
    UNKNOWN = "unknown"
    NOTICE = "notice"
    WARNING = "warning"
    CRITICAL = "critical"


class HealthCondition(StrEnum):
    """What can be wrong. Names describe the picture, not a proven cause."""

    STREAM_LOST = "stream_lost"
    LOW_RATE = "low_rate"
    DARK = "dark"
    OVEREXPOSED = "overexposed"
    SOFT = "soft"
    SUSPECTED_OBSTRUCTION = "suspected_obstruction"
    POSSIBLE_FREEZE = "possible_freeze"
    SHAKING = "shaking"
    VIEW_CHANGED = "view_changed"


SEVERITIES: dict[HealthCondition, Severity] = {
    HealthCondition.STREAM_LOST: Severity.CRITICAL,
    HealthCondition.LOW_RATE: Severity.NOTICE,
    HealthCondition.DARK: Severity.WARNING,
    HealthCondition.OVEREXPOSED: Severity.WARNING,
    HealthCondition.SOFT: Severity.NOTICE,
    HealthCondition.SUSPECTED_OBSTRUCTION: Severity.WARNING,
    HealthCondition.POSSIBLE_FREEZE: Severity.WARNING,
    HealthCondition.SHAKING: Severity.NOTICE,
    HealthCondition.VIEW_CHANGED: Severity.WARNING,
}


class GeometryStatus(StrEnum):
    """Whether places in the picture still mean the same places as in the reference."""

    NOT_APPLICABLE = "not_applicable"
    NO_REFERENCE = "no_reference"
    STEADY = "steady"
    UNSTEADY = "unsteady"
    MOVED = "moved"
    UNVERIFIED = "unverified"


ConditionState = Literal["active", "inactive", "unknown"]
MetricUnit = Literal["level_0_255", "variance", "fps", "s", "ms", "ratio", "px"]


class _HealthModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConditionReport(_HealthModel):
    """One condition. ``since`` is when the current state was reached."""

    condition: HealthCondition
    state: ConditionState
    severity: Severity
    reason: str = Field(min_length=1)
    since: datetime | None = None


class HealthMetric(_HealthModel):
    """One measured number with its unit and sample count, or the reason it is missing."""

    name: str = Field(min_length=1)
    value: float | None = Field(default=None, allow_inf_nan=False)
    unit: MetricUnit
    samples: int = Field(ge=0)
    reason: str | None = None

    @model_validator(mode="after")
    def _value_or_reason(self) -> HealthMetric:
        if (self.value is None) == (self.reason is None):
            raise ValueError("a metric has either a value or a reason for missing it")
        return self


class GeometryReport(_HealthModel):
    """Whether zones drawn for the reference view can be trusted.

    ``trusted_from`` and ``trusted_until`` are the last stretch in which the view was proven to match.
    A ``session`` reference was taken when watching began. It proves only that the view did not change
    since then, not that zones drawn earlier fit it. An ``approved`` one was set by the caller.
    """

    status: GeometryStatus
    warning: bool
    reason: str = Field(min_length=1)
    reference_id: str | None = None
    reference_origin: Literal["session", "approved"] | None = None
    trusted_from: datetime | None = None
    trusted_until: datetime | None = None


class CameraHealthSnapshot(_HealthModel):
    """The health of one camera and source at one moment."""

    schema_version: Literal["1.0"] = HEALTH_SCHEMA_VERSION
    camera_id: str = Field(min_length=1, max_length=128)
    source_id: str = Field(pattern=_SOURCE_PATTERN)
    generated_at: datetime
    availability: Availability
    severity: Severity
    #: Changes when the source reconnects. Samples from before are not used any more.
    generation: int = Field(ge=0)
    observed_from: datetime | None = None
    window_s: float = Field(gt=0)
    last_frame_at: datetime | None = None
    last_sample_at: datetime | None = None
    conditions: tuple[ConditionReport, ...]
    metrics: tuple[HealthMetric, ...]
    geometry: GeometryReport

    def condition(self, name: HealthCondition) -> ConditionReport:
        return next(item for item in self.conditions if item.condition is name)

    def metric(self, name: str) -> HealthMetric:
        return next(item for item in self.metrics if item.name == name)

    @property
    def active(self) -> tuple[HealthCondition, ...]:
        return tuple(item.condition for item in self.conditions if item.state == "active")


# ---------- What callers provide ----------


@dataclass(frozen=True)
class FrameTiming:
    """What the source knows about a picture. Leave out everything it does not know for certain."""

    #: Capture time. Set ``aligned`` only when it comes from the monitor's own clock.
    captured_at: float | None = None
    aligned: bool = False
    #: A number the *camera or driver* counts up for every picture. A counter in Lumen's own buffer
    #: does not qualify, because it cannot notice pictures that never arrived.
    sequence: int | None = None
    #: Changes when the source was opened again.
    connection: int | None = None


@dataclass(frozen=True)
class HealthLimits:
    """Limits and waiting times. A condition starts after ``_after`` seconds of evidence."""

    window_s: float = 60.0
    sample_interval_s: float = 1.0
    #: Measuring holds the calling thread for at most this share of the time. OpenCV uses several
    #: cores meanwhile, so the processor time is higher. On a slow device it happens less often. Only the
    #: light is looked at every ``sample_interval_s`` on every device, because that costs next to nothing.
    max_load: float = 0.05
    stale_after_s: float = 2.0
    lost_after_s: float = 5.0
    recovered_after_s: float = 3.0
    #: Without a new sample for this long, findings about the picture become unknown. If this device needs
    #: longer pauses between two samples, it is three of them.
    sample_expires_s: float = 15.0
    picture_after_s: float = 5.0
    picture_clear_s: float = 5.0
    freeze_after_s: float = 10.0
    rate_window_s: float = 10.0
    low_rate_share: float = 0.5
    low_rate_clear_share: float = 0.7
    warmup_s: float = 10.0
    warmup_samples: int = 5
    #: Shares of the picture width.
    moved_share: float = 0.01
    shake_share: float = 0.005
    shake_window_s: float = 5.0
    shake_after_s: float = 3.0
    moved_after_s: float = 10.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not value > 0:
                raise ValueError(f"{name} must be positive")
        if self.max_load > 1 or self.low_rate_share >= self.low_rate_clear_share:
            raise ValueError("load must be at most 1, and a low rate must clear above its limit")
        if not self.stale_after_s < self.lost_after_s:
            raise ValueError("stale_after_s must be shorter than lost_after_s")
        if self.window_s / self.sample_interval_s > 3600:
            raise ValueError("the window holds too many samples")


# ---------- Inside ----------

#: Evidence that is neither for nor against. The state stays, but waiting starts again.
_BETWEEN = "between"
#: How much blue, green, and red count for brightness, as in OpenCV.
_GRAY_WEIGHTS = np.array([0.114, 0.587, 0.299])
_Evidence = bool | Literal["between"] | None


class _Latch:
    """A state that changes only after evidence lasted long enough. Starts as unknown."""

    def __init__(self, start_s: float, clear_s: float) -> None:
        self._start_s, self._clear_s = start_s, clear_s
        self.reset("no_samples_yet")

    def reset(self, reason: str) -> None:
        self.state: bool | None = None
        self.reason, self.since = reason, None
        self._pending: bool | None = None
        self._pending_since = 0.0

    def update(self, now: float, evidence: _Evidence, reason: str) -> None:
        if evidence is None:
            if self.state is not None or self.reason != reason:
                self.reset(reason)
                self.since = now
            return
        if evidence == _BETWEEN or evidence == self.state:
            self._pending = None
            if evidence == self.state:
                self.reason = reason
            return
        if self._pending != evidence:
            self._pending, self._pending_since = bool(evidence), now
        if now - self._pending_since >= (self._start_s if evidence else self._clear_s):
            self.state, self.reason, self.since = bool(evidence), reason, now
            self._pending = None


@dataclass(frozen=True)
class _Reference:
    gray: np.ndarray
    cells: np.ndarray
    sharpness: float
    size: tuple[int, int]
    id: str
    origin: Literal["session", "approved"]


@dataclass(frozen=True)
class _Sample:
    at: float
    quality: PictureQuality
    size: tuple[int, int]
    digest: int
    #: Whether the source proved that this is a newer picture than the last sample.
    advanced: bool
    offset: ViewOffset | None = None


@dataclass
class _Bucket:
    index: int
    arrived: int = 0
    missing: int = 0


@dataclass
class _Candidate:
    gray: np.ndarray
    cells: np.ndarray
    size: tuple[int, int]
    since: float
    sharpness: list[float] = field(default_factory=list)


def _band(value: float, limit: float, clear: float) -> _Evidence:
    """Compare with a limit and a clearing limit on its other side."""
    if limit < clear:
        return True if value < limit else False if value > clear else _BETWEEN
    return True if value > limit else False if value < clear else _BETWEEN


class CameraHealthMonitor:
    """Watch one camera and source. Safe to call from several threads."""

    def __init__(
        self,
        camera_id: str,
        source_id: str,
        *,
        expected_fps: float | None = None,
        expected_static: bool = True,
        limits: HealthLimits | None = None,
        clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], datetime] = utcnow,
        cost_clock: Callable[[], float] = perf_counter,
    ) -> None:
        if expected_fps is not None and not expected_fps > 0:
            raise ValueError("expected_fps must be positive")
        if not camera_id.strip() or len(camera_id) > 128:
            raise ValueError("camera_id must have 1 to 128 characters")
        if not re.fullmatch(_SOURCE_PATTERN, source_id):
            raise ValueError("source_id must be a plain label, not an address")
        self.camera_id, self.source_id = camera_id, source_id
        self.limits = limits or HealthLimits()
        self._expected_fps, self._static = expected_fps, expected_static
        self._clock, self._wall_clock, self._cost_clock = clock, wall_clock, cost_clock
        self._lock = Lock()
        self._measuring = Lock()
        self._now = clock()
        self._began = self._now
        self._reference: _Reference | None = None
        self._generation = 0
        self._connection: int | None = None
        self._last_arrival: float | None = None
        limits = self.limits
        picture = limits.picture_after_s, limits.picture_clear_s
        self._latches = {
            HealthCondition.STREAM_LOST: _Latch(0.0, limits.recovered_after_s),
            HealthCondition.LOW_RATE: _Latch(*picture),
            HealthCondition.DARK: _Latch(*picture),
            HealthCondition.OVEREXPOSED: _Latch(*picture),
            HealthCondition.SOFT: _Latch(*picture),
            HealthCondition.SUSPECTED_OBSTRUCTION: _Latch(*picture),
            HealthCondition.POSSIBLE_FREEZE: _Latch(limits.freeze_after_s, 0.0),
            HealthCondition.SHAKING: _Latch(limits.shake_after_s, limits.shake_window_s),
            HealthCondition.VIEW_CHANGED: _Latch(limits.moved_after_s, limits.picture_clear_s),
        }
        self._samples: deque[_Sample] = deque(
            maxlen=ceil(limits.window_s / limits.sample_interval_s) + 1
        )
        #: When, and how bright. Whole samples count too.
        self._light: deque[tuple[float, float]] = deque(maxlen=5)
        self._buckets: deque[_Bucket] = deque(maxlen=ceil(limits.rate_window_s / _BUCKET_S) + 1)
        self._arrival_delays: deque[float] = deque(maxlen=120)
        self._processing_delays: deque[float] = deque(maxlen=120)
        self._costs: deque[float] = deque(maxlen=120)
        self._trusted: tuple[float, float] | None = None
        self._trust_open = False
        self._forget_samples("no_samples_yet")

    # ---------- Input ----------

    def observe(self, frame: np.ndarray | None, timing: FrameTiming | None = None) -> bool:
        """Count an arrival and measure it when a sample is due. Return whether it was measured.

        Counting takes microseconds. If another thread is still measuring, this picture is counted only.
        """
        timing = timing or FrameTiming()
        with self._lock:
            now = self._advance()
            self._arrive(now, timing)
            if now < self._next_sample_at or not self._measuring.acquire(blocking=False):
                self._look_at_light(frame, now)
                return False
            generation, reference, candidate = self._generation, self._reference, self._candidate
            advanced = self._advances(timing)
            # Ask for the next one after a full pause even if this one turns out to be unusable.
            self._next_sample_at = now + self.limits.sample_interval_s
        try:
            began = self._cost_clock()
            measured = self._measure(frame, now, advanced, reference, candidate)
            cost = max(0.0, self._cost_clock() - began)
        finally:
            self._measuring.release()
        with self._lock:
            self._costs.append(cost)
            self._next_sample_at = max(self._next_sample_at, now + self._pause())
            # A reconnect or a new reference during the measurement makes the result meaningless.
            if generation != self._generation or reference is not self._reference:
                return False
            if measured is None:
                self._invalid += 1
                return False
            sample, gray, cells = measured
            self._accept(sample, gray, cells)
            self._judge_time(self._now)
        return True

    def processed(self, timing: FrameTiming) -> None:
        """Record that work on a picture is finished. Ignored without a trustworthy capture time."""
        with self._lock:
            now = self._advance()
            if self._capture_problem is None and timing.aligned and timing.captured_at is not None:
                delay = now - timing.captured_at
                if delay >= 0:
                    self._processing_delays.append(delay * 1000)

    def tick(self) -> None:
        """Apply everything that depends on time. Call it about once a second, with or without pictures."""
        with self._lock:
            self._judge_time(self._advance())

    def set_reference(self, frame: np.ndarray, reference_id: str) -> None:
        """Use a picture that a person approved as the right view.

        This is the only way to accept a new camera position. The caller checks who may do that.
        """
        gray = self._gray(frame)
        small = None if gray is None else _analysis_gray(gray, _ANALYSIS_WIDTH)[0]
        if gray is None or small is None or not has_enough_detail(small):
            raise ValueError("the picture has too little detail to serve as a reference")
        if not reference_id.strip():
            raise ValueError("reference_id must not be empty")
        reference = _Reference(
            small.copy(), cell_contrast(small), self._sharpness(gray).laplacian_variance,
            gray.shape[:2], reference_id, "approved",
        )
        with self._lock:
            self._advance()
            self._reference, self._candidate = reference, None
            self._trusted, self._trust_open = None, False
            self._forget_view("no_samples_yet")
            for name in (HealthCondition.SOFT, HealthCondition.SUSPECTED_OBSTRUCTION):
                self._latches[name].reset("no_samples_yet")

    @property
    def last_arrival(self) -> float:
        """When the last picture arrived, or when watching began, on the monitor's clock."""
        with self._lock:
            return self._began if self._last_arrival is None else self._last_arrival

    # ---------- Clocks and arrivals ----------

    def _advance(self) -> float:
        """Read the clock. A clock that jumps back stands still until it catches up."""
        self._now = max(self._now, self._clock())
        return self._now

    def _arrive(self, now: float, timing: FrameTiming) -> None:
        new_connection = (
            timing.connection is not None and self._connection is not None
            and timing.connection != self._connection
        )
        silent = self._last_arrival is not None and now - self._last_arrival >= self.limits.lost_after_s
        if new_connection or silent:
            self._judge_time(now)
            self._generation += 1
            self._forget_samples("reconnected")
        if timing.connection is not None:
            self._connection = timing.connection
        if self._first_arrival is None:
            self._first_arrival = now
        self._last_arrival = now
        index = int(now / _BUCKET_S)
        if not self._buckets or self._buckets[-1].index != index:
            self._buckets.append(_Bucket(index))
        self._buckets[-1].arrived += 1
        self._count_sequence(timing.sequence)
        self._check_capture_time(now, timing)

    def _count_sequence(self, sequence: int | None) -> None:
        if sequence is None:
            self._sequence_problem = self._sequence_problem or "no_source_counter"
            return
        if self._sequence is not None and sequence < self._sequence:
            self._sequence_problem = "source_counter_went_back"
        elif self._sequence is not None:
            self._buckets[-1].missing += max(0, sequence - self._sequence - 1)
        self._sequence = sequence

    def _check_capture_time(self, now: float, timing: FrameTiming) -> None:
        captured = timing.captured_at
        if self._capture_problem in {"capture_time_went_back", "capture_time_in_the_future"}:
            return  # One impossible time makes this connection's clock useless.
        if captured is None or not timing.aligned:
            self._capture_problem = self._capture_problem or "no_aligned_capture_time"
        elif self._captured_at is not None and captured < self._captured_at:
            self._capture_problem = "capture_time_went_back"
        elif captured > now + 0.001:
            self._capture_problem = "capture_time_in_the_future"
        elif self._capture_problem is None:
            self._arrival_delays.append(max(0.0, now - captured) * 1000)
        if captured is not None:
            self._captured_at = captured

    def _advances(self, timing: FrameTiming) -> bool:
        """Whether the source itself proves that time went on since the last sample."""
        before, self._sampled_timing = self._sampled_timing, timing
        if before is None:
            return False
        if self._sequence_problem is None and before.sequence is not None and timing.sequence is not None:
            return timing.sequence > before.sequence
        return False

    def _forget_samples(self, reason: str) -> None:
        """Start again after a reconnect. The reference stays, because the camera may have moved."""
        self._samples.clear()
        self._light.clear()
        self._buckets.clear()
        for values in (self._arrival_delays, self._processing_delays):
            values.clear()
        self._first_arrival: float | None = None
        self._sequence: int | None = None
        self._sequence_problem: str | None = None
        self._captured_at: float | None = None
        self._capture_problem: str | None = None
        self._sampled_timing: FrameTiming | None = None
        self._candidate: _Candidate | None = None
        self._invalid = 0
        self._next_sample_at = float("-inf")
        for name, latch in self._latches.items():
            if name is not HealthCondition.STREAM_LOST and name is not HealthCondition.VIEW_CHANGED:
                latch.reset(reason)
        self._forget_view(reason, keep_moved=True)

    def _forget_view(self, reason: str, *, keep_moved: bool = False) -> None:
        self._offsets: deque[tuple[float, ViewOffset]] = deque(maxlen=64)
        self._unproven_since: float | None = None
        self._unproven_reason = reason
        self._trust_open = False
        self._latches[HealthCondition.SHAKING].reset(reason)
        # A lost connection does not put a moved camera back.
        if not (keep_moved and self._latches[HealthCondition.VIEW_CHANGED].state):
            self._latches[HealthCondition.VIEW_CHANGED].reset(reason)

    def _pause(self) -> float:
        """Return how long to wait between two samples, so that measuring stays below its share of the time.

        The usual cost decides, not the last one: a single slow measurement, such as the first one or one while another
        program started, says nothing about the next. Until three are known, the pause is at most four intervals.
        """
        limits, last = self.limits, list(self._costs)[-5:]
        if len(last) < 3:
            return max(limits.sample_interval_s, min(min(last) / limits.max_load, 4 * limits.sample_interval_s))
        return max(limits.sample_interval_s, median(last) / limits.max_load)

    def _look_at_light(self, frame: np.ndarray | None, now: float) -> None:
        """Judge only the light, from every eighth pixel, when no whole sample is due. It takes less than a tenth of a millisecond.

        A dark or a dazzled camera is found after the same time on every device, however long a whole sample takes there.
        """
        if self._light and now - self._light[-1][0] < self.limits.sample_interval_s:
            return
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim not in (2, 3) or min(frame.shape[:2]) < 32 or (
                frame.ndim == 3 and frame.shape[2] not in (3, 4)):
            return
        some = frame[::8, ::8]
        self._light.append((now, float(some.mean() if some.ndim == 2 else some[..., :3].mean(axis=(0, 1)) @ _GRAY_WEIGHTS)))
        self._judge_light(now)

    # ---------- Measuring, without holding the lock ----------

    @staticmethod
    def _gray(frame: np.ndarray | None) -> np.ndarray | None:
        if (
            not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim not in (2, 3)
            or (frame.ndim == 3 and frame.shape[2] not in (3, 4)) or min(frame.shape[:2]) < 32
        ):
            return None
        return _to_gray(frame)

    @staticmethod
    def _sharpness(gray: np.ndarray) -> PictureQuality:
        return measure_gray(_analysis_gray(gray, _SHARPNESS_WIDTH)[0])

    def _measure(
        self, frame: np.ndarray | None, now: float, advanced: bool,
        reference: _Reference | None, candidate: _Candidate | None,
    ) -> tuple[_Sample, np.ndarray, np.ndarray] | None:
        gray = self._gray(frame)
        if gray is None:
            return None
        small, _ = _analysis_gray(gray, _ANALYSIS_WIDTH)
        quality = self._sharpness(gray)
        compare = reference or candidate
        offset = None
        if (
            self._static and compare is not None and compare.size == gray.shape[:2]
            and quality.brightness >= DARK_BRIGHTNESS / 2
        ):
            offset = view_offset(compare.gray, small)
        digest = zlib.crc32(np.ascontiguousarray(gray[::3, ::3]))
        sample = _Sample(now, quality, gray.shape[:2], digest, advanced, offset)
        # ``small`` can be the caller's own picture, which it may reuse.
        return sample, small.copy(), cell_contrast(small)

    # ---------- Judging one sample ----------

    def _accept(self, sample: _Sample, gray: np.ndarray, cells: np.ndarray) -> None:
        now, before = sample.at, self._samples[-1] if self._samples else None
        repeated = before is not None and before.digest == sample.digest and before.size == sample.size
        self._samples.append(sample)
        self._light.append((now, sample.quality.brightness))
        self._judge_light(now)
        if repeated and sample.advanced:
            # Newer pictures that look exactly the same: a still scene, or a camera that repeats itself.
            self._update(HealthCondition.POSSIBLE_FREEZE, now, None, "identical_but_counting")
        elif before is not None:
            self._update(
                HealthCondition.POSSIBLE_FREEZE, now, repeated,
                "identical_pictures" if repeated else "pictures_change",
            )
        dark = self._light_problem()
        if self._reference is None:
            self._warm_up(sample, gray, cells, usable=dark is None and not (repeated and not sample.advanced))
        self._judge_detail(sample, cells, dark)
        self._judge_view(sample, gone_dark=dark, unproven_repeat=repeated and not sample.advanced)

    def _update(self, name: HealthCondition, now: float, evidence: _Evidence, reason: str) -> None:
        self._latches[name].update(now, evidence, reason)

    def _recent(self, name: str) -> float:
        """Median of the last samples, so that one flash or shadow decides nothing."""
        return median(getattr(item.quality, name) for item in list(self._samples)[-5:])

    def _judge_light(self, now: float) -> None:
        # The median of the last five, so that one flash or shadow decides nothing.
        brightness = median(value for _, value in self._light)
        self._update(
            HealthCondition.DARK, now, _band(brightness, DARK_BRIGHTNESS, DARK_BRIGHTNESS + 10),
            "low_brightness" if brightness < DARK_BRIGHTNESS else "enough_light",
        )
        self._update(
            HealthCondition.OVEREXPOSED, now,
            _band(brightness, BRIGHT_BRIGHTNESS, BRIGHT_BRIGHTNESS - 10),
            "high_brightness" if brightness > BRIGHT_BRIGHTNESS else "not_too_bright",
        )

    def _light_problem(self) -> str | None:
        brightness = self._samples[-1].quality.brightness
        if brightness < DARK_BRIGHTNESS or self._latches[HealthCondition.DARK].state:
            return "too_dark_to_tell"
        if brightness > BRIGHT_BRIGHTNESS or self._latches[HealthCondition.OVEREXPOSED].state:
            return "too_bright_to_tell"
        return None

    def _warm_up(self, sample: _Sample, gray: np.ndarray, cells: np.ndarray, *, usable: bool) -> None:
        """Take a reference once the view stayed the same for a while."""
        limits, candidate = self.limits, self._candidate
        if not self._static or not usable or sample.quality.contrast < LOW_CONTRAST:
            self._candidate = None
            return
        steady = (
            candidate is not None and candidate.size == sample.size and sample.offset is not None
            and sample.offset.corner <= limits.shake_share * gray.shape[1]
        )
        if not steady:
            self._candidate = (
                _Candidate(gray, cells, sample.size, sample.at, [sample.quality.laplacian_variance])
                if has_enough_detail(gray) else None
            )
            return
        assert candidate is not None
        candidate.sharpness.append(sample.quality.laplacian_variance)
        if (
            sample.at - candidate.since >= limits.warmup_s
            and len(candidate.sharpness) >= limits.warmup_samples
        ):
            self._reference = _Reference(
                candidate.gray, candidate.cells, median(candidate.sharpness), candidate.size,
                f"session-{self._generation}", "session",
            )
            self._candidate = None
            self._forget_view("no_samples_yet")
        elif len(candidate.sharpness) > 256:
            del candidate.sharpness[0]

    def _judge_detail(self, sample: _Sample, cells: np.ndarray, dark: str | None) -> None:
        now, reference = sample.at, self._reference
        soft, covered = HealthCondition.SOFT, HealthCondition.SUSPECTED_OBSTRUCTION
        problem = dark
        if problem is None and reference is None:
            problem = "no_reference"
        elif problem is None and reference is not None and reference.size != sample.size:
            problem = "picture_size_changed"
        elif problem is None and self._latches[HealthCondition.VIEW_CHANGED].state:
            problem = "view_changed"
        if problem is not None or reference is None:
            for name in (soft, covered):
                self._update(name, now, None, problem or "no_reference")
            return

        textured = reference.cells > 8
        share = None
        if textured.sum() >= 12:
            share = float((cells[textured] < 0.3 * reference.cells[textured]).mean())
        everywhere = share is not None and share >= 0.9
        if share is None:
            self._update(covered, now, None, "too_little_detail_in_reference")
        elif everywhere:
            # Fog, a lost focus, and a covered lens look alike. Only the missing detail is certain.
            self._update(covered, now, None, "detail_lost_everywhere")
        else:
            self._update(
                covered, now, _band(share, 0.35, 0.2),
                "detail_lost_in_part_of_the_view" if share > 0.35 else "view_is_clear",
            )

        sharpness = self._recent("laplacian_variance")
        if reference.sharpness < LOW_BLUR_VARIANCE:
            self._update(soft, now, None, "reference_was_not_sharp")
        elif share is not None and share > 0.35 and not everywhere:
            self._update(soft, now, None, "part_of_the_view_lost_detail")
        else:
            limit = min(LOW_BLUR_VARIANCE, 0.5 * reference.sharpness)
            self._update(
                soft, now, _band(sharpness, limit, 1.2 * limit),
                "detail_lost_everywhere" if everywhere
                else "less_detail_than_reference" if sharpness < limit else "sharp",
            )

    def _judge_view(self, sample: _Sample, *, gone_dark: str | None, unproven_repeat: bool) -> None:
        now, limits, reference = sample.at, self.limits, self._reference
        shaking, moved = HealthCondition.SHAKING, HealthCondition.VIEW_CHANGED
        if not self._static or reference is None:
            reason = "camera_is_expected_to_move" if not self._static else "no_reference"
            self._update(shaking, now, None, reason)
            self._update(moved, now, None, reason)
            return
        offset = sample.offset
        if unproven_repeat:
            # The same picture again proves nothing about where the camera points now.
            offset, self._unproven_reason = None, "identical_pictures"
        elif offset is None:
            self._unproven_reason = (
                "picture_size_changed" if reference.size != sample.size
                else gone_dark or "reference_not_found_in_picture"
            )
        if offset is None:
            if self._unproven_since is None:
                self._unproven_since = now
            self._update(shaking, now, _BETWEEN, "")
            # Not being able to compare never confirms a move, and never clears one.
            self._update(moved, now, _BETWEEN, "")
            return

        self._unproven_since = None
        self._offsets.append((now, offset))
        width = reference.gray.shape[1]
        far, wobble = limits.moved_share * width, limits.shake_share * width
        in_window = sum(now - at <= limits.shake_window_s for at, _ in self._offsets)
        # Under load, samples are far apart. Three of them are the least that can show a rhythm.
        recent = [item for _, item in list(self._offsets)[-max(3, in_window):]]
        spread = self._spread(recent)
        if spread is None:
            self._update(shaking, now, _BETWEEN, "")
        else:
            # One push moves the view once. Only a view that moves again and again is shaking.
            step = median(
                hypot(after.dx - before.dx, after.dy - before.dy)
                for before, after in zip(recent, recent[1:], strict=False)
            )
            self._update(
                shaking, now, _band(step, wobble, wobble / 2),
                "view_keeps_moving" if step > wobble else "view_is_still",
            )
        settled = spread is not None and spread <= wobble
        if offset.corner > far:
            self._update(moved, now, True if settled else _BETWEEN, "stays_away_from_reference")
        else:
            self._update(
                moved, now, False if offset.corner < far / 2 else _BETWEEN, "matches_reference"
            )
        good = (
            offset.corner <= far and (spread is None or settled)
            and not self._latches[shaking].state and not self._latches[moved].state
        )
        if good and self._trust_open and self._trusted is not None:
            self._trusted = self._trusted[0], now
        elif good:
            self._trusted, self._trust_open = (now, now), True
        else:
            self._trust_open = False

    @staticmethod
    def _spread(offsets: list[ViewOffset]) -> float | None:
        """How far apart the positions of the last seconds are."""
        if len(offsets) < 3:
            return None
        return hypot(
            max(item.dx for item in offsets) - min(item.dx for item in offsets),
            max(item.dy for item in offsets) - min(item.dy for item in offsets),
        )

    # ---------- Judging time ----------

    def _judge_time(self, now: float) -> None:
        limits, lost = self.limits, HealthCondition.STREAM_LOST
        silence = now - (self._began if self._last_arrival is None else self._last_arrival)
        if silence >= limits.lost_after_s:
            self._update(
                lost, now, True,
                "no_picture_arrived_yet" if self._last_arrival is None else "pictures_stopped",
            )
        elif self._last_arrival is not None:
            arriving = silence < limits.stale_after_s
            self._update(lost, now, False if arriving else _BETWEEN, "pictures_arrive")
        last = self._samples[-1].at if self._samples else None
        gone = silence >= limits.lost_after_s
        expires = limits.sample_expires_s if not self._costs else max(limits.sample_expires_s, 3 * self._pause())
        reason = "stream_lost" if gone else "no_recent_sample"
        if gone or self._light and now - self._light[-1][0] >= limits.sample_expires_s:
            for name in (HealthCondition.DARK, HealthCondition.OVEREXPOSED):
                self._update(name, now, None, reason)
        if gone or last is not None and now - last >= expires:
            for name in (
                HealthCondition.SOFT, HealthCondition.SUSPECTED_OBSTRUCTION, HealthCondition.POSSIBLE_FREEZE,
                HealthCondition.SHAKING,
            ):
                self._update(name, now, None, reason)
            if self._unproven_since is None:
                self._unproven_since = last if last is not None else now
            self._unproven_reason, self._trust_open = reason, False
        self._judge_rate(now, silence)

    def _rate(self, now: float) -> tuple[float | None, int, int]:
        """Return pictures per second, pictures that arrived, and pictures missing in between."""
        if self._first_arrival is None:
            return None, 0, 0
        window = self.limits.rate_window_s
        since = max(self._first_arrival, now - window)
        used = [item for item in self._buckets if (item.index + 1) * _BUCKET_S > since]
        arrived, missing = sum(item.arrived for item in used), sum(item.missing for item in used)
        span = now - since
        return (arrived / span if span >= window / 2 else None), arrived, missing

    def _judge_rate(self, now: float, silence: float) -> None:
        limits, name = self.limits, HealthCondition.LOW_RATE
        rate, _, _ = self._rate(now)
        if silence >= limits.stale_after_s:
            self._update(name, now, None, "pictures_do_not_arrive")
        elif self._expected_fps is None:
            self._update(name, now, None, "expected_rate_unknown")
        elif rate is None:
            self._update(name, now, None, "too_few_seconds_observed")
        else:
            share = rate / self._expected_fps
            self._update(
                name, now, _band(share, limits.low_rate_share, limits.low_rate_clear_share),
                "fewer_pictures_than_expected" if share < limits.low_rate_share else "expected_rate",
            )

    # ---------- Output ----------

    def snapshot(self) -> CameraHealthSnapshot:
        """Return the state at this moment. It also notices silence, like :meth:`tick`."""
        with self._lock:
            now = self._advance()
            self._judge_time(now)
            wall = self._wall_clock()

            def when(at: float | None) -> datetime | None:
                return None if at is None else wall - timedelta(seconds=now - at)

            availability = self._availability(now)
            conditions = tuple(
                ConditionReport(
                    condition=name,
                    state="unknown" if latch.state is None else "active" if latch.state else "inactive",
                    severity=(
                        Severity.UNKNOWN if latch.state is None
                        else SEVERITIES[name] if latch.state else Severity.OK
                    ),
                    reason=latch.reason, since=when(latch.since),
                )
                for name, latch in self._latches.items()
            )
            geometry = self._geometry(now, when)
            return CameraHealthSnapshot(
                camera_id=self.camera_id, source_id=self.source_id, generated_at=wall,
                availability=availability,
                severity=self._severity(availability, conditions, geometry),
                generation=self._generation, observed_from=when(self._first_arrival),
                window_s=self.limits.window_s, last_frame_at=when(self._last_arrival),
                last_sample_at=when(self._samples[-1].at if self._samples else None),
                conditions=conditions, metrics=self._metrics(now), geometry=geometry,
            )

    def _availability(self, now: float) -> Availability:
        since = self._began if self._last_arrival is None else self._last_arrival
        if now - since >= self.limits.lost_after_s:
            return Availability.LOST
        if self._last_arrival is None:
            return Availability.WAITING
        if now - since >= self.limits.stale_after_s:
            return Availability.STALE
        lost = self._latches[HealthCondition.STREAM_LOST].state
        return Availability.RECOVERING if lost else Availability.ONLINE

    @staticmethod
    def _severity(
        availability: Availability, conditions: Iterable[ConditionReport], geometry: GeometryReport
    ) -> Severity:
        order = [Severity.NOTICE, Severity.WARNING, Severity.CRITICAL]
        found = [item.severity for item in conditions if item.state == "active"]
        if geometry.warning:
            found.append(Severity.WARNING)
        if found:
            return max(found, key=order.index)
        light = [item for item in conditions if item.condition is HealthCondition.DARK]
        unsure = availability is not Availability.ONLINE or light[0].state == "unknown"
        return Severity.UNKNOWN if unsure else Severity.OK

    def _geometry(self, now: float, when: Callable[[float | None], datetime | None]) -> GeometryReport:
        reference = self._reference
        moved = self._latches[HealthCondition.VIEW_CHANGED]
        shaking = self._latches[HealthCondition.SHAKING]
        unproven = self._unproven_since
        long_unproven = unproven is not None and now - unproven >= self.limits.moved_after_s
        if not self._static:
            status, reason = GeometryStatus.NOT_APPLICABLE, "camera_is_expected_to_move"
        elif reference is None:
            status = GeometryStatus.NO_REFERENCE
            reason = "warming_up" if self._candidate is not None else "no_usable_picture_yet"
        elif moved.state:
            status, reason = GeometryStatus.MOVED, moved.reason
        elif not self._offsets or long_unproven:
            status, reason = GeometryStatus.UNVERIFIED, self._unproven_reason
        elif shaking.state:
            status, reason = GeometryStatus.UNSTEADY, shaking.reason
        elif not self._trust_open:
            status, reason = GeometryStatus.UNSTEADY, "view_differs_for_now"
        else:
            status, reason = GeometryStatus.STEADY, "matches_reference"
        warning = (
            status is GeometryStatus.MOVED
            or (status is GeometryStatus.UNVERIFIED and long_unproven)
            or (status is GeometryStatus.UNSTEADY and bool(shaking.state))
        )
        start, end = self._trusted or (None, None)
        return GeometryReport(
            status=status, warning=warning, reason=reason,
            reference_id=reference.id if reference else None,
            reference_origin=reference.origin if reference else None,
            trusted_from=when(start), trusted_until=when(end),
        )

    def _metrics(self, now: float) -> tuple[HealthMetric, ...]:
        recent = [item for item in self._samples if now - item.at <= self.limits.window_s]
        empty = "no_valid_picture" if self._invalid else "no_recent_sample"

        def metric(
            name: str, unit: MetricUnit, values: list[float], missing: str
        ) -> HealthMetric:
            return HealthMetric(
                name=name, unit=unit, samples=len(values),
                value=round(median(values), 3) if values else None, reason=None if values else missing,
            )

        rate, arrived, missing = self._rate(now)
        offsets = [item.offset.corner * item.size[1] / _small_width(item.size) for item in recent
                   if item.offset is not None and self._reference is not None]
        counted = arrived + missing
        drops = self._sequence_problem or (None if counted else "no_recent_picture")
        silence = None if self._last_arrival is None else now - self._last_arrival
        delays = self._capture_problem or "no_recent_picture"
        usable = self._capture_problem is None
        return (
            metric("brightness", "level_0_255", [item.quality.brightness for item in recent], empty),
            metric("contrast", "level_0_255", [item.quality.contrast for item in recent], empty),
            metric("sharpness", "variance", [item.quality.laplacian_variance for item in recent], empty),
            metric(
                "view_offset", "px", offsets,
                "no_reference" if self._reference is None else self._unproven_reason,
            ),
            HealthMetric(
                name="arrival_rate", unit="fps", samples=arrived,
                value=None if rate is None else round(rate, 2),
                reason="too_few_seconds_observed" if rate is None else None,
            ),
            HealthMetric(
                name="frame_age", unit="s", samples=0 if silence is None else 1,
                value=None if silence is None else round(silence, 3),
                reason="no_picture_arrived_yet" if silence is None else None,
            ),
            HealthMetric(
                name="missing_pictures", unit="ratio", samples=0 if drops else counted,
                value=None if drops else round(missing / counted, 4), reason=drops,
            ),
            metric(
                "capture_to_arrival", "ms", list(self._arrival_delays) if usable else [], delays,
            ),
            metric(
                "capture_to_processed", "ms", list(self._processing_delays) if usable else [],
                self._capture_problem or "processing_not_reported",
            ),
            metric("measuring_cost", "ms", [1000 * item for item in self._costs], "no_samples_yet"),
        )


def _small_width(size: tuple[int, int]) -> int:
    return min(size[1], _ANALYSIS_WIDTH)


class CameraHealthRegistry:
    """The monitors of one process, with an upper limit on their number."""

    def __init__(
        self,
        *,
        max_cameras: int = 32,
        forget_after_s: float = 3600.0,
        limits: HealthLimits | None = None,
        clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], datetime] = utcnow,
    ) -> None:
        if max_cameras < 1 or not forget_after_s > 0:
            raise ValueError("max_cameras and forget_after_s must be positive")
        self._max, self._forget_after_s, self._limits = max_cameras, forget_after_s, limits
        self._clock, self._wall_clock = clock, wall_clock
        self._lock = Lock()
        self._monitors: dict[tuple[str, str], CameraHealthMonitor] = {}

    def watch(
        self, camera_id: str, source_id: str, *,
        expected_fps: float | None = None, expected_static: bool = True,
    ) -> CameraHealthMonitor:
        """Return the monitor of this camera and source, and create it the first time."""
        self.tick()
        with self._lock:
            monitor = self._monitors.get((camera_id, source_id))
            if monitor is None:
                if len(self._monitors) >= self._max:
                    raise ValueError(f"at most {self._max} cameras can be watched")
                monitor = self._monitors[camera_id, source_id] = CameraHealthMonitor(
                    camera_id, source_id, expected_fps=expected_fps, expected_static=expected_static,
                    limits=self._limits, clock=self._clock, wall_clock=self._wall_clock,
                )
            return monitor

    def unwatch(self, camera_id: str, source_id: str) -> None:
        """Forget a camera that was stopped on purpose, so it is not reported as lost."""
        with self._lock:
            self._monitors.pop((camera_id, source_id), None)

    def tick(self) -> None:
        """Apply time to every camera and forget those that were silent for very long."""
        now = self._clock()
        with self._lock:
            for key, monitor in list(self._monitors.items()):
                if now - monitor.last_arrival >= self._forget_after_s:
                    del self._monitors[key]
            monitors = list(self._monitors.values())
        for monitor in monitors:
            monitor.tick()

    def snapshots(self, *, camera_scope: frozenset[str] | None) -> list[CameraHealthSnapshot]:
        """Return the cameras inside ``camera_scope``, as in ``AuthContext``. ``None`` means all.

        The caller checks the permission first. The argument has no default, so nobody forgets it.
        """
        with self._lock:
            monitors = [
                monitor for (camera_id, _), monitor in sorted(self._monitors.items())
                if camera_scope is None or camera_id in camera_scope
            ]
        return [monitor.snapshot() for monitor in monitors]


__all__ = [
    "HEALTH_SCHEMA_VERSION", "SEVERITIES", "Availability", "CameraHealthMonitor",
    "CameraHealthRegistry", "CameraHealthSnapshot", "ConditionReport", "FrameTiming",
    "GeometryReport", "GeometryStatus", "HealthCondition", "HealthLimits", "HealthMetric", "Severity",
]
