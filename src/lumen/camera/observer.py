"""Watch a camera that Lumen already uses. It reads along and never opens a camera itself.

Two threads of its own do the work, so neither the capture nor the detection waits for them. Pictures come
from the same one-place buffer that detection uses: when watching is slow, it skips pictures, and nothing
piles up. Whatever goes wrong here is logged and stays here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from typing import Protocol

import numpy as np

from lumen.camera.health import CameraHealthMonitor, FrameTiming, HealthLimits
from lumen.camera.history import AnalysisState, HealthHistory, HealthRecorder, history_path
from lumen.config import get_settings
from lumen.ingestion.latest_frame import LatestFrameBuffer
from lumen.ingestion.live import CapturedFrame
from lumen.schemas import utcnow

logger = logging.getLogger(__name__)
#: How often an unchanged state is written.
WRITE_EVERY_S = 5.0
#: The AI counts as silent after this long without a result.
SILENT_AFTER_S = 10.0


class _Capture(Protocol):
    frames: LatestFrameBuffer[CapturedFrame]


class CameraHealthObserver:
    """Watch one camera for as long as the ``with`` block runs."""

    def __init__(
        self, camera_id: str, source_id: str, *, path: Path, retention: timedelta, label: str = "",
        kind: str = "camera", frames: LatestFrameBuffer[CapturedFrame] | None = None,
        expected_fps: float | None = None, expected_static: bool = True,
        stopped: Callable[[], bool] = lambda: False, limits: HealthLimits | None = None,
        tick_s: float = 1.0, clock: Callable[[], float] = monotonic,
        wall_clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.monitor = CameraHealthMonitor(
            camera_id, source_id, expected_fps=expected_fps, expected_static=expected_static,
            limits=limits, clock=clock, wall_clock=wall_clock,
        )
        self._recorder = HealthRecorder(
            HealthHistory(path), camera_id, source_id, label=label or camera_id, kind=kind,
            retention=retention, clock=wall_clock,
        )
        self._frames: LatestFrameBuffer[CapturedFrame] = LatestFrameBuffer() if frames is None else frames
        self._stopped, self._tick_s, self._clock, self._wall_clock = stopped, tick_s, clock, wall_clock
        self._last_result: float | None = None
        self._done = Event()
        self._threads = [
            Thread(target=self._guard, args=(work,), name=f"lumen-health-{name}", daemon=True)
            for name, work in (("read", self._read), ("watch", self._watch))
        ]

    def __enter__(self) -> CameraHealthObserver:
        for thread in self._threads:
            thread.start()
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        self._done.set()
        for thread in self._threads:
            thread.join(3.0)
        reason = "failed" if kind is not None else "stopped" if self._stopped() else "source_ended"
        self._guard(lambda: self._write(end_reason=reason))

    # ---------- Called by the owner of the camera ----------

    def offer(self, image: np.ndarray, connection: int = 0) -> None:
        """Hand over a picture from a source without a shared buffer. Never waits."""
        self._frames.publish(CapturedFrame(image, self._clock(), 0.0, connection))

    def analysed(self, age_s: float | None = None) -> None:
        """The AI finished a picture that was read from the camera ``age_s`` seconds ago."""
        now = self._last_result = self._clock()
        if age_s is not None:
            self.monitor.processed(FrameTiming(captured_at=now - age_s, aligned=True))

    # ---------- Own threads ----------

    @staticmethod
    def _guard(work: Callable[[], None]) -> None:
        try:
            work()
        except Exception:
            logger.exception("camera health stopped; the camera and detection continue")

    def _read(self) -> None:
        cursor = 0
        while not self._done.is_set() and not self._frames.closed:
            item = self._frames.wait(cursor, 0.25)
            if item is None:
                continue
            sequence, frame = item
            timing = FrameTiming(
                captured_at=frame.captured_at, aligned=True, connection=frame.generation
            )
            # Pictures replaced while this thread measured did arrive, so they count too.
            for _ in range(min(sequence - cursor, 100) if cursor else 1):
                self.monitor.observe(frame.image, timing)
            cursor = sequence

    def _watch(self) -> None:
        while not self._done.wait(self._tick_s):
            self._write()

    def _analysis(self) -> AnalysisState:
        if self._last_result is None:
            return "not_started"
        return "producing" if self._clock() - self._last_result < SILENT_AFTER_S else "silent"

    def _write(self, end_reason: str | None = None) -> None:
        snapshot, analysis = self.monitor.snapshot(), self._analysis()
        if end_reason is None and not self._recorder.due(snapshot, analysis, WRITE_EVERY_S):
            return
        result = self._last_result
        self._recorder.record(
            snapshot, analysis,
            None if result is None else self._wall_clock() - timedelta(seconds=self._clock() - result),
            end_reason=end_reason,
        )


class _NoObserver:
    """Stands in when watching is turned off."""

    def __enter__(self) -> _NoObserver:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def offer(self, image: np.ndarray, connection: int = 0) -> None:
        pass

    def analysed(self, age_s: float | None = None) -> None:
        pass


def watch_camera(
    camera_id: str, source_id: str, *, capture: _Capture | None = None, label: str = "",
    kind: str = "camera", expected_fps: float | None = None, expected_static: bool = True,
    stopped: Callable[[], bool] = lambda: False,
) -> CameraHealthObserver | _NoObserver:
    """Return an observer for one camera of the site, or a stand-in when watching is off.

    Only for cameras of the site. Visitor cameras must never be connected.
    """
    settings = get_settings()
    if settings.is_public_demo or not settings.camera_health_monitoring:
        return _NoObserver()
    try:
        return CameraHealthObserver(
            camera_id, source_id, path=history_path(settings), label=label, kind=kind,
            retention=timedelta(days=settings.camera_health_retention_days),
            frames=None if capture is None else capture.frames,
            expected_fps=expected_fps, expected_static=expected_static, stopped=stopped,
        )
    except ValueError:
        logger.exception("camera health did not start; the camera and detection continue")
        return _NoObserver()
