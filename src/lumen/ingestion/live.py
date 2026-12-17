"""Single-writer latest-frame buffers and a reconnecting V4L2 reader."""

from __future__ import annotations

import fcntl
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic
from typing import Generic, TypeVar

import cv2
import numpy as np

from lumen.ingestion.video import FrameSample, VideoError, VideoMetadata, resize_for_inference
from lumen.live_metrics import LiveMetrics
from lumen.schemas import utcnow

logger = logging.getLogger(__name__)
T = TypeVar("T")


class LatestFrameBuffer(Generic[T]):
    """Keep one value. Readers have independent cursors and can skip obsolete frames."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._sequence = 0
        self._value: T | None = None
        self.closed = False

    def publish(self, value: T) -> None:
        with self._condition:
            if not self.closed:
                self._sequence += 1
                self._value = value
                self._condition.notify_all()

    def clear(self) -> None:
        with self._condition:
            self._value = None

    def wait(self, after: int, timeout: float) -> tuple[int, T] | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self.closed or (self._value is not None and self._sequence > after),
                timeout=timeout,
            )
            if self.closed or self._value is None or self._sequence <= after:
                return None
            return self._sequence, self._value

    def close(self) -> None:
        with self._condition:
            self.closed = True
            self._value = None
            self._condition.notify_all()


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray
    captured_at: float
    fps: float
    generation: int


class CameraCapture:
    """Own one device via one thread, holding the device lock across reconnects."""

    def __init__(
        self, device: Path, stop: Event, lock_dir: Path, *, metrics: LiveMetrics | None = None,
    ) -> None:
        self.device = device
        self.stop = stop
        self._metrics = metrics
        self.frames: LatestFrameBuffer[CapturedFrame] = LatestFrameBuffer()
        self._thread = Thread(target=self._capture, name="lumen-camera")
        self._lock_path = lock_dir / f"{device.name}.lock"

    def __enter__(self) -> CameraCapture:
        self._lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lock = self._lock_path.open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._thread.start()
        except BaseException:
            self._lock.close()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.frames.close()
        self._thread.join()
        self._lock.close()

    def _capture(self) -> None:
        generation = 0
        try:
            while not self.stop.is_set():
                capture = cv2.VideoCapture(str(self.device), cv2.CAP_V4L2)
                try:
                    generation += 1
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    if capture.isOpened() and np.isfinite(fps) and fps > 0:
                        while not self.stop.is_set():
                            try:
                                ok, image = capture.read()
                            except Exception:
                                if self._metrics is not None:
                                    self._metrics.count("camera_reads_failed")
                                raise
                            if not ok or image is None:
                                if self._metrics is not None:
                                    self._metrics.count("camera_reads_failed")
                                break
                            self.frames.publish(CapturedFrame(image, monotonic(), fps, generation))
                            if self._metrics is not None:
                                self._metrics.count("camera_reads_ok")
                    elif self._metrics is not None:
                        self._metrics.count("camera_open_failures")
                finally:
                    self.frames.clear()
                    capture.release()
                if not self.stop.wait(0.5):
                    logger.info("reopening camera")
        finally:
            self.frames.close()

    def next_run(self, source: str) -> LiveReader | None:
        cursor = 0
        while not self.stop.is_set() and not self.frames.closed:
            first = self.frames.wait(cursor, timeout=0.25)
            if first is not None:
                cursor, frame = first
                if monotonic() - frame.captured_at <= 1:
                    return LiveReader(self, first, source)
        return None


class LiveReader:
    """Expose the live camera through the recorded pipeline reader interface."""

    coverage_timing = "unknown"
    termination_reason = "unknown"

    def __init__(self, camera: CameraCapture, first: tuple[int, CapturedFrame], source: str) -> None:
        self.camera = camera
        sequence, frame = first
        self._cursor = sequence - 1
        self._generation = frame.generation
        self._base = frame.captured_at
        now = utcnow()
        self.started_at = now - timedelta(seconds=max(0, monotonic() - self._base))
        height, width = frame.image.shape[:2]
        self.metadata = VideoMetadata(source, width, height, frame.fps, 0, 0)
        self.decoded_frames = 0

    def frame_age(self, now: float, video_time_s: float) -> float:
        return now - (self._base + video_time_s)

    def iter_sampled(
        self, target_fps: float, max_inference_width: int, max_frames: int | None
    ) -> Iterator[FrameSample]:
        period = 1 / min(target_fps, self.metadata.fps)
        next_at = self._base
        frame_index = 0
        while not self.camera.stop.is_set():
            if self.camera.stop.wait(max(0, next_at - monotonic())):
                break
            item = self.camera.frames.wait(self._cursor, timeout=0.5)
            if item is None:
                if self.camera.frames.closed and not self.camera.stop.is_set():
                    raise VideoError("camera capture thread stopped unexpectedly")
                # End this rule timeline across a camera outage, even before reconnect.
                if monotonic() - next_at >= 2:
                    break
                continue
            self._cursor, frame = item
            if frame.generation != self._generation:
                break
            if monotonic() - frame.captured_at > 1:
                continue
            next_at = max(next_at + period, monotonic())
            video_time = frame.captured_at - self._base
            image, scale_x, scale_y = resize_for_inference(frame.image, max_inference_width)
            self.decoded_frames += 1
            yield FrameSample(frame_index, video_time, image, frame.image, scale_x, scale_y)
            frame_index += 1
            if max_frames is not None and frame_index >= max_frames:
                self.termination_reason = "processing_limit"
                return
        self.termination_reason = "cancelled" if self.camera.stop.is_set() else "processing_error"
