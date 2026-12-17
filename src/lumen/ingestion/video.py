"""Video decoding, target-FPS sampling, inference resize, and native-coordinate mapping."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lumen.ingestion.sampling import SamplingSchedule
from lumen.schemas import CoverageTermination

logger = logging.getLogger(__name__)


class VideoError(RuntimeError):
    """Raised when a video cannot be opened or decoded."""


@dataclass(frozen=True)
class VideoMetadata:
    """Static properties of a source video or bounded stream."""

    path: Path | str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float


@dataclass(frozen=True)
class FrameSample:
    """A decoded frame prepared for inference plus its native-size counterpart.

    ``scale_x``/``scale_y`` are inference/native ratios. Divide detector coordinates by these
    values to map them back to native video pixels.
    """

    frame_index: int
    video_time_s: float
    image: np.ndarray
    original: np.ndarray
    scale_x: float
    scale_y: float
    presentation_time_s: float | None = None

    @property
    def native_size(self) -> tuple[int, int]:
        """Native ``(width, height)`` of the source video."""
        return (int(self.original.shape[1]), int(self.original.shape[0]))

    @property
    def inference_size(self) -> tuple[int, int]:
        """``(width, height)`` of the image passed to perception backends."""
        return (int(self.image.shape[1]), int(self.image.shape[0]))


def resize_for_inference(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, float, float]:
    """Resize a native frame for inference and return it with inference/native scale ratios."""
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame, 1.0, 1.0
    scale = max_width / float(width)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, new_width / float(width), new_height / float(height)


class VideoReader:
    """Sequential video reader with target-FPS sampling.

    The reader decodes every source frame, applies the sampling schedule, and returns the
    inference-sized image alongside the untouched native frame. Detections produced on the
    inference image must be mapped back with ``scale_x``/``scale_y`` before storage.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.exists():
            raise VideoError(f"video file does not exist: {self.path}")
        self._capture = cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            self._capture.release()
            raise VideoError(f"cannot open video: {self.path}")
        self._closed = False
        self._iterated = False
        self._first_frame: np.ndarray | None = None
        self.decoded_frames = 0
        self.termination_reason: CoverageTermination = "unknown"
        self._verified_times = 0
        self._divergent_timing = False
        self._last_presentation_time_s: float | None = None
        self._has_nonzero_presentation_time = False
        self._metadata = self._read_metadata()
        self._record_decoded()

    def _read_metadata(self) -> VideoMetadata:
        # Container dimensions may differ from the decoded orientation or pixel layout.
        ok, first_frame = self._capture.read()
        if not ok or first_frame is None or first_frame.size == 0:
            self._capture.release()
            raise VideoError(f"could not decode the first frame: {self.path}")
        height, width = first_frame.shape[:2]
        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        reported_count = self._capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_count = int(reported_count) if np.isfinite(reported_count) else 0
        if width <= 0 or height <= 0:
            self._capture.release()
            raise VideoError(f"video has invalid dimensions: {self.path}")
        if not np.isfinite(fps) or fps <= 0:
            self._capture.release()
            raise VideoError(f"video has no usable frame rate: {self.path}")
        frame_count = max(0, frame_count)
        duration_s = frame_count / fps if frame_count > 0 else 0.0
        self._first_frame = first_frame
        return VideoMetadata(
            path=self.path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_s=duration_s,
        )

    @property
    def metadata(self) -> VideoMetadata:
        """Source video metadata."""
        return self._metadata

    def _record_decoded(self) -> None:
        nominal = self.decoded_frames / self.metadata.fps
        reported = self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        valid = bool(np.isfinite(reported) and (reported > 0 or (reported == 0 and nominal == 0)))
        if valid:
            self._verified_times += 1
            if abs(reported - nominal) > 0.001 or (
                self._last_presentation_time_s is not None
                and reported <= self._last_presentation_time_s
            ):
                self._divergent_timing = True
        elif self._has_nonzero_presentation_time:
            self._divergent_timing = True
        self._last_presentation_time_s = reported if valid else None
        self._has_nonzero_presentation_time |= valid and reported > 0
        self.decoded_frames += 1

    @property
    def coverage_timing(self) -> str:
        """Check decoder presentation timing without changing the sampling clock."""
        if self._divergent_timing:
            return "divergent"
        if self.decoded_frames > 1 and self._verified_times == self.decoded_frames:
            return "verified_nominal"
        return "nominal_only"

    def iter_sampled(
        self,
        target_fps: float,
        max_inference_width: int = 1280,
        max_frames: int | None = None,
        *,
        start_s: float = 0.0,
    ) -> Iterator[FrameSample]:
        """Yield sampled frames at ``target_fps``.

        Args:
            target_fps: Requested processing rate. Values above the source rate are capped by
                the source and produce a warning.
            max_inference_width: Resize width for inference; ``0`` keeps native size.
            max_frames: Optional limit on the number of *processed* frames.
            start_s: Optional lower bound on video time for offline window analysis.

        Yields:
            :class:`FrameSample` records with video-relative timestamps.
        """
        if self._closed:
            raise VideoError("cannot iterate a closed VideoReader")
        if self._iterated:
            raise VideoError("VideoReader can only be iterated once")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if max_inference_width < 0:
            raise ValueError("max_inference_width must be non-negative")
        if not math.isfinite(start_s) or start_s < 0:
            raise ValueError("start_s must be finite and non-negative")
        self._iterated = True

        if target_fps > self.metadata.fps:
            logger.warning(
                "target_fps exceeds source fps; processing every source frame",
                extra={
                    "context": {
                        "target_fps": target_fps,
                        "source_fps": self.metadata.fps,
                    }
                },
            )

        schedule = SamplingSchedule(self.metadata.fps, target_fps)
        frame_index = 0
        if start_s:
            # Retain the source-aligned sampling grid after seeking into a recorded window.
            seek_frame = max(0, math.floor((start_s - schedule.interval_s) * self.metadata.fps))
            if self.metadata.frame_count and seek_frame >= self.metadata.frame_count:
                self.termination_reason = "processing_limit"
                return
            if seek_frame and self._capture.set(cv2.CAP_PROP_POS_FRAMES, seek_frame):
                frame_index = seek_frame
                self._first_frame = None
        emitted = 0
        while True:
            if frame_index == 0 and self._first_frame is not None:
                frame = self._first_frame
                self._first_frame = None
                assert frame is not None
            else:
                try:
                    ok, frame = self._capture.read()
                except Exception:
                    self.termination_reason = "decode_exception"
                    raise
                if not ok or frame is None or frame.size == 0:
                    declared = self.metadata.frame_count
                    if not declared or frame_index > declared:
                        self.termination_reason = "unknown"
                    elif frame_index < declared or ok:
                        self.termination_reason = "premature_decode_failure"
                    else:
                        self.termination_reason = "end_of_input"
                    break
                self._record_decoded()
            video_time_s = frame_index / self.metadata.fps
            frame_index += 1
            if not schedule.accept(video_time_s) or video_time_s < start_s:
                continue
            image, scale_x, scale_y = resize_for_inference(frame, max_inference_width)
            yield FrameSample(
                frame_index=frame_index - 1,
                video_time_s=video_time_s,
                image=image,
                original=frame,
                scale_x=scale_x,
                scale_y=scale_y,
                presentation_time_s=self._last_presentation_time_s,
            )
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                self.termination_reason = "processing_limit"
                break

    def close(self) -> None:
        """Release the underlying capture. Safe to call more than once."""
        if not self._closed:
            self._capture.release()
            self._first_frame = None
            self._closed = True

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def read_video_metadata(path: Path) -> VideoMetadata:
    """Open a video briefly and return its metadata."""
    with VideoReader(path) as reader:
        return reader.metadata
