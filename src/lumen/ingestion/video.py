"""Video decoding, target-FPS sampling, inference resize, and native-coordinate mapping."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lumen.ingestion.sampling import SamplingSchedule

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
        self._metadata = self._read_metadata()

    def _read_metadata(self) -> VideoMetadata:
        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            self._capture.release()
            raise VideoError(f"video has invalid dimensions: {self.path}")
        if not np.isfinite(fps) or fps <= 0:
            self._capture.release()
            raise VideoError(f"video has no usable frame rate: {self.path}")
        frame_count = max(0, frame_count)
        duration_s = frame_count / fps if frame_count > 0 else 0.0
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

    def iter_sampled(
        self,
        target_fps: float,
        max_inference_width: int = 1280,
        max_frames: int | None = None,
    ) -> Iterator[FrameSample]:
        """Yield sampled frames at ``target_fps``.

        Args:
            target_fps: Requested processing rate. Values above the source rate are capped by
                the source and produce a warning.
            max_inference_width: Resize width for inference; ``0`` keeps native size.
            max_frames: Optional limit on the number of *processed* frames.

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
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_index = 0
        emitted = 0
        while True:
            ok, frame = self._capture.read()
            if not ok:
                if frame_index == 0:
                    raise VideoError(f"could not decode the first frame: {self.path}")
                break
            video_time_s = frame_index / self.metadata.fps
            frame_index += 1
            if not schedule.accept(video_time_s):
                continue
            image, scale_x, scale_y = resize_for_inference(frame, max_inference_width)
            yield FrameSample(
                frame_index=frame_index - 1,
                video_time_s=video_time_s,
                image=image,
                original=frame,
                scale_x=scale_x,
                scale_y=scale_y,
            )
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break

    def close(self) -> None:
        """Release the underlying capture. Safe to call more than once."""
        if not self._closed:
            self._capture.release()
            self._closed = True

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def read_video_metadata(path: Path) -> VideoMetadata:
    """Open a video briefly and return its metadata."""
    with VideoReader(path) as reader:
        return reader.metadata
