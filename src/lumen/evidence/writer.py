"""Streaming H.264 writer shared by annotated video and evidence clips."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

logger = logging.getLogger(__name__)


class LiveRecordingTimeline:
    """Keep a constant-rate file aligned to the live capture clock during skipped inference."""

    def __init__(self, fps: float, write: Callable[[np.ndarray], None]) -> None:
        self._fps = fps
        self._write = write
        self._origin: float | None = None
        self._last: np.ndarray | None = None
        self._next_index = 0

    @property
    def frame_count(self) -> int:
        return self._next_index

    def write(self, image: np.ndarray, time_s: float) -> None:
        if self._origin is None:
            self._origin = time_s
        index = round((time_s - self._origin) * self._fps)
        if index < self._next_index:
            return
        if self._last is not None:
            for _ in range(index - self._next_index):
                self._write(self._last)
        self._write(image)
        self._last = image
        self._next_index = index + 1


class AnnotationWriter:
    """Stream annotated BGR frames into an H.264 MP4 using imageio-ffmpeg."""

    def __init__(
        self,
        path: Path,
        size: tuple[int, int],
        fps: float,
        *,
        codec: str = "libx264",
        crf: int = 23,
        preset: str = "veryfast",
        ffmpeg_log_level: str = "warning",
    ) -> None:
        """Open an encoder. ``size`` is ``(width, height)`` in pixels."""
        if size[0] <= 0 or size[1] <= 0:
            raise ValueError("annotation size must be positive")
        if fps <= 0:
            raise ValueError("annotation fps must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._size = size
        self._closed = False
        output_params = ["-crf", str(crf), "-preset", preset] if codec == "libx264" else []
        self._writer = imageio_ffmpeg.write_frames(
            str(self.path),
            size,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=fps,
            quality=None,
            codec=codec,
            macro_block_size=2,
            ffmpeg_log_level=ffmpeg_log_level,
            output_params=output_params,
        )
        self._writer.send(None)
        logger.info(
            "video writer opened",
            extra={"context": {"path": str(self.path), "size": list(size), "fps": fps}},
        )

    def write(self, frame: np.ndarray) -> None:
        """Encode one BGR frame."""
        if self._closed:
            raise RuntimeError("cannot write to a closed AnnotationWriter")
        height, width = frame.shape[:2]
        if (width, height) != self._size:
            raise ValueError(
                f"annotation frame size {(width, height)} does not match encoder size {self._size}"
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._writer.send(np.ascontiguousarray(rgb))

    def close(self) -> None:
        """Finish the video. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._writer.close()

    def __enter__(self) -> AnnotationWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
