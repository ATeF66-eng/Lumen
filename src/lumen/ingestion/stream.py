"""Live RTSP / bounded stream ingestion and concurrent multi-stream runner."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from lumen.config import ConfigError, LoadedConfig, get_settings
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.sampling import SamplingSchedule
from lumen.ingestion.video import FrameSample, VideoError, VideoMetadata, resize_for_inference
from lumen.schemas import CoverageTermination, TimestampSource, utcnow

if TYPE_CHECKING:
    from lumen.pipeline.run import RunResult

logger = logging.getLogger(__name__)

_STREAM_URI_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def is_stream_uri(source: str | Path) -> bool:
    """Return true when ``source`` looks like a network stream URI (e.g. ``rtsp://``)."""
    return bool(_STREAM_URI_RE.match(str(source).strip()))


def _normalize_stream_fps(raw_fps: float, fallback_fps: float) -> float:
    if not np.isfinite(raw_fps) or raw_fps <= 0.0 or raw_fps > 240.0:
        logger.warning(
            "stream reported unusable fps; using fallback fps",
            extra={"context": {"reported_fps": raw_fps, "fallback_fps": fallback_fps}},
        )
        return fallback_fps
    return raw_fps


class StreamReader:
    """Reconnect-capable RTSP or file stream reader producing :class:`FrameSample` records."""

    def __init__(
        self,
        source: str | Path,
        *,
        reconnect_attempts: int = 3,
        reconnect_backoff_s: float = 0.5,
        max_duration_s: float | None = None,
        fallback_fps: float = 15.0,
        capture_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if reconnect_attempts < 0:
            raise ValueError("reconnect_attempts must be non-negative")
        if reconnect_backoff_s < 0.0:
            raise ValueError("reconnect_backoff_s must be non-negative")
        if max_duration_s is not None and max_duration_s <= 0.0:
            raise ValueError("max_duration_s must be positive")
        if fallback_fps <= 0.0:
            raise ValueError("fallback_fps must be positive")

        if get_settings().privacy_locked:
            raise ConfigError("Stream ingestion is disabled pending raw-media approval")
        self._is_uri = is_stream_uri(source)
        if self._is_uri and get_settings().is_public_demo:
            raise ConfigError(
                "Stream ingestion is disabled in public demonstration mode. "
                "Set LUMEN_DEMO_MODE=normal for local or production runs."
            )
        if self._is_uri and capture_factory is None and not get_settings().external_transfer_allowed:
            raise ConfigError("Native network decoding is disabled pending owner approval")
        # Credentials can occur anywhere in a signed URL, including the path.
        self.source: str | Path = "stream://redacted" if self._is_uri else Path(source).resolve()
        self._capture_source = str(source).strip() if self._is_uri else str(self.source)
        if not self._is_uri and not Path(self.source).exists():
            raise VideoError(f"stream source file does not exist: {self.source}")

        self._reconnect_attempts = reconnect_attempts
        self._reconnect_backoff_s = reconnect_backoff_s
        self._max_duration_s = max_duration_s
        self._fallback_fps = fallback_fps
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._closed = False
        self._iterated = False
        self.decoded_frames = 0
        self.termination_reason: CoverageTermination = "unknown"
        self._capture = self._open_capture()
        try:
            self._metadata = self._read_metadata()
        except Exception:
            with suppress(Exception):
                self.close()
            if self._is_uri:
                raise VideoError("cannot read network stream metadata") from None
            raise

    def _new_capture(self) -> Any:
        try:
            return self._capture_factory(self._capture_source)
        except Exception:
            if self._is_uri:
                raise VideoError("cannot open network stream") from None
            raise

    def _open_capture(self) -> Any:
        capture = self._new_capture()
        try:
            if not capture.isOpened():
                raise VideoError(f"cannot open stream: {self.source}")
        except Exception:
            with suppress(Exception):
                capture.release()
            if self._is_uri:
                raise VideoError("cannot open network stream") from None
            raise
        return capture

    def _read_metadata(self) -> VideoMetadata:
        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        raw_count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise VideoError(f"stream has invalid dimensions: {self.source}")
        fps = _normalize_stream_fps(raw_fps, self._fallback_fps)
        frame_count = max(0, raw_count) if not self._is_uri else 0
        duration_s = (frame_count / fps) if frame_count > 0 else 0.0
        return VideoMetadata(
            path=self.source,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_s=duration_s,
        )

    @property
    def metadata(self) -> VideoMetadata:
        """Source stream dimensions and effective nominal FPS."""
        return self._metadata

    def _try_reconnect(self) -> bool:
        for attempt in range(1, self._reconnect_attempts + 1):
            logger.warning(
                "stream frame read failed; attempting reconnect",
                extra={"context": {"source": str(self.source), "attempt": attempt}},
            )
            self._capture.release()
            if self._reconnect_backoff_s > 0.0:
                time.sleep(self._reconnect_backoff_s)
            candidate = self._new_capture()
            if candidate.isOpened():
                self._capture = candidate
                return True
            candidate.release()
        return False

    def iter_sampled(
        self,
        target_fps: float,
        max_inference_width: int = 1280,
        max_frames: int | None = None,
    ) -> Iterator[FrameSample]:
        """Yield sampled frames with bounded retries, ``max_frames``, and ``max_duration_s``."""
        if self._closed:
            raise VideoError("cannot iterate a closed StreamReader")
        if self._iterated:
            raise VideoError("StreamReader can only be iterated once")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if max_inference_width < 0:
            raise ValueError("max_inference_width must be non-negative")
        self._iterated = True

        schedule = SamplingSchedule(self.metadata.fps, target_fps)
        frame_index = 0
        emitted = 0
        discontinuous = False
        while True:
            try:
                ok, frame = self._capture.read()
                if not ok and self._is_uri and self._try_reconnect():
                    discontinuous = True
                    ok, frame = self._capture.read()
            except Exception:
                self.termination_reason = "decode_exception"
                if self._is_uri:
                    raise VideoError("network stream decode failed") from None
                raise
            if not ok or frame is None or frame.size == 0:
                if self._is_uri or 0 < frame_index < self.metadata.frame_count:
                    self.termination_reason = "premature_decode_failure"
                elif (
                    not ok and frame_index > 0 and frame_index == self.metadata.frame_count
                ):
                    self.termination_reason = "end_of_input"
                if frame_index == 0:
                    raise VideoError(f"could not decode the first frame: {self.source}")
                break

            self.decoded_frames += 1
            video_time_s = frame_index / self.metadata.fps
            if self._max_duration_s is not None and video_time_s > self._max_duration_s:
                self.termination_reason = (
                    "premature_decode_failure" if discontinuous else "interval_limit"
                )
                break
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
                self.termination_reason = (
                    "premature_decode_failure" if discontinuous else "processing_limit"
                )
                break

    def close(self) -> None:
        """Release the underlying capture."""
        if not self._closed:
            self._closed = True
            try:
                self._capture.release()
            except Exception:
                if self._is_uri:
                    raise VideoError("cannot release network decoder") from None
                raise

    def __enter__(self) -> StreamReader:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


@dataclass(frozen=True)
class StreamRunSpec:
    """One camera stream assignment for :func:`run_multi_stream`."""

    source: str | Path = field(repr=False)
    camera_id: str
    loaded_config: LoadedConfig
    output_dir: Path | None = None


@dataclass(frozen=True)
class StreamRunReport:
    """Measured runtime and run result for one camera stream."""

    camera_id: str
    source: str
    result: RunResult
    elapsed_s: float
    processing_fps: float


@dataclass(frozen=True)
class MultiStreamSummary:
    """Aggregate throughput summary across concurrent camera streams."""

    streams: tuple[StreamRunReport, ...]
    wall_elapsed_s: float
    aggregate_fps: float


def run_stream(
    *,
    source: str | Path,
    camera_id: str,
    loaded_config: LoadedConfig,
    output_dir: Path | None = None,
    max_frames: int | None = None,
    max_duration_s: float | None = None,
    reconnect_attempts: int = 3,
    reconnect_backoff_s: float = 0.5,
    capture_factory: Callable[[str], Any] | None = None,
    start_time: str | None = None,
    detector: Any = None,
    tracker: Any = None,
    pose_estimator: Any = None,
    repository: Any = None,
) -> StreamRunReport:
    """Run the Lumen pipeline on a live RTSP URI or bounded video stream."""
    from lumen.pipeline.preflight import validate_media_preflight
    from lumen.pipeline.run import run_ingestion

    if get_settings().is_public_demo:
        raise ConfigError(
            "Stream ingestion is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or production runs."
        )
    validate_media_preflight(loaded_config.config)
    started = time.perf_counter()
    anchor = (
        None
        if start_time is not None
        else TimestampAnchor(wall_clock=utcnow(), source=TimestampSource.CLI)
    )
    with StreamReader(
        source,
        reconnect_attempts=reconnect_attempts,
        reconnect_backoff_s=reconnect_backoff_s,
        max_duration_s=max_duration_s,
        fallback_fps=max(loaded_config.config.ingestion.target_fps, 1.0),
        capture_factory=capture_factory,
    ) as reader:
        result = run_ingestion(
            video_path=reader.metadata.path,
            camera_id=camera_id,
            loaded_config=loaded_config,
            start_time=start_time,
            timestamp_anchor=anchor,
            output_dir=output_dir,
            max_frames=max_frames,
            probe_container=False,
            reader=reader,
            detector=detector,
            tracker=tracker,
            pose_estimator=pose_estimator,
            repository=repository,
        )
    elapsed_s = max(time.perf_counter() - started, 1e-6)
    fps = result.processed_frames / elapsed_s
    return StreamRunReport(
        camera_id=camera_id,
        source=str(reader.source) if is_stream_uri(source) else str(source),
        result=result,
        elapsed_s=elapsed_s,
        processing_fps=fps,
    )


def run_multi_stream(
    specs: list[StreamRunSpec] | tuple[StreamRunSpec, ...],
    *,
    max_workers: int | None = None,
    max_frames: int | None = None,
    max_duration_s: float | None = None,
    reconnect_attempts: int = 3,
    reconnect_backoff_s: float = 0.5,
    capture_factory: Callable[[str], Any] | None = None,
    detector_factory: Callable[[StreamRunSpec], Any] | None = None,
    tracker_factory: Callable[[StreamRunSpec], Any] | None = None,
    pose_factory: Callable[[StreamRunSpec], Any] | None = None,
) -> MultiStreamSummary:
    """Run multiple camera streams concurrently and measure aggregate throughput."""
    if get_settings().is_public_demo:
        raise ConfigError(
            "Stream ingestion is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or production runs."
        )
    if not specs:
        raise ValueError("at least one stream spec is required")
    workers = min(len(specs), max_workers or len(specs))
    wall_start = time.perf_counter()

    def _run_one(spec: StreamRunSpec) -> StreamRunReport:
        return run_stream(
            source=spec.source,
            camera_id=spec.camera_id,
            loaded_config=spec.loaded_config,
            output_dir=spec.output_dir,
            max_frames=max_frames,
            max_duration_s=max_duration_s,
            reconnect_attempts=reconnect_attempts,
            reconnect_backoff_s=reconnect_backoff_s,
            capture_factory=capture_factory,
            detector=detector_factory(spec) if detector_factory is not None else None,
            tracker=tracker_factory(spec) if tracker_factory is not None else None,
            pose_estimator=pose_factory(spec) if pose_factory is not None else None,
        )

    executor_ctx = (
        ThreadPoolExecutor(max_workers=workers)
        if workers > 1
        else nullcontext(None)
    )
    with executor_ctx as executor:
        if executor is None:
            reports = tuple(_run_one(spec) for spec in specs)
        else:
            reports = tuple(executor.map(_run_one, specs))

    wall_elapsed_s = max(time.perf_counter() - wall_start, 1e-6)
    total_frames = sum(report.result.processed_frames for report in reports)
    return MultiStreamSummary(
        streams=reports,
        wall_elapsed_s=wall_elapsed_s,
        aggregate_fps=total_frames / wall_elapsed_s,
    )
