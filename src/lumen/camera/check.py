"""Single-video camera quality check with conservative recommendations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from lumen.camera.motion import MotionMonitor, MotionSummary
from lumen.ingestion.video import VideoReader
from lumen.schemas import DEFAULT_MOTION_THRESHOLD_PX

_DEFAULT_MAX_FRAMES = 120
_DEFAULT_TARGET_FPS = 5.0
_LOW_BLUR_VARIANCE = 100.0
_DARK_BRIGHTNESS = 50.0
_BRIGHT_BRIGHTNESS = 205.0
_LOW_CONTRAST = 20.0
_LOW_FPS = 8.0
_LOW_WIDTH = 640


@dataclass(frozen=True)
class CameraCheckResult:
    """Measurements and conservative recommendations for one video."""

    path: str
    width: int
    height: int
    source_fps: float
    duration_s: float
    source_frames: int
    analyzed_frames: int
    sampled_fps: float
    laplacian_variance: float
    brightness: float
    contrast: float
    motion_median_px: float | None
    motion_p95_px: float | None
    motion_max_px: float | None
    motion_threshold_px: float
    frames_with_motion: int
    verdict: str
    recommendations: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "source_fps": self.source_fps,
            "duration_s": self.duration_s,
            "source_frames": self.source_frames,
            "analyzed_frames": self.analyzed_frames,
            "sampled_fps": self.sampled_fps,
            "laplacian_variance": self.laplacian_variance,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "motion_median_px": self.motion_median_px,
            "motion_p95_px": self.motion_p95_px,
            "motion_max_px": self.motion_max_px,
            "motion_threshold_px": self.motion_threshold_px,
            "frames_with_motion": self.frames_with_motion,
            "verdict": self.verdict,
            "recommendations": list(self.recommendations),
        }


def _recommendations(
    *,
    result: CameraCheckResult,
    motion: MotionSummary,
) -> tuple[str, ...]:
    notes: list[str] = []
    if motion.frames_analyzed == 0:
        notes.append(
            "Only one frame was compared; increase --max-frames for a motion verdict."
        )
    elif motion.exceeded:
        notes.append(
            "Global motion exceeds the static-camera threshold; fix the mount before trusting "
            "zone geometry. For small residual shake, evaluate preprocess.stabilize."
        )
    if result.laplacian_variance < _LOW_BLUR_VARIANCE:
        notes.append(
            "The image is soft (low Laplacian variance); check focus and lens cleanliness, and "
            "evaluate preprocess.sharpen only after fixing focus."
        )
    if result.brightness < _DARK_BRIGHTNESS:
        notes.append("The scene is dark; improve lighting or exposure before tuning the detector.")
    elif result.brightness > _BRIGHT_BRIGHTNESS:
        notes.append("The scene is overexposed; reduce exposure or glare before tuning the detector.")
    if result.contrast < _LOW_CONTRAST:
        notes.append(
            "Contrast is low; improve lighting or evaluate preprocess.enhance (CLAHE) on a copy."
        )
    if result.source_fps < _LOW_FPS:
        notes.append(
            "Source FPS is low for moving people; capture at a higher frame rate or lower "
            "ingestion.target_fps to avoid large frame-to-frame motion."
        )
    if result.width < _LOW_WIDTH:
        notes.append(
            "Horizontal resolution is low; small objects such as phones may be missed. "
            "Raise capture resolution rather than upscaling after the fact."
        )
    if not notes:
        notes.append("No camera-quality issue was detected by these conservative heuristics.")
    return tuple(notes)


def check_video(
    path: Path,
    *,
    target_fps: float = _DEFAULT_TARGET_FPS,
    max_frames: int = _DEFAULT_MAX_FRAMES,
    motion_threshold_px: float = DEFAULT_MOTION_THRESHOLD_PX,
) -> CameraCheckResult:
    """Measure resolution, FPS, duration, blur, brightness, contrast, and global motion.

    Frames are sampled at ``target_fps`` (capped by the source rate) and at most ``max_frames``
    are analyzed. Motion is reported in native pixels per sampled frame, so the threshold is
    comparable to a pipeline run using the same sampling rate.
    """
    if target_fps <= 0.0:
        raise ValueError("target_fps must be positive")
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if motion_threshold_px <= 0.0:
        raise ValueError("motion_threshold_px must be positive")

    path = Path(path)
    variances: list[float] = []
    brightness: list[float] = []
    contrast: list[float] = []
    monitor = MotionMonitor(threshold_px=motion_threshold_px, expected_static=True)

    with VideoReader(path) as reader:
        metadata = reader.metadata
        sampled_fps = min(float(target_fps), metadata.fps)
        for sample in reader.iter_sampled(
            target_fps=sampled_fps,
            max_inference_width=0,
            max_frames=max_frames,
        ):
            gray = cv2.cvtColor(sample.original, cv2.COLOR_BGR2GRAY)
            variances.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            brightness.append(float(gray.mean()))
            contrast.append(float(gray.std()))
            monitor.update(sample.original)

    motion = monitor.summary()
    if variances:
        laplacian_variance = float(np.mean(variances))
        mean_brightness = float(np.mean(brightness))
        mean_contrast = float(np.mean(contrast))
    else:  # pragma: no cover - VideoReader rejects empty clips
        laplacian_variance = 0.0
        mean_brightness = 0.0
        mean_contrast = 0.0
    if not all(
        isfinite(value) for value in (laplacian_variance, mean_brightness, mean_contrast)
    ):
        raise ValueError("camera measurements must be finite")

    result = CameraCheckResult(
        path=str(path.resolve()),
        width=metadata.width,
        height=metadata.height,
        source_fps=metadata.fps,
        duration_s=metadata.duration_s,
        source_frames=metadata.frame_count,
        analyzed_frames=len(variances),
        sampled_fps=sampled_fps,
        laplacian_variance=laplacian_variance,
        brightness=mean_brightness,
        contrast=mean_contrast,
        motion_median_px=motion.median_motion_px,
        motion_p95_px=motion.p95_motion_px,
        motion_max_px=motion.max_motion_px,
        motion_threshold_px=motion_threshold_px,
        frames_with_motion=motion.frames_with_motion,
        verdict="moving" if motion.exceeded else "static",
        recommendations=(),
    )
    return replace(
        result,
        recommendations=_recommendations(result=result, motion=motion),
    )
