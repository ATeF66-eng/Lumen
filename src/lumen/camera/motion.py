"""Deterministic global-motion estimation for camera diagnostics and run manifests.

The estimator is intentionally small: sparse corners are tracked with pyramidal Lucas-Kanade,
then a robust partial-affine transform is fitted with RANSAC. When feature tracking fails, phase
correlation provides a translation-only fallback. Only camera movement is described; moving
people or objects are outliers that RANSAC ignores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, ceil, degrees, hypot

import cv2
import numpy as np

DEFAULT_ANALYSIS_WIDTH = 640
DEFAULT_MAX_CORNERS = 300


@dataclass(frozen=True)
class MotionEstimate:
    """Global motion between two consecutive analyzed frames, in native pixels."""

    dx_px: float
    dy_px: float
    magnitude_px: float
    rotation_deg: float
    scale: float
    method: str
    inliers: int
    transform: np.ndarray | None = field(default=None, repr=False, compare=False)

    def exceeds(self, threshold_px: float) -> bool:
        """Return true when the translation magnitude is above ``threshold_px``."""
        return self.magnitude_px > threshold_px


@dataclass(frozen=True)
class MotionSummary:
    """Aggregate motion statistics for one clip or one run."""

    frames_analyzed: int
    frames_with_motion: int
    median_motion_px: float | None
    p95_motion_px: float | None
    max_motion_px: float | None
    threshold_px: float
    expected_static: bool
    exceeded: bool


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _analysis_gray(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    """Return a grayscale analysis image and the native/small scale factor."""
    gray = _to_gray(frame)
    height, width = gray.shape[:2]
    if max_width <= 0 or width <= max_width:
        return gray, 1.0
    scale = max_width / float(width)
    small = cv2.resize(
        gray,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return small, width / float(small.shape[1])


def _feature_motion(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    scale: float,
    max_corners: int,
) -> MotionEstimate | None:
    points = cv2.goodFeaturesToTrack(
        previous,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
    )
    if points is None or len(points) < 4:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        previous,
        current,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if tracked is None or status is None:
        return None
    good = status.reshape(-1) == 1
    previous_points = points.reshape(-1, 2)[good]
    current_points = tracked.reshape(-1, 2)[good]
    if len(previous_points) < 4:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(
        previous_points,
        current_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.995,
    )
    if transform is None:
        return None
    inlier_count = int(inliers.sum()) if inliers is not None else 0
    if inlier_count < 4:
        return None

    # Convert the small-image transform to native coordinates: p_native = S^-1 M S p_native.
    native = transform.copy()
    native[0, 2] *= scale
    native[1, 2] *= scale
    dx = float(native[0, 2])
    dy = float(native[1, 2])
    linear_scale = float(hypot(native[0, 0], native[1, 0]))
    rotation = degrees(atan2(native[1, 0], native[0, 0]))
    return MotionEstimate(
        dx_px=dx,
        dy_px=dy,
        magnitude_px=float(hypot(dx, dy)),
        rotation_deg=rotation,
        scale=linear_scale,
        method="features",
        inliers=inlier_count,
        transform=native,
    )


def required_moving_frames(frames_analyzed: int) -> int:
    """Return how many over-threshold comparisons count as sustained motion.

    A single noisy match must not make a static camera look moving. Short clips need every
    comparison; longer clips need at least 10% (and at least two) over-threshold pairs.
    """
    if frames_analyzed <= 0:
        return 0
    if frames_analyzed == 1:
        return 1
    return max(2, ceil(0.1 * frames_analyzed))


def _phase_motion(previous: np.ndarray, current: np.ndarray, *, scale: float) -> MotionEstimate | None:
    if previous.shape != current.shape:
        return None
    height, width = previous.shape[:2]
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    try:
        (dx, dy), response = cv2.phaseCorrelate(
            previous.astype(np.float32),
            current.astype(np.float32),
            window,
        )
    except cv2.error:
        return None
    if not np.isfinite(response) or response < 0.05:
        return None
    native_dx = float(dx * scale)
    native_dy = float(dy * scale)
    transform = np.array([[1.0, 0.0, native_dx], [0.0, 1.0, native_dy]], dtype=np.float64)
    return MotionEstimate(
        dx_px=native_dx,
        dy_px=native_dy,
        magnitude_px=float(hypot(native_dx, native_dy)),
        rotation_deg=0.0,
        scale=1.0,
        method="phase",
        inliers=0,
        transform=transform,
    )


def estimate_motion(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    max_width: int = DEFAULT_ANALYSIS_WIDTH,
    max_corners: int = DEFAULT_MAX_CORNERS,
) -> MotionEstimate | None:
    """Estimate global motion from ``previous`` to ``current`` in native pixels.

    Returns ``None`` when the two frames cannot be compared or no reliable transform can be
    estimated. Sign and translation conventions are not part of a stable public contract; use
    ``magnitude_px`` for diagnostics.
    """
    if previous is None or current is None:
        return None
    if previous.shape[:2] != current.shape[:2]:
        return None
    if previous.ndim >= 3 and current.ndim >= 3 and previous.shape[2] != current.shape[2]:
        return None
    previous_small, scale = _analysis_gray(previous, max_width)
    current_small, current_scale = _analysis_gray(current, max_width)
    if previous_small.shape != current_small.shape or abs(scale - current_scale) > 1e-9:
        return None
    return _estimate_analysis_motion(previous_small, current_small, scale=scale, max_corners=max_corners)


def _estimate_analysis_motion(
    previous: np.ndarray,
    current: np.ndarray,
    *,
    scale: float,
    max_corners: int,
) -> MotionEstimate | None:
    if current.shape[0] < 8 or current.shape[1] < 8:
        return None

    estimate = _feature_motion(
        previous,
        current,
        scale=scale,
        max_corners=max_corners,
    )
    if estimate is not None:
        return estimate
    return _phase_motion(previous, current, scale=scale)


class MotionMonitor:
    """Streaming motion monitor for one run or one clip.

    ``update`` compares each frame with the previous analyzed frame. The monitor keeps only
    the analysis-sized grayscale frame in memory.
    """

    def __init__(
        self,
        *,
        threshold_px: float,
        expected_static: bool = True,
        max_width: int = DEFAULT_ANALYSIS_WIDTH,
        max_corners: int = DEFAULT_MAX_CORNERS,
    ) -> None:
        if threshold_px <= 0.0:
            raise ValueError("threshold_px must be positive")
        if max_width < 0:
            raise ValueError("max_width must be non-negative")
        if max_corners < 4:
            raise ValueError("max_corners must be at least 4")
        self._threshold_px = float(threshold_px)
        self._expected_static = bool(expected_static)
        self._max_width = int(max_width)
        self._max_corners = int(max_corners)
        self._previous: np.ndarray | None = None
        self._previous_size: tuple[int, int] | None = None
        self._magnitudes: list[float] = []
        self._frames_with_motion = 0

    @property
    def threshold_px(self) -> float:
        """Configured motion threshold in native pixels per analyzed frame."""
        return self._threshold_px

    @property
    def exceeded(self) -> bool:
        """Return true when enough comparisons crossed the threshold to count as sustained."""
        if not self._magnitudes:
            return False
        return self._frames_with_motion >= required_moving_frames(len(self._magnitudes))

    def update(self, frame: np.ndarray) -> MotionEstimate | None:
        """Compare ``frame`` with the previous update and record its motion magnitude."""
        size = frame.shape[:2]
        gray, scale = _analysis_gray(frame, self._max_width)
        estimate = None
        if self._previous is not None and size == self._previous_size:
            estimate = _estimate_analysis_motion(
                self._previous,
                gray,
                scale=scale,
                max_corners=self._max_corners,
            )
        self._previous = gray
        self._previous_size = size
        if estimate is None:
            return None
        self._magnitudes.append(estimate.magnitude_px)
        if estimate.exceeds(self._threshold_px):
            self._frames_with_motion += 1
        return estimate

    def summary(self) -> MotionSummary:
        """Return aggregate statistics for every successful comparison so far."""
        magnitudes = np.asarray(self._magnitudes, dtype=np.float64)
        if magnitudes.size == 0:
            median = p95 = maximum = None
        else:
            median = float(np.median(magnitudes))
            p95 = float(np.percentile(magnitudes, 95))
            maximum = float(magnitudes.max())
        return MotionSummary(
            frames_analyzed=int(magnitudes.size),
            frames_with_motion=self._frames_with_motion,
            median_motion_px=median,
            p95_motion_px=p95,
            max_motion_px=maximum,
            threshold_px=self._threshold_px,
            expected_static=self._expected_static,
            exceeded=self.exceeded,
        )

    def reset(self) -> None:
        """Forget the previous frame and all statistics."""
        self._previous = None
        self._previous_size = None
        self._magnitudes.clear()
        self._frames_with_motion = 0
