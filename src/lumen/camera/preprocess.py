"""Optional deterministic frame preprocessing.

Every step is off by default. The order is fixed: deinterlace, denoise, CLAHE enhancement,
unsharp-mask sharpening, then stabilization. Stabilization aligns each frame to the first accepted
frame using sparse feature tracking and a partial-affine transform. All output frames keep the
source dimensions and therefore share the first frame's native coordinate space; zones drawn on
that frame remain valid.
"""

from __future__ import annotations

from math import atan2, degrees, hypot

import cv2
import numpy as np

from lumen.config import PreprocessConfig

_ANALYSIS_WIDTH = 640


def _deinterlace(frame: np.ndarray) -> np.ndarray:
    """Blend adjacent lines inside each field to reduce interlaced combing."""
    output = frame.copy()
    for start in (0, 1):
        field = frame[start::2]
        if field.shape[0] < 2:
            continue
        blended = field.copy()
        blended[1:] = cv2.addWeighted(field[1:], 0.5, field[:-1], 0.5, 0)
        output[start::2] = blended
    return output


def _enhance(frame: np.ndarray, clip_limit: float) -> np.ndarray:
    """Apply CLAHE to luminance only, leaving chroma unchanged."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(luminance)
    return cv2.cvtColor(cv2.merge((enhanced, channel_a, channel_b)), cv2.COLOR_LAB2BGR)


def _sharpen(frame: np.ndarray, amount: float) -> np.ndarray:
    """Apply a deterministic unsharp mask."""
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.0, sigmaY=1.0)
    return cv2.addWeighted(frame, 1.0 + amount, blurred, -amount, 0)


class _Stabilizer:
    """Align frames to the first accepted frame with a partial-affine transform."""

    def __init__(self, *, max_corners: int, min_inliers: int) -> None:
        self._max_corners = max_corners
        self._min_inliers = min_inliers
        self._reference: np.ndarray | None = None
        self._reference_points: np.ndarray | None = None
        self._scale = 1.0

    def _small_gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        height, width = gray.shape[:2]
        if width <= _ANALYSIS_WIDTH:
            self._scale = 1.0
            return gray
        scale = _ANALYSIS_WIDTH / float(width)
        self._scale = width / float(max(1, int(round(width * scale))))
        return cv2.resize(
            gray,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    def stabilize(self, frame: np.ndarray) -> np.ndarray:
        """Return ``frame`` aligned to the reference frame, or unchanged when alignment fails."""
        small = self._small_gray(frame)
        if self._reference is None:
            self._reference = small.copy()
            self._reference_points = cv2.goodFeaturesToTrack(
                self._reference,
                maxCorners=self._max_corners,
                qualityLevel=0.01,
                minDistance=7,
                blockSize=7,
            )
            return frame
        if self._reference_points is None or len(self._reference_points) < 4:
            return frame
        if self._reference.shape != small.shape:
            return frame

        current_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._reference,
            small,
            self._reference_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if current_points is None or status is None:
            return frame
        good = status.reshape(-1) == 1
        reference_pts = self._reference_points.reshape(-1, 2)[good]
        current_pts = current_points.reshape(-1, 2)[good]
        if len(reference_pts) < self._min_inliers:
            return frame

        # Maps reference points to current points. Invert it to warp current -> reference.
        transform, inliers = cv2.estimateAffinePartial2D(
            reference_pts,
            current_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.995,
        )
        if transform is None or inliers is None:
            return frame
        if int(inliers.sum()) < self._min_inliers:
            return frame

        native = transform.copy()
        native[0, 2] *= self._scale
        native[1, 2] *= self._scale
        linear_scale = hypot(native[0, 0], native[1, 0])
        rotation = abs(degrees(atan2(native[1, 0], native[0, 0])))
        height, width = frame.shape[:2]
        max_shift = 0.25 * hypot(width, height)
        if not 0.85 <= linear_scale <= 1.15 or rotation > 15.0:
            return frame
        if abs(native[0, 2]) > max_shift or abs(native[1, 2]) > max_shift:
            return frame

        inverse = cv2.invertAffineTransform(native)
        return cv2.warpAffine(
            frame,
            inverse,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


class Preprocessor:
    """Apply the configured preprocessing steps to native-size frames."""

    def __init__(self, config: PreprocessConfig) -> None:
        self._config = config
        self._stabilizer = (
            _Stabilizer(
                max_corners=config.stabilize_max_corners,
                min_inliers=config.stabilize_min_inliers,
            )
            if config.stabilize
            else None
        )

    @property
    def enabled(self) -> bool:
        """Return true when at least one preprocessing step is enabled."""
        return self._config.enabled

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Return the preprocessed frame, or the input object when preprocessing is off."""
        if not self._config.enabled:
            return frame
        output = frame
        if self._config.deinterlace:
            output = _deinterlace(output)
        if self._config.denoise:
            output = cv2.medianBlur(output, 3)
        if self._config.enhance:
            output = _enhance(output, self._config.clahe_clip_limit)
        if self._config.sharpen:
            output = _sharpen(output, self._config.sharpen_amount)
        if self._stabilizer is not None:
            output = self._stabilizer.stabilize(output)
        return output
