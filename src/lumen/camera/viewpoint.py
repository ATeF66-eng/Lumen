"""Compare a camera's picture with a reference picture and say how far the view moved.

A shift counts only when moving the reference by it really reproduces the current picture. Without that
proof the answer is ``None``: something may cover the view, the light may differ too much, or the camera
may show a different place.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from lumen.camera.motion import estimate_motion

#: Agreement between the moved reference and the picture, from -1 to 1, that counts as proof.
MIN_AGREEMENT = 0.5
MIN_FEATURES = 30
_MIN_MATCHES = 12


@dataclass(frozen=True)
class ViewOffset:
    """How the view differs from the reference, in pixels of the compared pictures."""

    dx: float
    dy: float
    #: Largest movement of a picture corner. It also shows turning and zooming.
    corner: float
    agreement: float
    method: str


def has_enough_detail(gray: np.ndarray) -> bool:
    """Whether a picture has enough distinct points to serve as a reference."""
    if min(gray.shape[:2]) < 32:
        return False
    points = cv2.goodFeaturesToTrack(
        gray, maxCorners=MIN_FEATURES, qualityLevel=0.01, minDistance=7, blockSize=7
    )
    return points is not None and len(points) >= MIN_FEATURES


def _structure(gray: np.ndarray) -> np.ndarray:
    """Keep edges of medium size, which survive noise and changes of light."""
    values = gray.astype(np.float32)
    return cv2.GaussianBlur(values, (0, 0), 1.5) - cv2.GaussianBlur(values, (0, 0), 6.0)


def _agreement(reference: np.ndarray, current: np.ndarray, transform: np.ndarray) -> float:
    height, width = current.shape[:2]
    moved = cv2.warpAffine(reference, transform, (width, height))
    inside = cv2.warpAffine(np.ones_like(reference, dtype=np.uint8), transform, (width, height)) > 0
    # With little overlap, a match says nothing about the whole view.
    if inside.mean() < 0.3:
        return 0.0
    first, second = moved[inside], current[inside]
    first, second = first - first.mean(), second - second.mean()
    scale = float(np.sqrt((first * first).sum() * (second * second).sum()))
    return float((first * second).sum() / scale) if scale > 1e-6 else 0.0


def _large_shift(reference: np.ndarray, current: np.ndarray) -> np.ndarray | None:
    """Find a movement that is too large for following points from picture to picture."""
    finder = cv2.ORB_create(nfeatures=500)
    first_points, first = finder.detectAndCompute(reference, None)
    second_points, second = finder.detectAndCompute(current, None)
    if first is None or second is None or len(first) < _MIN_MATCHES or len(second) < _MIN_MATCHES:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(first, second)
    if len(matches) < _MIN_MATCHES:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(
        np.float32([first_points[item.queryIdx].pt for item in matches]),
        np.float32([second_points[item.trainIdx].pt for item in matches]),
        method=cv2.RANSAC, ransacReprojThreshold=3.0,
    )
    if transform is None or inliers is None or int(inliers.sum()) < _MIN_MATCHES:
        return None
    return transform


def view_offset(reference: np.ndarray, current: np.ndarray) -> ViewOffset | None:
    """Return the proven offset of ``current`` from ``reference``. Both are small gray pictures."""
    if reference.shape != current.shape or min(current.shape[:2]) < 32:
        return None
    shapes = _structure(reference), _structure(current)

    def proven(transform: np.ndarray | None, method: str) -> ViewOffset | None:
        if transform is None or not np.isfinite(transform).all():
            return None
        agreement = _agreement(*shapes, transform)
        if agreement < MIN_AGREEMENT:
            return None
        height, width = current.shape[:2]
        points = np.array([
            [0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1], [width / 2, height / 2, 1],
        ], dtype=np.float64)
        shifts = points @ transform.T - points[:, :2]
        return ViewOffset(
            dx=float(shifts[4, 0]), dy=float(shifts[4, 1]),
            corner=max(float(hypot(x, y)) for x, y in shifts), agreement=agreement, method=method,
        )

    small = estimate_motion(reference, current, max_width=0)
    answer = proven(small.transform, small.method) if small is not None else None
    return answer or proven(_large_shift(reference, current), "matches")
