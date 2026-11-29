"""Head blur and bbox clipping shared by rendered video and evidence clips."""

from __future__ import annotations

import cv2
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.schemas import Detection, Keypoints

_HEAD_KEYPOINT_NAMES = frozenset({"nose", "left_eye", "right_eye", "left_ear", "right_ear"})


def clip_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Clip a float bbox to integer frame bounds, or return ``None`` if degenerate."""
    x1 = max(0, min(int(round(bbox[0])), width - 1))
    y1 = max(0, min(int(round(bbox[1])), height - 1))
    x2 = max(0, min(int(round(bbox[2])), width))
    y2 = max(0, min(int(round(bbox[3])), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _head_region(
    keypoints: Keypoints | None,
    person_bbox: tuple[float, float, float, float],
    min_visibility: float,
) -> tuple[float, float, float, float] | None:
    """Return a head box around visible face keypoints, or ``None`` for the bbox fallback."""
    if keypoints is None:
        return None
    points = [
        point
        for point in keypoints.points
        if point.name in _HEAD_KEYPOINT_NAMES
        and point.x is not None
        and point.y is not None
        and point.visibility >= min_visibility
    ]
    if len(points) < 2:
        return None
    xs = [point.x for point in points if point.x is not None]
    ys = [point.y for point in points if point.y is not None]
    x1, y1, x2, y2 = person_bbox
    margin = max(2.0, (y2 - y1) * 0.08)
    return (
        max(x1, min(xs) - margin),
        max(y1, min(ys) - margin),
        min(x2, max(xs) + margin),
        min(y2, max(ys) + margin),
    )


def blur_heads(
    frame: np.ndarray,
    detections: list[Detection],
    config: HeadBlurConfig,
    keypoints: list[Keypoints] | None = None,
) -> np.ndarray:
    """Blur each person's head. Returns a new frame.

    Visible face keypoints define a tighter head region when available. Otherwise the documented
    fallback blurs the top fraction of the person bbox. The blur runs before boxes and labels are
    drawn.
    """
    rendered = frame.copy()
    if not config.enabled:
        return rendered
    height, width = rendered.shape[:2]
    keypoints_by_track = {
        entry.track_id: entry
        for entry in (keypoints or [])
        if entry.track_id is not None
    }
    for detection in detections:
        if detection.class_name != "person":
            continue
        box = clip_bbox(detection.bbox, width, height)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        head_box = None
        if detection.track_id is not None:
            region = _head_region(
                keypoints_by_track.get(detection.track_id),
                detection.bbox,
                config.pose_keypoint_visibility,
            )
            if region is not None:
                head_box = clip_bbox(region, width, height)
        if head_box is None:
            head_height = max(1, int(round((y2 - y1) * config.bbox_top_fraction)))
            head_box = (x1, y1, x2, min(y1 + head_height, y2))
        head_x1, head_y1, head_x2, head_y2 = head_box
        head = rendered[head_y1:head_y2, head_x1:head_x2]
        if head.size == 0:
            continue
        rendered[head_y1:head_y2, head_x1:head_x2] = cv2.GaussianBlur(
            head, (config.kernel, config.kernel), 0
        )
    return rendered
