"""Head blur and bbox clipping shared by rendered video and evidence clips."""

from __future__ import annotations

import cv2
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.schemas import Detection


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


def blur_heads(
    frame: np.ndarray,
    detections: list[Detection],
    config: HeadBlurConfig,
) -> np.ndarray:
    """Blur the top fraction of every person box. Returns a new frame.

    Pose head keypoints are not available until M6, so the documented bbox-top fallback is used.
    The blur runs before boxes and labels are drawn.
    """
    rendered = frame.copy()
    if not config.enabled:
        return rendered
    height, width = rendered.shape[:2]
    for detection in detections:
        if detection.class_name != "person":
            continue
        box = clip_bbox(detection.bbox, width, height)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        head_height = max(1, int(round((y2 - y1) * config.bbox_top_fraction)))
        head = rendered[y1 : min(y1 + head_height, y2), x1:x2]
        if head.size == 0:
            continue
        rendered[y1 : min(y1 + head_height, y2), x1:x2] = cv2.GaussianBlur(
            head, (config.kernel, config.kernel), 0
        )
    return rendered
