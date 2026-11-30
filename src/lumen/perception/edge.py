"""Opt-in filtering for low-confidence person boxes near the frame border.

Partial people entering or leaving a camera view often produce truncated, low-confidence boxes.
Dropping only those boxes keeps the rest of the detector stream unchanged. The filter operates on
native-pixel boxes, after detector coordinates have been mapped back from the inference image.
"""

from __future__ import annotations

from collections.abc import Sequence

from lumen.schemas import Detection


def touches_frame_edge(
    bbox: tuple[float, float, float, float],
    frame_size: tuple[int, int],
    margin_px: float,
) -> bool:
    """Return whether ``bbox`` touches or lies within ``margin_px`` of any frame border."""
    width, height = frame_size
    x1, y1, x2, y2 = bbox
    return (
        x1 <= margin_px
        or y1 <= margin_px
        or x2 >= width - margin_px
        or y2 >= height - margin_px
    )


def filter_edge_persons(
    detections: Sequence[Detection],
    *,
    frame_size: tuple[int, int],
    min_confidence: float | None,
    margin_px: float,
) -> list[Detection]:
    """Drop border-adjacent person boxes below ``min_confidence``.

    The filter is disabled when ``min_confidence`` is ``None``. Only ``person`` detections are
    affected; other classes pass through unchanged. A detection exactly at the confidence
    threshold is kept. ``frame_size``, ``margin_px``, and detection boxes are in native pixels.
    """
    if min_confidence is None:
        return list(detections)
    return [
        detection
        for detection in detections
        if not (
            detection.class_name == "person"
            and detection.confidence < min_confidence
            and touches_frame_edge(detection.bbox, frame_size, margin_px)
        )
    ]
