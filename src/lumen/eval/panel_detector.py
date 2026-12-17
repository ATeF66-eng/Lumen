"""Use a trained panel segmentation checkpoint to build an assembly track."""

from __future__ import annotations

import logging
import math
from pathlib import Path

from lumen.eval.component_tracking import component_track_row, read_wrists, sampled_component_clip
from lumen.features.automatic_assembly import Box


def track_detected_panel(
    video: Path,
    weights: Path,
    pose_weights: Path,
    source: Box,
    *,
    start_s: float,
    end_s: float,
    fps: float,
    device: str,
    confidence: float = 0.25,
    include_outline: bool = False,
) -> list[dict]:
    """Detect the panel independently in each frame and associate plausible continuations."""
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    if not 0.0 < confidence <= 1.0:
        raise ValueError("panel confidence must be in (0, 1]")

    with sampled_component_clip(video, start_s, end_s, fps) as (clip, times, width, height):
        left, top, right, bottom = source
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("the source XYXY region must be inside the native video frame")

        log_level = LOGGER.level
        LOGGER.setLevel(logging.WARNING)
        try:
            wrists = read_wrists(clip, pose_weights, device)
            model = YOLO(str(weights))
            panel_ids = [index for index, name in model.names.items() if name == "panel"]
            if model.task != "segment" or not panel_ids:
                raise ValueError("use a segmentation checkpoint containing the 'panel' class")
            predictions = model.predict(
                source=str(clip),
                device=device or None,
                stream=True,
                verbose=False,
                conf=confidence,
                classes=panel_ids,
                imgsz=640,
                retina_masks=True,
            )
            rows = []
            previous_box = None
            previous_time = None
            try:
                for time_s, result, points in zip(times, predictions, wrists, strict=True):
                    boxes = result.boxes.xyxy.cpu().tolist() if result.masks is not None else []
                    scores = result.boxes.conf.cpu().tolist() if boxes else []
                    elapsed = time_s - previous_time if previous_time is not None else 0.0
                    index = _select_panel(boxes, scores, source, previous_box, elapsed)
                    if index is not None:
                        previous_box, previous_time = boxes[index], time_s
                    panel = result[index : index + 1] if index is not None else result[:0]
                    row = component_track_row(time_s, panel, points, True, include_outline)
                    row["detector_confidence"] = scores[index] if index is not None else None
                    rows.append(row)
            finally:
                predictions.close()
            return rows
        finally:
            LOGGER.setLevel(log_level)


def _select_panel(boxes, scores, source, previous_box, elapsed) -> int | None:
    if previous_box is None or elapsed > 0.65:
        left, top, right, bottom = source
        in_source = []
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            if left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom:
                in_source.append(index)
        return max(in_source, key=scores.__getitem__, default=None)

    x1, y1, x2, y2 = previous_box
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    max_distance = math.hypot(x2 - x1, y2 - y1) * (0.35 + 3.0 * elapsed)
    nearby = []
    for index, (left, top, right, bottom) in enumerate(boxes):
        distance = math.dist(center, ((left + right) / 2, (top + bottom) / 2))
        if distance <= max_distance:
            nearby.append((distance, -scores[index], index))
    return min(nearby)[2] if nearby else None
