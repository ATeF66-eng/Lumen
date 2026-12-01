"""Annotated H.264 output with head blur applied before boxes are drawn."""

from __future__ import annotations

import cv2
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.context.zones import ZoneIndex, foot_point
from lumen.evidence.blur import blur_heads, clip_bbox
from lumen.evidence.writer import AnnotationWriter
from lumen.schemas import Detection, FrameResult

_PERSON_COLOR = (0, 200, 0)
_OUTSIDE_ZONE_COLOR = (0, 0, 220)
_PHONE_COLOR = (0, 165, 255)
_OTHER_COLOR = (255, 200, 0)
_ZONE_FILL_ALPHA = 0.18

__all__ = ["AnnotationWriter", "annotate_frame", "blur_heads"]


def _label(detection: Detection) -> str:
    class_name = "phone" if detection.class_name == "cell phone" else detection.class_name
    if detection.track_id is None:
        return f"{class_name} {detection.confidence:.2f}"
    return f"#{detection.track_id} {class_name} {detection.confidence:.2f}"


def _contrast_text_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return high-contrast BGR text color for a filled label background."""
    blue, green, red = color
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return (15, 15, 15) if luminance >= 110.0 else (245, 245, 245)


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - text_height - baseline - 4)
    cv2.rectangle(
        frame,
        (x, top),
        (x + text_width + 6, top + text_height + baseline + 4),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        text,
        (x + 3, top + text_height + 2),
        font,
        scale,
        _contrast_text_color(color),
        thickness,
        cv2.LINE_AA,
    )


def _person_count(frame: FrameResult) -> int:
    """Count person detections in the frame, matching the benchmark's per-frame count."""
    return sum(1 for detection in frame.detections if detection.class_name == "person")


def _hud_lines(frame: FrameResult) -> list[str]:
    """Return deterministic HUD text, including the per-frame person count."""
    timestamp = (
        frame.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"
        if frame.timestamp is not None
        else "wall-clock unavailable"
    )
    return [
        f"{frame.camera_id}  t={frame.video_time_s:.3f}s",
        timestamp,
        f"People in frame: {_person_count(frame)}",
    ]


def _draw_hud(frame: FrameResult, rendered: np.ndarray) -> None:
    width = rendered.shape[1]
    scale = max(0.45, min(1.0, width / 1280.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    lines = _hud_lines(frame)
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    box_width = max(size[0] for size in sizes) + 12
    box_height = sum(size[1] for size in sizes) + 18
    cv2.rectangle(rendered, (6, 6), (6 + box_width, 6 + box_height), (20, 20, 20), cv2.FILLED)
    y = 6 + sizes[0][1] + 6
    for line, size in zip(lines, sizes, strict=True):
        cv2.putText(
            rendered,
            line,
            (12, y),
            font,
            scale,
            (235, 235, 235),
            thickness,
            cv2.LINE_AA,
        )
        y += size[1] + 8


def _draw_zones(
    rendered: np.ndarray,
    zones: ZoneIndex,
    occupied_zone_ids: set[str],
    scale: float,
) -> None:
    """Draw configured zone polygons: green when occupied by a person foot point, red when empty."""
    height, width = rendered.shape[:2]
    thickness = max(2, int(round(scale * 2)))
    overlay = rendered.copy()
    polygons: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    for zone in zones.zones:
        color = _PERSON_COLOR if zone.id in occupied_zone_ids else _OUTSIDE_ZONE_COLOR
        points = np.array(
            [
                [
                    int(round(min(max(x, 0.0), float(width - 1)))),
                    int(round(min(max(y, 0.0), float(height - 1)))),
                ]
                for x, y in zone.polygon
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [points], color)
        polygons.append((points, color, zone.name or zone.id))

    if polygons:
        cv2.addWeighted(overlay, _ZONE_FILL_ALPHA, rendered, 1.0 - _ZONE_FILL_ALPHA, 0.0, rendered)
        for points, color, label in polygons:
            cv2.polylines(rendered, [points], True, color, thickness)
            label_x = int(points[:, 0].min())
            label_y = max(20, int(points[:, 1].min()))
            _draw_label(rendered, label, label_x, label_y, color, scale)


def annotate_frame(
    frame: np.ndarray,
    frame_result: FrameResult,
    head_blur: HeadBlurConfig,
    *,
    apply_blur: bool | None = None,
    zones: ZoneIndex | None = None,
) -> np.ndarray:
    """Render boxes, ids, confidence, zones, and time onto a native frame.

    ``apply_blur`` overrides the config's annotated-video switch. Evidence clips pass their own
    ``apply_to_evidence`` setting through this argument. When ``zones`` has enabled polygons, each
    zone and person box renders green while a person foot point is inside a zone and red otherwise.
    """
    should_blur = head_blur.apply_to_annotated_video if apply_blur is None else apply_blur
    rendered = (
        blur_heads(frame, frame_result.detections, head_blur, frame_result.keypoints)
        if should_blur
        else frame.copy()
    )
    height, width = rendered.shape[:2]
    scale = max(0.4, min(1.0, width / 1280.0))

    has_zones = zones is not None and bool(zones.zones)
    occupied_zone_ids: set[str] = set()
    person_in_zone: dict[int, bool] = {}
    if has_zones and zones is not None:
        for index, detection in enumerate(frame_result.detections):
            if detection.class_name != "person":
                continue
            foot_x, foot_y = foot_point(detection.bbox)
            hits = zones.containing(foot_x, foot_y)
            person_in_zone[index] = bool(hits)
            for zone in hits:
                occupied_zone_ids.add(zone.id)
        _draw_zones(rendered, zones, occupied_zone_ids, scale)

    for index, detection in enumerate(frame_result.detections):
        box = clip_bbox(detection.bbox, width, height)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        if detection.class_name == "person":
            if has_zones:
                color = _PERSON_COLOR if person_in_zone.get(index, False) else _OUTSIDE_ZONE_COLOR
            else:
                color = _PERSON_COLOR
        elif detection.class_name in {"cell phone", "phone"}:
            color = _PHONE_COLOR
        else:
            color = _OTHER_COLOR
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, max(1, int(round(scale * 2))))
        _draw_label(rendered, _label(detection), x1, y1, color, scale)
    _draw_hud(frame_result, rendered)
    return rendered
