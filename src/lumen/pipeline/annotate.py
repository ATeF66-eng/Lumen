"""Annotated H.264 output with head blur applied before boxes are drawn."""

from __future__ import annotations

import cv2
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.evidence.blur import blur_heads, clip_bbox
from lumen.evidence.writer import AnnotationWriter
from lumen.schemas import Detection, FrameResult

_PERSON_COLOR = (0, 200, 0)
_PHONE_COLOR = (0, 165, 255)
_OTHER_COLOR = (255, 200, 0)

__all__ = ["AnnotationWriter", "annotate_frame", "blur_heads"]


def _label(detection: Detection) -> str:
    class_name = "phone" if detection.class_name == "cell phone" else detection.class_name
    if detection.track_id is None:
        return f"{class_name} {detection.confidence:.2f}"
    return f"#{detection.track_id} {class_name} {detection.confidence:.2f}"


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
        (15, 15, 15),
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


def annotate_frame(
    frame: np.ndarray,
    frame_result: FrameResult,
    head_blur: HeadBlurConfig,
    *,
    apply_blur: bool | None = None,
) -> np.ndarray:
    """Render boxes, ids, confidence, and time onto a native frame.

    ``apply_blur`` overrides the config's annotated-video switch. Evidence clips pass their own
    ``apply_to_evidence`` setting through this argument.
    """
    should_blur = head_blur.apply_to_annotated_video if apply_blur is None else apply_blur
    rendered = (
        blur_heads(frame, frame_result.detections, head_blur, frame_result.keypoints)
        if should_blur
        else frame.copy()
    )
    height, width = rendered.shape[:2]
    scale = max(0.4, min(1.0, width / 1280.0))
    for detection in frame_result.detections:
        box = clip_bbox(detection.bbox, width, height)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        if detection.class_name == "person":
            color = _PERSON_COLOR
        elif detection.class_name == "cell phone":
            color = _PHONE_COLOR
        else:
            color = _OTHER_COLOR
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, max(1, int(round(scale * 2))))
        _draw_label(rendered, _label(detection), x1, y1, color, scale)
    _draw_hud(frame_result, rendered)
    return rendered
