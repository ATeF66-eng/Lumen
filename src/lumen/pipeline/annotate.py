"""Annotated H.264 output with head blur applied before boxes are drawn."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.schemas import Detection, FrameResult

logger = logging.getLogger(__name__)

_PERSON_COLOR = (0, 200, 0)
_PHONE_COLOR = (0, 165, 255)
_OTHER_COLOR = (255, 200, 0)


def _clip_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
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
    """Blur the top fraction of every person box. Returns a new frame."""
    rendered = frame.copy()
    if not config.enabled:
        return rendered
    height, width = rendered.shape[:2]
    for detection in detections:
        if detection.class_name != "person":
            continue
        box = _clip_bbox(detection.bbox, width, height)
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


def _draw_hud(frame: FrameResult, rendered: np.ndarray) -> None:
    height, width = rendered.shape[:2]
    scale = max(0.45, min(1.0, width / 1280.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    timestamp = (
        frame.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"
        if frame.timestamp is not None
        else "wall-clock unavailable"
    )
    lines = [
        f"{frame.camera_id}  t={frame.video_time_s:.3f}s",
        timestamp,
    ]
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
) -> np.ndarray:
    """Render boxes, ids, confidence, and time onto a native frame."""
    rendered = (
        blur_heads(frame, frame_result.detections, head_blur)
        if head_blur.apply_to_annotated_video
        else frame.copy()
    )
    height, width = rendered.shape[:2]
    scale = max(0.4, min(1.0, width / 1280.0))
    for detection in frame_result.detections:
        box = _clip_bbox(detection.bbox, width, height)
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


class AnnotationWriter:
    """Stream annotated BGR frames into an H.264 MP4 using imageio-ffmpeg."""

    def __init__(
        self,
        path: Path,
        size: tuple[int, int],
        fps: float,
        *,
        codec: str = "libx264",
        crf: int = 23,
        preset: str = "veryfast",
        ffmpeg_log_level: str = "warning",
    ) -> None:
        """Open an encoder. ``size`` is ``(width, height)`` in pixels."""
        if size[0] <= 0 or size[1] <= 0:
            raise ValueError("annotation size must be positive")
        if fps <= 0:
            raise ValueError("annotation fps must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._size = size
        self._closed = False
        output_params = ["-crf", str(crf), "-preset", preset] if codec == "libx264" else []
        self._writer = imageio_ffmpeg.write_frames(
            str(self.path),
            size,
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            fps=fps,
            quality=None,
            codec=codec,
            macro_block_size=2,
            ffmpeg_log_level=ffmpeg_log_level,
            output_params=output_params,
        )
        self._writer.send(None)
        logger.info(
            "annotated video opened",
            extra={"context": {"path": str(self.path), "size": list(size), "fps": fps}},
        )

    def write(self, frame: np.ndarray) -> None:
        """Encode one BGR frame."""
        if self._closed:
            raise RuntimeError("cannot write to a closed AnnotationWriter")
        height, width = frame.shape[:2]
        if (width, height) != self._size:
            raise ValueError(
                f"annotation frame size {(width, height)} does not match encoder size {self._size}"
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._writer.send(np.ascontiguousarray(rgb))

    def close(self) -> None:
        """Finish the video. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._writer.close()

    def __enter__(self) -> AnnotationWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
