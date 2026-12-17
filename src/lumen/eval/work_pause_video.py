"""Render the evidence and score timeline for a bench pause replay."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.evidence.blur import blur_heads
from lumen.evidence.writer import AnnotationWriter
from lumen.ingestion.video import VideoReader
from lumen.schemas import Detection, ModelInfo

_TEXT = (243, 246, 249)
_MUTED = (185, 195, 207)
_PAUSE = (71, 187, 255)
_REFERENCE = (141, 227, 113)
_UNKNOWN = (161, 148, 185)
_WAIT = (231, 170, 133)
_SURFACE = (236, 210, 122)
_PANEL = (30, 33, 40)


def render_work_pause_replay(
    video: Path,
    report: dict,
    output: Path,
    *,
    include_reference: bool = True,
    clip_window: tuple[float, float] | None = None,
) -> None:
    """Render source time, wrist points, work surface, and pause intervals at playback speed."""
    samples = report["samples"]
    sample_times = [sample["time_s"] for sample in samples]
    start_s, end_s = clip_window or (report["start_s"], report["end_s"])
    source_polygon = np.asarray(report["config"]["work_surface_xy"], dtype=float)
    blur_config = HeadBlurConfig(bbox_top_fraction=0.24)
    pose_model = ModelInfo(name="bench-pose", backend="yolo")
    output.parent.mkdir(parents=True, exist_ok=True)
    with VideoReader(video) as reader:
        width = 1280
        scale = width / reader.metadata.width
        height = max(2, round(reader.metadata.height * scale / 2) * 2)
        fps = min(15.0, reader.metadata.fps)
        polygon = np.rint(source_polygon * scale).astype(np.int32)
        with AnnotationWriter(output, (width, height + 130), fps) as writer:
            for source in reader.iter_sampled(fps, max_inference_width=0, start_s=start_s):
                time_s = source.video_time_s
                if time_s < start_s:
                    continue
                if time_s >= end_s:
                    break
                index = bisect_right(sample_times, time_s + 1e-6) - 1
                sample = samples[index] if index >= 0 else None
                people = (
                    [
                        Detection(
                            class_name="person",
                            bbox=entry[:4],
                            confidence=entry[4],
                            model=pose_model,
                        )
                        for entry in sample.get("person_detections", [])
                    ]
                    if sample
                    else []
                )
                redacted = (
                    blur_heads(source.original, people, blur_config) if people else source.original
                )
                frame = cv2.resize(redacted, (width, height), interpolation=cv2.INTER_AREA)
                cv2.polylines(frame, [polygon], True, _SURFACE, 2, cv2.LINE_AA)
                for wrist in sample["wrists"] if sample else ():
                    if wrist is not None:
                        cv2.circle(
                            frame,
                            tuple(round(p * scale) for p in wrist),
                            7,
                            _SURFACE,
                            2,
                            cv2.LINE_AA,
                        )
                canvas = np.full((height + 130, width, 3), _PANEL, dtype=np.uint8)
                canvas[:height] = frame
                _draw_timeline(
                    canvas, height, time_s, report, sample, include_reference, (start_s, end_s)
                )
                writer.write(canvas)


def _label(image, text, x, y, color=_TEXT, size=0.57) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _draw_timeline(canvas, height, now, report, sample, include_reference, window) -> None:
    start, end = window
    left, right = 235, 1248

    def time_x(time_s):
        return round(left + (right - left) * (min(end, max(start, time_s)) - start) / (end - start))

    pauses = report["pauses"]
    current_pause = next(
        (pause for pause in pauses if pause["start_s"] <= now <= pause["end_s"]), None
    )
    state = sample["state"] if sample else "unknown"
    if current_pause and now >= current_pause["detected_at_s"] and state == "quiet":
        reading = f"Pause candidate  |  {now - current_pause['start_s']:.1f} s"
        color = _PAUSE
    else:
        reading, color = {
            "active": ("Work motion visible", _TEXT),
            "quiet": ("Low motion", _MUTED),
            "unknown": ("Visibility insufficient", _UNKNOWN),
            "allowed_wait": ("Scheduled wait", _WAIT),
        }[state]
    _label(canvas, reading, 25, height + 29, color, 0.72)
    _label(canvas, f"Source time  {now:06.2f} s", 1020, height + 28, _MUTED)

    def lane(name, y, items, color, detection_marks=False):
        _label(canvas, name, 25, y + 5, color)
        cv2.line(canvas, (left, y), (right, y), (77, 83, 94), 6, cv2.LINE_AA)
        for item in items:
            if item["start_s"] >= end or item["end_s"] <= start:
                continue
            x1, x2 = time_x(item["start_s"]), time_x(item["end_s"])
            cv2.line(canvas, (x1, y), (x2, y), color, 7, cv2.LINE_AA)
            if detection_marks:
                cv2.circle(canvas, (time_x(item["detected_at_s"]), y), 4, _TEXT, -1, cv2.LINE_AA)

    lane("Detected pauses", height + 56, pauses, _PAUSE, detection_marks=True)
    if include_reference and "reference" in report:
        reference = report["reference"]
        lane("Manually labeled pauses", height + 80, reference["pauses"], _REFERENCE)
        lane("Normal waits", height + 104, reference["normal_waits"], _WAIT)
        for span in reference["unscored"]:
            cv2.line(
                canvas,
                (time_x(span["start_s"]), height + 80),
                (time_x(span["end_s"]), height + 80),
                _UNKNOWN,
                7,
                cv2.LINE_AA,
            )
    cursor = time_x(now)
    cv2.line(canvas, (cursor, height + 43), (cursor, height + 116), _TEXT, 1, cv2.LINE_AA)
