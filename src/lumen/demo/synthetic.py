"""Synthetic demo video and scripted detections.

The demo is intentionally deterministic and offline: no weights, network, GPU, or real footage.
It shows a worker walking into a workstation zone, holding a phone near the body for a few
seconds, leaving the station, and the station staying empty. M7 turns the zone occupancy into
``zone_entry`` candidates, the phone proximity into ``possible_phone_use``, and the empty station
into ``unexpected_absence``. The profile declares a stationary task, so the still worker never
produces an ``inactivity_candidate``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from lumen.evidence.writer import AnnotationWriter
from lumen.perception.fake import FAKE_DETECTOR_MODEL
from lumen.schemas import Detection

DEMO_CAMERA_ID = "demo-cam"
DEMO_WIDTH = 640
DEMO_HEIGHT = 360
DEMO_FPS = 10.0
DEMO_DURATION_S = 24.0
DEMO_FRAME_COUNT = int(DEMO_FPS * DEMO_DURATION_S)
DEMO_START_TIME = datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
DEMO_ZONE_POLYGON: tuple[tuple[float, float], ...] = (
    (360.0, 120.0),
    (600.0, 120.0),
    (600.0, 340.0),
    (360.0, 340.0),
)

_PERSON_HALF_WIDTH = 30.0
_PERSON_TOP = 160.0
_PERSON_BOTTOM = 310.0
_PHONE_OFFSET_X = 28.0
_PHONE_TOP = 230.0
_PHONE_BOTTOM = 250.0


@dataclass(frozen=True)
class DemoScenario:
    """A generated source video plus the detections a fake detector should return."""

    video_path: Path
    script: dict[int, list[Detection]]


def person_center_x(video_time_s: float) -> float | None:
    """Return the person's center x at a video time, or ``None`` when the person is absent."""
    if video_time_s < 0.0:
        return None
    if video_time_s < 2.0:
        return 80.0 + 40.0 * video_time_s
    if video_time_s < 4.0:
        return 160.0 + (470.0 - 160.0) * (video_time_s - 2.0) / 2.0
    if video_time_s < 15.0:
        return 470.0
    if video_time_s < 19.0:
        return 470.0 - (470.0 - 60.0) * (video_time_s - 15.0) / 4.0
    return None


def person_bbox(center_x: float) -> tuple[float, float, float, float]:
    """Return the person detection bbox for a center x."""
    return (
        center_x - _PERSON_HALF_WIDTH,
        _PERSON_TOP,
        center_x + _PERSON_HALF_WIDTH,
        _PERSON_BOTTOM,
    )


def phone_bbox(center_x: float) -> tuple[float, float, float, float]:
    """Return the phone bbox near the person's right hand."""
    return (
        center_x + _PHONE_OFFSET_X,
        _PHONE_TOP,
        center_x + _PHONE_OFFSET_X + 18.0,
        _PHONE_BOTTOM,
    )


def build_detection_script() -> dict[int, list[Detection]]:
    """Build the deterministic per-source-frame detection script."""
    script: dict[int, list[Detection]] = {}
    for frame_index in range(DEMO_FRAME_COUNT):
        video_time_s = frame_index / DEMO_FPS
        center_x = person_center_x(video_time_s)
        if center_x is None:
            continue
        detections = [
            Detection(
                class_id=0,
                class_name="person",
                bbox=person_bbox(center_x),
                confidence=0.91,
                track_id=None,
                model=FAKE_DETECTOR_MODEL,
            )
        ]
        if 8.0 <= video_time_s < 12.0:
            detections.append(
                Detection(
                    class_id=67,
                    class_name="cell phone",
                    bbox=phone_bbox(center_x),
                    confidence=0.82,
                    track_id=None,
                    model=FAKE_DETECTOR_MODEL,
                )
            )
        script[frame_index] = detections
    return script


def render_source_video(path: Path) -> Path:
    """Render the synthetic source video as H.264 MP4."""
    path = Path(path)
    with AnnotationWriter(
        path,
        (DEMO_WIDTH, DEMO_HEIGHT),
        DEMO_FPS,
        codec="libx264",
        crf=20,
        preset="veryfast",
    ) as writer:
        for frame_index in range(DEMO_FRAME_COUNT):
            writer.write(_render_frame(frame_index / DEMO_FPS))
    return path


def _render_frame(video_time_s: float) -> np.ndarray:
    frame = np.full((DEMO_HEIGHT, DEMO_WIDTH, 3), (34, 36, 40), dtype=np.uint8)
    cv2.rectangle(frame, (0, 300), (DEMO_WIDTH, DEMO_HEIGHT), (58, 61, 66), cv2.FILLED)
    cv2.line(frame, (0, 332), (DEMO_WIDTH, 332), (92, 96, 102), 3)

    zone = np.array(DEMO_ZONE_POLYGON, dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone], (28, 110, 28))
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0.0, frame)
    cv2.polylines(frame, [zone], True, (0, 205, 0), 2)
    cv2.putText(
        frame,
        "assembly_station",
        (374, 148),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (170, 240, 170),
        1,
        cv2.LINE_AA,
    )

    cv2.rectangle(frame, (390, 238), (580, 300), (52, 74, 112), cv2.FILLED)
    cv2.rectangle(frame, (390, 238), (580, 250), (92, 120, 158), cv2.FILLED)
    cv2.putText(
        frame,
        "STATION A",
        (438, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 215, 220),
        1,
        cv2.LINE_AA,
    )

    center_x = person_center_x(video_time_s)
    if center_x is not None:
        _draw_person(frame, center_x, video_time_s)

    cv2.rectangle(frame, (0, 0), (DEMO_WIDTH, 28), (18, 18, 20), cv2.FILLED)
    cv2.putText(
        frame,
        "SYNTHETIC DEMO - NOT REAL FOOTAGE",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"t={video_time_s:05.2f}s",
        (540, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return frame


def _draw_person(frame: np.ndarray, center_x: float, video_time_s: float) -> None:
    x = int(round(center_x))
    cv2.line(frame, (x - 12, 270), (x - 18, 310), (42, 44, 52), 8)
    cv2.line(frame, (x + 12, 270), (x + 18, 310), (42, 44, 52), 8)
    cv2.rectangle(frame, (x - 25, 190), (x + 25, 280), (28, 92, 178), cv2.FILLED)
    cv2.rectangle(frame, (x - 25, 190), (x + 25, 210), (22, 24, 30), cv2.FILLED)
    cv2.line(frame, (x - 25, 205), (x - 38, 250), (28, 92, 178), 8)
    cv2.line(frame, (x + 25, 205), (x + 38, 250), (28, 92, 178), 8)
    cv2.circle(frame, (x, 175), 14, (150, 180, 210), cv2.FILLED)
    cv2.ellipse(frame, (x, 168), (18, 8), 0, 180, 360, (20, 180, 240), cv2.FILLED)

    if 8.0 <= video_time_s < 12.0:
        phone = phone_bbox(center_x)
        cv2.rectangle(
            frame,
            (int(phone[0]), int(phone[1])),
            (int(phone[2]), int(phone[3])),
            (18, 18, 24),
            cv2.FILLED,
        )
        cv2.rectangle(
            frame,
            (int(phone[0]) + 2, int(phone[1]) + 2),
            (int(phone[2]) - 2, int(phone[3]) - 2),
            (70, 120, 160),
            1,
        )
