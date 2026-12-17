"""Replay one fixed assembly workstation and score pauses in visible work."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from pydantic import Field, model_validator

from lumen.eval.component_tracking import sampled_component_clip
from lumen.eval.events import temporal_iou
from lumen.features.work_pauses import (
    PauseInterval,
    WorkState,
    changed_pixel_fraction,
    find_work_pauses,
)
from lumen.schemas import LumenModel

Point = tuple[float, float]
Box = tuple[int, int, int, int]
Wrists = tuple[Point | None, Point | None]


class TimeSpan(LumenModel):
    start_s: float = Field(ge=0, allow_inf_nan=False)
    end_s: float = Field(gt=0, allow_inf_nan=False)
    note: str = ""

    @model_validator(mode="after")
    def check_interval(self) -> Self:
        if self.start_s >= self.end_s:
            raise ValueError("span start must precede its end")
        return self

    def contains(self, time_s: float) -> bool:
        return self.start_s <= time_s < self.end_s


class BenchPauseConfig(LumenModel):
    workstation_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    operator_region_xyxy: Box
    work_surface_xy: list[tuple[int, int]] = Field(min_length=3)
    minimum_pause_s: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    maximum_unknown_s: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    wrist_confidence: float = Field(default=0.4, gt=0, le=1)
    wrist_motion_px: float = Field(default=16.0, gt=0, allow_inf_nan=False)
    surface_motion_fraction: float = Field(default=0.008, gt=0, le=1)
    allowed_waits: list[TimeSpan] = Field(default_factory=list)


class BenchPauseLabels(LumenModel):
    workstation_id: str = Field(min_length=1)
    source_video: str = Field(min_length=1)
    pauses: list[TimeSpan]
    unscored: list[TimeSpan] = Field(default_factory=list)
    normal_waits: list[TimeSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_disjoint(self) -> Self:
        spans = sorted([*self.pauses, *self.unscored, *self.normal_waits], key=lambda s: s.start_s)
        if any(first.end_s > second.start_s for first, second in pairwise(spans)):
            raise ValueError("reference intervals must not overlap")
        return self


@dataclass(frozen=True)
class BenchSample:
    time_s: float
    state: WorkState
    wrists: Wrists
    wrist_motion_px: float | None
    surface_motion_fraction: float | None
    person_detections: list[tuple[float, float, float, float, float]]


def _selected_wrists(result, region: Box, confidence: float) -> Wrists:
    if result.keypoints is None or result.keypoints.conf is None:
        return (None, None)
    left, top, right, bottom = region
    selected = []
    for points, scores in zip(
        result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy(), strict=True
    ):
        if min(scores[5:7]) < 0.35:
            continue
        x, y = points[5:7].mean(axis=0)
        if left <= x <= right and top <= y <= bottom:
            selected.append(
                tuple(
                    (float(point[0]), float(point[1])) if score >= confidence else None
                    for point, score in zip(points[9:11], scores[9:11], strict=True)
                )
            )
    if len(selected) != 1:
        return (None, None)
    return selected[0]


def _wrist_motion(older: Wrists, current: Wrists, polygon: np.ndarray) -> float | None:
    if any(point is None for point in (*older, *current)):
        return None
    return max(
        (
            math.dist(first, last)
            for first, last in zip(older, current, strict=True)
            if max(
                cv2.pointPolygonTest(polygon, first, True),
                cv2.pointPolygonTest(polygon, last, True),
            )
            >= -20.0
        ),
        default=0.0,
    )


def _surface_image(
    frame: np.ndarray, bounds: tuple[int, int, int, int], image_size: tuple[int, int]
) -> np.ndarray:
    x, y, w, h = bounds
    gray = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.resize(gray, image_size, interpolation=cv2.INTER_AREA), (3, 3), 0)


def _measure_bench(
    clip: Path,
    times: list[float],
    config: BenchPauseConfig,
    pose_weights: Path,
    device: str,
) -> list[BenchSample]:
    from ultralytics import YOLO

    polygon = np.array(config.work_surface_xy, dtype=np.int32)
    bounds = cv2.boundingRect(polygon)
    x, y, w, h = bounds
    image_size = (max(1, w // 2), max(1, h // 2))
    mask = np.zeros(image_size[::-1], dtype=np.uint8)
    points = np.rint((polygon - (x, y)) / (w, h) * image_size).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    inside_surface = mask.astype(bool)

    model = YOLO(str(pose_weights))
    if model.task != "pose":
        raise ValueError("use a pose checkpoint with COCO wrist and shoulder keypoints")
    stream = model.predict(source=str(clip), device=device or None, stream=True, verbose=False)
    history: deque[tuple[float, Wrists, np.ndarray]] = deque()
    samples = []
    try:
        for time_s, result in zip(times, stream, strict=True):
            wrists = _selected_wrists(result, config.operator_region_xyxy, config.wrist_confidence)
            surface = _surface_image(result.orig_img, bounds, image_size)
            while len(history) > 1 and time_s - history[1][0] >= 0.45:
                history.popleft()

            hand_motion = surface_motion = None
            if history and 0.32 <= time_s - history[0][0] <= 0.8:
                _, older_wrists, older_surface = history[0]
                hand_motion = _wrist_motion(older_wrists, wrists, polygon)
                surface_motion = changed_pixel_fraction(surface, older_surface, inside_surface)

            state: WorkState = "unknown"
            if any(wait.contains(time_s) for wait in config.allowed_waits):
                state = "allowed_wait"
            elif (
                surface_motion is not None
                and any(wrist is not None for wrist in wrists)
                and (
                    surface_motion >= config.surface_motion_fraction
                    or (hand_motion is not None and hand_motion >= config.wrist_motion_px)
                )
            ):
                state = "active"
            elif hand_motion is not None:
                state = "quiet"
            people = []
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                people = [(*box, score) for box, score in zip(boxes, scores, strict=True)]
            samples.append(BenchSample(time_s, state, wrists, hand_motion, surface_motion, people))
            history.append((time_s, wrists, surface))
    finally:
        stream.close()
    return samples


def replay_bench_pauses(
    video: Path,
    config: BenchPauseConfig,
    pose_weights: Path,
    *,
    start_s: float,
    end_s: float,
    fps: float,
    device: str,
    labels: BenchPauseLabels | None = None,
) -> dict:
    if not math.isfinite(fps) or fps < 4:
        raise ValueError("sample at least four frames per second to observe hand motion")
    if labels is not None:
        if labels.source_video != video.name or labels.workstation_id != config.workstation_id:
            raise ValueError("reference labels must describe the source video and workstation")
        for span in [*labels.pauses, *labels.unscored, *labels.normal_waits]:
            if not start_s <= span.start_s < span.end_s <= end_s:
                raise ValueError(
                    "all reference intervals must be inside the requested replay window"
                )

    with sampled_component_clip(video, start_s, end_s, fps) as (clip, times, width, height):
        left, top, right, bottom = config.operator_region_xyxy
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("operator region must be a nonempty rectangle inside the source frame")
        polygon = np.array(config.work_surface_xy, dtype=np.int32)
        if cv2.contourArea(polygon) < 100 or any(
            not (0 <= x < width and 0 <= y < height) for x, y in config.work_surface_xy
        ):
            raise ValueError("work surface must be a polygon inside the source frame")
        if len(times) < 2:
            raise ValueError("pause replay requires at least two sampled frames")
        samples = _measure_bench(clip, times, config, pose_weights, device)

    pauses = find_work_pauses(
        [(sample.time_s, sample.state) for sample in samples],
        minimum_pause_s=config.minimum_pause_s,
        maximum_unknown_s=config.maximum_unknown_s,
        sample_period_s=(times[-1] - times[0]) / (len(times) - 1),
    )
    report = {
        "source_video": video.name,
        "start_s": start_s,
        "end_s": end_s,
        "analysis_fps": fps,
        "config": config.model_dump(),
        "sample_counts": {
            state: sum(sample.state == state for sample in samples)
            for state in ("active", "quiet", "unknown", "allowed_wait")
        },
        "pauses": [asdict(pause) for pause in pauses],
        "samples": [asdict(sample) for sample in samples],
    }
    if labels is not None:
        report["reference"] = labels.model_dump()
        report["metrics"] = score_bench_pauses(pauses, labels)
    return report


def score_bench_pauses(
    pauses: list[PauseInterval], labels: BenchPauseLabels, *, minimum_iou: float = 0.30
) -> dict:
    unscored = [
        index
        for index, pause in enumerate(pauses)
        if any(
            span.start_s <= pause.start_s and pause.end_s <= span.end_s for span in labels.unscored
        )
    ]
    scores = []
    for index, pause in enumerate(pauses):
        if index in unscored:
            continue
        for label_index, reference in enumerate(labels.pauses):
            iou = temporal_iou(pause.start_s, pause.end_s, reference.start_s, reference.end_s)
            if iou >= minimum_iou:
                scores.append((-iou, label_index, index))
    matches = []
    used_labels, used_predictions = set(), set(unscored)
    for negative_iou, label_index, index in sorted(scores):
        if label_index in used_labels or index in used_predictions:
            continue
        used_labels.add(label_index)
        used_predictions.add(index)
        matches.append(
            {"reference_index": label_index, "prediction_index": index, "iou": -negative_iou}
        )
    return {
        "minimum_temporal_iou": minimum_iou,
        "true_positives": len(matches),
        "false_positives": len(pauses) - len(used_predictions),
        "false_negatives": len(labels.pauses) - len(used_labels),
        "unscored_predictions": len(unscored),
        "matches": matches,
    }
