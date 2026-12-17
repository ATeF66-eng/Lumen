"""Compact single-class multi-object tracking evaluation.

The evaluator computes CLEAR MOT (MOTA, ID switches), IDF1 from a global track-overlap
assignment, and HOTA over 0.05:0.05:0.95 IoU thresholds. It uses ``lap`` (already required by the
tracker) for optimal assignments and does not require TrackEval or motmetrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lap
import numpy as np

from lumen.eval.annotations import MotBox
from lumen.eval.errors import EvalError
from lumen.schemas import DetectionRecord

HOTA_ALPHAS: tuple[float, ...] = tuple(round(0.05 * index, 2) for index in range(1, 20))


@dataclass(frozen=True)
class TrackingEvaluation:
    """Tracking metrics for one run and one person class."""

    iou_threshold: float
    frames: int
    ground_truth_detections: int
    predicted_detections: int
    matches: int
    false_positives: int
    false_negatives: int
    id_switches: int
    mota: float | None
    idf1: float | None
    hota: float | None
    deta: float | None
    assa: float | None


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _match_frame(
    gt_boxes: dict[int, tuple[float, float, float, float]],
    predicted_boxes: dict[int, tuple[float, float, float, float]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    if not gt_boxes or not predicted_boxes:
        return []
    gt_ids = sorted(gt_boxes)
    prediction_ids = sorted(predicted_boxes)
    overlaps = np.zeros((len(gt_ids), len(prediction_ids)), dtype=float)
    for row, gt_id in enumerate(gt_ids):
        for column, prediction_id in enumerate(prediction_ids):
            overlaps[row, column] = _iou(gt_boxes[gt_id], predicted_boxes[prediction_id])

    costs = 1.0 - overlaps
    costs[overlaps < threshold] = 2.0
    _, assignments, _ = lap.lapjv(
        costs,
        extend_cost=True,
        cost_limit=1.0 - threshold,
    )
    matches: list[tuple[int, int, float]] = []
    for row, column in enumerate(assignments):
        if column < 0:
            continue
        overlap = float(overlaps[row, int(column)])
        if overlap >= threshold:
            matches.append((gt_ids[row], prediction_ids[int(column)], overlap))
    return matches


def _global_idtp(
    matches_by_frame: dict[int, list[tuple[int, int, float]]],
) -> int:
    pair_counts: dict[tuple[int, int], int] = {}
    for matches in matches_by_frame.values():
        for gt_id, prediction_id, _ in matches:
            key = (gt_id, prediction_id)
            pair_counts[key] = pair_counts.get(key, 0) + 1
    if not pair_counts:
        return 0

    gt_ids = sorted({key[0] for key in pair_counts})
    prediction_ids = sorted({key[1] for key in pair_counts})
    overlaps = np.zeros((len(gt_ids), len(prediction_ids)), dtype=float)
    for row, gt_id in enumerate(gt_ids):
        for column, prediction_id in enumerate(prediction_ids):
            overlaps[row, column] = pair_counts.get((gt_id, prediction_id), 0)
    _, assignments, _ = lap.lapjv(
        -overlaps,
        extend_cost=True,
        cost_limit=-0.5,
    )
    total = 0
    for row, column in enumerate(assignments):
        if column >= 0:
            total += int(overlaps[row, int(column)])
    return total


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _hota(
    gt_by_frame: dict[int, dict[int, tuple[float, float, float, float]]],
    predictions_by_frame: dict[int, dict[int, tuple[float, float, float, float]]],
    *,
    num_gt: int,
    num_predictions: int,
) -> tuple[float | None, float | None, float | None]:
    if num_gt == 0:
        return None, None, None

    gt_counts: dict[int, int] = {}
    for frame in gt_by_frame.values():
        for track_id in frame:
            gt_counts[track_id] = gt_counts.get(track_id, 0) + 1
    prediction_counts: dict[int, int] = {}
    for frame in predictions_by_frame.values():
        for track_id in frame:
            prediction_counts[track_id] = prediction_counts.get(track_id, 0) + 1

    hotas: list[float] = []
    detections: list[float] = []
    associations: list[float] = []
    for alpha in HOTA_ALPHAS:
        matches_by_frame: dict[int, list[tuple[int, int, float]]] = {}
        for frame in sorted(set(gt_by_frame) | set(predictions_by_frame)):
            matches_by_frame[frame] = _match_frame(
                gt_by_frame.get(frame, {}),
                predictions_by_frame.get(frame, {}),
                alpha,
            )
        true_positives = sum(len(matches) for matches in matches_by_frame.values())
        false_negatives = num_gt - true_positives
        false_positives = num_predictions - true_positives
        denominator = true_positives + false_negatives + false_positives
        if denominator == 0:
            continue
        detection_accuracy = true_positives / denominator

        pair_counts: dict[tuple[int, int], int] = {}
        for matches in matches_by_frame.values():
            for gt_id, prediction_id, _ in matches:
                key = (gt_id, prediction_id)
                pair_counts[key] = pair_counts.get(key, 0) + 1

        association_values: list[float] = []
        for matches in matches_by_frame.values():
            for gt_id, prediction_id, _ in matches:
                pair_hits = pair_counts[(gt_id, prediction_id)]
                union = (
                    gt_counts[gt_id] + prediction_counts[prediction_id] - pair_hits
                )
                association_values.append(pair_hits / union)
        association_accuracy = _mean(association_values) or 0.0
        detections.append(detection_accuracy)
        associations.append(association_accuracy)
        hotas.append(math.sqrt(detection_accuracy * association_accuracy))

    return _mean(hotas), _mean(detections), _mean(associations)


def evaluate_tracking(
    records: list[DetectionRecord],
    ground_truth: tuple[MotBox, ...],
    *,
    iou_threshold: float = 0.5,
    person_class: str = "person",
) -> TrackingEvaluation:
    """Evaluate tracked person boxes against MOT ground truth."""
    if not 0.0 < iou_threshold <= 1.0:
        raise EvalError("iou_threshold must be greater than 0 and at most 1")
    if not person_class:
        raise EvalError("person_class must be non-empty")

    gt_by_frame: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for box in ground_truth:
        frame = gt_by_frame.setdefault(box.frame_index, {})
        if box.track_id in frame:
            raise EvalError(
                f"duplicate MOT ground-truth track {box.track_id} in frame "
                f"{box.frame_index + 1}"
            )
        frame[box.track_id] = box.bbox

    tracked_boxes: dict[int, dict[int, tuple[tuple[float, float, float, float], float]]] = {}
    for record in records:
        if record.class_name != person_class or record.track_id is None:
            continue
        frame = tracked_boxes.setdefault(record.frame_index, {})
        existing = frame.get(record.track_id)
        # A tracker should emit one box per track and frame. If it does not, keep the most
        # confident box so the duplicate does not inflate the prediction count.
        if existing is None or record.confidence > existing[1]:
            frame[record.track_id] = (record.bbox, record.confidence)
    predictions_by_frame = {
        frame: {track_id: bbox for track_id, (bbox, _) in boxes.items()}
        for frame, boxes in tracked_boxes.items()
    }

    num_gt = sum(len(frame) for frame in gt_by_frame.values())
    num_predictions = sum(len(frame) for frame in predictions_by_frame.values())
    frames = sorted(set(gt_by_frame) | set(predictions_by_frame))
    matches_by_frame = {
        frame: _match_frame(
            gt_by_frame.get(frame, {}),
            predictions_by_frame.get(frame, {}),
            iou_threshold,
        )
        for frame in frames
    }
    true_positives = sum(len(matches) for matches in matches_by_frame.values())
    false_negatives = num_gt - true_positives
    false_positives = num_predictions - true_positives

    id_switches = 0
    previous_match: dict[int, tuple[int, int]] = {}
    for frame in frames:
        for gt_id, prediction_id, _ in matches_by_frame[frame]:
            previous = previous_match.get(gt_id)
            if previous is not None and previous[1] != prediction_id:
                id_switches += 1
            previous_match[gt_id] = (frame, prediction_id)

    idtp = _global_idtp(matches_by_frame)
    mota = (
        1.0 - (false_negatives + false_positives + id_switches) / num_gt
        if num_gt > 0
        else None
    )
    idf1 = (
        2.0 * idtp / (num_gt + num_predictions)
        if num_gt > 0 and num_gt + num_predictions > 0
        else None
    )
    hota, deta, assa = _hota(
        gt_by_frame,
        predictions_by_frame,
        num_gt=num_gt,
        num_predictions=num_predictions,
    )

    return TrackingEvaluation(
        iou_threshold=iou_threshold,
        frames=len(frames),
        ground_truth_detections=num_gt,
        predicted_detections=num_predictions,
        matches=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        id_switches=id_switches,
        mota=mota,
        idf1=idf1,
        hota=hota,
        deta=deta,
        assa=assa,
    )


def person_track_counts(records: list[DetectionRecord]) -> tuple[int, int]:
    """Return unique predicted person ids after and before motion-only stitching.

    Stitched detections keep the established id and record the replaced new id in
    ``stitched_from``. The union of both sets therefore recovers the raw tracklet count without
    storing appearance features or a second tracker pass.
    """
    after: set[int] = set()
    before: set[int] = set()
    for record in records:
        if record.class_name != "person":
            continue
        if record.track_id is not None:
            after.add(record.track_id)
            before.add(record.track_id)
        if record.stitched_from is not None:
            before.add(record.stitched_from)
    return len(after), len(before)


def track_fragmentation(
    tracked_persons: int,
    mot_tracks: int | None,
) -> float | None:
    if mot_tracks is None or mot_tracks == 0:
        return None
    return tracked_persons / mot_tracks - 1.0
