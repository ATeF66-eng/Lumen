"""Event evaluation against labeled video-time intervals.

Matching is one-to-one per event type and uses temporal IoU. A labeled zone or workstation must
match the candidate's scope when the label declares one. Temporary track ids are never required
for a match because tracker ids can change without changing the event.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from lumen.eval.annotations import EventAnnotationFile, EventInterval
from lumen.eval.errors import EvalError
from lumen.schemas import Event, EventType


@dataclass(frozen=True)
class EventTypeMetrics:
    """Event metrics for one type, or for all types when ``event_type`` is null."""

    event_type: EventType | None
    ground_truth: int
    predictions: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None
    false_alerts_per_camera_hour: float | None
    mean_delay_s: float | None
    max_delay_s: float | None
    unmatched_predictions: tuple[int, ...]
    unmatched_ground_truth: tuple[int, ...]
    mean_absolute_duration_error_s: float | None = None
    matched_clip_reference_rate: float | None = None


@dataclass(frozen=True)
class EventEvaluation:
    """Event evaluation for one camera run."""

    min_temporal_iou: float
    duration_s: float
    types: tuple[EventTypeMetrics, ...]
    overall: EventTypeMetrics
    ground_truth: tuple[EventInterval, ...]
    predictions: tuple[Event, ...]


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def temporal_iou(
    first_start: float,
    first_end: float,
    second_start: float,
    second_end: float,
) -> float:
    """Return the temporal intersection over union for two intervals."""
    intersection = max(0.0, min(first_end, second_end) - max(first_start, second_start))
    union = max(first_end, second_end) - min(first_start, second_start)
    if union <= 0.0:
        return 1.0 if first_start == second_start else 0.0
    return intersection / union


def _scope_matches(annotation: EventInterval, event: Event) -> bool:
    if annotation.zone_id is not None and event.zone_id != annotation.zone_id:
        return False
    return not (
        annotation.workstation_id is not None
        and event.workstation_id != annotation.workstation_id
    )


def _false_alerts_per_hour(false_positives: int, duration_s: float) -> float | None:
    if duration_s <= 0.0:
        return None
    return false_positives / (duration_s / 3600.0)


def _metrics(
    *,
    event_type: EventType | None,
    gt_indices: list[int],
    prediction_indices: list[int],
    annotations: EventAnnotationFile,
    predictions: list[Event],
    matches: list[tuple[int, int, float]],
    duration_s: float,
) -> EventTypeMetrics:
    matched_gt = {match[0] for match in matches}
    matched_predictions = {match[1] for match in matches}
    delays: list[float] = []
    duration_errors: list[float] = []
    matches_with_clip = 0
    for ground_truth_index, prediction_index, _ in matches:
        label = annotations.events[ground_truth_index]
        prediction = predictions[prediction_index]
        delay = prediction.start_video_time_s - label.start_video_time_s
        delays.append(delay)
        duration_errors.append(abs(prediction.end_video_time_s - label.end_video_time_s - delay))
        matches_with_clip += bool(prediction.evidence.clip_path)
    true_positives = len(matches)
    false_positives = len(prediction_indices) - true_positives
    false_negatives = len(gt_indices) - true_positives
    precision = _ratio(true_positives, len(prediction_indices))
    recall = _ratio(true_positives, len(gt_indices))
    return EventTypeMetrics(
        event_type=event_type,
        ground_truth=len(gt_indices),
        predictions=len(prediction_indices),
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=_ratio(2 * true_positives, len(prediction_indices) + len(gt_indices)),
        false_alerts_per_camera_hour=_false_alerts_per_hour(false_positives, duration_s),
        mean_delay_s=mean(delays) if delays else None,
        max_delay_s=max(delays) if delays else None,
        mean_absolute_duration_error_s=mean(duration_errors) if duration_errors else None,
        matched_clip_reference_rate=_ratio(matches_with_clip, true_positives),
        unmatched_predictions=tuple(
            sorted(index for index in prediction_indices if index not in matched_predictions)
        ),
        unmatched_ground_truth=tuple(
            sorted(index for index in gt_indices if index not in matched_gt)
        ),
    )


def evaluate_events(
    predictions: list[Event],
    annotations: EventAnnotationFile,
    *,
    camera_id: str,
    duration_s: float,
    min_temporal_iou: float = 0.3,
) -> EventEvaluation:
    """Evaluate candidate events against labeled intervals."""
    if not 0.0 <= min_temporal_iou <= 1.0:
        raise EvalError("min_temporal_iou must be between 0 and 1")
    if duration_s < 0.0:
        raise EvalError("duration_s must be non-negative")
    if annotations.camera_id != camera_id:
        raise EvalError(
            f"event annotations are for camera {annotations.camera_id!r}, "
            f"but the run camera is {camera_id!r}"
        )
    for event in predictions:
        if event.camera_id != camera_id:
            raise EvalError(
                f"event {event.event_id!r} belongs to camera {event.camera_id!r}, "
                f"not {camera_id!r}"
            )

    type_metrics: list[EventTypeMetrics] = []
    all_matches: list[tuple[int, int, float]] = []
    all_gt_indices: list[int] = []
    all_prediction_indices: list[int] = []
    for event_type in EventType:
        gt_indices = [
            index
            for index, annotation in enumerate(annotations.events)
            if annotation.event_type is event_type
        ]
        prediction_indices = [
            index
            for index, event in enumerate(predictions)
            if event.event_type is event_type
        ]
        all_gt_indices.extend(gt_indices)
        all_prediction_indices.extend(prediction_indices)

        candidates: list[tuple[float, int, int]] = []
        for ground_truth_index in gt_indices:
            annotation = annotations.events[ground_truth_index]
            for prediction_index in prediction_indices:
                event = predictions[prediction_index]
                if not _scope_matches(annotation, event):
                    continue
                overlap = temporal_iou(
                    annotation.start_video_time_s,
                    annotation.end_video_time_s,
                    event.start_video_time_s,
                    event.end_video_time_s,
                )
                if overlap >= min_temporal_iou:
                    candidates.append((overlap, ground_truth_index, prediction_index))
        candidates.sort(
            key=lambda item: (
                -item[0],
                annotations.events[item[1]].start_video_time_s,
                predictions[item[2]].start_video_time_s,
                predictions[item[2]].event_id,
            )
        )
        used_gt: set[int] = set()
        used_predictions: set[int] = set()
        matches: list[tuple[int, int, float]] = []
        for overlap, ground_truth_index, prediction_index in candidates:
            if ground_truth_index in used_gt or prediction_index in used_predictions:
                continue
            used_gt.add(ground_truth_index)
            used_predictions.add(prediction_index)
            matches.append((ground_truth_index, prediction_index, overlap))
        all_matches.extend(matches)
        type_metrics.append(
            _metrics(
                event_type=event_type,
                gt_indices=gt_indices,
                prediction_indices=prediction_indices,
                annotations=annotations,
                predictions=predictions,
                matches=matches,
                duration_s=duration_s,
            )
        )

    overall = _metrics(
        event_type=None,
        gt_indices=all_gt_indices,
        prediction_indices=all_prediction_indices,
        annotations=annotations,
        predictions=predictions,
        matches=all_matches,
        duration_s=duration_s,
    )
    return EventEvaluation(
        min_temporal_iou=min_temporal_iou,
        duration_s=duration_s,
        types=tuple(type_metrics),
        overall=overall,
        ground_truth=tuple(annotations.events),
        predictions=tuple(predictions),
    )
