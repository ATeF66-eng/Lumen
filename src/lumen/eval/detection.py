"""COCO-style detection evaluation without a heavyweight dependency.

The evaluator reports 101-point interpolated AP per class at IoU 0.50:0.05:0.95, AP50, AP75,
precision/recall/F1 at a chosen score threshold, and a small false-positive error breakdown.
Predictions on frames that are absent from the COCO ground truth are counted and ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

from lumen.eval.annotations import CocoGroundTruth
from lumen.eval.errors import EvalError
from lumen.schemas import DetectionRecord

DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.50 + 0.05 * index, 2) for index in range(10)
)
ERROR_KEYS = ("background", "classification", "duplicate", "localization")


@dataclass(frozen=True)
class ClassDetectionMetrics:
    """Detection metrics for one class name."""

    category: str
    ground_truth: int
    predictions: int
    ap: float | None
    ap50: float | None
    ap75: float | None
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None
    error_counts: dict[str, int]
    ap_at_match_iou: float | None = None


@dataclass(frozen=True)
class DetectionEvaluation:
    """Detection evaluation for one run."""

    iou_thresholds: tuple[float, ...]
    score_threshold: float
    match_iou: float
    classes: tuple[ClassDetectionMetrics, ...]
    map_50_95: float | None
    map_50: float | None
    map_75: float | None
    true_positives: int
    false_positives: int
    false_negatives: int
    micro_precision: float | None
    micro_recall: float | None
    micro_f1: float | None
    error_counts: dict[str, int]
    unknown_class_predictions: int
    out_of_scope_predictions: int
    ignored_crowd: int
    map_at_match_iou: float | None = None
    average_recall_at_match_iou: float | None = None


@dataclass(frozen=True)
class _Prediction:
    frame_index: int
    category: str
    bbox: tuple[float, float, float, float]
    confidence: float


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


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0.0:
        return None
    return 2.0 * precision * recall / (precision + recall)


def _average_precision(
    predictions: list[_Prediction],
    gt_by_frame: dict[int, list[tuple[float, float, float, float]]],
    threshold: float,
) -> float | None:
    total_gt = sum(len(boxes) for boxes in gt_by_frame.values())
    if total_gt == 0:
        return None

    matched: dict[int, set[int]] = {}
    flags: list[int] = []
    for prediction in sorted(
        predictions, key=lambda item: (-item.confidence, item.frame_index, item.bbox)
    ):
        candidates = gt_by_frame.get(prediction.frame_index, [])
        used = matched.setdefault(prediction.frame_index, set())
        best_index: int | None = None
        best_iou = 0.0
        for index, box in enumerate(candidates):
            if index in used:
                continue
            overlap = _iou(prediction.bbox, box)
            if overlap > best_iou:
                best_iou = overlap
                best_index = index
        if best_index is not None and best_iou >= threshold:
            used.add(best_index)
            flags.append(1)
        else:
            flags.append(0)

    true_positives = 0
    false_positives = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for flag in flags:
        true_positives += flag
        false_positives += 1 - flag
        recalls.append(true_positives / total_gt)
        precisions.append(true_positives / (true_positives + false_positives))

    interpolated = 0.0
    for step in range(101):
        recall_level = step / 100.0
        best = max(
            (
                precision
                for recall, precision in zip(recalls, precisions, strict=False)
                if recall >= recall_level
            ),
            default=0.0,
        )
        interpolated += best
    return interpolated / 101.0


def _classify_false_positive(
    prediction: _Prediction,
    *,
    gt_by_frame: dict[int, dict[str, list[tuple[float, float, float, float]]]],
    match_iou: float,
) -> str:
    frame_gt = gt_by_frame.get(prediction.frame_index, {})
    same_class = frame_gt.get(prediction.category, [])
    best_same = max((_iou(prediction.bbox, box) for box in same_class), default=0.0)
    if best_same >= match_iou:
        return "duplicate"
    if best_same > 0.0:
        return "localization"
    for category, boxes in frame_gt.items():
        if category == prediction.category:
            continue
        if any(_iou(prediction.bbox, box) >= match_iou for box in boxes):
            return "classification"
    return "background"


def _threshold_metrics(
    predictions: list[_Prediction],
    gt_by_frame: dict[int, dict[str, list[tuple[float, float, float, float]]]],
    *,
    match_iou: float,
) -> tuple[dict[str, tuple[int, int, int]], dict[str, dict[str, int]]]:
    """Return per-class (TP, FP, FN) and per-class FP error counts."""
    by_category: dict[str, list[_Prediction]] = {}
    for prediction in predictions:
        by_category.setdefault(prediction.category, []).append(prediction)

    categories = {category for frame in gt_by_frame.values() for category in frame}
    categories.update(by_category)
    counts: dict[str, tuple[int, int, int]] = {}
    errors: dict[str, dict[str, int]] = {}

    for category in sorted(categories):
        frame_gt = {
            frame: boxes.get(category, [])
            for frame, boxes in gt_by_frame.items()
            if boxes.get(category)
        }
        total_gt = sum(len(boxes) for boxes in frame_gt.values())
        matched: dict[int, set[int]] = {}
        true_positives = 0
        false_positives = 0
        category_errors = dict.fromkeys(ERROR_KEYS, 0)

        frame_predictions: dict[int, list[_Prediction]] = {}
        for prediction in by_category.get(category, []):
            frame_predictions.setdefault(prediction.frame_index, []).append(prediction)
        frames = sorted(set(frame_gt) | set(frame_predictions))
        for frame in frames:
            candidates = frame_gt.get(frame, [])
            used = matched.setdefault(frame, set())
            for prediction in sorted(
                frame_predictions.get(frame, []),
                key=lambda item: (-item.confidence, item.bbox),
            ):
                best_index: int | None = None
                best_iou = 0.0
                for index, box in enumerate(candidates):
                    if index in used:
                        continue
                    overlap = _iou(prediction.bbox, box)
                    if overlap > best_iou:
                        best_iou = overlap
                        best_index = index
                if best_index is not None and best_iou >= match_iou:
                    used.add(best_index)
                    true_positives += 1
                else:
                    false_positives += 1
                    reason = _classify_false_positive(
                        prediction, gt_by_frame=gt_by_frame, match_iou=match_iou
                    )
                    category_errors[reason] += 1

        false_negatives = total_gt - true_positives
        counts[category] = (true_positives, false_positives, false_negatives)
        errors[category] = category_errors

    return counts, errors


def evaluate_detections(
    records: list[DetectionRecord],
    ground_truth: CocoGroundTruth,
    *,
    score_threshold: float = 0.25,
    match_iou: float = 0.5,
    iou_thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS,
) -> DetectionEvaluation:
    """Evaluate detection records against COCO ground truth."""
    if not 0.0 <= score_threshold <= 1.0:
        raise EvalError("score_threshold must be between 0 and 1")
    if not 0.0 < match_iou <= 1.0:
        raise EvalError("match_iou must be greater than 0 and at most 1")
    if not iou_thresholds or any(not 0.0 < value <= 1.0 for value in iou_thresholds):
        raise EvalError("iou_thresholds must contain values greater than 0 and at most 1")
    thresholds = tuple(sorted(set(iou_thresholds)))
    if 0.5 not in thresholds or 0.75 not in thresholds:
        raise EvalError("iou_thresholds must include 0.5 and 0.75 for AP50/AP75")

    known_categories = set(ground_truth.categories.values())
    in_scope_frames = ground_truth.frame_indices

    gt_by_frame: dict[int, dict[str, list[tuple[float, float, float, float]]]] = {}
    for box in ground_truth.boxes:
        gt_by_frame.setdefault(box.frame_index, {}).setdefault(box.category, []).append(box.bbox)

    predictions: list[_Prediction] = []
    unknown_class_predictions = 0
    out_of_scope_predictions = 0
    for record in records:
        if record.frame_index not in in_scope_frames:
            out_of_scope_predictions += 1
            continue
        if record.class_name not in known_categories:
            unknown_class_predictions += 1
            continue
        predictions.append(
            _Prediction(
                frame_index=record.frame_index,
                category=record.class_name,
                bbox=record.bbox,
                confidence=record.confidence,
            )
        )

    by_category: dict[str, list[_Prediction]] = {}
    for prediction in predictions:
        by_category.setdefault(prediction.category, []).append(prediction)

    categories = sorted(known_categories | set(by_category))
    class_metrics: list[ClassDetectionMetrics] = []
    threshold_counts, threshold_errors = _threshold_metrics(
        [prediction for prediction in predictions if prediction.confidence >= score_threshold],
        gt_by_frame,
        match_iou=match_iou,
    )

    for category in categories:
        category_predictions = by_category.get(category, [])
        category_gt = {
            frame: boxes[category]
            for frame, boxes in gt_by_frame.items()
            if category in boxes
        }
        gt_count = sum(len(boxes) for boxes in category_gt.values())
        aps = {
            threshold: _average_precision(category_predictions, category_gt, threshold)
            for threshold in thresholds
        }
        ap_values = [value for value in aps.values() if value is not None]
        ap_at_match_iou = (
            aps[match_iou] if match_iou in aps
            else _average_precision(category_predictions, category_gt, match_iou)
        )
        true_positives, false_positives, false_negatives = threshold_counts.get(
            category, (0, 0, gt_count)
        )
        precision = _ratio(true_positives, true_positives + false_positives)
        recall = _ratio(true_positives, gt_count)
        class_metrics.append(
            ClassDetectionMetrics(
                category=category,
                ground_truth=gt_count,
                predictions=len(category_predictions),
                ap=sum(ap_values) / len(ap_values) if ap_values else None,
                ap50=aps.get(0.5),
                ap75=aps.get(0.75),
                ap_at_match_iou=ap_at_match_iou,
                true_positives=true_positives,
                false_positives=false_positives,
                false_negatives=false_negatives,
                precision=precision,
                recall=recall,
                f1=_f1(precision, recall),
                error_counts=threshold_errors.get(category, dict.fromkeys(ERROR_KEYS, 0)),
            )
        )

    true_positives = sum(item.true_positives for item in class_metrics)
    false_positives = sum(item.false_positives for item in class_metrics)
    false_negatives = sum(item.false_negatives for item in class_metrics)
    micro_precision = _ratio(true_positives, true_positives + false_positives)
    micro_recall = _ratio(true_positives, true_positives + false_negatives)
    error_counts = dict.fromkeys(ERROR_KEYS, 0)
    for item in class_metrics:
        for key, value in item.error_counts.items():
            error_counts[key] += value

    ap_classes = [item for item in class_metrics if item.ap is not None]
    map_50_95 = (
        sum(item.ap for item in ap_classes if item.ap is not None) / len(ap_classes)
        if ap_classes
        else None
    )
    ap50_classes = [item for item in class_metrics if item.ap50 is not None]
    ap75_classes = [item for item in class_metrics if item.ap75 is not None]
    map_50 = (
        sum(item.ap50 for item in ap50_classes if item.ap50 is not None) / len(ap50_classes)
        if ap50_classes
        else None
    )
    map_75 = (
        sum(item.ap75 for item in ap75_classes if item.ap75 is not None) / len(ap75_classes)
        if ap75_classes
        else None
    )

    matched_aps = [item.ap_at_match_iou for item in class_metrics if item.ap_at_match_iou is not None]
    matched_recalls = [item.recall for item in class_metrics if item.recall is not None]
    return DetectionEvaluation(
        iou_thresholds=thresholds,
        score_threshold=score_threshold,
        match_iou=match_iou,
        classes=tuple(class_metrics),
        map_50_95=map_50_95,
        map_50=map_50,
        map_75=map_75,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        micro_precision=micro_precision,
        micro_recall=micro_recall,
        micro_f1=_f1(micro_precision, micro_recall),
        error_counts=error_counts,
        unknown_class_predictions=unknown_class_predictions,
        out_of_scope_predictions=out_of_scope_predictions,
        ignored_crowd=ground_truth.crowd_count,
        map_at_match_iou=sum(matched_aps) / len(matched_aps) if matched_aps else None,
        average_recall_at_match_iou=(
            sum(matched_recalls) / len(matched_recalls) if matched_recalls else None
        ),
    )
