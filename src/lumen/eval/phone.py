"""Phone detection metrics by object width.

A phone is small in most industrial camera views, so aggregate phone recall can hide the fact that
only the largest phones are detected. This evaluator reports precision and recall for the width
buckets used by the annotation guidelines. It reuses the COCO loader and does not require a
heavyweight dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

from lumen.eval.annotations import CocoGroundTruth
from lumen.eval.errors import EvalError
from lumen.perception.geometry import bbox_iou
from lumen.schemas import DetectionRecord

PHONE_BUCKETS: tuple[str, ...] = ("<24", "24-48", ">48")
PHONE_CLASS_NAMES: frozenset[str] = frozenset({"cell phone", "phone"})


@dataclass(frozen=True)
class PhoneBucketMetrics:
    """Phone precision/recall for one width bucket."""

    bucket: str
    ground_truth: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None


@dataclass(frozen=True)
class PhoneEvaluation:
    """Phone detection evaluation for one run."""

    score_threshold: float
    match_iou: float
    categories: tuple[str, ...]
    ground_truth: int
    predictions: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    buckets: tuple[PhoneBucketMetrics, ...]
    out_of_scope_predictions: int


@dataclass(frozen=True)
class _PhoneBox:
    bbox: tuple[float, float, float, float]
    bucket: str


@dataclass(frozen=True)
class _PhonePrediction:
    bbox: tuple[float, float, float, float]
    bucket: str
    confidence: float


def phone_bucket(width: float) -> str:
    """Return the width bucket for a phone box.

    The bucket names are stable report labels. ``<24`` is strictly less than 24 native pixels,
    ``24-48`` is inclusive on both ends, and ``>48`` is strictly greater than 48.
    """
    if width < 24.0:
        return "<24"
    if width <= 48.0:
        return "24-48"
    return ">48"


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def evaluate_phones(
    records: list[DetectionRecord],
    ground_truth: CocoGroundTruth,
    *,
    score_threshold: float = 0.25,
    match_iou: float = 0.5,
    phone_classes: frozenset[str] = PHONE_CLASS_NAMES,
) -> PhoneEvaluation:
    """Evaluate phone detections against COCO boxes by width bucket.

    Matching is one-to-one per frame across all phone boxes, so a correct detection is not
    penalized when its predicted width crosses a bucket boundary. A matched detection contributes
    to the precision bucket of its predicted width and to the recall bucket of its ground-truth
    width. Unmatched predictions contribute false positives to their predicted bucket; unmatched
    ground truth contributes false negatives to its own bucket.

    Predictions on frames outside ``ground_truth.frame_indices`` are counted separately and not
    matched, matching the frame-scope behavior of the existing COCO evaluator.
    """
    if not 0.0 <= score_threshold <= 1.0:
        raise EvalError("score_threshold must be between 0 and 1")
    if not 0.0 < match_iou <= 1.0:
        raise EvalError("match_iou must be greater than 0 and at most 1")
    if not phone_classes:
        raise EvalError("phone_classes must be non-empty")

    gt_by_frame: dict[int, list[_PhoneBox]] = {}
    categories: set[str] = set()
    for box in ground_truth.boxes:
        if box.category not in phone_classes:
            continue
        categories.add(box.category)
        width = box.bbox[2] - box.bbox[0]
        gt_by_frame.setdefault(box.frame_index, []).append(
            _PhoneBox(bbox=box.bbox, bucket=phone_bucket(width))
        )

    pred_by_frame: dict[int, list[_PhonePrediction]] = {}
    out_of_scope = 0
    for record in records:
        if record.class_name not in phone_classes:
            continue
        if record.frame_index not in ground_truth.frame_indices:
            out_of_scope += 1
            continue
        if record.confidence < score_threshold:
            continue
        width = record.bbox[2] - record.bbox[0]
        categories.add(record.class_name)
        pred_by_frame.setdefault(record.frame_index, []).append(
            _PhonePrediction(
                bbox=record.bbox,
                bucket=phone_bucket(width),
                confidence=record.confidence,
            )
        )

    gt_totals = dict.fromkeys(PHONE_BUCKETS, 0)
    tp_by_gt_bucket = dict.fromkeys(PHONE_BUCKETS, 0)
    tp_by_pred_bucket = dict.fromkeys(PHONE_BUCKETS, 0)
    fp_by_pred_bucket = dict.fromkeys(PHONE_BUCKETS, 0)
    fn_by_gt_bucket = dict.fromkeys(PHONE_BUCKETS, 0)

    for frame in sorted(ground_truth.frame_indices):
        boxes = gt_by_frame.get(frame, [])
        predictions = sorted(
            pred_by_frame.get(frame, []),
            key=lambda item: (-item.confidence, item.bbox),
        )
        used: set[int] = set()
        for prediction in predictions:
            best_index: int | None = None
            best_iou = 0.0
            for index, box in enumerate(boxes):
                if index in used:
                    continue
                overlap = bbox_iou(prediction.bbox, box.bbox)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index
            if best_index is not None and best_iou >= match_iou:
                used.add(best_index)
                gt_bucket = boxes[best_index].bucket
                tp_by_gt_bucket[gt_bucket] += 1
                tp_by_pred_bucket[prediction.bucket] += 1
            else:
                fp_by_pred_bucket[prediction.bucket] += 1
        for index, box in enumerate(boxes):
            gt_totals[box.bucket] += 1
            if index not in used:
                fn_by_gt_bucket[box.bucket] += 1

    buckets: list[PhoneBucketMetrics] = []
    for bucket in PHONE_BUCKETS:
        buckets.append(
            PhoneBucketMetrics(
                bucket=bucket,
                ground_truth=gt_totals[bucket],
                true_positives=tp_by_gt_bucket[bucket],
                false_positives=fp_by_pred_bucket[bucket],
                false_negatives=fn_by_gt_bucket[bucket],
                precision=_ratio(
                    tp_by_pred_bucket[bucket],
                    tp_by_pred_bucket[bucket] + fp_by_pred_bucket[bucket],
                ),
                recall=_ratio(tp_by_gt_bucket[bucket], gt_totals[bucket]),
            )
        )

    total_gt = sum(gt_totals.values())
    total_tp = sum(tp_by_gt_bucket.values())
    total_fp = sum(fp_by_pred_bucket.values())
    total_fn = sum(fn_by_gt_bucket.values())
    return PhoneEvaluation(
        score_threshold=score_threshold,
        match_iou=match_iou,
        categories=tuple(sorted(categories)),
        ground_truth=total_gt,
        predictions=sum(len(items) for items in pred_by_frame.values()),
        true_positives=total_tp,
        false_positives=total_fp,
        false_negatives=total_fn,
        precision=_ratio(total_tp, total_tp + total_fp),
        recall=_ratio(total_tp, total_gt),
        buckets=tuple(buckets),
        out_of_scope_predictions=out_of_scope,
    )
