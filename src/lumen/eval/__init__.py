"""Offline evaluation for detection, tracking, events, runtime, and reviews."""

from __future__ import annotations

from lumen.eval.annotations import (
    CocoBox,
    CocoGroundTruth,
    EventAnnotationFile,
    EventInterval,
    MotBox,
    load_coco_ground_truth,
    load_event_annotations,
    load_mot_ground_truth,
    read_detections,
    read_events,
    read_manifest,
)
from lumen.eval.detection import (
    ClassDetectionMetrics,
    DetectionEvaluation,
    evaluate_detections,
)
from lumen.eval.errors import EvalError
from lumen.eval.events import (
    EventEvaluation,
    EventTypeMetrics,
    evaluate_events,
    temporal_iou,
)
from lumen.eval.phone import (
    PHONE_BUCKETS,
    PHONE_CLASS_NAMES,
    PhoneBucketMetrics,
    PhoneEvaluation,
    evaluate_phones,
    phone_bucket,
)
from lumen.eval.report import EvaluationResult, render_report, render_review_table
from lumen.eval.review_training import ReviewTrainingResult, export_review_training
from lumen.eval.reviews import (
    ReviewEvaluation,
    RuleReviewMetrics,
    evaluate_reviews,
)
from lumen.eval.runner import evaluate_run, write_report
from lumen.eval.runtime import LatencyStats, RuntimeEvaluation, evaluate_runtime
from lumen.eval.tracking import TrackingEvaluation, evaluate_tracking

__all__ = [
    "ClassDetectionMetrics",
    "CocoBox",
    "CocoGroundTruth",
    "DetectionEvaluation",
    "EvalError",
    "EvaluationResult",
    "EventAnnotationFile",
    "EventEvaluation",
    "EventInterval",
    "EventTypeMetrics",
    "LatencyStats",
    "MotBox",
    "PHONE_BUCKETS",
    "PHONE_CLASS_NAMES",
    "PhoneBucketMetrics",
    "PhoneEvaluation",
    "ReviewEvaluation",
    "ReviewTrainingResult",
    "RuleReviewMetrics",
    "RuntimeEvaluation",
    "TrackingEvaluation",
    "evaluate_detections",
    "evaluate_events",
    "evaluate_phones",
    "evaluate_reviews",
    "evaluate_run",
    "evaluate_runtime",
    "evaluate_tracking",
    "export_review_training",
    "load_coco_ground_truth",
    "load_event_annotations",
    "load_mot_ground_truth",
    "phone_bucket",
    "read_detections",
    "read_events",
    "read_manifest",
    "render_report",
    "render_review_table",
    "temporal_iou",
    "write_report",
]
