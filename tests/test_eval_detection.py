"""Hand-computed COCO detection evaluation fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lumen.eval import (
    ClassDetectionMetrics,
    CocoBox,
    CocoGroundTruth,
    DetectionEvaluation,
    EvalError,
    evaluate_detections,
)
from lumen.eval.annotations import load_coco_ground_truth
from lumen.schemas import DetectionRecord, ModelInfo, TimestampSource

MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")


def _record(
    frame_index: int,
    class_name: str,
    bbox: tuple[float, float, float, float],
    confidence: float,
) -> DetectionRecord:
    return DetectionRecord(
        run_id="run-1",
        camera_id="cam01",
        frame_index=frame_index,
        video_time_s=frame_index / 5.0,
        timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        class_id=None,
        class_name=class_name,
        bbox=bbox,
        confidence=confidence,
        track_id=None,
        model=MODEL,
    )


def _ground_truth(
    boxes: list[CocoBox],
    *,
    categories: dict[int, str] | None = None,
    crowd_count: int = 0,
) -> CocoGroundTruth:
    return CocoGroundTruth(
        categories=categories or {1: "person", 2: "cell phone"},
        image_frames={1: 0, 2: 1},
        boxes=tuple(boxes),
        crowd_count=crowd_count,
    )


def _class(result: DetectionEvaluation, category: str) -> ClassDetectionMetrics:
    return next(item for item in result.classes if item.category == category)


def test_perfect_detection_has_unit_ap_and_micro_scores() -> None:
    gt = _ground_truth(
        [
            CocoBox(1, 0, "person", (0.0, 0.0, 10.0, 10.0)),
            CocoBox(2, 1, "person", (10.0, 10.0, 20.0, 20.0)),
        ]
    )
    result = evaluate_detections(
        [
            _record(0, "person", (0.0, 0.0, 10.0, 10.0), 0.9),
            _record(1, "person", (10.0, 10.0, 20.0, 20.0), 0.8),
        ],
        gt,
    )

    assert result.map_50_95 == pytest.approx(1.0)
    assert result.map_50 == pytest.approx(1.0)
    assert result.map_75 == pytest.approx(1.0)
    assert result.micro_precision == pytest.approx(1.0)
    assert result.micro_recall == pytest.approx(1.0)
    assert result.micro_f1 == pytest.approx(1.0)
    assert result.true_positives == 2
    assert result.false_positives == 0
    assert result.false_negatives == 0
    assert sum(result.error_counts.values()) == 0


def test_high_score_false_positive_reduces_ap_and_precision() -> None:
    gt = _ground_truth(
        [
            CocoBox(1, 0, "person", (0.0, 0.0, 10.0, 10.0)),
            CocoBox(2, 1, "person", (10.0, 10.0, 20.0, 20.0)),
        ]
    )
    result = evaluate_detections(
        [
            _record(0, "person", (50.0, 50.0, 60.0, 60.0), 0.9),
            _record(0, "person", (0.0, 0.0, 10.0, 10.0), 0.8),
            _record(1, "person", (10.0, 10.0, 20.0, 20.0), 0.7),
        ],
        gt,
    )

    person = _class(result, "person")
    assert person.category == "person"
    assert person.ap == pytest.approx(2.0 / 3.0)
    assert person.ap50 == pytest.approx(2.0 / 3.0)
    assert result.map_50_95 == pytest.approx(2.0 / 3.0)
    assert result.micro_precision == pytest.approx(2.0 / 3.0)
    assert result.micro_recall == pytest.approx(1.0)
    assert result.micro_f1 == pytest.approx(0.8)
    assert result.error_counts["background"] == 1


def test_duplicate_detection_is_counted_but_does_not_reduce_ap() -> None:
    gt = _ground_truth([CocoBox(1, 0, "person", (0.0, 0.0, 10.0, 10.0))])
    result = evaluate_detections(
        [
            _record(0, "person", (0.0, 0.0, 10.0, 10.0), 0.9),
            _record(0, "person", (0.0, 0.0, 10.0, 10.0), 0.8),
        ],
        gt,
    )

    assert _class(result, "person").ap == pytest.approx(1.0)
    assert result.micro_precision == pytest.approx(0.5)
    assert result.micro_recall == pytest.approx(1.0)
    assert result.error_counts["duplicate"] == 1


def test_localization_failure_is_reported_separately() -> None:
    gt = _ground_truth([CocoBox(1, 0, "person", (0.0, 0.0, 10.0, 10.0))])
    result = evaluate_detections(
        [_record(0, "person", (0.0, 0.0, 4.0, 10.0), 0.9)],
        gt,
    )

    assert _class(result, "person").ap50 == pytest.approx(0.0)
    assert result.micro_precision == pytest.approx(0.0)
    assert result.micro_recall == pytest.approx(0.0)
    assert result.error_counts["localization"] == 1


def test_classification_crowd_unknown_and_out_of_scope_are_separated() -> None:
    gt = _ground_truth(
        [
            CocoBox(1, 0, "person", (0.0, 0.0, 10.0, 10.0)),
            CocoBox(2, 1, "person", (20.0, 20.0, 30.0, 30.0)),
        ],
        crowd_count=1,
    )
    result = evaluate_detections(
        [
            _record(0, "person", (0.0, 0.0, 10.0, 10.0), 0.9),
            _record(0, "cell phone", (0.0, 0.0, 10.0, 10.0), 0.8),
            _record(1, "person", (20.0, 20.0, 30.0, 30.0), 0.7),
            _record(0, "person", (40.0, 40.0, 50.0, 50.0), 0.6),
            _record(2, "person", (0.0, 0.0, 10.0, 10.0), 0.5),
            _record(0, "forklift", (60.0, 60.0, 70.0, 70.0), 0.4),
        ],
        gt,
    )

    assert result.unknown_class_predictions == 1
    assert result.out_of_scope_predictions == 1
    assert result.ignored_crowd == 1
    assert result.error_counts["classification"] == 1
    assert result.error_counts["background"] == 1
    phone = _class(result, "cell phone")
    assert phone.ground_truth == 0
    assert phone.ap is None
    assert phone.precision == pytest.approx(0.0)
    assert phone.recall is None


def test_coco_loader_maps_images_to_frames_and_ignores_crowds(tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 10, "frame_index": 0, "file_name": "frame0.jpg"},
                    {"id": 11, "frame_index": 1, "file_name": "frame1.jpg"},
                ],
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 2, "name": "cell phone"},
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 10,
                        "category_id": 1,
                        "bbox": [1, 2, 10, 20],
                        "iscrowd": 0,
                    },
                    {
                        "id": 2,
                        "image_id": 11,
                        "category_id": 2,
                        "bbox": [5, 6, 7, 8],
                        "iscrowd": 1,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    ground_truth = load_coco_ground_truth(path)

    assert ground_truth.frame_indices == frozenset({0, 1})
    assert ground_truth.categories == {1: "person", 2: "cell phone"}
    assert ground_truth.boxes == (CocoBox(10, 0, "person", (1.0, 2.0, 11.0, 22.0)),)
    assert ground_truth.crowd_count == 1


def test_coco_loader_rejects_duplicate_frame_mapping(tmp_path: Path) -> None:
    path = tmp_path / "gt.json"
    path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "frame_index": 0},
                    {"id": 2, "frame_index": 0},
                ],
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(EvalError, match="same"):
        load_coco_ground_truth(path)
