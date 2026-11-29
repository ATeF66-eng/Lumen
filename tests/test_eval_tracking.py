"""Hand-computed CLEAR MOT and HOTA fixtures."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from lumen.eval import EvalError, MotBox, evaluate_tracking
from lumen.eval.annotations import load_mot_ground_truth
from lumen.schemas import DetectionRecord, ModelInfo, TimestampSource

MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")
BOX = (0.0, 0.0, 10.0, 10.0)


def _record(
    frame_index: int,
    track_id: int,
    bbox: tuple[float, float, float, float] = BOX,
    confidence: float = 0.9,
    class_name: str = "person",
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
        track_id=track_id,
        model=MODEL,
    )


def _mot(frame_index: int, track_id: int = 1) -> MotBox:
    return MotBox(frame_index=frame_index, track_id=track_id, bbox=BOX, visibility=1.0)


def test_perfect_tracking_has_unit_metrics() -> None:
    result = evaluate_tracking(
        [_record(0, 1), _record(1, 1), _record(2, 1)],
        (_mot(0), _mot(1), _mot(2)),
    )

    assert result.mota == pytest.approx(1.0)
    assert result.idf1 == pytest.approx(1.0)
    assert result.hota == pytest.approx(1.0)
    assert result.deta == pytest.approx(1.0)
    assert result.assa == pytest.approx(1.0)
    assert result.id_switches == 0
    assert result.matches == 3
    assert result.false_positives == 0
    assert result.false_negatives == 0


def test_id_switch_reduces_mota_and_idf1() -> None:
    result = evaluate_tracking(
        [_record(0, 10), _record(1, 20)],
        (_mot(0), _mot(1)),
    )

    assert result.id_switches == 1
    assert result.mota == pytest.approx(0.5)
    assert result.idf1 == pytest.approx(0.5)
    assert result.deta == pytest.approx(1.0)
    assert result.assa == pytest.approx(0.5)
    assert result.hota == pytest.approx(math.sqrt(0.5))


def test_id_switch_after_a_gap_is_counted() -> None:
    result = evaluate_tracking(
        [_record(0, 10), _record(2, 20)],
        (_mot(0), _mot(1), _mot(2)),
    )

    assert result.id_switches == 1
    assert result.matches == 2
    assert result.false_negatives == 1
    assert result.mota == pytest.approx(1.0 / 3.0)


def test_missed_frame_reduces_recall_and_hota() -> None:
    result = evaluate_tracking(
        [_record(0, 1)],
        (_mot(0), _mot(1)),
    )

    assert result.mota == pytest.approx(0.5)
    assert result.idf1 == pytest.approx(2.0 / 3.0)
    assert result.deta == pytest.approx(0.5)
    assert result.assa == pytest.approx(0.5)
    assert result.hota == pytest.approx(0.5)
    assert result.false_negatives == 1


def test_extra_track_reduces_precision_and_hota() -> None:
    result = evaluate_tracking(
        [_record(0, 1), _record(1, 2)],
        (_mot(0),),
    )

    assert result.mota == pytest.approx(0.0)
    assert result.idf1 == pytest.approx(2.0 / 3.0)
    assert result.deta == pytest.approx(0.5)
    assert result.assa == pytest.approx(1.0)
    assert result.hota == pytest.approx(math.sqrt(0.5))
    assert result.false_positives == 1


def test_tracking_without_ground_truth_has_no_metrics() -> None:
    result = evaluate_tracking([_record(0, 1)], ())

    assert result.mota is None
    assert result.idf1 is None
    assert result.hota is None
    assert result.ground_truth_detections == 0
    assert result.predicted_detections == 1


def test_mot_loader_filters_class_confidence_and_visibility(tmp_path: Path) -> None:
    path = tmp_path / "gt.txt"
    path.write_text(
        "\n".join(
            [
                "# frame,id,x,y,w,h,conf,class,visibility",
                "1,1,0,0,10,10,1,1,0.9",
                "1,2,0,0,10,10,0,1,1.0",
                "2,1,0,0,10,10,1,2,1.0",
                "3,1,0,0,10,10,1,1,0.2",
                "4,1,5,5,10,10,1,1,1.0",
            ]
        ),
        encoding="utf-8",
    )

    boxes = load_mot_ground_truth(path, min_visibility=0.5)

    assert [(box.frame_index, box.track_id) for box in boxes] == [(0, 1), (3, 1)]
    assert boxes[0].bbox == (0.0, 0.0, 10.0, 10.0)


def test_mot_loader_rejects_duplicate_track_in_frame(tmp_path: Path) -> None:
    path = tmp_path / "gt.txt"
    path.write_text(
        "1,1,0,0,10,10,1,1,1\n1,1,0,0,10,10,1,1,1\n",
        encoding="utf-8",
    )

    with pytest.raises(EvalError, match="duplicate"):
        load_mot_ground_truth(path)
