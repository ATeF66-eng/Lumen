"""Phone-width metrics and preset benchmark tests."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import TrackerConfig, get_settings
from lumen.eval.annotations import CocoBox, CocoGroundTruth
from lumen.eval.bench import (
    _hardware_note,
    _hardware_rows,
    _person_counts,
    _track_fragmentation,
)
from lumen.eval.phone import evaluate_phones, phone_bucket
from lumen.perception.fake import FakeTracker
from lumen.perception.stitching import TrackStitcher
from lumen.schemas import DetectionRecord, ModelInfo, TimestampSource

runner = CliRunner()

_FAKE_MODEL = ModelInfo(name="fake", backend="fake", device="cpu")


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


def _record(
    frame_index: int,
    bbox: tuple[float, float, float, float],
    *,
    confidence: float = 0.9,
    class_name: str = "cell phone",
    track_id: int | None = None,
    stitched_from: int | None = None,
) -> DetectionRecord:
    return DetectionRecord(
        run_id="bench-test",
        camera_id="cam01",
        frame_index=frame_index,
        video_time_s=frame_index / 10.0,
        timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        class_id=67,
        class_name=class_name,
        bbox=bbox,
        confidence=confidence,
        track_id=track_id,
        stitched_from=stitched_from,
        model=_FAKE_MODEL,
    )


def _phone_ground_truth() -> CocoGroundTruth:
    return CocoGroundTruth(
        categories={1: "cell phone"},
        image_frames={1: 0, 2: 1},
        boxes=(
            CocoBox(image_id=1, frame_index=0, category="cell phone", bbox=(10, 10, 30, 30)),
            CocoBox(image_id=1, frame_index=0, category="cell phone", bbox=(40, 10, 70, 40)),
            CocoBox(image_id=2, frame_index=1, category="cell phone", bbox=(50, 20, 110, 80)),
        ),
        crowd_count=0,
    )


def test_phone_bucket_boundaries() -> None:
    assert phone_bucket(0.0) == "<24"
    assert phone_bucket(23.999) == "<24"
    assert phone_bucket(24.0) == "24-48"
    assert phone_bucket(48.0) == "24-48"
    assert phone_bucket(48.001) == ">48"


def test_track_fragmentation_formula() -> None:
    assert _track_fragmentation(2, 2) == 0.0
    assert _track_fragmentation(3, 2) == 0.5
    assert _track_fragmentation(0, 2) == -1.0
    assert _track_fragmentation(3, None) is None
    assert _track_fragmentation(3, 0) is None


def test_person_counts_recover_tracklets_before_stitching() -> None:
    records = [
        _record(0, (0, 0, 10, 10), class_name="person", track_id=1),
        _record(1, (0, 0, 10, 10), class_name="person", track_id=1),
        _record(2, (0, 0, 10, 10), class_name="person", track_id=1, stitched_from=2),
        _record(3, (0, 0, 10, 10), class_name="person", track_id=1),
    ]

    assert _person_counts(records) == (1, 2)
    assert _track_fragmentation(1, 1) == 0.0
    assert _track_fragmentation(2, 1) == 1.0


def test_person_counts_ignore_non_person_stitching_metadata() -> None:
    records = [
        _record(0, (0, 0, 10, 10), track_id=7, stitched_from=8),
    ]

    assert _person_counts(records) == (0, 0)


def test_phone_width_buckets_and_scope() -> None:
    records = [
        _record(0, (10, 10, 30, 30)),
        _record(0, (40, 10, 70, 40)),
        _record(1, (0, 0, 60, 60)),
        _record(0, (0, 0, 10, 10), confidence=0.1),
        _record(5, (0, 0, 60, 60)),
    ]
    result = evaluate_phones(records, _phone_ground_truth())

    assert result.ground_truth == 3
    assert result.predictions == 3
    assert result.true_positives == 2
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert result.out_of_scope_predictions == 1
    assert result.precision == 2.0 / 3.0
    assert result.recall == 2.0 / 3.0

    buckets = {bucket.bucket: bucket for bucket in result.buckets}
    assert buckets["<24"].ground_truth == 1
    assert buckets["<24"].true_positives == 1
    assert buckets["<24"].false_negatives == 0
    assert buckets["<24"].precision == 1.0
    assert buckets["<24"].recall == 1.0

    assert buckets["24-48"].ground_truth == 1
    assert buckets["24-48"].true_positives == 1
    assert buckets["24-48"].precision == 1.0
    assert buckets["24-48"].recall == 1.0

    assert buckets[">48"].ground_truth == 1
    assert buckets[">48"].true_positives == 0
    assert buckets[">48"].false_positives == 1
    assert buckets[">48"].false_negatives == 1
    assert buckets[">48"].precision == 0.0
    assert buckets[">48"].recall == 0.0


def test_phone_without_ground_truth_has_no_score() -> None:
    empty = CocoGroundTruth(
        categories={1: "cell phone"},
        image_frames={1: 0},
        boxes=(),
        crowd_count=0,
    )
    result = evaluate_phones([_record(0, (10, 10, 30, 30))], empty)
    assert result.ground_truth == 0
    assert result.precision == 0.0
    assert result.recall is None
    assert all(bucket.recall is None for bucket in result.buckets)


def test_phone_classes_are_configurable() -> None:
    ground_truth = CocoGroundTruth(
        categories={1: "mobile"},
        image_frames={1: 0},
        boxes=(CocoBox(image_id=1, frame_index=0, category="mobile", bbox=(10, 10, 30, 30)),),
        crowd_count=0,
    )
    records = [_record(0, (10, 10, 30, 30), class_name="mobile")]
    default_result = evaluate_phones(records, ground_truth)
    custom_result = evaluate_phones(
        records,
        ground_truth,
        phone_classes=frozenset({"mobile"}),
    )

    assert default_result.ground_truth == 0
    assert custom_result.ground_truth == 1
    assert custom_result.true_positives == 1
    assert custom_result.recall == 1.0


def _write_person_coco(path: Path) -> None:
    frames = [0, 2, 4, 6]
    payload = {
        "images": [
            {"id": index, "frame_index": frame}
            for index, frame in enumerate(frames)
        ],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            {
                "id": index,
                "image_id": index,
                "category_id": 1,
                "bbox": [51.2 + 3.2 * index, 132.0, 25.6, 84.0],
            }
            for index in range(len(frames))
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_mot(path: Path) -> None:
    frames = [0, 2, 4, 6]
    lines = [
        f"{frame + 1},1,{51.2 + 3.2 * index},132,25.6,84,1,1,1.0"
        for index, frame in enumerate(frames)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_phone_coco(path: Path) -> None:
    payload = {
        "images": [{"id": 1, "frame_index": 0}],
        "categories": [{"id": 1, "name": "cell phone"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _stub_tracker_backend(
    monkeypatch: pytest.MonkeyPatch, expected_backend: str
) -> list[str]:
    """Use FakeTracker in place of optional Ultralytics trackers while recording preset backend."""
    observed: list[str] = []

    def _build(config: TrackerConfig):
        assert config.backend == expected_backend
        observed.append(config.backend)
        tracker = FakeTracker()
        if config.stitching.enabled:
            return TrackStitcher(tracker, config.stitching)
        return tracker

    monkeypatch.setattr("lumen.pipeline.run.build_tracker", _build)
    return observed


def test_bench_reports_person_and_mot_metrics(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = _stub_tracker_backend(monkeypatch, "bytetrack")
    coco_gt = tmp_path / "person.json"
    mot_gt = tmp_path / "gt.txt"
    report = tmp_path / "reports" / "bench.md"
    _write_person_coco(coco_gt)
    _write_mot(mot_gt)

    result = runner.invoke(
        app,
        [
            "bench",
            "--video",
            str(synthetic_video),
            "--config",
            str(config_path),
            "--presets",
            "fast",
            "--max-frames",
            "4",
            "--coco-gt",
            str(coco_gt),
            "--mot-gt",
            str(mot_gt),
            "--out",
            str(report),
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed == ["bytetrack"]
    assert "fast:" in result.output
    assert "Report:" in result.output
    text = report.read_text(encoding="utf-8")
    assert "# Lumen preset benchmark" in text
    assert "## Summary" in text
    assert "## Detection accuracy" in text
    assert "## Phone accuracy by width" in text
    assert "## Tracking" in text
    assert "Track fragmentation before stitching" in text
    assert "100.0%" in text
    assert "1.000" in text
    assert "| fast | 4 | 4 | 0 | 0 | 100.0% | 100.0% |" in text
    assert "0.00" in text
    assert "Phone metrics are not evaluated" in text
    assert "--config" in text
    assert "--max-frames 4" in text


def test_bench_loads_phone_ground_truth(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = _stub_tracker_backend(monkeypatch, "bytetrack")
    phone_gt = tmp_path / "phone.json"
    report = tmp_path / "reports" / "bench.md"
    _write_phone_coco(phone_gt)

    result = runner.invoke(
        app,
        [
            "bench",
            "--video",
            str(synthetic_video),
            "--config",
            str(config_path),
            "--presets",
            "fast",
            "--max-frames",
            "4",
            "--phone-gt",
            str(phone_gt),
            "--out",
            str(report),
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed == ["bytetrack"]
    text = report.read_text(encoding="utf-8")
    assert "| fast | <24 | 1 | 0 | 0 | 1 | n/a | 0.0% |" in text
    assert "Phone metrics are not evaluated" not in text
    assert "Person detection metrics are not evaluated" in text


def test_bench_reports_cpu_hardware_and_device_override(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = _stub_tracker_backend(monkeypatch, "bytetrack")
    report = tmp_path / "reports" / "bench.md"

    result = runner.invoke(
        app,
        [
            "bench",
            "--video",
            str(synthetic_video),
            "--config",
            str(config_path),
            "--presets",
            "fast",
            "--devices",
            "cpu",
            "--max-frames",
            "4",
            "--out",
            str(report),
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed == ["bytetrack"]
    assert "fast@cpu:" in result.output
    text = report.read_text(encoding="utf-8")
    assert "## Hardware" in text
    assert "Only CPU runs were recorded" in text
    assert "| cpu | 1 | fast@cpu |" in text
    assert "--devices cpu" in text


def test_bench_rejects_an_invalid_device(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
) -> None:
    result = runner.invoke(
        app,
        [
            "bench",
            "--video",
            str(synthetic_video),
            "--config",
            str(config_path),
            "--presets",
            "fast",
            "--devices",
            "tpu",
            "--max-frames",
            "2",
            "--out",
            str(tmp_path / "bench.md"),
        ],
    )

    assert result.exit_code != 0
    assert "invalid device" in result.output


def test_hardware_report_compares_best_cpu_and_cuda_fps() -> None:
    result = SimpleNamespace(
        results=(
            SimpleNamespace(
                preset="fast@cpu",
                manifest=SimpleNamespace(device="cpu"),
                runtime=SimpleNamespace(processing_fps=10.0),
            ),
            SimpleNamespace(
                preset="fast@cuda",
                manifest=SimpleNamespace(device="cuda:0"),
                runtime=SimpleNamespace(processing_fps=25.0),
            ),
        )
    )

    assert "2.50x" in _hardware_note(result)
    assert _hardware_rows(result) == [
        ["cpu", 1, "fast@cpu", "10.00", "10.00"],
        ["cuda:0", 1, "fast@cuda", "25.00", "25.00"],
    ]
