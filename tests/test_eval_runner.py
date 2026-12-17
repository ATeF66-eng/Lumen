"""Evaluation runner and report integration tests."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

from lumen.config import get_settings
from lumen.eval import EvalError, evaluate_run, render_report, write_report
from lumen.schemas import DetectionRecord, EventType, ModelInfo, TimestampSource
from tests.helpers import UTC_START, make_event, make_manifest

MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


def _detection(
    frame_index: int,
    class_name: str,
    bbox: tuple[float, float, float, float],
    confidence: float,
    track_id: int | None,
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


def _write_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    manifest = make_manifest().model_copy(
        update={
            "processed_frames": 3,
            "duration_s": 60.0,
            "finished_at": UTC_START + timedelta(seconds=10),
            "peak_rss_mb": 100.0,
            "outputs": {
                "frames": "frames.jsonl",
                "detections": "detections.jsonl",
                "events": "events.jsonl",
            },
            "counts": {"frames": 3, "detections": 3, "events": 1},
        }
    )
    (run_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    (run_dir / "frames.jsonl").write_text(
        "\n".join(
            [
                '{"processing_ms": 10, "stage_timings_ms": {"detector": 6, "tracker": 4}}',
                '{"processing_ms": 20, "stage_timings_ms": {"detector": 12, "tracker": 8}}',
                '{"processing_ms": 30, "stage_timings_ms": {"detector": 18, "tracker": 12}}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    detections = [
        _detection(0, "person", (0.0, 0.0, 10.0, 10.0), 0.9, 1),
        _detection(1, "person", (10.0, 10.0, 20.0, 20.0), 0.8, 1),
        _detection(0, "cell phone", (0.0, 0.0, 10.0, 10.0), 0.7, None),
    ]
    (run_dir / "detections.jsonl").write_text(
        "\n".join(record.model_dump_json() for record in detections) + "\n",
        encoding="utf-8",
    )
    event = make_event(event_id="zone-1", event_type=EventType.ZONE_ENTRY)
    (run_dir / "events.jsonl").write_text(event.model_dump_json() + "\n", encoding="utf-8")


def _write_ground_truth(tmp_path: Path) -> tuple[Path, Path, Path]:
    coco = tmp_path / "coco.json"
    coco.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "frame_index": 0},
                    {"id": 2, "frame_index": 1},
                ],
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 2, "name": "cell phone"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                    {"id": 2, "image_id": 2, "category_id": 1, "bbox": [10, 10, 10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )
    mot = tmp_path / "gt.txt"
    mot.write_text(
        "1,1,0,0,10,10,1,1,1\n2,1,10,10,10,10,1,1,1\n",
        encoding="utf-8",
    )
    events = tmp_path / "events.json"
    events.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "camera_id": "cam01",
                "events": [
                    {
                        "event_type": "zone_entry",
                        "start_video_time_s": 0.0,
                        "end_video_time_s": 10.0,
                        "zone_id": "zone-a",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return coco, mot, events


def test_evaluate_run_and_render_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_run(run_dir)
    coco, mot, events = _write_ground_truth(tmp_path)

    result = evaluate_run(
        run_dir,
        coco_gt=coco,
        mot_gt=mot,
        events_gt=events,
    )

    assert result.detection is not None
    assert result.detection.map_50_95 == pytest.approx(1.0)
    assert result.detection.micro_precision == pytest.approx(2.0 / 3.0)
    assert result.tracking is not None
    assert result.tracking.mota == pytest.approx(1.0)
    assert result.tracking.idf1 == pytest.approx(1.0)
    assert result.events is not None
    assert result.events.overall.true_positives == 1
    assert result.runtime.frame_latency.count == 3
    assert result.runtime.frame_latency.p50_ms == pytest.approx(20.0)
    assert result.runtime.peak_rss_mb == pytest.approx(100.0)

    report = render_report(result)
    assert report == render_report(result)
    assert "# Lumen evaluation report" in report
    assert "mAP@[.50:.95]" in report
    assert "MOTA" in report
    assert "zone_entry" in report
    assert "## Limitations" in report
    assert "data/raw/sample.mp4" in report

    report_path = write_report(result, tmp_path / "report.md")
    assert report_path.read_text(encoding="utf-8") == report


def test_evaluate_run_requires_detections_for_detection_ground_truth(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    _write_run(run_dir)
    (run_dir / "detections.jsonl").unlink()
    coco, _, _ = _write_ground_truth(tmp_path)

    with pytest.raises(EvalError, match="no detections"):
        evaluate_run(run_dir, coco_gt=coco)


def test_evaluate_run_rejects_manifest_path_escape(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_run(run_dir)
    manifest_path = run_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["outputs"]["frames"] = "../frames.jsonl"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvalError, match="escapes"):
        evaluate_run(run_dir)
