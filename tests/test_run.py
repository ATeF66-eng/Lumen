"""End-to-end M2 pipeline tests: video -> detections/tracks -> JSONL + annotated video."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import cv2
import pytest
import yaml

from lumen.config import ConfigError, TrackStitchingConfig, get_settings, load_config
from lumen.logging import JsonFormatter
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.perception.stitching import TrackStitcher
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    Detection,
    DetectionRecord,
    Event,
    EventStatus,
    EventType,
    FrameResult,
    ModelInfo,
    MovementFeatures,
    Posture,
    RunManifest,
    RunStatus,
    TimestampSource,
)
from lumen.storage import Repository


def read_frames(path: Path) -> list[FrameResult]:
    return [
        FrameResult.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def read_detections(path: Path) -> list[DetectionRecord]:
    return [
        DetectionRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def read_features(path: Path) -> list[MovementFeatures]:
    return [
        MovementFeatures.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("setting", ["enabled", "apply_to_annotated_video", "apply_to_evidence", "kernel"])
@pytest.mark.parametrize("lock", ["0", "invalid", "1", "dotenv"])
def test_locked_blur_rejects_unsafe_run(config_path, tmp_path, monkeypatch, setting, lock):
    if lock == "dotenv":
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", raising=False)
        (tmp_path / ".env").write_text("LUMEN_ALLOW_HEAD_BLUR_DISABLE=0\n", encoding="utf-8")
        get_settings.cache_clear()
    else:
        monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", lock)
    if lock == "1":
        monkeypatch.setenv("LUMEN_DEPLOYMENT_PROFILE", "production")
        monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
        monkeypatch.setenv("LUMEN_AUTH_SECRET", "isolated-test-only" * 3)
        get_settings.cache_clear()
    loaded = load_config(config_path)
    setattr(loaded.config.evidence.head_blur, setting, 1 if setting == "kernel" else False)
    output = tmp_path / "blocked"
    with pytest.raises(ConfigError, match="head blur"):
        run_ingestion(video_path=tmp_path / "unused.avi", camera_id="cam01",
                      loaded_config=loaded, output_dir=output)
    assert not output.exists()


def test_run_with_cli_start_time(synthetic_video: Path, config_path: Path, tmp_path: Path) -> None:
    loaded = load_config(config_path)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        start_time="2026-01-01T08:00:00Z",
        output_dir=tmp_path / "run",
        run_id="run-test",
        probe_container=False,
    )

    assert result.processed_frames == 15
    assert result.frames_path is not None
    assert result.detections_path is not None
    assert result.annotated_video_path is None
    frames = read_frames(result.frames_path)
    assert len(frames) == 15
    assert frames[0].frame_index == 0
    assert frames[0].timestamp == datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
    assert frames[-1].timestamp == datetime(2026, 1, 1, 8, 0, 2, 800000, tzinfo=UTC)
    assert all(frame.timestamp_source is TimestampSource.CLI for frame in frames)
    assert all(len(frame.detections) == 1 for frame in frames)
    assert all(frame.detections[0].class_name == "person" for frame in frames)
    assert all(frame.detections[0].track_id == 1 for frame in frames)
    assert all(frame.detections[0].confidence == pytest.approx(0.9) for frame in frames)
    assert frames[0].detections[0].bbox == pytest.approx((51.2, 132.0, 76.8, 216.0))
    assert all(frame.processing_ms is not None for frame in frames)
    assert all(
        set(frame.stage_timings_ms) == {"detector", "tracker"}
        and all(value >= 0.0 for value in frame.stage_timings_ms.values())
        for frame in frames
    )

    detections = read_detections(result.detections_path)
    assert len(detections) == 15
    assert detections[0].frame_index == 0
    assert detections[0].track_id == 1
    assert detections[0].timestamp == datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
    assert detections[-1].timestamp == datetime(2026, 1, 1, 8, 0, 2, 800000, tzinfo=UTC)

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.status is RunStatus.COMPLETED
    assert manifest.run_id == "run-test"
    assert manifest.processed_frames == 15
    assert manifest.timestamp_source is TimestampSource.CLI
    assert manifest.timestamp_anchor == datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
    assert manifest.config_hash == loaded.config_hash
    assert manifest.device == "cpu"
    assert manifest.peak_rss_mb is not None
    assert manifest.peak_rss_mb > 0.0
    assert manifest.outputs["frames"] == "frames.jsonl"
    assert manifest.outputs["detections"] == "detections.jsonl"
    assert "annotated_video" not in manifest.outputs
    assert "features" not in manifest.outputs
    assert result.features_path is None
    assert manifest.counts["frames"] == 15
    assert manifest.counts["detections"] == 15
    assert manifest.counts["tracked_persons"] == 1
    assert manifest.counts["phones"] == 0
    assert manifest.counts["poses"] == 0
    assert manifest.counts["feature_windows"] == 0
    assert [model.name for model in manifest.models] == ["fake-detector", "fake-tracker"]
    assert (result.output_dir / "config.yaml").exists()
    assert (result.output_dir / "manifest.json").exists()


def test_run_persisted_json_log_omits_database_credentials(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        repository.database,
        "database_url",
        "postgresql://sentinel_user:sentinel_password@localhost/lumen?token=sentinel_token",
    )
    loaded = load_config(config_path)
    loaded.config.output.write_db = True
    with caplog.at_level(logging.INFO, logger="lumen.pipeline.run"):
        result = run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=tmp_path / "persisted",
            run_id="run-persisted",
            probe_container=False,
            repository=repository,
        )

    assert repository.get_run("run-persisted") is not None
    record, = (record for record in caplog.records if record.getMessage() == "run persisted")
    rendered = JsonFormatter().format(record)
    assert "sentinel" not in rendered
    payload = json.loads(rendered)
    assert "database_url" not in payload
    assert payload["run_id"] == "run-persisted"
    assert payload["events"] == result.event_count


def test_pose_and_movement_features_are_written(
    synthetic_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"] = {
        "detector": {
            "backend": "fake",
            "model": "fake-detector",
            "classes": ["person", "cell phone"],
        },
        "tracker": {"backend": "fake"},
        "pose": {"enabled": True, "backend": "fake", "model": "fake-pose"},
        "features": {
            "enabled": True,
            "window_s": 1.0,
            "stride_s": 0.5,
            "min_frames": 2,
        },
    }
    config_path = tmp_path / "pose-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "pose-run",
        max_frames=15,
        probe_container=False,
    )

    assert result.features_path is not None
    records = read_features(result.features_path)
    assert len(records) == 5
    assert all(record.track_id == 1 for record in records)
    assert all(record.frame_count >= 2 for record in records)
    assert all(record.pose_frame_count == record.frame_count for record in records)
    assert all(record.posture is Posture.STANDING for record in records)
    assert all(record.visibility_coverage == pytest.approx(0.95) for record in records)
    assert all(record.normalized_keypoint_displacement is not None for record in records)
    assert all(record.normalized_centroid_speed is not None for record in records)
    assert records[-1].window_end_video_time_s == pytest.approx(2.8)
    assert all(
        [model.name for model in record.model_info]
        == ["fake-detector", "fake-tracker", "fake-pose"]
        for record in records
    )

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.outputs["features"] == "features.jsonl"
    assert manifest.counts["poses"] == 15
    assert manifest.counts["feature_windows"] == len(records)
    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    assert all("pose" in frame.stage_timings_ms for frame in frames)
    assert all(frame.stage_timings_ms["pose"] >= 0.0 for frame in frames)
    assert [model.name for model in manifest.models] == [
        "fake-detector",
        "fake-tracker",
        "fake-pose",
    ]


def test_edge_confidence_filter_runs_on_native_pixels_before_tracking(
    synthetic_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["ingestion"] = {"target_fps": 5.0, "max_inference_width": 160}
    payload["perception"] = {
        "detector": {
            "backend": "fake",
            "model": "fake-detector",
            "classes": ["person", "cell phone"],
            "edge_min_confidence": 0.65,
            "edge_margin_px": 8,
        },
        "tracker": {"backend": "fake"},
        "pose": {"enabled": False},
        "features": {"enabled": False},
    }
    config_path = tmp_path / "edge-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    model = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")

    def detection(
        class_id: int,
        class_name: str,
        bbox: tuple[float, float, float, float],
        confidence: float,
    ) -> Detection:
        return Detection(
            class_id=class_id,
            class_name=class_name,
            bbox=bbox,
            confidence=confidence,
            track_id=None,
            model=model,
        )

    # Scripted in inference pixels; the 320x240 clip is resized to 160x120, so native = 2x.
    detector = FakeDetector(
        script={
            0: [
                detection(0, "person", (50.0, 50.0, 70.0, 100.0), 0.5),
                detection(0, "person", (0.0, 10.0, 15.0, 40.0), 0.5),
                detection(0, "person", (145.0, 10.0, 159.5, 40.0), 0.65),
                detection(0, "person", (8.0, 50.0, 24.0, 100.0), 0.5),
                detection(0, "person", (4.0, 50.0, 20.0, 100.0), 0.5),
                detection(67, "cell phone", (0.0, 5.0, 10.0, 20.0), 0.5),
            ]
        }
    )
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "edge-run",
        max_frames=1,
        probe_container=False,
        detector=detector,
        tracker=FakeTracker(),
    )

    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    assert len(frames) == 1
    detections = frames[0].detections
    assert [item.class_name for item in detections] == [
        "person",
        "person",
        "person",
        "cell phone",
    ]
    assert [item.confidence for item in detections] == pytest.approx([0.5, 0.65, 0.5, 0.5])
    expected_bboxes = [
        (100.0, 100.0, 140.0, 200.0),
        (290.0, 20.0, 319.0, 80.0),
        (16.0, 100.0, 48.0, 200.0),
        (0.0, 10.0, 20.0, 40.0),
    ]
    for item, expected_bbox in zip(detections, expected_bboxes, strict=True):
        assert item.bbox == pytest.approx(expected_bbox)
    assert all(item.track_id is not None for item in detections[:3])
    assert detections[3].track_id is None

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.counts["detections"] == 4
    assert manifest.counts["tracked_persons"] == 3
    assert manifest.counts["phones"] == 1


def test_relative_run_has_null_wall_clock(
    synthetic_video: Path, config_path: Path, tmp_path: Path
) -> None:
    loaded = load_config(config_path)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        start_time=None,
        output_dir=tmp_path / "relative",
        run_id="run-relative",
        probe_container=False,
    )

    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    assert all(frame.timestamp is None for frame in frames)
    assert all(frame.timestamp_source is TimestampSource.VIDEO_RELATIVE for frame in frames)
    detections = read_detections(result.detections_path)  # type: ignore[arg-type]
    assert all(record.timestamp is None for record in detections)
    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.timestamp_anchor is None
    assert manifest.timestamp_source is TimestampSource.VIDEO_RELATIVE


def test_max_frames_is_respected(synthetic_video: Path, config_path: Path, tmp_path: Path) -> None:
    loaded = load_config(config_path)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "limited",
        max_frames=3,
        probe_container=False,
    )
    assert result.processed_frames == 3
    assert len(read_frames(result.frames_path)) == 3  # type: ignore[arg-type]
    assert len(read_detections(result.detections_path)) == 3  # type: ignore[arg-type]


def test_annotated_video_is_h264_and_readable(
    synthetic_video: Path,
    config_path: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = dict(config_payload)
    payload["output"] = {
        "annotated_video": True,
        "write_jsonl": True,
        "write_db": False,
        "codec": "libx264",
        "crf": 23,
        "preset": "veryfast",
    }
    annotated_config = tmp_path / "annotated.yaml"
    annotated_config.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    loaded = load_config(annotated_config)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        start_time="2026-01-01T08:00:00Z",
        output_dir=tmp_path / "annotated",
        max_frames=5,
        probe_container=False,
    )

    assert result.annotated_video_path is not None
    assert result.annotated_video_path.exists()
    assert result.annotated_video_path.stat().st_size > 0
    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.outputs["annotated_video"] == "annotated.mp4"

    capture = cv2.VideoCapture(str(result.annotated_video_path))
    try:
        assert capture.isOpened()
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        assert fourcc in {
            cv2.VideoWriter_fourcc(*"h264"),
            cv2.VideoWriter_fourcc(*"avc1"),
        }
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5.0, abs=0.1)
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 240
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            assert frame.shape == (240, 320, 3)
            frames += 1
        assert frames == 5
    finally:
        capture.release()


def test_camera_id_must_match_config(
    synthetic_video: Path, config_path: Path, tmp_path: Path
) -> None:
    loaded = load_config(config_path)
    with pytest.raises(ConfigError, match="camera-id"):
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam02",
            loaded_config=loaded,
            output_dir=tmp_path / "mismatch",
            probe_container=False,
        )


def test_zone_events_and_evidence_are_written(
    synthetic_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    zones_path = tmp_path / "zones" / "cam01.yaml"
    zones_path.parent.mkdir(parents=True)
    zones_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "camera_id": "cam01",
                "resolution": [320, 240],
                "zones": [
                    {
                        "schema_version": "1.0",
                        "id": "assembly",
                        "name": "Assembly area",
                        "camera_id": "cam01",
                        "resolution": [320, 240],
                        "polygon": [[0, 190], [120, 190], [120, 240], [0, 240]],
                        "kind": "station",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    payload = dict(config_payload)
    payload["context"] = {"zones_file": "zones/cam01.yaml", "workstation_files": []}
    config_path = tmp_path / "zone-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "zone-run",
        max_frames=15,
        probe_container=False,
    )

    assert result.event_count == 1
    assert result.events_path is not None
    events = [
        Event.model_validate_json(line)
        for line in result.events_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(events) == 1
    event = events[0]
    assert event.event_type is EventType.ZONE_ENTRY
    assert event.event_status is EventStatus.OPEN_AT_END
    assert event.zone_id == "assembly"
    assert event.track_id == 1
    assert event.review_status.value == "pending"
    assert event.evidence.clip_path is not None
    assert (result.output_dir / event.evidence.clip_path).exists()
    assert event.evidence.keyframe_paths
    assert all((result.output_dir / path).exists() for path in event.evidence.keyframe_paths)

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.outputs["events"] == "events.jsonl"
    assert manifest.outputs["clips"] == "clips"
    assert manifest.counts["events"] == 1
    assert manifest.counts["evidence_clips"] == 1
    assert manifest.counts["evidence_pre_roll_frames"] == 25


def test_camera_motion_warns_once_and_notes_zone_events(
    shifted_pattern_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    zones_path = tmp_path / "zones" / "cam01.yaml"
    zones_path.parent.mkdir(parents=True)
    zones_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "camera_id": "cam01",
                "resolution": [320, 240],
                "zones": [
                    {
                        "schema_version": "1.0",
                        "id": "assembly",
                        "name": "Assembly area",
                        "camera_id": "cam01",
                        "resolution": [320, 240],
                        "polygon": [[0, 180], [160, 180], [160, 240], [0, 240]],
                        "kind": "station",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    payload = copy.deepcopy(config_payload)
    payload["camera"] = {
        **payload["camera"],
        "expected_static": True,
        "motion_threshold_px": 2.0,
    }
    payload["context"] = {"zones_file": "zones/cam01.yaml", "workstation_files": []}
    config_path = tmp_path / "motion-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    caplog.set_level(logging.WARNING, logger="lumen.pipeline.run")
    result = run_ingestion(
        video_path=shifted_pattern_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "motion-run",
        max_frames=15,
        probe_container=False,
    )

    warnings = [
        record
        for record in caplog.records
        if record.name == "lumen.pipeline.run"
        and "camera motion exceeds" in record.getMessage()
    ]
    assert len(warnings) == 1

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.camera_motion is not None
    assert manifest.camera_motion.expected_static is True
    assert manifest.camera_motion.threshold_px == pytest.approx(2.0)
    assert manifest.camera_motion.frames_analyzed >= 6
    assert manifest.camera_motion.frames_with_motion >= 6
    assert manifest.camera_motion.exceeded is True
    assert manifest.camera_motion.median_motion_px is not None
    assert manifest.camera_motion.median_motion_px > 2.0

    assert result.events_path is not None
    events = [
        Event.model_validate_json(line)
        for line in result.events_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(events) == 1
    assert "camera moved; zone geometry may be invalid" in events[0].evidence.notes
    assert events[0].zone_id == "assembly"


def test_stabilized_run_keeps_reference_space_zone_events(
    shifted_pattern_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    zones_path = tmp_path / "zones" / "cam01.yaml"
    zones_path.parent.mkdir(parents=True)
    zones_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "camera_id": "cam01",
                "resolution": [320, 240],
                "zones": [
                    {
                        "schema_version": "1.0",
                        "id": "assembly",
                        "name": "Assembly area",
                        "camera_id": "cam01",
                        "resolution": [320, 240],
                        "polygon": [[0, 180], [160, 180], [160, 240], [0, 240]],
                        "kind": "station",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    payload = copy.deepcopy(config_payload)
    payload["camera"] = {**payload["camera"], "expected_static": False}
    payload["preprocess"] = {"stabilize": True}
    payload["context"] = {"zones_file": "zones/cam01.yaml", "workstation_files": []}
    config_path = tmp_path / "stabilized-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    result = run_ingestion(
        video_path=shifted_pattern_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "stabilized-run",
        max_frames=15,
        probe_container=False,
    )

    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    assert all("preprocess" in frame.stage_timings_ms for frame in frames)
    assert all(frame.stage_timings_ms["preprocess"] >= 0.0 for frame in frames)
    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.camera_motion is not None
    assert manifest.camera_motion.expected_static is False
    assert result.events_path is not None
    events = [
        Event.model_validate_json(line)
        for line in result.events_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(events) == 1
    assert events[0].zone_id == "assembly"
    assert events[0].event_type is EventType.ZONE_ENTRY
    assert "camera moved; zone geometry may be invalid" not in events[0].evidence.notes


def test_person_quality_filters_run_before_tracking(
    synthetic_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["ingestion"] = {"target_fps": 5.0, "max_inference_width": 0}
    payload["perception"] = {
        "detector": {
            "backend": "fake",
            "model": "fake-detector",
            "classes": ["person", "cell phone"],
            "confidence": 0.25,
            "person_confidence": 0.5,
            "phone_confidence": 0.2,
            "min_box_height_px": 50,
            "ignore_regions": [[[0, 0], [50, 0], [50, 240], [0, 240]]],
        },
        "tracker": {"backend": "fake"},
        "pose": {"enabled": False},
        "features": {"enabled": False},
    }
    config_path = tmp_path / "quality-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    model = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")

    def detection(
        class_id: int,
        class_name: str,
        bbox: tuple[float, float, float, float],
        confidence: float,
    ) -> Detection:
        return Detection(
            class_id=class_id,
            class_name=class_name,
            bbox=bbox,
            confidence=confidence,
            track_id=None,
            model=model,
        )

    detector = FakeDetector(
        script={
            0: [
                detection(0, "person", (10.0, 100.0, 30.0, 200.0), 0.9),
                detection(0, "person", (100.0, 100.0, 130.0, 200.0), 0.49),
                detection(67, "cell phone", (200.0, 100.0, 210.0, 105.0), 0.19),
                detection(0, "person", (160.0, 100.0, 180.0, 140.0), 0.9),
                detection(0, "person", (200.0, 100.0, 230.0, 200.0), 0.5),
                detection(67, "cell phone", (240.0, 100.0, 250.0, 105.0), 0.2),
            ]
        }
    )
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "quality-run",
        max_frames=1,
        probe_container=False,
        detector=detector,
        tracker=FakeTracker(),
    )

    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    detections = frames[0].detections
    assert [item.class_name for item in detections] == ["person", "cell phone"]
    assert [item.confidence for item in detections] == pytest.approx([0.5, 0.2])
    assert detections[0].bbox == pytest.approx((200.0, 100.0, 230.0, 200.0))
    assert detections[0].track_id == 1
    assert detections[1].track_id is None

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.counts["detections"] == 2
    assert manifest.counts["tracked_persons"] == 1
    assert manifest.counts["phones"] == 1


def test_pose_verification_drops_low_confidence_persons_before_events(
    synthetic_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["ingestion"] = {"target_fps": 5.0, "max_inference_width": 0}
    payload["perception"] = {
        "detector": {
            "backend": "fake",
            "model": "fake-detector",
            "classes": ["person", "cell phone"],
        },
        "tracker": {"backend": "fake"},
        "pose": {
            "enabled": True,
            "backend": "fake",
            "model": "fake-pose",
            "verify_low_confidence": True,
            "verify_below_conf": 0.65,
            "min_visible_keypoints": 4,
            "min_keypoint_visibility": 0.4,
        },
        "features": {"enabled": False},
    }
    config_path = tmp_path / "verify-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    model = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")

    def detection(
        bbox: tuple[float, float, float, float], confidence: float
    ) -> Detection:
        return Detection(
            class_id=0,
            class_name="person",
            bbox=bbox,
            confidence=confidence,
            track_id=None,
            model=model,
        )

    detector = FakeDetector(
        script={
            0: [
                detection((20.0, 50.0, 60.0, 150.0), 0.5),
                detection((200.0, 50.0, 240.0, 150.0), 0.9),
            ]
        }
    )
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "verify-run",
        max_frames=1,
        probe_container=False,
        detector=detector,
        tracker=FakeTracker(),
        pose_estimator=FakePose(visibility=0.1),
    )

    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    assert len(frames[0].detections) == 1
    assert frames[0].detections[0].confidence == pytest.approx(0.9)
    assert frames[0].detections[0].track_id == 2
    assert [pose.track_id for pose in frames[0].keypoints] == [2]

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.counts["detections"] == 1
    assert manifest.counts["tracked_persons"] == 1
    assert manifest.counts["poses"] == 1


def test_failed_run_writes_failed_manifest(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = load_config(config_path)

    def boom(self: object, record: object) -> None:
        raise RuntimeError("simulated writer failure")

    monkeypatch.setattr("lumen.pipeline.run.JsonlWriter.write", boom)
    with pytest.raises(RuntimeError, match="simulated writer failure"):
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=tmp_path / "failed",
            probe_container=False,
        )

    payload = json.loads((tmp_path / "failed" / "manifest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert "simulated writer failure" in payload["error"]
    assert "peak_rss_mb" in payload


def test_save_run_error_is_redacted_in_failed_manifest(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
) -> None:
    from sqlalchemy.exc import OperationalError

    loaded = load_config(config_path)
    loaded.config.output.write_db = True
    sentinel = "SUPER_SECRET_DB_PASSWORD_SENTINEL"

    class FailingRepository:
        read_only = False

        def initialize(self) -> None:
            pass

        def save_run(self, *args: object, **kwargs: object) -> None:
            raise OperationalError(
                "INSERT INTO runs ...",
                {"password": sentinel},
                Exception(f"FATAL: authentication failed for {sentinel}"),
            )

    with pytest.raises(OperationalError):
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=tmp_path / "db-failed",
            probe_container=False,
            repository=FailingRepository(),  # type: ignore[arg-type]
        )

    manifest_text = (tmp_path / "db-failed" / "manifest.json").read_text(encoding="utf-8")
    assert sentinel not in manifest_text
    payload = json.loads(manifest_text)
    assert payload["status"] == "failed"
    assert payload["error"] == "persistence failed (OperationalError)"


def test_pipeline_persists_stitched_from_on_merged_detections(
    synthetic_video: Path,
    config_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"] = {
        "detector": {
            "backend": "fake",
            "model": "fake-detector",
            "classes": ["person", "cell phone"],
        },
        "tracker": {
            "backend": "fake",
            "stitching": {
                "enabled": True,
                "max_gap_s": 2.0,
                "max_dist_person_heights": 1.5,
                "min_size_similarity": 0.5,
            },
        },
        "pose": {"enabled": False},
        "features": {"enabled": False},
    }
    config_path = tmp_path / "stitch-config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)
    model = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")

    def detection(
        bbox: tuple[float, float, float, float],
    ) -> Detection:
        return Detection(
            class_id=0,
            class_name="person",
            bbox=bbox,
            confidence=0.9,
            track_id=None,
            model=model,
        )

    class SwitchingTracker:
        """Assign id 1 for two frames, then id 2, to exercise a stitched gap."""

        def __init__(self) -> None:
            self.calls = 0
            self._model_info = ModelInfo(
                name="switching-tracker", version="1.0", backend="fake", device="cpu"
            )

        @property
        def model_info(self) -> ModelInfo:
            return self._model_info

        def update(
            self,
            detections: list[Detection],
            *,
            frame: object = None,
            video_time_s: float | None = None,
        ) -> list[Detection]:
            del frame, video_time_s
            self.calls += 1
            track_id = 1 if self.calls <= 2 else 2
            return [
                detection.model_copy(update={"track_id": track_id})
                if detection.class_name == "person"
                else detection
                for detection in detections
            ]

        def reset(self) -> None:
            self.calls = 0

    detector = FakeDetector(
        script={
            0: [detection((5.0, 5.0, 15.0, 55.0))],
            2: [detection((7.0, 5.0, 17.0, 55.0))],
            4: [detection((9.0, 5.0, 19.0, 55.0))],
        }
    )
    tracker = TrackStitcher(
        SwitchingTracker(),
        TrackStitchingConfig(enabled=True, max_gap_s=2.0, max_dist_person_heights=1.5),
    )
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "stitch-run",
        max_frames=3,
        probe_container=False,
        detector=detector,
        tracker=tracker,
    )

    frames = read_frames(result.frames_path)  # type: ignore[arg-type]
    assert frames[2].detections[0].track_id == 1
    assert frames[2].detections[0].stitched_from == 2

    records = read_detections(result.detections_path)  # type: ignore[arg-type]
    assert records[-1].track_id == 1
    assert records[-1].stitched_from == 2

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.counts["tracked_persons"] == 1
