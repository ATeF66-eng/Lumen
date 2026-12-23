"""Contract tests for schema versioning, invariants, and deterministic export."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from lumen.schemas import (
    COCO_KEYPOINT_NAMES,
    DetectionRecord,
    Event,
    EventEvidence,
    EventStatus,
    EventType,
    FrameResult,
    Keypoint,
    Keypoints,
    ModelInfo,
    MovementFeatures,
    Posture,
    ReviewStatus,
    RunManifest,
    RunStatus,
    TimestampSource,
    WorkstationProfile,
    Zone,
    ZonesFile,
    export_schemas,
)

MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")


def make_detection_bbox(bbox: tuple[float, float, float, float]) -> dict[str, object]:
    return {
        "class_id": 0,
        "class_name": "person",
        "bbox": bbox,
        "confidence": 0.9,
        "track_id": 1,
        "model": MODEL,
    }


def make_event(**overrides: object) -> Event:
    payload: dict[str, object] = {
        "event_id": "evt-1",
        "run_id": "run-1",
        "camera_id": "cam01",
        "event_type": EventType.ZONE_ENTRY,
        "event_status": EventStatus.CLOSED,
        "track_id": 1,
        "zone_id": "assembly",
        "start_video_time_s": 1.0,
        "end_video_time_s": 4.0,
        "start_timestamp": datetime(2026, 1, 1, 8, 0, 1, tzinfo=UTC),
        "end_timestamp": datetime(2026, 1, 1, 8, 0, 4, tzinfo=UTC),
        "timestamp_source": TimestampSource.CLI,
        "confidence": 0.8,
        "confidence_basis": "mean_person_detection_confidence",
        "rule_id": "zone_entry",
        "rule_version": "1.0",
        "params": {"debounce_frames": 3},
        "explanation": "Track 1 entered zone assembly for 3.0 s.",
        "evidence": EventEvidence(clip_path="clips/evt-1.mp4"),
    }
    payload.update(overrides)
    return Event.model_validate(payload)


def test_detection_requires_positive_area() -> None:
    from lumen.schemas import Detection

    with pytest.raises(ValidationError):
        Detection.model_validate(make_detection_bbox((10.0, 10.0, 10.0, 20.0)))
    with pytest.raises(ValidationError):
        Detection.model_validate(make_detection_bbox((10.0, 10.0, 5.0, 20.0)))


def test_detection_rejects_non_finite_coordinates() -> None:
    from lumen.schemas import Detection

    with pytest.raises(ValidationError):
        Detection.model_validate(make_detection_bbox((0.0, 0.0, float("inf"), 10.0)))


def test_detection_record_carries_frame_and_timestamp_context() -> None:
    record = DetectionRecord.model_validate(
        {
            **make_detection_bbox((10.0, 20.0, 50.0, 90.0)),
            "run_id": "run-1",
            "camera_id": "cam01",
            "frame_index": 4,
            "video_time_s": 0.8,
            "timestamp": datetime(2026, 1, 1, 8, 0, 0, 800000, tzinfo=UTC),
            "timestamp_source": TimestampSource.CLI,
        }
    )
    assert record.track_id == 1
    assert record.frame_index == 4
    assert record.timestamp_source is TimestampSource.CLI

    with pytest.raises(ValidationError):
        DetectionRecord.model_validate(
            {
                **make_detection_bbox((10.0, 20.0, 50.0, 90.0)),
                "run_id": "run-1",
                "camera_id": "cam01",
                "frame_index": 4,
                "video_time_s": 0.8,
                "timestamp": None,
                "timestamp_source": TimestampSource.CLI,
            }
        )


def test_relative_frame_has_null_wall_clock() -> None:
    frame = FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=0,
        video_time_s=0.0,
        timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
    )
    assert frame.timestamp is None
    assert frame.timestamp_source is TimestampSource.VIDEO_RELATIVE


def test_wall_clock_source_requires_timestamp() -> None:
    with pytest.raises(ValidationError):
        FrameResult(
            run_id="run-1",
            camera_id="cam01",
            frame_index=0,
            video_time_s=0.0,
            timestamp=None,
            timestamp_source=TimestampSource.CLI,
        )


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValidationError):
        FrameResult(
            run_id="run-1",
            camera_id="cam01",
            frame_index=0,
            video_time_s=0.0,
            timestamp=datetime(2026, 1, 1, 8, 0, 0),
            timestamp_source=TimestampSource.CLI,
        )


def test_event_relative_timestamps_are_explicit_nulls() -> None:
    event = make_event(
        start_timestamp=None,
        end_timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        confidence=None,
        confidence_basis="not_applicable",
    )
    assert event.start_timestamp is None
    assert event.end_timestamp is None
    assert event.review_status is ReviewStatus.PENDING


def test_event_rejects_reversed_time_range() -> None:
    with pytest.raises(ValidationError):
        make_event(start_video_time_s=5.0, end_video_time_s=4.0)


def test_event_review_requires_timestamp() -> None:
    with pytest.raises(ValidationError):
        make_event(review_status=ReviewStatus.CONFIRMED)


def test_event_round_trip() -> None:
    event = make_event()
    restored = Event.model_validate_json(event.model_dump_json())
    assert restored == event
    assert restored.review_status is ReviewStatus.PENDING


def test_event_evidence_rejects_traversal_and_absolute_paths() -> None:
    with pytest.raises(ValidationError):
        EventEvidence(clip_path="../secret.mp4")
    with pytest.raises(ValidationError):
        EventEvidence(clip_path="C:/secret.mp4")
    with pytest.raises(ValidationError):
        EventEvidence(keyframe_paths=["clips/../../secret.jpg"])


def test_zone_polygon_normalizes_closing_point() -> None:
    zone = Zone(
        id="assembly",
        name="Assembly",
        camera_id="cam01",
        resolution=(320, 240),
        polygon=[(0, 0), (100, 0), (100, 100), (0, 0)],
    )
    assert len(zone.polygon) == 3


def test_zone_rejects_degenerate_polygon() -> None:
    with pytest.raises(ValidationError):
        Zone(
            id="assembly",
            name="Assembly",
            camera_id="cam01",
            resolution=(320, 240),
            polygon=[(0, 0), (10, 10)],
        )
    with pytest.raises(ValidationError):
        Zone(
            id="assembly",
            name="Assembly",
            camera_id="cam01",
            resolution=(320, 240),
            polygon=[(-1, 0), (10, 0), (10, 10)],
        )


def test_zones_file_rejects_camera_mismatch() -> None:
    zone = Zone(
        id="assembly",
        name="Assembly",
        camera_id="cam02",
        resolution=(320, 240),
        polygon=[(0, 0), (10, 0), (10, 10)],
    )
    with pytest.raises(ValidationError):
        ZonesFile(camera_id="cam01", resolution=(320, 240), zones=[zone])


def test_workstation_profile_requires_zone_and_known_rules() -> None:
    with pytest.raises(ValidationError):
        WorkstationProfile(
            id="station-1",
            name="Station 1",
            camera_id="cam01",
            zone_ids=[],
        )
    with pytest.raises(ValidationError):
        WorkstationProfile(
            id="station-1",
            name="Station 1",
            camera_id="cam01",
            zone_ids=["assembly"],
            rule_overrides={"unknown_rule": {"threshold": 1}},
        )


def test_keypoints_require_coco17_order_and_missing_values_are_null() -> None:
    points = [
        Keypoint(name=name, x=float(index), y=float(index), visibility=0.9)
        for index, name in enumerate(COCO_KEYPOINT_NAMES)
    ]
    keypoints = Keypoints(track_id=1, points=points, model=MODEL)
    assert len(keypoints.points) == 17

    missing = [Keypoint(name=name, x=None, y=None, visibility=0.0) for name in COCO_KEYPOINT_NAMES]
    assert Keypoints(track_id=1, points=missing, model=MODEL).points[0].x is None

    with pytest.raises(ValidationError):
        Keypoints(track_id=1, points=points[:-1], model=MODEL)
    with pytest.raises(ValidationError):
        Keypoints(track_id=1, points=list(reversed(points)), model=MODEL)
    with pytest.raises(ValidationError):
        Keypoint(name="nose", x=None, y=None, visibility=0.5)


def test_run_manifest_requires_error_only_for_failed_runs() -> None:
    common = {
        "run_id": "run-1",
        "lumen_version": "0.1.0",
        "config_path": "configs/default.yaml",
        "config_hash": "a" * 64,
        "video_path": "data/raw/sample.avi",
        "camera_id": "cam01",
        "timestamp_anchor": datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC),
        "timestamp_source": TimestampSource.CLI,
        "target_fps": 5.0,
        "source_fps": 10.0,
        "source_width": 320,
        "source_height": 240,
        "processed_frames": 15,
        "duration_s": 3.0,
        "started_at": datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC),
        "finished_at": datetime(2026, 1, 1, 8, 0, 3, tzinfo=UTC),
        "device": "n/a",
        "models": [MODEL],
        "outputs": {"frames": "frames.jsonl"},
        "counts": {"frames": 15},
        "python_version": "3.11.9",
        "platform": "test",
        "seed": 42,
    }
    manifest = RunManifest(**common, status=RunStatus.COMPLETED)
    assert manifest.status is RunStatus.COMPLETED
    with pytest.raises(ValidationError):
        RunManifest(**common, status=RunStatus.FAILED)
    with pytest.raises(ValidationError):
        RunManifest(**common, status=RunStatus.COMPLETED, error="boom")


def test_movement_features_keep_unknown_values_explicit() -> None:
    record = MovementFeatures(
        run_id="run-1",
        camera_id="cam01",
        track_id=3,
        window_start_frame=10,
        window_end_frame=20,
        window_start_video_time_s=1.0,
        window_end_video_time_s=2.0,
        start_timestamp=None,
        end_timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        frame_count=5,
        pose_frame_count=0,
        visibility_coverage=None,
        normalized_keypoint_displacement=None,
        centroid_speed_px_s=12.5,
        normalized_centroid_speed=None,
        person_height_px=100.0,
        posture=Posture.UNKNOWN,
        model_info=[MODEL],
    )
    assert record.posture is Posture.UNKNOWN
    assert record.visibility_coverage is None

    with pytest.raises(ValidationError):
        MovementFeatures(
            **record.model_dump(exclude={"window_end_frame"}),
            window_end_frame=9,
        )
    with pytest.raises(ValidationError):
        MovementFeatures(
            **record.model_dump(exclude={"pose_frame_count"}),
            pose_frame_count=6,
        )
    with pytest.raises(ValidationError):
        MovementFeatures(
            **record.model_dump(
                exclude={"timestamp_source", "start_timestamp", "end_timestamp"}
            ),
            timestamp_source=TimestampSource.CLI,
        )


def test_export_schemas_is_deterministic(tmp_path: Path) -> None:
    first = export_schemas(tmp_path / "schemas")
    first_bytes = {path.name: path.read_bytes() for path in first}

    second = export_schemas(tmp_path / "schemas")
    second_bytes = {path.name: path.read_bytes() for path in second}
    assert first_bytes == second_bytes

    frame_schema = json.loads(first_bytes["frame_result.json"])
    assert frame_schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    schema_version = frame_schema["properties"]["schema_version"]
    assert schema_version["default"] == "1.5"
    assert schema_version["enum"] == ["1.0", "1.1", "1.2", "1.3", "1.4", "1.5"]
    assert "detection_record.json" in first_bytes
    assert "phone_confirmation.json" in first_bytes
    assert "worker_alias_binding.json" in first_bytes
    detection_schema = json.loads(first_bytes["detection.json"])
    assert detection_schema["properties"]["stitched_from"]["default"] is None
    phone_schema = json.loads(first_bytes["phone_confirmation.json"])
    assert phone_schema["properties"]["mode"]["enum"] == [
        "full_frame",
        "tiled",
        "hand_roi",
        "person_upper",
    ]
    assert phone_schema["properties"]["wrist"]["enum"] == ["left", "right"]
    assert phone_schema["required"] == [
        "mode",
        "person_track_id",
        "wrist",
        "hits",
        "window",
    ]
