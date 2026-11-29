"""Offline demo end-to-end tests and zone-edit acceptance."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest
import yaml

from lumen.config import load_config
from lumen.context.zones import write_zones_file
from lumen.demo import DEMO_START_TIME, DemoError, build_detection_script, run_demo
from lumen.demo.synthetic import render_source_video
from lumen.ingestion.camera import TimestampAnchor
from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    Event,
    EventStatus,
    EventType,
    MovementFeatures,
    Posture,
    ReviewStatus,
    RunManifest,
    RunStatus,
    TimestampSource,
    Zone,
    ZoneKind,
    ZonesFile,
)
from lumen.storage import Repository

ROOT = Path(__file__).resolve().parents[1]
DEMO_CONFIG = ROOT / "configs" / "demo.yaml"


def read_events(path: Path) -> list[Event]:
    return [
        Event.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def read_features(path: Path) -> list[MovementFeatures]:
    return [
        MovementFeatures.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_demo_runs_offline_and_produces_reviewable_evidence(
    tmp_path: Path, repository: Repository
) -> None:
    result = run_demo(config_path=DEMO_CONFIG, output_dir=tmp_path / "demo", repository=repository)
    run = result.run

    assert result.source_video.exists()
    assert run.processed_frames == 120
    assert run.event_count == 1
    assert run.events_path is not None
    assert run.events_path.exists()

    events = read_events(run.events_path)
    assert len(events) == 1
    event = events[0]
    assert event.event_type is EventType.ZONE_ENTRY
    assert event.event_status is EventStatus.CLOSED
    assert event.track_id == 1
    assert event.zone_id == "assembly_station"
    assert event.timestamp_source is TimestampSource.SYNTHETIC
    assert event.review_status is ReviewStatus.PENDING
    assert event.start_timestamp is not None
    assert event.start_timestamp.hour == 8
    assert event.evidence.clip_path is not None
    clip = run.output_dir / event.evidence.clip_path
    assert clip.exists()
    assert event.evidence.keyframe_paths
    assert all((run.output_dir / path).exists() for path in event.evidence.keyframe_paths)
    assert event.evidence.frame_count is not None and event.evidence.frame_count > 0

    manifest = RunManifest.model_validate_json(run.manifest_path.read_text(encoding="utf-8"))
    assert manifest.status is RunStatus.COMPLETED
    assert manifest.timestamp_source is TimestampSource.SYNTHETIC
    assert manifest.outputs["events"] == "events.jsonl"
    assert manifest.outputs["clips"] == "clips"
    assert manifest.outputs["features"] == "features.jsonl"
    assert manifest.counts["events"] == 1
    assert manifest.counts["evidence_clips"] == 1
    assert manifest.counts["phones"] > 0
    assert manifest.counts["keyframes"] >= 1
    assert manifest.counts["poses"] > 0
    assert manifest.counts["feature_windows"] > 0
    assert [model.name for model in manifest.models] == [
        "fake-detector",
        "fake-tracker",
        "fake-pose",
    ]

    assert run.features_path is not None
    feature_records = read_features(run.features_path)
    assert len(feature_records) == manifest.counts["feature_windows"]
    assert all(record.pose_frame_count > 0 for record in feature_records)
    assert all(record.posture is Posture.STANDING for record in feature_records)
    assert all(record.timestamp_source is TimestampSource.SYNTHETIC for record in feature_records)
    assert all(record.start_timestamp is not None for record in feature_records)

    capture = cv2.VideoCapture(str(clip))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5.0, abs=0.1)
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == event.evidence.frame_count
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 360
    finally:
        capture.release()

    assert run.annotated_video_path is not None
    assert run.annotated_video_path.exists()
    detection_lines = (run.output_dir / "detections.jsonl").read_text(encoding="utf-8")
    assert '"class_name":"cell phone"' in detection_lines

    stored = repository.get_run("demo")
    assert stored is not None
    assert stored.manifest.run_id == "demo"
    persisted, total = repository.list_events()
    assert total == 1
    assert persisted[0].event_id == event.event_id
    clip_record = repository.get_clip(event.event_id)
    assert clip_record is not None
    assert repository.resolve_clip_path(clip_record) == clip


def test_demo_refuses_to_replace_a_non_empty_directory(
    tmp_path: Path, repository: Repository
) -> None:
    output_dir = tmp_path / "demo"
    output_dir.mkdir()
    marker = output_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(DemoError, match="not empty"):
        run_demo(config_path=DEMO_CONFIG, output_dir=output_dir, repository=repository)
    assert marker.exists()

    result = run_demo(
        config_path=DEMO_CONFIG, output_dir=output_dir, force=True, repository=repository
    )
    assert not marker.exists()
    assert result.run.event_count == 1


def test_editing_zone_yaml_changes_events_without_model_change(tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    render_source_video(source_video)
    demo_config = load_config(DEMO_CONFIG)
    base_payload = demo_config.config.model_dump(mode="json")
    base_payload["output"]["write_db"] = False

    inside_zone = Zone(
        id="assembly_station",
        name="Assembly station A",
        camera_id="demo-cam",
        resolution=(640, 360),
        polygon=[(360, 120), (600, 120), (600, 340), (360, 340)],
        kind=ZoneKind.STATION,
    )
    outside_zone = Zone(
        id="assembly_station",
        name="Assembly station A",
        camera_id="demo-cam",
        resolution=(640, 360),
        polygon=[(10, 10), (100, 10), (100, 100), (10, 100)],
        kind=ZoneKind.STATION,
    )

    loaded_configs = []
    for name, zone in (("inside", inside_zone), ("outside", outside_zone)):
        zones_path = tmp_path / f"{name}_zones.yaml"
        write_zones_file(
            zones_path,
            ZonesFile(camera_id="demo-cam", resolution=(640, 360), zones=[zone]),
        )
        payload = dict(base_payload)
        payload["context"] = {"zones_file": str(zones_path), "workstation_files": []}
        config_path = tmp_path / f"{name}.yaml"
        config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        loaded_configs.append(load_config(config_path))

    assert loaded_configs[0].config.perception == loaded_configs[1].config.perception
    assert loaded_configs[0].config_hash != loaded_configs[1].config_hash

    anchor = TimestampAnchor(wall_clock=DEMO_START_TIME, source=TimestampSource.SYNTHETIC)
    results = []
    for loaded, name in zip(loaded_configs, ("inside", "outside"), strict=True):
        results.append(
            run_ingestion(
                video_path=source_video,
                camera_id="demo-cam",
                loaded_config=loaded,
                timestamp_anchor=anchor,
                output_dir=tmp_path / name,
                run_id=name,
                max_frames=80,
                probe_container=False,
                detector=FakeDetector(build_detection_script()),
                tracker=FakeTracker(),
            )
        )

    inside_events = read_events(results[0].events_path)  # type: ignore[arg-type]
    outside_events = read_events(results[1].events_path)  # type: ignore[arg-type]
    assert len(inside_events) == 1
    assert inside_events[0].event_type is EventType.ZONE_ENTRY
    assert outside_events == []
