"""Offline demo end-to-end tests and zone-edit acceptance."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import pytest
import yaml

from lumen.config import get_settings, load_config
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


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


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
    assert run.event_count == 3
    assert run.events_path is not None
    assert run.events_path.exists()

    events = read_events(run.events_path)
    assert len(events) == 3
    events_by_type = {event.event_type: event for event in events}
    assert set(events_by_type) == {
        EventType.ZONE_ENTRY,
        EventType.POSSIBLE_PHONE_USE,
        EventType.UNEXPECTED_ABSENCE,
    }
    assert EventType.INACTIVITY_CANDIDATE not in events_by_type

    zone_event = events_by_type[EventType.ZONE_ENTRY]
    assert zone_event.event_status is EventStatus.CLOSED
    assert zone_event.track_id == 1
    assert zone_event.zone_id == "assembly_station"
    assert zone_event.timestamp_source is TimestampSource.SYNTHETIC
    assert zone_event.review_status is ReviewStatus.PENDING
    assert zone_event.start_timestamp is not None
    assert zone_event.start_timestamp.hour == 8
    assert zone_event.start_video_time_s == pytest.approx(3.4)
    assert zone_event.end_video_time_s == pytest.approx(16.0)

    phone_event = events_by_type[EventType.POSSIBLE_PHONE_USE]
    assert phone_event.event_status is EventStatus.CLOSED
    assert phone_event.track_id == 1
    assert phone_event.confidence is not None
    assert phone_event.confidence_basis == "mean_min_person_phone_detection_confidence"
    assert phone_event.params["persistence_s"] == pytest.approx(3.0)
    assert phone_event.params["normalized_distance"] < 0.35
    assert phone_event.params["detection_mode"] == "full_frame"
    assert phone_event.params["confirmation_hits"] == 5
    assert phone_event.params["confirmation_window"] == 5
    assert phone_event.params["phone_height_person_ratio"] > 0.0
    assert phone_event.start_video_time_s == pytest.approx(8.4)
    assert phone_event.end_video_time_s == pytest.approx(11.8)

    absence_event = events_by_type[EventType.UNEXPECTED_ABSENCE]
    assert absence_event.event_status is EventStatus.OPEN_AT_END
    assert absence_event.track_id is None
    assert absence_event.workstation_id == "station_a"
    assert absence_event.confidence is None
    assert absence_event.confidence_basis == "not_applicable"
    assert absence_event.start_video_time_s == pytest.approx(16.2)
    assert absence_event.end_video_time_s == pytest.approx(23.8)

    for event in events:
        assert event.evidence.clip_path is not None
        assert (run.output_dir / event.evidence.clip_path).exists()
        assert event.evidence.keyframe_paths
        assert all((run.output_dir / path).exists() for path in event.evidence.keyframe_paths)
        assert event.evidence.frame_count is not None and event.evidence.frame_count > 0

    manifest = RunManifest.model_validate_json(run.manifest_path.read_text(encoding="utf-8"))
    assert manifest.status is RunStatus.COMPLETED
    assert manifest.timestamp_source is TimestampSource.SYNTHETIC
    assert manifest.outputs["events"] == "events.jsonl"
    assert manifest.outputs["clips"] == "clips"
    assert manifest.outputs["features"] == "features.jsonl"
    assert manifest.counts["events"] == 3
    assert manifest.counts["evidence_clips"] == 3
    assert manifest.counts["phones"] > 0
    assert manifest.counts["keyframes"] >= 3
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

    clip = run.output_dir / zone_event.evidence.clip_path
    capture = cv2.VideoCapture(str(clip))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5.0, abs=0.1)
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == zone_event.evidence.frame_count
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
    assert total == 3
    assert {event.event_id for event in persisted} == {event.event_id for event in events}
    clip_record = repository.get_clip(zone_event.event_id)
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
    assert result.run.event_count == 3


def test_demo_without_a_trusted_clock_skips_absence(tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    render_source_video(source_video)
    payload = load_config(DEMO_CONFIG).config.model_dump(mode="json")
    payload["output"]["write_db"] = False
    payload["context"] = {
        "zones_file": str(ROOT / "configs" / "zones" / "demo.yaml"),
        "workstation_files": [str(ROOT / "configs" / "workstations" / "demo.yaml")],
    }
    config_path = tmp_path / "demo-relative.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    result = run_ingestion(
        video_path=source_video,
        camera_id="demo-cam",
        loaded_config=loaded,
        output_dir=tmp_path / "relative",
        run_id="demo-relative",
        probe_container=False,
        detector=FakeDetector(build_detection_script()),
        tracker=FakeTracker(),
    )

    events = read_events(result.events_path)  # type: ignore[arg-type]
    event_types = {event.event_type for event in events}
    assert EventType.UNEXPECTED_ABSENCE not in event_types
    assert EventType.ZONE_ENTRY in event_types
    assert EventType.POSSIBLE_PHONE_USE in event_types
    assert all(event.timestamp_source is TimestampSource.VIDEO_RELATIVE for event in events)
    assert all(event.start_timestamp is None for event in events)


def test_demo_emits_inactivity_when_the_profile_allows_it(tmp_path: Path) -> None:
    source_video = tmp_path / "source.mp4"
    render_source_video(source_video)
    payload = load_config(DEMO_CONFIG).config.model_dump(mode="json")
    payload["output"]["write_db"] = False

    workstation_payload = yaml.safe_load(
        (ROOT / "configs" / "workstations" / "demo.yaml").read_text(encoding="utf-8")
    )
    workstation_payload["stationary_task"] = False
    workstation_payload["allowed_wait"] = False
    workstation_path = tmp_path / "workstation.yaml"
    workstation_path.write_text(
        yaml.safe_dump(workstation_payload, sort_keys=False), encoding="utf-8"
    )
    payload["context"] = {
        "zones_file": str(ROOT / "configs" / "zones" / "demo.yaml"),
        "workstation_files": [str(workstation_path)],
    }
    config_path = tmp_path / "eligible.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)
    anchor = TimestampAnchor(wall_clock=DEMO_START_TIME, source=TimestampSource.SYNTHETIC)

    result = run_ingestion(
        video_path=source_video,
        camera_id="demo-cam",
        loaded_config=loaded,
        timestamp_anchor=anchor,
        output_dir=tmp_path / "eligible",
        run_id="demo-eligible",
        max_frames=90,
        probe_container=False,
        detector=FakeDetector(build_detection_script()),
        tracker=FakeTracker(),
    )

    events = read_events(result.events_path)  # type: ignore[arg-type]
    inactivity = [
        event for event in events if event.event_type is EventType.INACTIVITY_CANDIDATE
    ]
    assert len(inactivity) == 1
    event = inactivity[0]
    assert event.track_id == 1
    assert event.workstation_id == "station_a"
    assert event.confidence is None
    assert event.confidence_basis == "not_applicable"
    assert event.params["stationary_task"] is False
    assert event.params["allowed_wait"] is False
    assert event.start_video_time_s == pytest.approx(8.2)
    assert event.end_video_time_s == pytest.approx(15.0)
    assert event.evidence.clip_path is not None
    assert (result.output_dir / event.evidence.clip_path).exists()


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
    assert len(inside_events) == 2
    assert len(outside_events) == 1
    assert {event.event_type for event in inside_events} == {
        EventType.ZONE_ENTRY,
        EventType.POSSIBLE_PHONE_USE,
    }
    assert {event.event_type for event in outside_events} == {
        EventType.POSSIBLE_PHONE_USE,
    }
