"""Builders shared by storage, API, and CLI tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from lumen.schemas import (
    Event,
    EventEvidence,
    EventType,
    ModelInfo,
    ReviewStatus,
    RunManifest,
    RunStatus,
    TimestampSource,
)
from lumen.storage import Repository

UTC_START = datetime(2026, 5, 1, 8, 0, tzinfo=UTC)


def make_manifest(
    *,
    run_id: str = "run-1",
    camera_id: str = "cam01",
    started_at: datetime = UTC_START,
    status: RunStatus = RunStatus.COMPLETED,
    recorded_ml: bool = False,
) -> RunManifest:
    """Build a complete manifest for persistence tests."""
    return RunManifest(
        run_id=run_id,
        lumen_version="0.1.0",
        git_commit=None,
        git_dirty=False,
        config_path="configs/default.yaml",
        config_hash="a" * 64,
        video_path="data/raw/sample.mp4",
        camera_id=camera_id,
        timestamp_anchor=started_at,
        timestamp_source=TimestampSource.CLI if recorded_ml else TimestampSource.SYNTHETIC,
        target_fps=5.0,
        source_fps=10.0,
        source_width=320,
        source_height=240,
        processed_frames=10,
        duration_s=2.0,
        started_at=started_at,
        finished_at=started_at + timedelta(seconds=2),
        device="cpu",
        models=[ModelInfo(name="yolo11n.pt", backend="ultralytics", device="cpu")] if recorded_ml else [],
        outputs={},
        counts={"events": 0},
        status=status,
        error=None,
        python_version="3.11.9",
        platform="test",
        seed=42,
    )


def make_event(
    *,
    event_id: str = "event-1",
    run_id: str = "run-1",
    camera_id: str = "cam01",
    event_type: EventType = EventType.ZONE_ENTRY,
    zone_id: str | None = "zone-a",
    track_id: int | None = 1,
    start_timestamp: datetime | None = UTC_START,
    duration_s: float = 10.0,
    confidence: float | None = 0.9,
    review_status: ReviewStatus = ReviewStatus.PENDING,
    reviewed_at: datetime | None = None,
    clip_path: str | None = None,
    keyframe_paths: tuple[str, ...] = (),
) -> Event:
    """Build a closed candidate event with explicit provenance."""
    if start_timestamp is None:
        end_timestamp = None
        timestamp_source = TimestampSource.VIDEO_RELATIVE
    else:
        end_timestamp = start_timestamp + timedelta(seconds=duration_s)
        timestamp_source = TimestampSource.SYNTHETIC
    return Event(
        event_id=event_id,
        run_id=run_id,
        camera_id=camera_id,
        event_type=event_type,
        track_id=track_id,
        zone_id=zone_id,
        start_video_time_s=0.0,
        end_video_time_s=duration_s,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        timestamp_source=timestamp_source,
        confidence=confidence,
        confidence_basis="rule streak and track association",
        rule_id="zone_entry",
        rule_version="1.0",
        params={"min_streak": 3},
        explanation="Person foot point remained inside the zone.",
        evidence=EventEvidence(
            clip_path=clip_path,
            keyframe_paths=list(keyframe_paths),
            start_frame=0,
            end_frame=10,
            frame_count=11 if clip_path is not None else None,
            notes=[],
        ),
        review_status=review_status,
        review_note=None,
        reviewed_at=reviewed_at,
        model_info=[],
        created_at=start_timestamp or UTC_START,
    )


def write_evidence_files(run_dir: Path, event: Event) -> None:
    """Write placeholder clip and keyframe files for an event."""
    for relative in [event.evidence.clip_path, *event.evidence.keyframe_paths]:
        if relative is None:
            continue
        path = run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"lumen-evidence")


def seed_run(
    repository: Repository,
    run_dir: Path,
    events: list[Event],
    *,
    run_id: str = "run-1",
    camera_id: str = "cam01",
    status: RunStatus = RunStatus.COMPLETED,
    recorded_ml: bool = False,
) -> None:
    """Persist a run, its events, and placeholder evidence files."""
    for event in events:
        write_evidence_files(run_dir, event)
    repository.save_run(
        make_manifest(run_id=run_id, camera_id=camera_id, status=status, recorded_ml=recorded_ml),
        run_dir,
        events=events,
    )
