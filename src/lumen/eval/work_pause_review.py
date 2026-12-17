"""Save offline bench-pause candidates to Lumen's standard local review queue."""

from __future__ import annotations

import hashlib
import platform
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from lumen import __version__
from lumen.eval.work_pause_video import render_work_pause_replay
from lumen.ingestion.video import read_video_metadata
from lumen.pipeline.manifest import get_git_state, write_manifest
from lumen.pipeline.writers import JsonlWriter
from lumen.schemas import (
    Event,
    EventEvidence,
    EventType,
    RunManifest,
    RunStatus,
    TimestampSource,
    utcnow,
)
from lumen.storage import Repository


def save_work_pause_review(
    video: Path,
    config_path: Path,
    report: dict,
    directory: Path,
    *,
    pose_weights: Path,
    device: str,
    started_at: datetime,
) -> dict[str, str]:
    """Create a local review run with one evidence clip per detected pause."""
    directory = directory.resolve()
    run_id = f"work-pauses-{uuid4().hex[:12]}"
    run_dir = directory / run_id
    run_dir.mkdir(parents=True)
    config = report["config"]
    source = read_video_metadata(video)
    camera = config["camera_id"]
    events = []
    writer = JsonlWriter(run_dir / "events.jsonl")
    try:
        for number, pause in enumerate(report["pauses"], start=1):
            event_id = f"{run_id}-{number}"
            clip = f"clips/{event_id}.mp4"
            start_s, end_s = pause["start_s"], pause["end_s"]
            render_work_pause_replay(
                video,
                report,
                run_dir / clip,
                include_reference=False,
                clip_window=(max(report["start_s"], start_s - 2), min(report["end_s"], end_s + 2)),
            )
            event = Event(
                event_id=event_id,
                run_id=run_id,
                camera_id=camera,
                event_type=EventType.INACTIVITY_CANDIDATE,
                workstation_id=config["workstation_id"],
                start_video_time_s=start_s,
                end_video_time_s=end_s,
                timestamp_source=TimestampSource.VIDEO_RELATIVE,
                confidence_basis="not_applicable",
                rule_id="assembly_work_pause",
                rule_version="1.0",
                params={
                    "detected_at_s": pause["detected_at_s"],
                    "duration_s": round(end_s - start_s, 3),
                    "minimum_pause_s": config["minimum_pause_s"],
                    "pose_weights": pose_weights.name,
                },
                explanation="Low wrist and work-surface movement during a visible assembly window.",
                evidence=EventEvidence(clip_path=clip),
            )
            writer.write(event)
            events.append(event)
    finally:
        writer.close()
    git_commit, git_dirty = get_git_state()
    manifest = RunManifest(
        run_id=run_id,
        lumen_version=__version__,
        git_commit=git_commit,
        git_dirty=git_dirty,
        config_path=config_path.resolve().as_posix(),
        config_hash=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        video_path=video.resolve().as_posix(),
        camera_id=camera,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        target_fps=report["analysis_fps"],
        source_fps=source.fps,
        source_width=source.width,
        source_height=source.height,
        processed_frames=len(report["samples"]),
        duration_s=source.duration_s,
        started_at=started_at,
        finished_at=utcnow(),
        device=device or "auto",
        outputs={"events": "events.jsonl"},
        counts={"events": len(events), "evidence_clips": len(events)},
        status=RunStatus.COMPLETED,
        python_version=platform.python_version(),
        platform=platform.platform(),
        seed=0,
    )
    write_manifest(run_dir / "manifest.json", manifest)
    database = directory / "lumen.db"
    repository = Repository.from_url(f"sqlite:///{database.as_posix()}")
    try:
        repository.initialize()
        repository.save_run(manifest, run_dir, events=events)
    finally:
        repository.dispose()
    return {"run_id": run_id, "database": database.as_posix(), "run_directory": run_dir.as_posix()}
