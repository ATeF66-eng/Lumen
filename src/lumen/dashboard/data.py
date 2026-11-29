"""Pure helpers for the Streamlit review dashboard.

The dashboard reads the shared repository directly (D-007). These helpers keep formatting,
artifact-path checks, and run health calculations testable without starting Streamlit.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lumen.schemas import Event, ReviewStatus
from lumen.storage import EventFilter, Repository, StoredRun


@dataclass(frozen=True)
class LatencySummary:
    """Frame-processing latency derived from a run's frames.jsonl."""

    frame_count: int
    p50_ms: float | None
    p95_ms: float | None


def format_confidence(value: float | None) -> str:
    """Render a confidence without inventing a value when it is null."""
    return "n/a" if value is None else f"{value:.2f}"


def format_wall_clock(value: datetime | None) -> str:
    """Render a UTC timestamp, or ``n/a`` when the source had no trusted clock."""
    if value is None:
        return "n/a"
    return value.strftime("%Y-%m-%d %H:%M:%S UTC")


def event_time_label(event: Event) -> str:
    """Use wall-clock time when available, otherwise the video-relative start."""
    if event.start_timestamp is not None:
        return format_wall_clock(event.start_timestamp)
    return f"video {event.start_video_time_s:.1f}s"


def event_label(event: Event) -> str:
    """Compact label for the event selector."""
    track = "no track" if event.track_id is None else f"track {event.track_id}"
    return (
        f"{event.start_video_time_s:6.1f}s | {event.event_type.value} | "
        f"{track} | {event.review_status.value}"
    )


def run_label(run: StoredRun) -> str:
    """Compact label for the run selector."""
    manifest = run.manifest
    return (
        f"{format_wall_clock(manifest.started_at)} | {manifest.run_id} | "
        f"{manifest.camera_id} | {manifest.status.value}"
    )


def safe_artifact(root: Path, relative: str | None) -> Path | None:
    """Resolve an artifact under a run root, rejecting absolute or traversal paths."""
    if not relative:
        return None
    candidate = Path(relative)
    if candidate.is_absolute():
        return None
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if resolved == resolved_root or not resolved.is_relative_to(resolved_root):
        return None
    return resolved if resolved.is_file() else None


def artifact_path(run: StoredRun, relative: str | None) -> Path | None:
    """Resolve a manifest-relative artifact for one stored run."""
    return safe_artifact(run.output_dir, relative)


def run_processing_fps(run: StoredRun) -> float | None:
    """Frames processed per wall-clock second for a completed run."""
    manifest = run.manifest
    elapsed = (manifest.finished_at - manifest.started_at).total_seconds()
    if elapsed <= 0.0 or manifest.processed_frames <= 0:
        return None
    return manifest.processed_frames / elapsed


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def frame_latency_summary(frames_path: Path | None) -> LatencySummary:
    """Read processing_ms values from frames.jsonl and return count, p50, and p95."""
    if frames_path is None:
        return LatencySummary(0, None, None)
    values: list[float] = []
    try:
        with frames_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                value = record.get("processing_ms") if isinstance(record, dict) else None
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                numeric = float(value)
                if math.isfinite(numeric) and numeric >= 0.0:
                    values.append(numeric)
    except OSError:
        return LatencySummary(0, None, None)
    if not values:
        return LatencySummary(0, None, None)
    return LatencySummary(
        frame_count=len(values),
        p50_ms=_percentile(values, 0.50),
        p95_ms=_percentile(values, 0.95),
    )


def review_counts(
    repository: Repository,
    *,
    run_id: str | None = None,
) -> dict[ReviewStatus, int]:
    """Count events by review status, optionally for one run."""
    counts: dict[ReviewStatus, int] = {}
    for status in ReviewStatus:
        _, total = repository.list_events(
            EventFilter(run_id=run_id, review_status=status, limit=1)
        )
        counts[status] = total
    return counts
