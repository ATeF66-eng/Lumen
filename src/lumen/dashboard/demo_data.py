"""Pure Demo Mode replay data loaders and synchronized clock math (D1/D2).

Zero Streamlit imports so timeline alignment, people-count lookup, and
candidate alert windowing stay deterministic and fast to unit test.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from lumen.dashboard.data import (
    RunSource,
    artifact_path,
    load_run_config,
    recorded_ml_runs,
    run_source,
)
from lumen.demo.seed import DemoSeedSession
from lumen.demo.synthetic import DEMO_START_TIME
from lumen.demo.templates import severity_for_event
from lumen.schemas import Event, ReviewStatus
from lumen.storage import EventFilter, Repository, StoredRun

DEFAULT_DEMO_SESSION_PATH = Path("outputs/demo_seed/demo_session.json")


@dataclass(frozen=True)
class DemoTimelineEvent:
    """Event projected onto the shared Demo Mode replay timeline."""

    event: Event
    display_name: str
    area: str
    severity: str
    clock_start_s: float
    clock_end_s: float


@dataclass(frozen=True)
class DemoWallTile:
    """Synchronized camera tile payload built from a persisted pipeline run."""

    camera_id: str
    display_name: str
    area: str
    run_id: str
    stored_run: StoredRun
    annotated_video_path: Path | None
    duration_s: float
    loop_length_s: float
    offset_s: float
    used_synthetic_fallback: bool
    people_timeline: tuple[tuple[float, int], ...]
    events: tuple[DemoTimelineEvent, ...]


@dataclass(frozen=True)
class TileClockState:
    """Evaluated per-tile state at a specific shared demo clock position."""

    clock_s: float
    local_video_s: float | None
    active: bool
    people_count: int
    status_label: str
    status_tone: str
    last_event: DemoTimelineEvent | None


def load_demo_session(session_path: Path | None = None) -> DemoSeedSession | None:
    """Load ``demo_session.json`` when present and valid; return ``None`` otherwise."""
    target = session_path or DEFAULT_DEMO_SESSION_PATH
    if not target.is_file():
        return None
    try:
        return DemoSeedSession.model_validate_json(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_people_timeline(frames_path: Path | None) -> tuple[tuple[float, int], ...]:
    """Extract sorted ``(video_time_s, person_count)`` pairs from ``frames.jsonl``."""
    if frames_path is None or not frames_path.is_file():
        return ()
    points: list[tuple[float, int]] = []
    try:
        with frames_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                video_time = record.get("video_time_s")
                detections = record.get("detections")
                if isinstance(video_time, bool) or not isinstance(video_time, (int, float)):
                    continue
                if not isinstance(detections, list):
                    continue
                count = sum(
                    1
                    for det in detections
                    if isinstance(det, dict) and det.get("class_name") == "person"
                )
                points.append((float(video_time), count))
    except OSError:
        return ()
    points.sort(key=lambda item: item[0])
    return tuple(points)


def resolve_local_video_time(
    clock_s: float,
    *,
    offset_s: float,
    loop_length_s: float,
    loop: bool = True,
) -> float | None:
    """Map shared demo ``clock_s`` onto a tile's local clip time, or ``None`` before offset."""
    if clock_s < offset_s:
        return None
    elapsed = clock_s - offset_s
    if loop_length_s <= 0.0:
        return 0.0
    if loop:
        return elapsed % loop_length_s
    return min(elapsed, loop_length_s)


def tile_state_at_clock(
    tile: DemoWallTile,
    clock_s: float,
    *,
    loop: bool = True,
) -> TileClockState:
    """Evaluate a camera tile's people count, status chip, and last event at ``clock_s``."""
    local_s = resolve_local_video_time(
        clock_s,
        offset_s=tile.offset_s,
        loop_length_s=tile.loop_length_s,
        loop=loop,
    )
    if local_s is None:
        return TileClockState(
            clock_s=clock_s,
            local_video_s=None,
            active=False,
            people_count=0,
            status_label=f"Starts at +{tile.offset_s:.1f}s",
            status_tone="neutral",
            last_event=None,
        )

    people_count = 0
    if tile.people_timeline:
        times = [point[0] for point in tile.people_timeline]
        idx = bisect_right(times, local_s) - 1
        if idx >= 0:
            people_count = tile.people_timeline[idx][1]

    last_event: DemoTimelineEvent | None = None
    active_high = False
    active_candidate = False
    for item in tile.events:
        if item.event.start_video_time_s <= local_s:
            last_event = item
            if local_s <= item.event.end_video_time_s + 0.5:
                if item.severity == "high":
                    active_high = True
                else:
                    active_candidate = True

    if active_high:
        status_label, status_tone = "Restricted / High alert", "critical"
    elif active_candidate:
        status_label, status_tone = "Candidate active", "warning"
    else:
        status_label, status_tone = "Monitoring", "success"

    return TileClockState(
        clock_s=clock_s,
        local_video_s=local_s,
        active=True,
        people_count=people_count,
        status_label=status_label,
        status_tone=status_tone,
        last_event=last_event,
    )


def _tile_from_run(
    repository: Repository,
    run: StoredRun,
    *,
    display_name: str,
    area: str,
    loop_length_s: float,
    offset_s: float,
    used_synthetic_fallback: bool,
) -> DemoWallTile:
    events, _ = repository.list_events(EventFilter(run_id=run.manifest.run_id, limit=200))
    ordered_events = sorted(
        events,
        key=lambda ev: (ev.start_video_time_s, ev.event_id),
    )
    projected = tuple(
        DemoTimelineEvent(
            event=event,
            display_name=display_name,
            area=area,
            severity=severity_for_event(event.event_type),
            clock_start_s=offset_s + event.start_video_time_s,
            clock_end_s=offset_s + event.end_video_time_s,
        )
        for event in ordered_events
    )
    frames_path = artifact_path(run, run.manifest.outputs.get("frames"))
    try:
        annotated = artifact_path(run, run.manifest.outputs.get("annotated_video"))
    except (OSError, RuntimeError, ValueError):
        annotated = None
    duration = max(run.manifest.duration_s, loop_length_s, 1.0)
    return DemoWallTile(
        camera_id=run.manifest.camera_id,
        display_name=display_name,
        area=area,
        run_id=run.manifest.run_id,
        stored_run=run,
        annotated_video_path=annotated,
        duration_s=duration,
        loop_length_s=loop_length_s if loop_length_s > 0 else duration,
        offset_s=offset_s,
        used_synthetic_fallback=used_synthetic_fallback,
        people_timeline=read_people_timeline(frames_path),
        events=projected,
    )


def wall_source(tile: DemoWallTile) -> RunSource:
    """Use the replay session's explicit synthetic-source flag when supplied."""
    if tile.used_synthetic_fallback:
        return RunSource.ILLUSTRATIVE
    return run_source(tile.stored_run)


def wall_summary(tiles: list[DemoWallTile]) -> tuple[int, int, str]:
    """Count visible cameras and runs separately and describe their provenance."""
    sources = {wall_source(tile) for tile in tiles}
    if sources == {RunSource.RECORDED_ML}:
        label = RunSource.RECORDED_ML.value
    elif sources == {RunSource.ILLUSTRATIVE}:
        label = "Illustrative content"
    elif len(sources) == 1:
        label = next(iter(sources)).value
    else:
        label = "Mixed sources" if sources else "No sources"
    return len({tile.camera_id for tile in tiles}), len({tile.run_id for tile in tiles}), label


def load_demo_wall_tiles(
    repository: Repository,
    *,
    session_path: Path | None = None,
    max_tiles: int = 6,
    allow_repository_fallback: bool = True,
    recorded_presentation: bool = False,
) -> tuple[DemoSeedSession | None, list[DemoWallTile]]:
    """Load camera wall tiles from ``demo_session.json`` or recent repository runs.

    Public demonstration pages disable the repository fallback: when the session
    index is missing or invalid they must show an empty state instead of exposing
    arbitrary operational runs.
    """
    session = None if recorded_presentation else load_demo_session(session_path)
    tiles: list[DemoWallTile] = []

    if session is not None:
        for camera in session.cameras[:max_tiles]:
            run = repository.get_run(camera.run_id)
            if run is None:
                continue
            tiles.append(
                _tile_from_run(
                    repository,
                    run,
                    display_name=camera.display_name,
                    area=camera.area,
                    loop_length_s=camera.loop_length_s,
                    offset_s=camera.offset_s,
                    used_synthetic_fallback=camera.used_synthetic_fallback,
                )
            )
        if tiles:
            return session, tiles

    if not allow_repository_fallback:
        return session, []

    runs = repository.list_runs(limit=200 if recorded_presentation else max_tiles)
    if recorded_presentation:
        runs = [
            run for run in recorded_ml_runs(runs)
            if artifact_path(run, run.manifest.outputs.get("annotated_video")) is not None
        ][:max_tiles]
    for idx, run in enumerate(runs):
        cfg = load_run_config(run)
        display_name = (
            f"Recorded analysis {idx + 1}" if recorded_presentation
            else (cfg.camera.name if cfg is not None else run.manifest.camera_id)
        )
        area = (
            cfg.camera.location
            if cfg is not None and cfg.camera.location
            else ("Recorded video" if recorded_presentation else f"Recorded Run #{idx + 1}")
        )
        duration = max(run.manifest.duration_s, 10.0)
        tiles.append(
            _tile_from_run(
                repository,
                run,
                display_name=display_name,
                area=area,
                loop_length_s=duration,
                offset_s=0.0,
                used_synthetic_fallback=run_source(run) is RunSource.ILLUSTRATIVE,
            )
        )
    return session, tiles


def timeline_anchor(session: DemoSeedSession | None) -> datetime:
    """Return the shared UTC start timestamp for formatting demo clock time."""
    if session is not None:
        return session.timeline_start
    return DEMO_START_TIME


def format_demo_clock(session: DemoSeedSession | None, clock_s: float) -> str:
    """Format shared clock offset as ``HH:MM:SS UTC (+Xs)``."""
    wall = timeline_anchor(session) + timedelta(seconds=max(0.0, clock_s))
    return f"{wall.strftime('%Y-%m-%d %H:%M:%S')} UTC (+{clock_s:.1f}s)"


def events_up_to_clock(
    tiles: list[DemoWallTile],
    clock_s: float,
    *,
    only_pending: bool = False,
) -> list[DemoTimelineEvent]:
    """Return all candidate events across ``tiles`` whose aligned start <= ``clock_s``."""
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    collected = [
        item
        for tile in tiles
        for item in tile.events
        if item.clock_start_s <= clock_s
        and (not only_pending or item.event.review_status is ReviewStatus.PENDING)
    ]
    collected.sort(
        key=lambda item: (
            -item.clock_start_s,
            severity_rank.get(item.severity, 3),
            item.event.event_id,
        )
    )
    return collected


def newly_triggered_events(
    tiles: list[DemoWallTile],
    *,
    seen_event_ids: set[str],
    clock_s: float,
) -> list[DemoTimelineEvent]:
    """Return chronological events whose ``clock_start_s <= clock_s`` and are not yet seen."""
    triggered = [
        item
        for tile in tiles
        for item in tile.events
        if item.clock_start_s <= clock_s and item.event.event_id not in seen_event_ids
    ]
    triggered.sort(key=lambda item: (item.clock_start_s, item.event.event_id))
    return triggered
