"""Pure helpers for the Streamlit multi-page Lumen dashboard.

The dashboard reads the shared repository and run artifacts directly (D-007).
These helpers keep formatting, artifact-path validation, JSONL parsing, and
configuration discovery testable without starting Streamlit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import yaml
from pydantic import ValidationError

from lumen.config import AppConfig
from lumen.context.zones import ZoneError, read_zones_file
from lumen.dashboard.i18n import own
from lumen.eval.runtime import RuntimeEvaluation, evaluate_runtime
from lumen.schemas import (
    DetectionRecord,
    Event,
    EventType,
    MovementFeatures,
    ReviewStatus,
    RunStatus,
    TimestampSource,
    WorkstationProfile,
    ZonesFile,
)
from lumen.storage import EventFilter, Repository, StoredRun

REVIEW_STATUS_TONES: dict[ReviewStatus, str] = {
    ReviewStatus.PENDING: "warning",
    ReviewStatus.CONFIRMED: "success",
    ReviewStatus.DISMISSED: "critical",
    ReviewStatus.UNCERTAIN: "info",
}

REVIEW_STATUS_LABELS: dict[ReviewStatus, str] = {
    ReviewStatus.PENDING: "Pending review",
    ReviewStatus.CONFIRMED: "Confirmed",
    ReviewStatus.DISMISSED: "Dismissed",
    ReviewStatus.UNCERTAIN: "Uncertain",
}

OVERVIEW_REVIEW_TARGET_KEY = "overview_review_target"

TIMESTAMP_SOURCE_LABELS = {
    TimestampSource.CLI: "Provided recording time",
    TimestampSource.CONTAINER_METADATA: "Video file metadata",
    TimestampSource.VIDEO_RELATIVE: "Video-relative time",
    TimestampSource.SYNTHETIC: "Illustrative timeline",
}


class RunSource(StrEnum):
    RECORDED_ML = "Recorded ML analysis"
    RECORDED_REHEARSAL = "Recorded ML rehearsal"
    ILLUSTRATIVE = "Illustrative workflow scenario"
    WORKFLOW_TEST = "Fake-backend workflow test"
    LIVE = "Live session history"
    UNKNOWN = "Unverified run source"


def _uses_fake_perception(run: StoredRun) -> bool:
    coverage = run.manifest.rule_coverage
    provenance = coverage.provenance if coverage else None
    return any((model.backend or "").lower() == "fake" for model in run.manifest.models) or (
        provenance is not None and provenance.perception == "fake"
    )


def run_source(run: StoredRun) -> RunSource:
    """Classify the persisted source and perception independently of camera naming."""
    manifest = run.manifest
    coverage = manifest.rule_coverage
    provenance = coverage.provenance if coverage else None
    real_perception = (provenance and provenance.perception == "real_model") or any(
        model.backend == "ultralytics" and model.device for model in manifest.models
    )
    if provenance and provenance.input_kind == "synthetic":
        return RunSource.ILLUSTRATIVE
    if manifest.timestamp_source is TimestampSource.SYNTHETIC:
        return (
            RunSource.RECORDED_REHEARSAL
            if real_perception and not _uses_fake_perception(run)
            else RunSource.ILLUSTRATIVE
        )
    if _uses_fake_perception(run):
        return RunSource.WORKFLOW_TEST
    if manifest.video_path.startswith("live://"):
        return RunSource.LIVE
    if real_perception:
        return RunSource.RECORDED_ML
    return RunSource.UNKNOWN


def recorded_ml_runs(runs: Sequence[StoredRun]) -> list[StoredRun]:
    """Return completed recordings with real perception, newest first."""
    return sorted(
        (
            run for run in runs
            if run_source(run) is RunSource.RECORDED_ML
            and run.manifest.status is RunStatus.COMPLETED
            and run.manifest.processed_frames > 0
        ),
        key=lambda run: run.manifest.started_at,
        reverse=True,
    )


def run_source_notice(run: StoredRun) -> str:
    source = run_source(run)
    if source is RunSource.RECORDED_REHEARSAL:
        return "Real footage and model detections. The clock and occupancy schedule are for rehearsal."
    if source is RunSource.ILLUSTRATIVE:
        if _uses_fake_perception(run):
            return "Illustrative workflow scenario. Its observations come from a fake-backend demonstration."
        return "Illustrative workflow scenario. Its observations are shown on a demonstration timeline."
    if source is RunSource.WORKFLOW_TEST:
        return "Fake-backend workflow test. Its timings measure test processing only."
    if source is RunSource.LIVE:
        return "Historical live session. These stored results provide no current connection status."
    return "Model provenance could not be verified for this run."


def scoped_events(
    repository: Repository,
    runs: Sequence[StoredRun],
    *,
    limit: int,
    review_status: ReviewStatus | None = None,
) -> tuple[list[Event], int]:
    """Sample events from the supplied runs, prioritizing newer analyses."""
    events: list[Event] = []
    total = 0
    for run in runs:
        remaining = limit - len(events)
        sample, count = repository.list_events(EventFilter(
            run_id=run.manifest.run_id, limit=remaining, review_status=review_status,
        ))
        events.extend(sample)
        total += count
    return events, total

# Keep the observation terminology aligned with the English demo alert titles.
_OBSERVATION_TITLES = {
    EventType.ZONE_ENTRY: "Zone entry observation",
    EventType.RESTRICTED_ZONE_ENTRY: "Restricted zone entry",
    EventType.POSSIBLE_PHONE_USE: "Possible phone use",
    EventType.POSSIBLE_MISSING_PPE: "Possible missing PPE",
    EventType.UNEXPECTED_ABSENCE: "Unexpected workstation absence",
    EventType.INACTIVITY_CANDIDATE: "Stationary inactivity",
}

_OBSERVATION_SUMMARIES = {
    EventType.ZONE_ENTRY: "The system detected a person entering a configured zone.",
    EventType.RESTRICTED_ZONE_ENTRY: "The system detected a person entering a restricted zone.",
    EventType.POSSIBLE_PHONE_USE: "The system detected an object near a person's hand that may be a phone.",
    EventType.POSSIBLE_MISSING_PPE: "The system flagged possible missing protective equipment.",
    EventType.UNEXPECTED_ABSENCE: "The workstation appeared unoccupied during a scheduled occupancy window.",
    EventType.INACTIVITY_CANDIDATE: "The system detected low movement at a workstation during machine operation.",
}


def event_display_title(event_type: EventType) -> str:
    """Return an operator-facing observation title."""
    return _OBSERVATION_TITLES[event_type]


def model_display_name(name: str) -> str:
    """Describe checkpoint families and known trackers in operator-facing tables."""
    stem = Path(name).stem.lower()
    if stem.startswith(("yolo11", "yolov8")):
        family = "YOLO11" if stem.startswith("yolo11") else "YOLOv8"
        task = "pose model" if "pose" in stem else "detector"
        return f"{family} {task}"
    return {"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}.get(stem, name)


def event_observation_summary(event_type: EventType) -> str:
    """Describe the automatic observation in plain language."""
    return _OBSERVATION_SUMMARIES[event_type]


@dataclass(frozen=True)
class RunLocationNames:
    """Configuration names recovered from one run's own artifacts."""

    zones: Mapping[str, str]
    workstations: Mapping[str, str]


def event_location_label(event: Event, names: RunLocationNames | None = None) -> str:
    """Prefer names recorded on the event, then use any historical run snapshot."""
    zone_name = event.params.get("zone_name")
    workstation_name = event.params.get("workstation_name")
    candidates = (
        zone_name,
        workstation_name,
        names.zones.get(event.zone_id or "") if names is not None else None,
        names.workstations.get(event.workstation_id or "") if names is not None else None,
    )
    for name in candidates:
        if isinstance(name, str) and name.strip():
            return name.strip()
    if event.params.get("scope") == "camera_wide":
        return "Camera-wide"
    return "Location not recorded"


def run_location_names(run: StoredRun) -> RunLocationNames:
    """Read only snapshot files under the run directory, never current site config."""
    zones: dict[str, str] = {}
    workstations: dict[str, str] = {}
    config = load_run_config(run)
    if config is None:
        return RunLocationNames(zones, workstations)

    zones_ref = config.context.zones_file
    path = artifact_path(run, str(zones_ref)) if zones_ref is not None else None
    if path is not None:
        try:
            snapshot = read_zones_file(path)
        except (ZoneError, UnicodeError):
            pass
        else:
            if snapshot.camera_id == run.manifest.camera_id:
                zones.update((zone.id, zone.name) for zone in snapshot.zones)

    for ref in config.context.workstation_files:
        path = artifact_path(run, str(ref))
        if path is None:
            continue
        try:
            profile = WorkstationProfile.model_validate(yaml.safe_load(path.read_text()))
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if profile.camera_id == run.manifest.camera_id:
            workstations[profile.id] = profile.name

    return RunLocationNames(zones, workstations)


def observation_row(event: Event, names: RunLocationNames | None = None) -> dict[str, str]:
    """Build concise operational fields shared by the two review surfaces."""
    time_label = (
        event.start_timestamp.strftime("%H:%M:%S UTC")
        if event.start_timestamp is not None
        else f"Video {event.start_video_time_s:.1f} s"
    )
    return {
        "Observation": event_display_title(event.event_type),
        "Location": event_location_label(event, names),
        "Camera": event.camera_id,
        "Time": time_label,
        "Status": REVIEW_STATUS_LABELS[event.review_status],
    }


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
    track = "no track" if event.track_id is None else f"person {event.track_id}"
    return (
        f"{event.start_video_time_s:.1f}s · {event_display_title(event.event_type)} · "
        f"{track} · {REVIEW_STATUS_LABELS[event.review_status]}"
    )


def run_label(run: StoredRun) -> str:
    """Compact label for the run selector."""
    manifest = run.manifest
    source = run_source(run)
    filename = (
        f" · {own(Path(manifest.video_path).name)}"
        if source in {RunSource.RECORDED_ML, RunSource.RECORDED_REHEARSAL}
        else ""
    )
    return (
        f"{source}{filename} · {own(manifest.camera_id)} · {format_wall_clock(manifest.started_at)}"
        + (f" · {manifest.status.value.title()}" if manifest.status is not RunStatus.COMPLETED else "")
    )


def safe_artifact(root: Path, relative: str | None) -> Path | None:
    """Resolve an artifact under a run root, rejecting absolute or traversal paths."""
    if not relative or relative.startswith("/") or any(c in relative for c in ("\x00", "\\", ":")):
        return None
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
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


def run_runtime_evaluation(run: StoredRun) -> RuntimeEvaluation:
    """Evaluate runtime and stage latencies for one stored run."""
    frames_path = artifact_path(run, run.manifest.outputs.get("frames"))
    return evaluate_runtime(run.manifest, frames_path)


def review_counts(
    repository: Repository,
    *,
    run_id: str | None = None,
) -> dict[ReviewStatus, int]:
    """Count events by review status, optionally for one run."""
    counts = dict.fromkeys(ReviewStatus, 0)
    for by_status in repository.review_counts_by_type(run_id=run_id).values():
        for status, total in by_status.items():
            counts[status] += total
    return counts


def review_counts_line(counts: dict[ReviewStatus, int]) -> str:
    """Render a compact summary of review status counts."""
    return " · ".join(f"{status.value}: {counts[status]}" for status in ReviewStatus)


def candidate_event_rows(events: Sequence[Event]) -> list[dict[str, Any]]:
    """Build display table rows for candidate events without fabricating fields."""
    return [
        {
            "Time": event_time_label(event),
            "Video time (s)": round(event.start_video_time_s, 1),
            "Type": event_display_title(event.event_type),
            "Camera": event.camera_id,
            "Track": "n/a" if event.track_id is None else str(event.track_id),
            "Zone": event.zone_id or "n/a",
            "Confidence": format_confidence(event.confidence),
            "Review": REVIEW_STATUS_LABELS[event.review_status],
            "Event id": event.event_id,
        }
        for event in events
    ]


def run_overview_rows(
    runs: Sequence[StoredRun],
) -> list[dict[str, Any]]:
    """Build run diagnostics from persisted manifests without querying per-run events."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        manifest = run.manifest
        fps = run_processing_fps(run)
        rows.append(
            {
                "Analysis": run_label(run),
                "Camera": manifest.camera_id,
                "Status": manifest.status.value,
                "Started": format_wall_clock(manifest.started_at),
                "Frames": manifest.processed_frames,
                "Events emitted": manifest.counts.get("events"),
                "Throughput": "—" if fps is None or run_source(run) is not RunSource.RECORDED_ML
                else f"{fps:.1f} fps",
                "Time source": TIMESTAMP_SOURCE_LABELS[manifest.timestamp_source],
            }
        )
    return rows


def load_detections(
    detections_path: Path | None,
    *,
    limit: int = 1000,
) -> tuple[list[DetectionRecord], int]:
    """Load validated detection records from ``detections.jsonl`` up to ``limit``."""
    if detections_path is None or not detections_path.is_file():
        return [], 0
    records: list[DetectionRecord] = []
    total = 0
    try:
        with detections_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = DetectionRecord.model_validate_json(line)
                except (ValidationError, ValueError):
                    continue
                total += 1
                if len(records) < limit:
                    records.append(record)
    except OSError:
        return [], 0
    return records, total


def detection_class_summary(records: Sequence[DetectionRecord]) -> list[dict[str, Any]]:
    """Summarize detection counts, track coverage, and confidence by class."""
    grouped: dict[str, list[DetectionRecord]] = {}
    for record in records:
        grouped.setdefault(record.class_name, []).append(record)
    rows: list[dict[str, Any]] = []
    for class_name in sorted(grouped):
        items = grouped[class_name]
        confidences = [item.confidence for item in items]
        tracks = {item.track_id for item in items if item.track_id is not None}
        confirmed_phones = sum(1 for item in items if item.phone_confirmation is not None)
        rows.append(
            {
                "Class": class_name,
                "Detections": len(items),
                "Distinct tracks": len(tracks) if tracks else None,
                "Mean confidence": round(sum(confidences) / len(confidences), 2),
                "Min confidence": round(min(confidences), 2),
                "Max confidence": round(max(confidences), 2),
                "Phone confirmed": (
                    confirmed_phones if class_name in {"cell phone", "phone"} else None
                ),
            }
        )
    return rows


def load_movement_features(
    features_path: Path | None,
    *,
    limit: int = 1000,
) -> tuple[list[MovementFeatures], int]:
    """Load validated movement feature windows from ``features.jsonl``."""
    if features_path is None or not features_path.is_file():
        return [], 0
    records: list[MovementFeatures] = []
    total = 0
    try:
        with features_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = MovementFeatures.model_validate_json(line)
                except (ValidationError, ValueError):
                    continue
                total += 1
                if len(records) < limit:
                    records.append(record)
    except OSError:
        return [], 0
    return records, total


def load_frame_timings(
    frames_path: Path | None,
    *,
    limit: int = 2000,
) -> list[dict[str, Any]]:
    """Read per-frame latency records from ``frames.jsonl`` for visualization."""
    if frames_path is None or not frames_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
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
                frame_index = record.get("frame_index")
                video_time_s = record.get("video_time_s")
                processing_ms = record.get("processing_ms")
                if (
                    isinstance(frame_index, bool)
                    or not isinstance(frame_index, int)
                    or isinstance(video_time_s, bool)
                    or not isinstance(video_time_s, (int, float))
                    or isinstance(processing_ms, bool)
                    or not isinstance(processing_ms, (int, float))
                ):
                    continue
                numeric_ms = float(processing_ms)
                if not math.isfinite(numeric_ms) or numeric_ms < 0.0:
                    continue
                rows.append(
                    {
                        "frame_index": frame_index,
                        "video_time_s": float(video_time_s),
                        "processing_ms": numeric_ms,
                    }
                )
                if len(rows) >= limit:
                    break
    except OSError:
        return []
    return rows


def load_run_config(run: StoredRun) -> AppConfig | None:
    """Load the effective ``config.yaml`` saved beside a run, if present and valid."""
    config_rel = run.manifest.outputs.get("config") or "config.yaml"
    config_path = artifact_path(run, config_rel)
    if config_path is None:
        return None
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        try:
            return AppConfig.model_validate(payload)
        except ValidationError as exc:
            # Archived Phase 1 runs contain options from a different pipeline build.
            # Keep the original YAML and its hash. Only the dashboard projection drops extras.
            for error in exc.errors(include_input=False):
                if error["type"] != "extra_forbidden":
                    return None
                *parents, leaf = error["loc"]
                container = payload
                for field in parents:
                    container = container[field]
                del container[leaf]
            return AppConfig.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, KeyError, IndexError, TypeError):
        return None


def find_repo_root(start: Path | None = None) -> Path | None:
    """Locate the Lumen workspace root containing ``pyproject.toml`` and ``configs/``."""
    seeds = [start] if start is not None else [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for seed in seeds:
        current = seed.resolve()
        while True:
            if (current / "pyproject.toml").is_file() and (current / "configs").is_dir():
                return current
            if current.parent == current:
                break
            current = current.parent
    return None


def _display_config_source(path: Path, repo_root: Path | None) -> str:
    resolved = path.resolve()
    if repo_root is not None:
        try:
            return resolved.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    return resolved.name


def discover_zone_configs(
    runs: Sequence[StoredRun],
    *,
    repo_root: Path | None = None,
) -> tuple[list[tuple[str, ZonesFile]], list[str]]:
    """Discover and validate zone YAML files from workspace configs and run configs."""
    resolved_root = repo_root if repo_root is not None else find_repo_root()
    candidates: list[Path] = []
    if resolved_root is not None:
        zones_dir = resolved_root / "configs" / "zones"
        if zones_dir.is_dir():
            candidates.extend(sorted(zones_dir.glob("*.yaml")))

    for run in runs:
        app_cfg = load_run_config(run)
        if app_cfg is None or app_cfg.context.zones_file is None:
            continue
        ref = app_cfg.context.zones_file
        if ref.is_absolute():
            candidates.append(ref)
        else:
            candidates.append(run.output_dir / ref)
            if resolved_root is not None:
                candidates.append(resolved_root / "configs" / ref)
                candidates.append(resolved_root / ref)

    seen: set[Path] = set()
    loaded: list[tuple[str, ZonesFile]] = []
    errors: list[str] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            zones = read_zones_file(resolved)
        except ZoneError as exc:
            errors.append(f"{_display_config_source(resolved, resolved_root)}: {exc}")
            continue
        loaded.append((_display_config_source(resolved, resolved_root), zones))
    return loaded, errors


def discover_workstation_configs(
    runs: Sequence[StoredRun],
    *,
    repo_root: Path | None = None,
) -> tuple[list[tuple[str, WorkstationProfile]], list[str]]:
    """Discover and validate workstation YAML profiles from workspace and run configs."""
    resolved_root = repo_root if repo_root is not None else find_repo_root()
    candidates: list[Path] = []
    if resolved_root is not None:
        ws_dir = resolved_root / "configs" / "workstations"
        if ws_dir.is_dir():
            candidates.extend(sorted(ws_dir.glob("*.yaml")))

    for run in runs:
        app_cfg = load_run_config(run)
        if app_cfg is None:
            continue
        for ref in app_cfg.context.workstation_files:
            if ref.is_absolute():
                candidates.append(ref)
            else:
                candidates.append(run.output_dir / ref)
                if resolved_root is not None:
                    candidates.append(resolved_root / "configs" / ref)
                    candidates.append(resolved_root / ref)

    seen: set[Path] = set()
    loaded: list[tuple[str, WorkstationProfile]] = []
    errors: list[str] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        source_label = _display_config_source(resolved, resolved_root)
        try:
            payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("workstation file root must be a mapping")
            profile = WorkstationProfile.model_validate(payload)
        except (OSError, yaml.YAMLError, ValidationError, ValueError) as exc:
            errors.append(f"{source_label}: {exc}")
            continue
        loaded.append((source_label, profile))
    return loaded, errors


def redact_database_url(database_url: str) -> str:
    """Return a display-safe database URL without embedded credentials."""
    parsed = urlsplit(database_url)
    if parsed.scheme.startswith("sqlite"):
        return database_url
    if not parsed.netloc:
        return f"{parsed.scheme}://(configured)" if parsed.scheme else "(configured)"
    host_part = parsed.hostname or ""
    if parsed.port is not None:
        host_part = f"{host_part}:{parsed.port}"
    if parsed.username:
        netloc = f"{parsed.username}:***@{host_part}" if parsed.password else f"{parsed.username}@{host_part}"
    else:
        netloc = host_part
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
