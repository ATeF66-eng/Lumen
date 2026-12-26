"""Read the few numbers of a recording that :mod:`lumen.eval.drift` compares.

A recording can have thousands of pictures, and neighbors are much alike. So only pictures spread evenly over the file
are read, without reading what lies between them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from lumen.eval.annotations import EventAnnotationFile
from lumen.eval.comparison import compare_events
from lumen.eval.drift import EVENT_TYPES, Labelled, Recording, Sample, Task
from lumen.eval.review_eligibility import is_demonstration
from lumen.eval.review_training import MODEL_CLASSES
from lumen.schemas import TRUSTED_TIMESTAMP_SOURCES, Event, RunManifest, RunStatus
from lumen.storage import StoredRun

_PICTURES = 60
_MAX_LINE = 4_000_000
_STAGES: dict[str, str] = {"phone": "phone_detection", "ppe": "ppe", "person": "detector"}


def unusable(run: StoredRun) -> str | None:
    """Say why a recording has no place in time or no real detections."""
    manifest = run.manifest
    if manifest.status is not RunStatus.COMPLETED:
        return "not_finished"
    if is_demonstration(run):
        return "demonstration"
    if manifest.timestamp_source not in TRUSTED_TIMESTAMP_SOURCES or manifest.timestamp_anchor is None:
        return "time_unknown"
    if manifest.duration_s <= 0 or not manifest.processed_frames:
        return "empty"
    return None


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _without(value: Any, names: frozenset[str]) -> Any:
    if isinstance(value, dict):
        return {key: _without(item, names) for key, item in value.items() if key not in names}
    return value


@lru_cache(maxsize=64)
def _parsed(text: str) -> Any:
    """Read settings once. Hundreds of recordings of one camera have the same ones."""
    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _config(run: StoredRun) -> dict[str, Any] | None:
    try:
        root = run.output_dir.resolve()
        path = (root / run.manifest.outputs.get("config", "config.yaml")).resolve()
        if not path.is_relative_to(root):
            return None
        data = _parsed(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("perception"), dict) else None


def settings_of(run: StoredRun, task: Task) -> tuple[dict[str, str], tuple[str, str]]:
    """Return what must be equal for a comparison, and the name and version of the model."""
    manifest = run.manifest
    picture = {"picture": f"{manifest.source_width}x{manifest.source_height}"}
    config = _config(run)
    if config is None:
        return picture, ("unknown", "unknown")
    perception = config["perception"]
    stage = perception.get(_STAGES[task]) or {}
    # Without a model of its own, phones come from the detector.
    wanted = Path(str(stage.get("model") or perception.get("detector", {}).get("model") or "")).name
    models = sorted((item.name, item.version or "unknown") for item in manifest.models)
    own = [item for item in models if item[0] == wanted] or [(wanted or "unknown", "unknown")]
    ignored = frozenset({"model", "device", "half", "backend"})
    parts = {
        "task_model": own, "other_models": [item for item in models if item not in own],
        "preprocessing": [config.get("preprocess"), config.get("ingestion")],
        "thresholds": _without({key: value for key, value in perception.items()
                                if key not in {"worker_id", "features"}}, ignored),
        "rules": config.get("events"), "context": config.get("context"), "everything": config,
        "hash": manifest.config_hash,
    }
    return {**picture, **{name: _digest(value) for name, value in parts.items()}}, own[0]


def _pictures(path: Path) -> list[dict[str, Any]]:
    """Read pictures at even distances in the file."""
    found, seen = [], set()
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        for index in range(_PICTURES):
            handle.seek(size * index // _PICTURES)
            if index:
                handle.readline(_MAX_LINE)
            at = handle.tell()
            if at in seen:
                continue
            seen.add(at)
            try:
                row = json.loads(handle.readline(_MAX_LINE))
            except ValueError:
                continue
            if isinstance(row, dict):
                found.append(row)
    return found


def _box_values(rows: list[dict[str, Any]], manifest: RunManifest, task: Task) -> dict[str, tuple[float, float]]:
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    classes = MODEL_CLASSES[task]
    count: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.get("run_id") != manifest.run_id:
            continue
        for item in row.get("detections") or ():
            try:
                name, confidence = str(item["class_name"]), float(item["confidence"])
                top, bottom = float(item["bbox"][1]), float(item["bbox"][3])
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if not math.isfinite(confidence):
                continue
            count[name] += 1
            if name in classes:
                total = totals[f"confidence:{name}"]
                total[0], total[1] = total[0] + confidence, total[1] + 1
            if name == "person":
                total = totals["person_size"]
                total[0], total[1] = total[0] + (bottom - top) / manifest.source_height, total[1] + 1
    if task == "ppe":
        for bad, good in (("no_helmet", "helmet"), ("no_vest", "vest")):
            totals[f"class_share:{bad}"] = [count[bad], count[bad] + count[good]]
    if task == "phone":
        totals["phones_per_person"] = [count["phone"], count["person"]]
    return {name: (round(total, 6), number) for name, (total, number) in totals.items() if number}


def read_recording(run: StoredRun, task: Task) -> Recording:
    """Return the numbers of one usable recording. Missing files leave numbers out."""
    manifest = run.manifest
    assert manifest.timestamp_anchor is not None
    expected = round(manifest.duration_s * min(manifest.target_fps, manifest.source_fps))
    values: dict[str, tuple[float, float]] = {}
    if expected:
        values["pictures_missing"] = (float(max(0, expected - manifest.processed_frames)), float(expected))
    motion = manifest.camera_motion
    if motion is not None and motion.expected_static and motion.frames_analyzed:
        values["camera_moved"] = (float(motion.exceeded), 1.0)
    relative = manifest.outputs.get("frames")
    if relative:
        try:
            root = run.output_dir.resolve()
            path = (root / relative).resolve()
            if path.is_relative_to(root):
                values.update(_box_values(_pictures(path), manifest, task))
        except OSError:
            pass
    return Recording(
        run_id=manifest.run_id, camera_id=manifest.camera_id, at=manifest.timestamp_anchor,
        hours=manifest.duration_s / 3600, settings=settings_of(run, task)[0], values=values,
    )


def hourly(values: list[tuple[datetime, float, float]]) -> tuple[Sample, ...]:
    """Join measurements of one hour. Minutes that follow each other are no independent proof."""
    hours: dict[datetime, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for at, total, count in values:
        start = at.replace(minute=0, second=0, microsecond=0)
        hours[start][0] += total
        hours[start][1] += count
    return tuple(
        Sample(source=f"{at:%Y%m%dT%H}", at=at, total=total, count=count)
        for at, (total, count) in sorted(hours.items()) if count > 0
    )


def split_at_hours(start: datetime, end: datetime) -> list[tuple[datetime, float]]:
    """Cut a stretch into the seconds of each hour."""
    parts = []
    while start < end:
        cut = min(end, start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
        parts.append((start, (cut - start).total_seconds()))
        start = cut
    return parts


def label_recording(
    run: StoredRun, task: Task, annotations: EventAnnotationFile, events: list[Event],
    labelled: list[tuple[float, float]], *, chosen: str, at: datetime, by: str,
) -> Labelled:
    """Count what a person wrote down against what Lumen said, in the way every comparison does."""
    if (problem := unusable(run)) is not None:
        raise ValueError(f"This recording cannot be used: {problem.replace('_', ' ')}.")
    if annotations.camera_id != run.manifest.camera_id:
        raise ValueError("The labels belong to another camera.")
    if any(end > run.manifest.duration_s + 1 for _, end in labelled):
        raise ValueError("The labelled time is longer than the recording.")
    result = compare_events(
        annotations, events, events, camera_id=run.manifest.camera_id, labelled=labelled,
        labelled_types=EVENT_TYPES[task],
    )
    if not result.available or not result.labelled_hours:
        raise ValueError("Say which seconds were labelled completely, such as 0-600.")
    known = [side.metrics for side in result.current if side.labelled]
    return Labelled(
        run_id=run.manifest.run_id, camera_id=run.manifest.camera_id, task=task, hours=result.labelled_hours,
        chosen=chosen, found=sum(item.true_positives or 0 for item in known),
        missed=sum(item.false_negatives or 0 for item in known),
        false=sum(item.false_positives or 0 for item in known), labelled_at=at, labelled_by=by,
    )
