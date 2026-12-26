"""Decide whether a camera, its pictures, or a model behaves differently than in a reference period.

This module only counts. It reads no file and shows nothing, see :mod:`lumen.eval.drift_runs` and
:mod:`lumen.dashboard.model_drift`. Three questions are kept apart:

* Did the input change? (light, sharpness, size of people, missing pictures)
* Did the predictions change? (confidence, mix of classes) This says nothing about right and wrong.
* Did the quality change? Only recordings that a person labelled completely, chosen by chance, can answer that.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
from zlib import crc32

import numpy as np
import yaml
from pydantic import ConfigDict, Field, ValidationError, field_validator

from lumen.schemas import EventType, LumenModel, ensure_utc

DRIFT_SCHEMA_VERSION = "1.0"
_RESAMPLES = 500
_PART_OF_DAY_H = 6

Task = Literal["phone", "ppe", "person"]
Group = Literal["input", "coverage", "prediction", "quality"]
Kind = Literal["camera", "quality", "predictions"]
Finding = Literal["camera", "quality", "predictions", "steady", "not_enough", "new_reference_needed"]

#: Observations that depend on each model.
EVENT_TYPES: dict[str, frozenset[EventType]] = {
    "phone": frozenset({EventType.POSSIBLE_PHONE_USE}),
    "ppe": frozenset({EventType.POSSIBLE_MISSING_PPE}),
    "person": frozenset({EventType.ZONE_ENTRY, EventType.RESTRICTED_ZONE_ENTRY}),
}
_GROUPS: dict[str, Group] = {
    "brightness": "input", "sharpness": "input", "person_size": "input", "pictures_missing": "coverage",
    "camera_silent": "coverage", "camera_moved": "coverage", "confidence": "prediction", "class_share": "prediction",
    "phones_per_person": "prediction", "recall": "quality", "false_alarms": "quality",
}
#: Watched by camera health, hour by hour, and not taken from recordings.
HEALTH_MEASURES = frozenset({"brightness", "sharpness", "camera_silent"})
_NEWEST = ("brightness", "sharpness", "pictures_missing", "camera_silent")

#: What a different part of the settings makes incomparable.
_PREDICTION_BREAKS = frozenset({
    "picture_size_changed", "model_changed", "other_model_changed", "preprocessing_changed", "thresholds_changed",
    "camera_moved", "settings_unknown",
})
BREAKS: dict[str, frozenset[str]] = {
    "person_size": _PREDICTION_BREAKS, "confidence": _PREDICTION_BREAKS, "class_share": _PREDICTION_BREAKS,
    "phones_per_person": _PREDICTION_BREAKS,
    "recall": _PREDICTION_BREAKS | {"rules_changed", "zones_changed", "zones_not_proven"},
    "false_alarms": _PREDICTION_BREAKS | {"rules_changed", "zones_changed", "zones_not_proven"},
}


class _DriftModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Limit(_DriftModel):
    """The smallest change that counts."""

    change: float = Field(gt=0)
    relative: bool = False
    only: Literal["up", "down"] | None = None


class DriftRules(_DriftModel):
    """All limits, from ``configs/monitoring/model_drift.yaml``."""

    rules_version: str = Field(min_length=1)
    recent_days: int = Field(ge=1, le=28)
    history_days: int = Field(ge=1, le=90)
    min_recordings: int = Field(ge=2)
    min_newest_recordings: int = Field(ge=2)
    min_hours: float = Field(gt=0)
    min_boxes: int = Field(ge=1)
    min_labelled_recordings: int = Field(ge=2)
    min_labelled_objects: int = Field(ge=1)
    persistence_checks: int = Field(ge=1)
    recovery_checks: int = Field(ge=1)
    cooldown_days: int = Field(ge=0)
    limits: dict[str, Limit]

    @field_validator("limits")
    @classmethod
    def _every_measure(cls, value: dict[str, Limit]) -> dict[str, Limit]:
        if set(value) != set(_GROUPS):
            raise ValueError(f"limits must name exactly: {', '.join(sorted(_GROUPS))}")
        return value

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def load_rules(path: Path) -> DriftRules:
    """Read the limits. Raises ``ValueError`` when they are incomplete."""
    try:
        return DriftRules.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"The limits for model drift cannot be used: {exc}") from exc


class Sample(_DriftModel):
    """One recording or one watched hour: a sum and what it is divided by.

    Pictures of one recording are much alike, so a recording counts once when chance is judged.
    """

    source: str
    at: datetime
    total: float
    count: float

    @field_validator("at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        result = ensure_utc(value)
        assert result is not None
        return result

    @property
    def part_of_day(self) -> int:
        return self.at.hour // _PART_OF_DAY_H


Samples = dict[str, tuple[Sample, ...]]


class Recording(_DriftModel):
    """The numbers of one analyzed recording. No track, worker, picture, or path."""

    run_id: str
    camera_id: str
    at: datetime
    hours: float
    #: What must be equal for a comparison, as fingerprints.
    settings: dict[str, str]
    #: For each measure, such as ``confidence:phone``, a sum and its divisor.
    values: dict[str, tuple[float, float]]

    def samples(self) -> dict[str, Sample]:
        return {
            name: Sample(source=self.run_id, at=self.at, total=total, count=count)
            for name, (total, count) in self.values.items() if count > 0
        }


class Labelled(_DriftModel):
    """What a person found in a completely labelled recording, against what Lumen said."""

    run_id: str
    camera_id: str
    task: Task
    hours: float = Field(gt=0)
    #: ``random``: chosen by chance or by a fixed plan. ``picked``: chosen because of what is in it.
    chosen: Literal["random", "picked"]
    found: int = Field(ge=0)
    missed: int = Field(ge=0)
    false: int = Field(ge=0)
    labelled_at: datetime
    labelled_by: str


class Reference(_DriftModel):
    """The pinned period. It is never changed; pinning again adds a new one."""

    schema_version: Literal["1.0"] = DRIFT_SCHEMA_VERSION
    reference_id: str
    camera_id: str
    task: Task
    start: datetime
    end: datetime
    settings: dict[str, str]
    model_name: str
    model_version: str
    run_ids: tuple[str, ...]
    hours: float
    samples: Samples
    pinned_at: datetime
    pinned_by: str
    note: str = ""
    replaces: str | None = None


class Change(_DriftModel):
    """One measure in both periods. ``state`` is ``not_enough`` when nothing can be said."""

    measure: str
    group: Group
    state: Literal["steady", "changed", "not_enough"]
    #: Only the last day, for changes that came suddenly.
    newest_day: bool = False
    reference: float | None = None
    recent: float | None = None
    difference: float | None = None
    #: How far chance alone could move the difference.
    low: float | None = None
    high: float | None = None
    limit: float
    relative: bool = False
    reference_samples: int = 0
    recent_samples: int = 0
    reason: str | None = None


class Reading(_DriftModel):
    """One check."""

    at: datetime
    recent_start: datetime
    recent_recordings: int
    recent_hours: float
    changes: tuple[Change, ...] = ()
    #: Recordings that were not used for some measures, by reason.
    excluded: dict[str, int] = Field(default_factory=dict)
    finding: Finding
    reason: str | None = None

    def of(self, *groups: Group) -> tuple[Change, ...]:
        return tuple(item for item in self.changes if item.group in groups)


class DriftWarning(_DriftModel):
    """One warning. It stays the same one from its beginning to its end."""

    kind: Kind
    opened_at: datetime
    closed_at: datetime | None = None
    #: The measures that led to it, as they were then.
    because: tuple[Change, ...]


class Standing(_DriftModel):
    """Where one kind of warning stands after the last check."""

    kind: Kind
    state: Literal["clear", "watching", "warning", "recovering", "cooling_down"]
    #: Checks in a row that count towards the next state.
    checks: int = 0


# ---------- Comparing ----------


def differences(reference: Mapping[str, str], recent: Mapping[str, str]) -> tuple[str, ...]:
    """Name what differs between the settings of two recordings."""
    if "everything" not in reference or "everything" not in recent:
        found = ["settings_unknown"]
        if reference.get("picture") != recent.get("picture"):
            found.append("picture_size_changed")
        return tuple(found)
    names = {
        "picture": "picture_size_changed", "task_model": "model_changed", "other_models": "other_model_changed",
        "preprocessing": "preprocessing_changed", "thresholds": "thresholds_changed", "rules": "rules_changed",
        "context": "zones_changed",
    }
    found = [code for key, code in names.items() if reference.get(key) != recent.get(key)]
    if reference.get("hash") != recent.get("hash") and "zones_changed" not in found:
        # The fingerprint of a run covers its zones. With equal settings only they can differ.
        same = reference["everything"] == recent["everything"]
        found.append("zones_changed" if same else "zones_not_proven")
    return tuple(found)


def _by_part(samples: Iterable[Sample]) -> dict[int, np.ndarray]:
    parts: dict[int, list[tuple[float, float]]] = {}
    for item in samples:
        parts.setdefault(item.part_of_day, []).append((item.total, item.count))
    return {part: np.array(rows, dtype=float) for part, rows in parts.items()}


def compare_measure(
    name: str, reference: Sequence[Sample], recent: Sequence[Sample], limit: Limit, *,
    min_sources: int, min_count: float = 0, newest_day: bool = False,
) -> Change:
    """Compare one measure at the same times of the day.

    Whole recordings are drawn again and again, so that one long recording cannot prove a change.
    """
    group = _GROUPS[name.split(":")[0]]
    base = {"measure": name, "group": group, "limit": limit.change, "relative": limit.relative, "newest_day": newest_day}
    first, second = _by_part(reference), _by_part(recent)
    parts = sorted(set(first) & set(second))
    support = {
        "reference_samples": sum(len(first[part]) for part in parts),
        "recent_samples": sum(len(second[part]) for part in parts),
    }
    if not reference or not recent:
        return Change(**base, state="not_enough", reason="no_data_then" if not reference else "no_data_now")
    if not parts:
        return Change(**base, state="not_enough", reason="other_time_of_day")
    counts = [sum(side[part][:, 1].sum() for part in parts) for side in (first, second)]
    if min(support.values()) < min_sources or min(counts) < min_count:
        return Change(**base, **support, state="not_enough", reason="too_few")
    weights = np.array([first[part][:, 1].sum() for part in parts])
    weights /= weights.sum()
    random = np.random.default_rng(crc32(name.encode()))

    def exact(side: dict[int, np.ndarray]) -> float:
        return float(sum(
            weight * side[part][:, 0].sum() / side[part][:, 1].sum() for weight, part in zip(weights, parts, strict=True)))

    def drawn(side: dict[int, np.ndarray]) -> np.ndarray:
        total = np.zeros(_RESAMPLES)
        for weight, part in zip(weights, parts, strict=True):
            rows = side[part]
            sums = rows[random.integers(len(rows), size=(_RESAMPLES, len(rows)))].sum(axis=1)
            total += weight * sums[:, 0] / sums[:, 1]
        return total

    before, after = exact(first), exact(second)
    spread = drawn(second) - drawn(first)
    low, high = (float(value) for value in np.percentile(spread, (2.5, 97.5)))
    difference = after - before
    size = abs(difference) / abs(before) if limit.relative and before else abs(difference)
    if limit.relative and not before:
        size = float("inf") if after else 0.0
    wanted = limit.only is None or (difference > 0) == (limit.only == "up")
    changed = wanted and size >= limit.change and (low > 0 or high < 0)
    return Change(
        **base, **support, state="changed" if changed else "steady", reference=before, recent=after,
        difference=difference, low=low, high=high,
    )


def quality_samples(labels: Iterable[Labelled], times: Mapping[str, datetime]) -> Samples:
    """Turn labelled recordings into samples. ``times`` holds the recordings that may be used."""
    recall, false = [], []
    for item in labels:
        if item.chosen != "random" or item.run_id not in times:
            continue
        at = times[item.run_id]
        if item.found + item.missed:
            recall.append(Sample(source=item.run_id, at=at, total=item.found, count=item.found + item.missed))
        false.append(Sample(source=item.run_id, at=at, total=item.false, count=item.hours))
    return {"recall": tuple(recall), "false_alarms": tuple(false)}


def check(
    reference: Reference, recordings: Sequence[Recording], health: Mapping[str, Sequence[Sample]],
    labels: Sequence[Labelled], rules: DriftRules, at: datetime,
    moved: Sequence[tuple[datetime, datetime]] = (),
) -> Reading:
    """Compare the days before ``at`` with the reference.

    ``moved`` are stretches in which camera health saw that the view was not the one of before.
    """
    start = max(at - timedelta(days=rules.recent_days), reference.end)
    recent = [item for item in recordings if start <= item.at < at and item.run_id not in reference.run_ids]
    watched = {name: [item for item in values if start <= item.at < at] for name, values in health.items()}
    excluded: Counter[str] = Counter()
    codes: dict[str, set[str]] = {}
    for item in recent:
        end = item.at + timedelta(hours=item.hours)
        found = set(differences(reference.settings, item.settings))
        if any(first < end and last > item.at for first, last in moved):
            found.add("camera_moved")
        codes[item.run_id] = found
        excluded.update(found)

    def usable(measure: str) -> list[Recording]:
        breaks = BREAKS.get(measure.split(":")[0], frozenset())
        return [item for item in recent if not breaks & codes[item.run_id]]

    then = {**reference.samples, **quality_samples(
        labels, {run: reference.start for run in reference.run_ids})}
    # Labels of the reference were made in recordings at different hours, so quality ignores the time of day.
    now_quality = quality_samples(labels, {item.run_id: reference.start for item in usable("recall")})
    picked = {item.run_id for item in labels if item.chosen == "picked"} & {item.run_id for item in recent}
    if picked:
        excluded["labels_not_by_chance"] = len(picked)

    def samples_now(name: str) -> list[Sample]:
        base = name.split(":")[0]
        if base in HEALTH_MEASURES:
            return watched.get(name, [])
        if _GROUPS[base] == "quality":
            return list(now_quality[base])
        found = [sample for item in usable(name) if (sample := item.samples().get(name)) is not None]
        if base == "camera_moved":
            return [item.model_copy(update={"total": 1.0}) if "camera_moved" in codes[item.source] else item for item in found]
        return found

    hours = sum(item.hours for item in recent)
    changes: list[Change] = []
    names = sorted({*then, *watched, *(name for item in recent for name in item.values)},
                   key=lambda name: (list(_GROUPS).index(name.split(":")[0]), name))
    last_day = at - timedelta(days=1)
    for name in names:
        base = name.split(":")[0]
        limit, values = rules.limits[base], samples_now(name)
        if _GROUPS[base] == "quality":
            needs = {"min_sources": rules.min_labelled_recordings,
                     "min_count": rules.min_labelled_objects if base == "recall" else 0}
        else:
            # A share of boxes needs boxes. Everything else is measured once for each recording or hour.
            boxes = base in {"confidence", "class_share", "person_size", "phones_per_person"}
            needs = {"min_sources": rules.min_recordings, "min_count": rules.min_boxes if boxes else 0}
        change = compare_measure(name, then.get(name, ()), values, limit, **needs)
        if base not in HEALTH_MEASURES and _GROUPS[base] != "quality" and change.state != "not_enough" and (
            min(hours, reference.hours) < rules.min_hours
        ):
            change = change.model_copy(update={"state": "not_enough", "reason": "too_little_time"})
        changes.append(change)
        if base in _NEWEST and change.state != "changed":
            newest = compare_measure(
                name, then.get(name, ()), [item for item in values if item.at >= last_day], limit,
                min_sources=rules.min_newest_recordings, newest_day=True)
            if newest.state == "changed":
                changes.append(newest)
    finding, reason = _finding(changes, recent, codes)
    return Reading(
        at=at, recent_start=start, recent_recordings=len(recent), recent_hours=round(hours, 3), changes=tuple(changes),
        excluded=dict(sorted(excluded.items())), finding=finding, reason=reason,
    )


def _finding(
    changes: Sequence[Change], recent: Sequence[Recording], codes: Mapping[str, set[str]],
) -> tuple[Finding, str | None]:
    """Say what to look at first. A camera that changed explains a lot, so it always comes before the model."""
    changed = {item.group for item in changes if item.state == "changed"}
    if changed & {"input", "coverage"}:
        return "camera", None
    if "quality" in changed:
        return "quality", None
    if "prediction" in changed:
        return "predictions", None
    if not recent:
        return "not_enough", "no_recordings"
    judged = any(item.state == "steady" and item.group in {"prediction", "quality"} for item in changes)
    if judged:
        return "steady", None
    # Compare with the majority, so that one odd recording does not ask for a new reference.
    broken = [found & _PREDICTION_BREAKS for found in codes.values()]
    if sum(bool(item) for item in broken) * 2 > len(broken):
        return "new_reference_needed", Counter(code for item in broken for code in item).most_common(1)[0][0]
    return "not_enough", "too_few"


# ---------- Warnings ----------


def _answers(reading: Reading) -> dict[Kind, bool | None]:
    """Say for each kind whether it changed. ``None`` is unknown and counts for neither side."""

    def answer(*groups: Group) -> bool | None:
        states = {item.state for item in reading.of(*groups)}
        return True if "changed" in states else False if "steady" in states else None

    camera = answer("input", "coverage")
    # While the camera is in doubt, nothing is said about the model.
    return {
        "camera": camera, "quality": None if camera else answer("quality"),
        "predictions": None if camera else answer("prediction"),
    }


def follow(readings: Sequence[Reading], rules: DriftRules) -> tuple[tuple[DriftWarning, ...], tuple[Standing, ...]]:
    """Turn checks, oldest first, into warnings: late to begin, late to end, and not again and again."""
    warnings: list[DriftWarning] = []
    standings = []
    groups: dict[Kind, tuple[Group, ...]] = {
        "camera": ("input", "coverage"), "quality": ("quality",), "predictions": ("prediction",)}
    for kind in groups:
        run = calm = 0
        current: DriftWarning | None = None
        ended: datetime | None = None
        held = False
        for reading in readings:
            answer = _answers(reading)[kind]
            if answer is None:
                continue
            run, calm = (run + 1, 0) if answer else (0, calm + 1)
            if current is None:
                held = False
                if run >= rules.persistence_checks:
                    if ended is not None and reading.at - ended < timedelta(days=rules.cooldown_days):
                        held = True
                        continue
                    current = DriftWarning(kind=kind, opened_at=reading.at, because=tuple(
                        item for item in reading.of(*groups[kind]) if item.state == "changed"))
            elif calm >= rules.recovery_checks:
                ended = reading.at
                warnings.append(current.model_copy(update={"closed_at": ended}))
                current = None
        if current is not None:
            warnings.append(current)
            state = ("recovering", calm) if calm else ("warning", run)
        elif held:
            state = "cooling_down", run
        else:
            state = ("watching", run) if run else ("clear", calm)
        standings.append(Standing(kind=kind, state=state[0], checks=state[1]))
    warnings.sort(key=lambda item: (item.opened_at, item.kind))
    return tuple(warnings), tuple(standings)


def check_times(reference: Reference, rules: DriftRules, now: datetime) -> list[datetime]:
    """Return the midnights (UTC) of all checks, oldest first. Looking at a page adds none."""
    last = now.replace(hour=0, minute=0, second=0, microsecond=0)
    times = [last - timedelta(days=back) for back in range(rules.history_days)]
    return sorted(at for at in times if at > reference.end)
