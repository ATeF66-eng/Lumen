"""Compare how a camera and its models behave now with a pinned reference period, and show it.

It reads finished recordings and camera health, and changes nothing about detection. A page view adds no check and
sends nothing. The only things written are references and labelled recordings, both on purpose and with a name.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.history import CameraHealthReader
from lumen.config import Settings, get_settings
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.camera_health import authorized_health_reader
from lumen.dashboard.components import data_table, empty_state, panel
from lumen.dashboard.i18n import own, words_of
from lumen.dashboard.model_comparison import authorized_comparison_reader
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.shadow_evaluation import authorized_shadow_reader
from lumen.eval.annotations import EventAnnotationFile
from lumen.eval.drift import (
    DRIFT_SCHEMA_VERSION,
    EVENT_TYPES,
    HEALTH_MEASURES,
    Change,
    DriftRules,
    DriftWarning,
    Labelled,
    Reading,
    Recording,
    Reference,
    Sample,
    Samples,
    Standing,
    Task,
    check,
    check_times,
    follow,
    load_rules,
)
from lumen.eval.drift_runs import (
    hourly,
    label_recording,
    read_recording,
    settings_of,
    split_at_hours,
    unusable,
)
from lumen.schemas import ReviewStatus, ensure_utc, utcnow
from lumen.storage import EventFilter, Repository, StoredRun

logger = logging.getLogger(__name__)
_RULES = Path(__file__).resolve().parents[3] / "configs/monitoring/model_drift.yaml"
_KEY = "model_drift_"
_PAGE = 200
_MOST_RUNS = 6000
#: Recordings of one day are much alike. More of them cost time and prove little.
_PER_DAY = 24
_REFERENCE_DAYS = 31
_TASKS: dict[Task, str] = {"phone": "Phones", "ppe": "Helmets and vests", "person": "People"}

MEASURES = {
    "brightness": "Light", "sharpness": "Sharpness", "person_size": "Size of people in the picture",
    "pictures_missing": "Pictures not analyzed", "camera_silent": "Watched time without pictures",
    "camera_moved": "Recordings with a moved camera", "confidence": "Confidence", "class_share": "Share of",
    "phones_per_person": "Phones for each person", "recall": "Labelled observations found",
    "false_alarms": "False alarms per labelled hour",
}
_PERCENT = {"person_size", "pictures_missing", "camera_silent", "camera_moved", "confidence", "class_share",
            "phones_per_person", "recall"}
REASONS = {
    "no_data_then": "not measured in the reference period", "no_data_now": "not measured now",
    "other_time_of_day": "measured only at other times of the day", "too_few": "too few measurements",
    "too_little_time": "too little recorded time", "no_recordings": "there are no recordings",
    "model_changed": "another model", "other_model_changed": "another model for a different step",
    "picture_size_changed": "another picture size", "preprocessing_changed": "another speed or picture preparation",
    "thresholds_changed": "other detection limits", "rules_changed": "other safety rules",
    "zones_changed": "other zones or workstations", "zones_not_proven": "zones that may be different",
    "settings_unknown": "settings that were deleted", "camera_moved": "a view that moved",
    "labels_not_by_chance": "labelled because of what is in them", "other_settings": "other settings",
    "time_unknown": "no known time", "demonstration": "demonstrations", "not_finished": "not finished", "empty": "empty",
    "more_than_needed": "more on one day than needed",
}


def reason_text(code: str) -> str:
    return REASONS.get(code, code.replace("_", " "))


@dataclass(frozen=True)
class ReviewOutcome:
    """What reviewers decided about observations Lumen already had."""

    confirmed: int
    dismissed: int
    uncertain: int
    pending: int

    @property
    def decided(self) -> int:
        return self.confirmed + self.dismissed

    @property
    def confirmed_share(self) -> float | None:
        return self.confirmed / self.decided if self.decided else None


@dataclass(frozen=True)
class DriftReport:
    """Everything about one camera and one model."""

    camera_id: str
    task: Task
    reference: Reference
    rules: DriftRules
    #: The checks, one a day, oldest first.
    readings: tuple[Reading, ...]
    warnings: tuple[DriftWarning, ...]
    standings: tuple[Standing, ...]
    #: Reviews never lead to a warning, because reviewers see only what a model already reported.
    reviews_then: ReviewOutcome
    reviews_now: ReviewOutcome
    #: The newest comparisons of the same model file, for accounts that manage models.
    comparison_id: str | None = None
    shadow_id: str | None = None

    @property
    def latest(self) -> Reading | None:
        return self.readings[-1] if self.readings else None

    @property
    def open_warnings(self) -> tuple[DriftWarning, ...]:
        return tuple(item for item in self.warnings if item.closed_at is None)


@dataclass(frozen=True)
class DriftSummary:
    """A few read-only facts for reports."""

    schema_version: str
    camera_id: str
    task: Task
    reference_id: str
    reference_start: datetime
    reference_end: datetime
    rules_version: str
    checked_at: datetime | None
    finding: str | None
    recordings: int
    hours: float
    open_warnings: tuple[tuple[str, datetime], ...] = field(default=())


# ---------- Read and pin ----------


class DriftReader:
    """Answer for exactly the cameras of one account. Use :func:`authorized_drift_reader` to create it."""

    def __init__(
        self, context: AuthContext, repository: Repository, health: CameraHealthReader, folder: Path,
        rules: DriftRules, memo: MutableMapping[Any, Any],
    ) -> None:
        self._context, self._repository, self._health = context, repository, health
        self._folder, self.rules, self._memo = folder, rules, memo

    # Stored things

    def references(self, camera_id: str, task: Task) -> list[Reference]:
        """Return all references that were ever pinned, newest first."""
        if not self._context.can_access_camera(camera_id):
            return []
        found = [item for item in self._stored("reference-*.json", Reference)
                 if item.camera_id == camera_id and item.task == task]
        return sorted(found, key=lambda item: (item.pinned_at, item.reference_id), reverse=True)

    def labels(self, camera_id: str, task: Task) -> list[Labelled]:
        """Return the newest labels of each recording."""
        if not self._context.can_access_camera(camera_id):
            return []
        found = [item for item in self._stored("labels-*.json", Labelled)
                 if item.camera_id == camera_id and item.task == task]
        return list({item.run_id: item for item in sorted(found, key=lambda item: item.labelled_at)}.values())

    def _stored(self, pattern: str, model: Any) -> Iterator[Any]:
        for path in sorted(self._folder.glob(pattern)):
            try:
                yield model.model_validate_json(path.read_bytes())
            except (OSError, ValidationError):
                logger.warning("a stored part of model drift cannot be read")

    def _store(self, name: str, value: Reference | Labelled) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        target = self._folder / f"{name}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(value.model_dump_json(indent=1), encoding="utf-8")
        temporary.replace(target)

    # Recordings and camera health

    def cameras(self) -> list[str]:
        """Return the cameras with recordings this account may see."""
        return sorted({run.manifest.camera_id for run in self._repository.list_runs(limit=_PAGE)})

    def _runs(self, camera_id: str, start: datetime, end: datetime) -> tuple[list[StoredRun], Counter[str]]:
        """Return usable recordings that began in a period, not more than needed for each day."""
        days: dict[date, list[StoredRun]] = {}
        left_out: Counter[str] = Counter()
        for offset in range(0, _MOST_RUNS, _PAGE):
            page = self._repository.list_runs(limit=_PAGE, offset=offset)
            for run in page:
                manifest = run.manifest
                if manifest.camera_id != camera_id:
                    continue
                at = manifest.timestamp_anchor
                if (problem := unusable(run)) is not None:
                    left_out[problem] += start <= manifest.started_at < end
                elif at is not None and start <= at < end:
                    days.setdefault(at.date(), []).append(run)
            # A recording is analyzed after it was made, so nothing older than this can matter.
            if len(page) < _PAGE or page[-1].manifest.started_at < start:
                break
        chosen = []
        for runs in days.values():
            runs.sort(key=lambda run: (run.manifest.timestamp_anchor, run.manifest.run_id))
            step = max(1.0, len(runs) / _PER_DAY)
            kept = [runs[int(index * step)] for index in range(min(len(runs), _PER_DAY))]
            left_out["more_than_needed"] += len(runs) - len(kept)
            chosen += kept
        chosen.sort(key=lambda run: (run.manifest.timestamp_anchor, run.manifest.run_id))
        return chosen, +left_out

    def _numbers(self, run: StoredRun, task: Task) -> Recording:
        key = "numbers", run.manifest.run_id, task
        if key not in self._memo:
            self._memo[key] = read_recording(run, task)
        return self._memo[key]

    def _watched(self, camera_id: str, start: datetime, end: datetime) -> Samples:
        found: Samples = {}
        for metric in ("brightness", "sharpness"):
            values = [(item.at, item.value, 1.0) for item in self._health.samples(
                start, end, camera_id=camera_id, metric=metric)]
            found[metric] = hourly(values)
        silent = [
            (at, seconds if item.state == "not_arriving" else 0.0, seconds)
            for item in self._health.intervals(start, end, camera_id=camera_id, kind="camera")
            for at, seconds in split_at_hours(item.start, item.end)
        ]
        found["camera_silent"] = hourly(silent)
        return {name: samples for name, samples in found.items() if samples}

    def _moved(self, camera_id: str, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        return [(item.start, item.end) for item in self._health.intervals(
            start, end, camera_id=camera_id, kind="geometry") if item.state == "moved"]

    # Answers

    def report(self, camera_id: str, task: Task, *, now: datetime | None = None) -> DriftReport | None:
        """Repeat every daily check since the reference. ``None`` without a reference or without access."""
        references = self.references(camera_id, task)
        if not references:
            return None
        reference, moment = references[0], ensure_utc(now or utcnow())
        assert moment is not None
        times = check_times(reference, self.rules, moment)
        labels = self.labels(camera_id, task)
        readings: list[Reading] = []
        runs: list[StoredRun] = []
        if times:
            start = max(reference.end, times[0] - timedelta(days=self.rules.recent_days))
            runs, _ = self._runs(camera_id, start, times[-1])
            recordings = [self._numbers(run, task) for run in runs]
            health = self._watched(camera_id, start, times[-1])
            moved = self._moved(camera_id, start, times[-1])
            readings = [check(reference, recordings, health, labels, self.rules, at, moved) for at in times]
        warnings, standings = follow(readings, self.rules)
        recent = [run.manifest.run_id for run in runs
                  if readings and run.manifest.timestamp_anchor >= readings[-1].recent_start]
        return DriftReport(
            camera_id=camera_id, task=task, reference=reference, rules=self.rules, readings=tuple(readings),
            warnings=warnings, standings=standings, reviews_then=self._reviews(reference.run_ids, task),
            reviews_now=self._reviews(recent, task), **self._other_evidence(task, reference),
        )

    def _reviews(self, run_ids: Sequence[str], task: Task) -> ReviewOutcome:
        totals: Counter[ReviewStatus] = Counter()
        for run_id in run_ids:
            for kind, counts in self._repository.review_counts_by_type(run_id=run_id).items():
                if kind in EVENT_TYPES[task]:
                    totals.update(counts)
        return ReviewOutcome(
            confirmed=totals[ReviewStatus.CONFIRMED], dismissed=totals[ReviewStatus.DISMISSED],
            uncertain=totals[ReviewStatus.UNCERTAIN], pending=totals[ReviewStatus.PENDING])

    def _other_evidence(self, task: Task, reference: Reference) -> dict[str, str | None]:
        """Point to comparisons that used the same model file. They are not about this camera's present."""
        def same(model: Any) -> bool:
            return model is not None and model.name == reference.model_name and model.sha256.startswith(
                reference.model_version.removeprefix("sha256:"))

        if reference.model_version == "unknown":
            return {}
        try:
            compared = authorized_comparison_reader(self._context).all(task)
            shadowed = authorized_shadow_reader(self._context).all(task)
        except AuthorizationError:
            return {}
        return {
            "comparison_id": next((item.comparison_id for item in compared if same(item.current)), None),
            "shadow_id": next((item.shadow_id for item in shadowed if same(item.current) and any(
                part.camera_id == reference.camera_id for part in item.recordings)), None),
        }

    def summary(self, camera_id: str, *, now: datetime | None = None) -> tuple[DriftSummary, ...]:
        """Return the state of every model of a camera that has a reference."""
        found = []
        for task in _TASKS:
            report = self.report(camera_id, task, now=now)
            if report is None:
                continue
            last = report.latest
            found.append(DriftSummary(
                schema_version=DRIFT_SCHEMA_VERSION, camera_id=camera_id, task=task,
                reference_id=report.reference.reference_id, reference_start=report.reference.start,
                reference_end=report.reference.end, rules_version=self.rules.rules_version,
                checked_at=last.at if last else None, finding=last.finding if last else None,
                recordings=last.recent_recordings if last else 0, hours=last.recent_hours if last else 0.0,
                open_warnings=tuple((item.kind, item.opened_at) for item in report.open_warnings),
            ))
        return tuple(found)

    # On purpose

    def _may_change(self, camera_id: str) -> None:
        self._context.require(Permission.MODELS_MANAGE)
        if not self._context.can_access_camera(camera_id):
            raise AuthorizationError(Permission.MODELS_MANAGE, "this account may not use this camera")

    def pin(
        self, camera_id: str, task: Task, start: datetime, end: datetime, *, note: str = "", now: datetime | None = None,
    ) -> Reference:
        """Pin a new reference period. Older references stay, and checks begin again after the new one."""
        self._may_change(camera_id)
        first, last, moment = ensure_utc(start), ensure_utc(end), ensure_utc(now or utcnow())
        assert first is not None and last is not None and moment is not None
        if not first < last <= moment:
            raise ValueError("The reference period must have ended.")
        if last - first > timedelta(days=_REFERENCE_DAYS):
            raise ValueError(f"The reference period can be at most {_REFERENCE_DAYS} days long.")
        runs, _ = self._runs(camera_id, first, last)
        numbers = [self._numbers(run, task) for run in runs]
        # Only recordings with equal settings belong together. The largest group is the reference.
        groups: dict[str, list[Recording]] = {}
        for item in numbers:
            groups.setdefault("|".join(f"{key}={value}" for key, value in sorted(item.settings.items())), []).append(item)
        kept = max(groups.values(), key=len, default=[])
        hours = sum(item.hours for item in kept)
        if len(kept) < self.rules.min_recordings or hours < self.rules.min_hours:
            raise ValueError(
                f"Not enough to be a reference: {len(kept)} recordings with equal settings and {hours:.1f} hours. "
                f"It needs {self.rules.min_recordings} recordings and {self.rules.min_hours:g} hours.")
        if "everything" not in kept[0].settings:
            raise ValueError("The settings of these recordings were deleted, so nothing can be compared with them.")
        moved = self._moved(camera_id, first, last)
        if any(begin < item.at + timedelta(hours=item.hours) and stop > item.at for begin, stop in moved for item in kept):
            raise ValueError("The camera moved in this period. Choose one in which it stood still.")
        samples: dict[str, list[Sample]] = {}
        for item in kept:
            for name, sample in item.samples().items():
                samples.setdefault(name, []).append(sample)
        before = self.references(camera_id, task)
        model_name, model_version = next(
            settings_of(run, task)[1] for run in runs if run.manifest.run_id == kept[0].run_id)
        reference = Reference(
            reference_id=f"{moment:%Y%m%dT%H%M%S%f}-{task}-{uuid4().hex[:8]}", camera_id=camera_id, task=task, start=first, end=last,
            settings=kept[0].settings,
            model_name=model_name, model_version=model_version,
            run_ids=tuple(item.run_id for item in kept), hours=hours,
            samples={**{name: tuple(values) for name, values in samples.items()}, **self._watched(camera_id, first, last)},
            pinned_at=moment, pinned_by=self._context.actor_label, note=note.strip()[:500],
            replaces=before[0].reference_id if before else None,
        )
        self._store(f"reference-{reference.reference_id}", reference)
        return reference

    def add_labels(
        self, run_id: str, task: Task, annotations: EventAnnotationFile, labelled: list[tuple[float, float]], *,
        by_chance: bool, now: datetime | None = None,
    ) -> Labelled:
        """Store the counts of a recording that a person labelled completely. The label file is not kept."""
        run = self._repository.get_run(run_id)
        if run is None:
            raise ValueError("There is no such recording.")
        self._may_change(run.manifest.camera_id)
        events, total = [], 1
        while len(events) < total:
            page, total = self._repository.list_events(EventFilter(run_id=run_id, limit=1000, offset=len(events)))
            if not page:
                break
            events += page
        moment = now or utcnow()
        result = label_recording(
            run, task, annotations, events, labelled, chosen="random" if by_chance else "picked", at=moment,
            by=self._context.actor_label)
        self._store(f"labels-{moment:%Y%m%dT%H%M%S%f}-{task}-{uuid4().hex[:8]}", result)
        return result


def authorized_drift_reader(
    context: AuthContext, repository: Repository, *, settings: Settings | None = None,
    memo: MutableMapping[Any, Any] | None = None, rules: DriftRules | None = None,
) -> DriftReader:
    """Return a reader for exactly the cameras ``context`` may see.

    Needs ``runs:read`` and ``events:read``, and ``models:manage`` to pin or label. Call it for every request with a
    freshly checked account. ``memo`` keeps numbers of recordings; use one for each signed-in session.
    """
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.RUNS_READ, "the public demo has no cameras")
    context.require(Permission.RUNS_READ)
    context.require(Permission.EVENTS_READ)
    return DriftReader(
        context, repository.scoped_to(context.camera_scope), authorized_health_reader(context, resolved),
        resolved.effective_output_dir.resolve() / "model-drift", rules or load_rules(_RULES), {} if memo is None else memo,
    )


# ---------- Show ----------


def measure_name(name: str) -> str:
    base, _, kind = name.partition(":")
    words = kind.replace("_", " ")
    return f"{MEASURES[base]} {words}".strip() if base == "class_share" else (
        f"{MEASURES[base]}, {words}" if words else MEASURES[base])


def _value(name: str, value: float | None, *, sign: bool = False) -> str:
    if value is None:
        return "–"
    base = name.split(":")[0]
    if base in _PERCENT:
        return f"{value * 100:+.1f} points" if sign else f"{value * 100:.1f}%"
    return f"{value:+.1f}" if sign else f"{value:.1f}"


def change_rows(changes: Sequence[Change]) -> list[dict[str, str]]:
    """Return one row for each measure. A dash is unknown, never zero."""
    rows = []
    for item in changes:
        unit = "watched hours" if item.measure in HEALTH_MEASURES else (
            "labelled recordings" if item.group == "quality" else "recordings")
        words = {"steady": "No clear change", "changed": "Changed", "not_enough": "Not known"}[item.state]
        rows.append({
            "Measure": measure_name(item.measure) + (" (last day)" if item.newest_day else ""),
            "Result": f"{words}: {reason_text(item.reason)}" if item.reason else words,
            "Reference": _value(item.measure, item.reference), "Now": _value(item.measure, item.recent),
            "Difference": _value(item.measure, item.difference, sign=True),
            "Likely range": "–" if item.low is None else (
                f"{_value(item.measure, item.low, sign=True)} to {_value(item.measure, item.high, sign=True)}"
            ).replace(" points", ""),
            "Counts from": f"{item.limit * 100:g}% of the reference" if item.relative else _value(item.measure, item.limit),
            "Based on": f"{item.reference_samples:,} and {item.recent_samples:,} {unit}",
        })
    return rows


_KINDS = {
    "camera": ("Check camera or coverage",
               "The pictures or their number changed. Look at the camera first: a change there also changes predictions."),
    "quality": ("Check the model",
                "On labelled recordings chosen by chance, Lumen finds less or raises more false alarms than before."),
    "predictions": ("Look at examples",
                    "Lumen predicts differently than before. The work on site may have changed. This does not say that "
                    "the model got better or worse."),
}


def advice(reading: Reading) -> tuple[str, str]:
    """Say what to do first, and why."""
    if reading.finding in _KINDS:
        return _KINDS[reading.finding]
    if reading.finding == "steady":
        return "No clear change", "What could be compared stayed within the limits."
    if reading.finding == "new_reference_needed":
        return ("A new reference is needed",
                f"Most recordings were made with {reason_text(reading.reason or 'other_settings')}, so they are not "
                "compared with the reference.")
    if reading.reason == "no_recordings":
        return "Check camera or coverage", "There are no recordings in this period, so nothing can be compared."
    return "Not enough to say", "There are too few comparable recordings in this period."


def render_drift_panel() -> None:
    """Show the panel. This is the only entry point for a page."""
    if get_settings().is_public_demo:
        return
    with panel(
        "Is it still working as before?",
        eyebrow="Model drift",
        description=(
            "Compares the last days of one camera with a reference period. It keeps apart whether the pictures, the "
            "predictions, or the quality changed. It never trains or switches a model."
        ),
        key="model_drift_panel",
    ):
        _panel()


@st.fragment
def _panel() -> None:
    context = enforce_dashboard_auth()
    memo = st.session_state.setdefault(f"{_KEY}memo", {})
    try:
        reader = authorized_drift_reader(context, load_repository(), memo=memo)
    except AuthorizationError:
        st.session_state.pop(f"{_KEY}memo", None)
        st.info("Your account cannot open this comparison.")
        return
    except ValueError as problem:
        st.error(str(problem))
        return
    cameras = reader.cameras()
    if not cameras:
        empty_state("No recordings", "The comparison needs recordings of a camera with a known time.")
        return
    first, second = st.columns(2, gap="medium")
    with first:
        if st.session_state.get(f"{_KEY}camera") not in cameras:
            st.session_state[f"{_KEY}camera"] = cameras[0]
        camera = st.selectbox("Camera", cameras, key=f"{_KEY}camera")
    with second:
        task = st.segmented_control(
            "Model", list(_TASKS), default="phone", format_func=words_of(_TASKS), key=f"{_KEY}task") or "phone"
    with st.spinner("Reading recordings…"):
        report = reader.report(camera, task)
    if report is None:
        empty_state(
            "No reference yet",
            "Choose a period in which the camera and Lumen worked well. Later days are compared with it.", tone="info")
    else:
        _render_report(report, context)
    if context.can(Permission.MODELS_MANAGE):
        _render_pin(reader, camera, task, report)
    elif report is None:
        st.caption("An engineer can choose the reference period.")


def _render_report(report: DriftReport, context: AuthContext) -> None:
    reference, last = report.reference, report.latest
    st.caption(
        f"Reference: {reference.start:%Y-%m-%d} to {reference.end:%Y-%m-%d} UTC · {len(reference.run_ids)} recordings, "
        f"{reference.hours:.1f} hours · {own(reference.model_name)}")
    if last is None:
        st.info("The first check is at 00:00 UTC after the reference period. There is nothing to compare yet.")
        return
    for item in report.open_warnings:
        title, why = _KINDS[item.kind]
        names = ", ".join(measure_name(change.measure).lower() for change in item.because)
        st.warning(f"**{title}** · since {item.opened_at:%Y-%m-%d} · {names}. {why}")
    title, why = advice(last)
    if not report.open_warnings:
        (st.success if last.finding == "steady" else st.info)(f"**{title}.** {why}")
    for item in report.standings:
        name = _KINDS[item.kind][0]
        if item.state == "watching":
            st.caption(f"{name}: seen in {item.checks} of {report.rules.persistence_checks} checks needed for a warning.")
        elif item.state == "recovering":
            st.caption(f"{name}: gone for {item.checks} of {report.rules.recovery_checks} checks needed to end the warning.")
        elif item.state == "cooling_down":
            st.caption(f"{name}: seen again, but a warning ended less than {report.rules.cooldown_days} days ago.")
    st.caption(
        f"Last check {last.at:%Y-%m-%d %H:%M} UTC, for {last.recent_start:%Y-%m-%d} to {last.at:%Y-%m-%d}: "
        f"{last.recent_recordings} recordings, {last.recent_hours:.1f} hours.")
    for heading, groups, note in (
        ("Pictures and coverage", ("input", "coverage"),
         "Light and sharpness come from camera health, which watches running cameras only."),
        ("Predictions", ("prediction",),
         "Higher confidence is not better quality. It only says that the model is more certain."),
        ("Quality on labelled recordings", ("quality",),
         "Needs recordings that were chosen by chance and labelled completely, in both periods."),
    ):
        changes = last.of(*groups)
        st.markdown(f"**{heading}**")
        if changes:
            data_table(pd.DataFrame(change_rows(changes)), key=f"{_KEY}{groups[0]}", wrap=True, alt=heading)
        st.caption(note)
    _render_reviews(report)
    if last.excluded:
        parts = ", ".join(f"{count} with {reason_text(code)}" for code, count in last.excluded.items())
        st.caption(f"Not used for every measure: {parts}.")
    _render_links(report, context)
    with st.expander("Warnings and limits"):
        rows = [{
            "Warning": _KINDS[item.kind][0], "From": f"{item.opened_at:%Y-%m-%d}",
            "To": f"{item.closed_at:%Y-%m-%d}" if item.closed_at else "still open",
            "Because of": ", ".join(measure_name(change.measure) for change in item.because),
        } for item in report.warnings]
        if rows:
            data_table(pd.DataFrame(rows), key=f"{_KEY}warnings", wrap=True, alt="Warnings since the reference")
        else:
            st.caption("No warnings in the last checks.")
        rules = report.rules
        st.caption(
            f"Limits version {rules.rules_version} ({rules.digest[:12]}). One check a day. A warning needs "
            f"{rules.persistence_checks} checks in a row, ends after {rules.recovery_checks} without the change, and "
            f"does not come back within {rules.cooldown_days} days. The limits are in configs/monitoring/model_drift.yaml.")
        st.caption(f"Reference pinned {reference.pinned_at:%Y-%m-%d %H:%M} UTC by {own(reference.pinned_by)}."
                   + (f" Note: {own(reference.note)}" if reference.note else ""))


def _render_reviews(report: DriftReport) -> None:
    st.markdown("**What reviewers decided**")
    rows = [{
        "Period": name, "Confirmed": f"{item.confirmed:,}", "Dismissed": f"{item.dismissed:,}",
        "Uncertain": f"{item.uncertain:,}", "Waiting": f"{item.pending:,}",
        "Confirmed of decided": "–" if item.confirmed_share is None else f"{item.confirmed_share:.0%} of {item.decided:,}",
    } for name, item in (("Reference", report.reviews_then), ("Now", report.reviews_now))]
    data_table(pd.DataFrame(rows), key=f"{_KEY}reviews", wrap=True, alt="Review outcomes in both periods")
    st.caption(
        "This never leads to a warning. Reviewers see only what Lumen reported, and choose what they open, so it says "
        "nothing about what was missed.")


def _render_links(report: DriftReport, context: AuthContext) -> None:
    if context.camera_scope is not None:
        # The menu of an account limited to some cameras has no camera health.
        st.caption("Look at the observations of this camera in Events & Review.")
        return
    first, second = st.columns(2, gap="medium")
    with first:
        st.page_link("app_pages/events_review.py", label="Look at observations", icon=":material/fact_check:")
    with second:
        st.page_link("app_pages/system_health.py", label="Open camera health", icon=":material/monitor_heart:")
    if context.can(Permission.MODELS_MANAGE) and (report.comparison_id or report.shadow_id):
        st.page_link("app_pages/train_models.py", label="See model comparisons", icon=":material/compare_arrows:")


def _render_pin(reader: DriftReader, camera: str, task: Task, report: DriftReport | None) -> None:
    with st.expander("Choose a reference period" if report is None else "Replace the reference"):
        today = datetime.now(UTC).date()
        with st.form(f"{_KEY}pin", border=False):
            days = st.date_input(
                "Days (UTC)", (today - timedelta(days=7), today - timedelta(days=1)), max_value=today - timedelta(days=1),
                key=f"{_KEY}days")
            note = st.text_input("Note", key=f"{_KEY}note", max_chars=500, placeholder="Why this period")
            sure = st.checkbox("The camera and Lumen worked well in these days", key=f"{_KEY}sure")
            if report is not None:
                st.caption("The old reference is kept, but later days are compared with the new one. Warnings begin again.")
            pressed = st.form_submit_button("Pin reference", icon=":material/push_pin:")
        if not pressed:
            return
        if len(days) != 2:
            st.error("Choose the first and the last day.")
        elif not sure:
            st.error("Confirm that the camera and Lumen worked well in these days.")
        else:
            start, end = (datetime.combine(day, time(), UTC) for day in days)
            try:
                # The account is checked again here, not only when the form was drawn.
                current = authorized_drift_reader(enforce_dashboard_auth(), load_repository())
                current.pin(camera, task, start, end + timedelta(days=1), note=note)
            except (ValueError, AuthorizationError) as problem:
                st.error(str(problem))
                return
            st.rerun()


__all__ = [
    "DriftReader", "DriftReport", "DriftSummary", "ReviewOutcome", "advice", "authorized_drift_reader", "change_rows",
    "reason_text", "render_drift_panel",
]
