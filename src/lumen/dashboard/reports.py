"""Make a report for one account from everything it may see, and make files from it.

Nothing is taken from what a page happens to show. All recordings and observations of the period are read page by page.
Files are made in memory when somebody asks for them, and the account is checked again then.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from pydantic import ConfigDict

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.config import Settings, get_settings
from lumen.dashboard.camera_health import authorized_health_reader
from lumen.dashboard.data import RunSource, run_source
from lumen.dashboard.model_comparison import authorized_comparison_reader
from lumen.dashboard.model_drift import authorized_drift_reader
from lumen.dashboard.rule_releases import release_of_run
from lumen.reporting.period import Period, previous
from lumen.reporting.snapshot import (
    CameraLine,
    Counts,
    Exclusion,
    PlaceLine,
    ReportSnapshot,
    Row,
    Section,
    SectionLine,
    Totals,
    TypeLine,
    Value,
)
from lumen.schemas import (
    TRUSTED_TIMESTAMP_SOURCES,
    Event,
    EventType,
    LumenModel,
    ReviewStatus,
    RunStatus,
    ensure_utc,
    utcnow,
)
from lumen.spatial import SpatialMode, SpatialQuery
from lumen.spatial.reader import authorized_spatial_reader
from lumen.storage import EventFilter, Repository, StoredRun

logger = logging.getLogger(__name__)
_PAGE = 500
_MOST_ROWS = 20_000
#: Walking maps read every picture. More recordings than this would take minutes.
_MOST_SPATIAL_RUNS = 60
#: How far an unknown part may move a share before nothing is said about it.
_SHARE_DOUBT = 0.005
_INDUSTRIAL = {RunSource.RECORDED_ML, RunSource.LIVE}


class ReportRequest(LumenModel):
    """What a report is about. ``cameras`` is ``None`` for every camera of the account."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    period: Period
    cameras: tuple[str, ...] | None = None


class ReportRefused(PermissionError):
    """The report may not be shown or saved any more. ``code`` says why."""

    def __init__(self, code: Literal["no_right", "camera_not_allowed", "source_deleted"], text: str) -> None:
        self.code = code
        super().__init__(text)


# ---------- Reading ----------


@dataclass
class _Run:
    stored: StoredRun
    start: datetime
    end: datetime
    decided: int = 0

    @property
    def hours(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds() / 3600)


@dataclass
class _Period:
    """Everything that was found for one period."""

    period: Period
    end: datetime
    counts: Counter[ReviewStatus] = field(default_factory=Counter)
    events: list[tuple[Event, ReviewStatus, datetime | None, str | None]] = field(default_factory=list)
    hours: dict[str, float] = field(default_factory=dict)
    recordings: Counter[str] = field(default_factory=Counter)
    #: Recorded hours each recording adds, after overlaps.
    parts: list[tuple[_Run, float]] = field(default_factory=list)
    #: Every observation that was looked at, whether it was counted or left out for a reason.
    sources: set[str] = field(default_factory=set)
    excluded_runs: Counter[str] = field(default_factory=Counter)
    excluded_events: Counter[str] = field(default_factory=Counter)

    def totals(self) -> Totals:
        return Totals(
            counts=_counts(self.counts), elapsed_hours=max(0.0, (self.end - self.period.start).total_seconds() / 3600),
            camera_hours=round(sum(self.hours.values()), 6), recordings=sum(self.recordings.values()))


def _counts(found: Counter[ReviewStatus]) -> Counts:
    return Counts(**{status.value: found[status] for status in ReviewStatus})


def _add(union: list[tuple[datetime, datetime]], start: datetime, end: datetime) -> float:
    """Add a stretch to a list of separate ones, and return the seconds that are new."""
    new = max(0.0, (end - start).total_seconds())
    merged = []
    for first, last in union:
        if last < start or first > end:
            merged.append((first, last))
            continue
        new -= max(0.0, (min(last, end) - max(first, start)).total_seconds())
        start, end = min(first, start), max(last, end)
    merged.append((start, end))
    union[:] = merged
    return max(0.0, new)


class _Reader:
    """Read one scope up to one cutoff."""

    def __init__(self, repository: Repository, cameras: frozenset[str] | None, cutoff: datetime) -> None:
        self._repository, self._cameras, self._cutoff = repository, cameras, cutoff
        self._known: dict[str, StoredRun | None] = {}
        self.stored: Counter[str] = Counter()

    def wanted(self, camera_id: str) -> bool:
        return self._cameras is None or camera_id in self._cameras

    def runs(self, since: datetime) -> None:
        """Read every recording analyzed since then. It cannot have been analyzed before it was made."""
        after = None
        while True:
            page, after = self._repository.run_page(started_from=since, after=after)
            self._known.update({run.manifest.run_id: run for run in page})
            if after is None:
                return

    def _run(self, run_id: str) -> StoredRun | None:
        if run_id not in self._known:
            self._known[run_id] = self._repository.get_run(run_id)
        return self._known[run_id]

    def _problem(self, run: StoredRun) -> str | None:
        manifest = run.manifest
        if run_source(run) not in _INDUSTRIAL:
            return "not_industrial"
        # One moment decides about a recording and everything in it. An analysis that ended later was still running then.
        if manifest.status is not RunStatus.COMPLETED or manifest.finished_at > self._cutoff:
            return "not_finished"
        if manifest.timestamp_source not in TRUSTED_TIMESTAMP_SOURCES or manifest.timestamp_anchor is None:
            return "no_real_time"
        return None

    def events(self, filters: EventFilter) -> Iterator[Event]:
        after = None
        while True:
            page = self._repository.event_page(filters, after)
            yield from page.events
            after = page.next_cursor
            if after is None:
                return

    def _as_of(self, event: Event) -> tuple[ReviewStatus, datetime | None, str | None]:
        """Return the newest decision until the cutoff. Later ones are in later reports."""
        if event.review_status is ReviewStatus.PENDING:
            return ReviewStatus.PENDING, None, None
        if event.reviewed_at is not None and event.reviewed_at <= self._cutoff:
            return event.review_status, event.reviewed_at, event.dismissal_reason
        for entry in reversed(self._repository.list_audit(event.event_id)):
            if entry.action == "review" and entry.created_at <= self._cutoff and entry.new_value:
                return (ReviewStatus(entry.new_value["review_status"]), entry.created_at,
                        entry.new_value.get("dismissal_reason"))
        return ReviewStatus.PENDING, None, None

    def collect(self, period: Period) -> _Period:
        end = min(period.end, self._cutoff)
        found = _Period(period, end)
        runs: dict[str, _Run] = {}
        for run in self._known.values():
            if run is None or not self.wanted(run.manifest.camera_id) or run.manifest.started_at > self._cutoff:
                continue
            manifest, problem = run.manifest, self._problem(run)
            start = manifest.timestamp_anchor
            if problem is not None or start is None:
                # Without a real time only the day of the analysis is known.
                if period.start <= (start or manifest.started_at) < end:
                    found.excluded_runs[problem or "no_real_time"] += 1
                continue
            finish = start + timedelta(seconds=manifest.duration_s)
            if start < end and finish > period.start:
                runs[manifest.run_id] = _Run(run, start, finish)
        waiting = []
        if end > period.start:
            for event in self.events(EventFilter(start_from=period.start, start_before=end, limit=_PAGE)):
                if not self.wanted(event.camera_id):
                    continue
                self.stored[event.camera_id] += 1
                if event.created_at > self._cutoff:
                    continue
                found.sources.add(event.event_id)
                stored = self._run(event.run_id)
                problem = "not_finished" if stored is None else self._problem(stored)
                if problem is not None:
                    found.excluded_events[problem] += 1
                    continue
                status, decided_at, reason = self._as_of(event)
                waiting.append((event, status, decided_at, reason))
                if event.run_id in runs:
                    runs[event.run_id].decided += status in {ReviewStatus.CONFIRMED, ReviewStatus.DISMISSED}
        # The same time of one camera can be analyzed twice. The analysis people decided more about counts, then the newer.
        ordered = sorted(runs.values(), key=lambda item: (
            -item.decided, -item.stored.manifest.started_at.timestamp(), item.stored.manifest.run_id))
        ranks = {item.stored.manifest.run_id: rank for rank, item in enumerate(ordered)}
        by_camera: dict[str, list[_Run]] = defaultdict(list)
        unions: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
        for item in ordered:
            camera = item.stored.manifest.camera_id
            by_camera[camera].append(item)
            seconds = _add(unions[camera], max(item.start, period.start), min(item.end, end))
            if seconds <= 0 and item.hours > 0:
                # Its whole time was already counted with another analysis, so it adds nothing to any number.
                found.excluded_runs["analyzed_twice"] += 1
                continue
            found.parts.append((item, seconds / 3600))
            found.recordings[camera] += 1
            found.hours[camera] = found.hours.get(camera, 0.0) + seconds / 3600
        for event, status, decided_at, reason in waiting:
            rank, start = ranks.get(event.run_id, len(ranks)), event.start_timestamp
            assert start is not None
            if any(ranks[item.stored.manifest.run_id] < rank and item.start <= start < item.end
                   for item in by_camera[event.camera_id]):
                found.excluded_events["analyzed_twice"] += 1
                continue
            found.counts[status] += 1
            found.events.append((event, status, decided_at, reason))
        return found

    def decisions(self, period: Period) -> set[str]:
        """Name observations of any time whose newest decision until the cutoff was made in the period."""
        found: set[str] = set()
        if min(period.end, self._cutoff) <= period.start:
            return found
        # A decision that was changed after the cutoff is found by its newest time, so look until now.
        for event in self.events(EventFilter(reviewed_from=period.start, limit=_PAGE)):
            if not self.wanted(event.camera_id) or event.created_at > self._cutoff:
                continue
            run = self._run(event.run_id)
            if run is None or self._problem(run) in {"not_industrial", "not_finished"}:
                continue
            _, decided_at, _ = self._as_of(event)
            # Later than the cutoff was already left out above. One at that very moment counts, as everywhere else.
            if decided_at is not None and period.start <= decided_at < period.end:
                found.add(event.event_id)
        return found


# ---------- Lines ----------


def _place(event: Event) -> str | None:
    if event.zone_id or event.workstation_id:
        return event.zone_id or event.workstation_id
    zones = event.params.get("zone_ids") or ()
    return ", ".join(str(zone) for zone in zones) if zones else None


def _judged_share(judged: int, possible: int, unsure: Sequence[tuple[int, int]]) -> float | None:
    """Return which share of its chances a rule could judge, or ``None`` if the recordings do not tell.

    ``unsure`` holds (judged, possible) of recordings that count only in part. Nobody noted when in a recording its chances were,
    so any of them may lie in the other part. The share is told if that cannot move it by more than half a point.
    """
    more_judged = sum(item[0] for item in unsure)
    more_missed = sum(item[1] - item[0] for item in unsure)
    lowest = judged / (possible + more_missed) if possible + more_missed else None
    highest = (judged + more_judged) / (possible + more_judged) if possible + more_judged else None
    ends = [item for item in (lowest, highest) if item is not None]
    if not ends or max(ends) - min(ends) > _SHARE_DOUBT:
        return None
    return round(judged / possible if possible else ends[0], 6)


def _type_lines(found: _Period) -> tuple[TypeLine, ...]:
    counts: dict[EventType, Counter[ReviewStatus]] = defaultdict(Counter)
    for event, status, _, _ in found.events:
        counts[event.event_type][status] += 1
    lines = []
    for kind in EventType:
        hours, known, judged, possible = 0.0, False, 0, 0
        unsure: list[tuple[int, int]] = []
        for run, part in found.parts:
            coverage = run.stored.manifest.rule_coverage
            record = next((item for item in coverage.rules if item.rule_id is kind), None) if coverage else None
            if record is None:
                continue
            known = True
            if record.readiness == "ready":
                hours += part
                if record.applicable_opportunities is not None and record.evaluated_opportunities is not None:
                    if part < run.hours - 1e-6:
                        unsure.append((record.evaluated_opportunities, record.applicable_opportunities))
                        continue
                    judged += record.evaluated_opportunities
                    possible += record.applicable_opportunities
        if known or counts[kind]:
            lines.append(TypeLine(
                event_type=kind, counts=_counts(counts[kind]), watched_hours=round(hours, 6) if known else None,
                judged_share=_judged_share(judged, possible, unsure)))
    return tuple(lines)


def _lines(found: _Period) -> tuple[tuple[CameraLine, ...], tuple[PlaceLine, ...]]:
    cameras: dict[str, Counter[ReviewStatus]] = defaultdict(Counter)
    places: dict[tuple[str, str | None], Counter[ReviewStatus]] = defaultdict(Counter)
    for event, status, _, _ in found.events:
        cameras[event.camera_id][status] += 1
        places[event.camera_id, _place(event)][status] += 1
    return (
        tuple(CameraLine(
            camera_id=camera, counts=_counts(cameras[camera]), hours=round(found.hours.get(camera, 0.0), 6),
            recordings=found.recordings[camera]) for camera in sorted({*cameras, *found.recordings})),
        tuple(PlaceLine(camera_id=camera, place=place, counts=_counts(places[camera, place]))
              for camera, place in sorted(places, key=lambda item: (item[0], item[1] is None, item[1] or ""))),
    )


# ---------- Sections of other parts of Lumen ----------


def _hours(value: float) -> Value:
    return Value(name="hours", value=round(value, 4), unit="hours")


def _availability(context: AuthContext, settings: Settings, found: _Period, cameras: Sequence[str]) -> Section:
    """Time in which cameras were watched and sent pictures. Unwatched time is neither good nor bad."""
    if found.end <= found.period.start:
        return Section(key="availability", reasons=("not_started",))
    watched: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    reader = authorized_health_reader(context, settings)
    for camera in cameras:
        for item in reader.intervals(found.period.start, found.end, camera_id=camera, kind="camera"):
            watched[camera][item.state] += item.seconds / 3600
    lines = []
    for camera, states in sorted(watched.items()):
        total = sum(states.values())
        if total > 0:
            lines.append(SectionLine(subject=camera, values=(
                Value(name="watched", value=round(total, 4), unit="hours"),
                Value(name="with_pictures", value=round(states["arriving"] / total, 6), unit="share"))))
    return Section(key="availability", lines=tuple(lines), reasons=() if lines else ("not_watched",))


def _presence(context: AuthContext, repository: Repository, found: _Period) -> Section:
    """Hours of people in the picture, where positions can be trusted."""
    runs: dict[str, list[str]] = defaultdict(list)
    for run, part in found.parts:
        if part > 0:
            runs[run.stored.manifest.camera_id].append(run.stored.manifest.run_id)
    lines, reasons = [], []
    reader = authorized_spatial_reader(context, repository)
    for camera, ids in sorted(runs.items()):
        if len(ids) > _MOST_SPATIAL_RUNS:
            reasons.append("too_many_recordings")
            continue
        answer = reader.map(SpatialMode.DWELL, SpatialQuery(
            camera_id=camera, run_ids=tuple(ids), since=found.period.start, until=found.end))
        if answer.available and answer.coverage is not None:
            lines.append(SectionLine(subject=camera, values=(
                Value(name="observed", value=round(answer.coverage.observed_s / 3600, 4), unit="hours"),
                Value(name="people", value=round(answer.coverage.person_s / 3600, 4), unit="hours"))))
        else:
            reasons += answer.reasons
    return Section(key="presence", lines=tuple(lines), reasons=tuple(dict.fromkeys(reasons)) or (
        () if lines else ("no_recordings",)))


def _models(context: AuthContext, settings: Settings, cutoff: datetime) -> Section:
    """What the newest comparisons measured on labelled test images. They are not images of this period."""
    reader, lines = authorized_comparison_reader(context, settings), []
    for model in ("phone", "ppe", "person"):
        item = next((item for item in reader.all(model) if item.created_at <= cutoff and item.current is not None), None)
        part = next((part for part in item.sets if part.current), None) if item else None
        if item is None or item.current is None or part is None:
            continue
        for metrics in part.current:
            lines.append(SectionLine(subject=f"{item.current.name}: {metrics.name}", values=(
                Value(name="test_precision", value=metrics.precision, unit="share"),
                Value(name="test_recall", value=metrics.recall, unit="share"),
                Value(name="test_images", value=metrics.images, unit="count"))))
    return Section(key="models", lines=tuple(lines), reasons=() if lines else ("not_measured",))


def _drift(context: AuthContext, repository: Repository, settings: Settings, cutoff: datetime, cameras: Sequence[str]) -> Section:
    reader, lines = authorized_drift_reader(context, repository, settings=settings), []
    for camera in cameras:
        for item in reader.summary(camera, now=cutoff):
            lines.append(SectionLine(subject=f"{camera}: {item.task}", values=(
                Value(name="finding", value=None, unit="text", text=item.finding or "not_enough"),
                Value(name="open_warnings", value=len(item.open_warnings), unit="count"))))
    return Section(key="drift", lines=tuple(lines), reasons=() if lines else ("no_reference",))


def _rules(found: _Period) -> Section:
    """Which released rules recordings used. Without one they used the installed rules."""
    hours: dict[tuple[str, int], float] = defaultdict(float)
    for run, part in found.parts:
        release = release_of_run(run.stored)
        hours[run.stored.manifest.camera_id, int(release["version"]) if release else 0] += part
    return Section(key="rules", reasons=() if hours else ("no_recordings",), lines=tuple(
        SectionLine(subject=camera, values=(
            Value(name="release", value=version or None, unit="version"), _hours(value)))
        for (camera, version), value in sorted(hours.items())))


def _section(key: str, make: Callable[[], Section]) -> Section:
    """Ask one part of Lumen. If it has no answer for this account, the report says so and goes on."""
    try:
        return make()
    except AuthorizationError:
        return Section(key=key, reasons=("not_for_this_account",))
    except Exception as exc:
        logger.warning("a report section is missing: %s", type(exc).__name__)
        return Section(key=key, reasons=("could_not_be_read",))


# ---------- The report ----------


def _allowed(context: AuthContext, settings: Settings) -> None:
    if settings.is_public_demo:
        raise ReportRefused("no_right", "The public demo has no reports.")
    for permission in (Permission.RUNS_READ, Permission.EVENTS_READ):
        if not context.can(permission):
            raise ReportRefused("no_right", "This account may not read reports.")


def make_report(
    context: AuthContext, repository: Repository, request: ReportRequest, *, cutoff: datetime | None = None,
    settings: Settings | None = None,
) -> ReportSnapshot:
    """Make the report of one period for one account.

    ``cutoff`` is the moment the report knows about, now if not given. The same request with the same cutoff gives an equal
    snapshot, as long as nothing was deleted.
    """
    resolved = settings or get_settings()
    _allowed(context, resolved)
    if request.cameras is not None:
        for camera in request.cameras:
            if not context.can_access_camera(camera):
                raise ReportRefused("camera_not_allowed", "This account may not see one of these cameras.")
    moment = ensure_utc(cutoff or utcnow())
    assert moment is not None
    scoped = repository.scoped_to(context.camera_scope)
    reader = _Reader(scoped, None if request.cameras is None else frozenset(request.cameras), moment)
    period, before = request.period, previous(request.period)
    # A clock that is a little wrong must not hide a recording.
    reader.runs(before.start - timedelta(days=1))
    now = reader.collect(period)
    stored = +reader.stored
    then = reader.collect(before)
    by_camera, by_place = _lines(now)
    cameras = tuple(sorted(request.cameras)) if request.cameras is not None else tuple(sorted(
        {item.camera_id for item in by_camera} | set(then.recordings) | {item[0].camera_id for item in then.events}))
    problems = []
    if moment < period.end:
        problems.append("period_not_over")
    if not sum(then.hours.values()):
        problems.append("no_recordings_before")
    if not sum(now.hours.values()):
        problems.append("no_recordings_now")
    settings_used = [{run.stored.manifest.config_hash for run, part in item.parts if part > 0} for item in (now, then)]
    if all(settings_used) and settings_used[0] != settings_used[1]:
        problems.append("other_settings")
    rows = sorted(now.events, key=lambda item: (item[0].start_timestamp, item[0].event_id))
    codes = sorted({*now.excluded_runs, *now.excluded_events})
    decided = reader.decisions(period)
    listed = {item[0].event_id for item in rows[:_MOST_ROWS]}
    return ReportSnapshot(
        period=period, cutoff=moment, finished=moment >= period.end, cameras=cameras, totals=now.totals(),
        before_period=before, before=then.totals(), before_problems=tuple(problems), types=_type_lines(now),
        by_camera=by_camera, by_place=by_place, decisions_made=len(decided),
        decided_again=len(scoped.decided_again(period.start, now.end, moment) & {
            item[0].event_id for item in now.events}) if now.events else 0,
        exclusions=tuple(Exclusion(code=code, recordings=now.excluded_runs[code], observations=now.excluded_events[code])
                         for code in codes),
        sections=(
            _section("availability", lambda: _availability(context, resolved, now, cameras)),
            _section("presence", lambda: _presence(context, repository, now)),
            _rules(now),
            _section("models", lambda: _models(context, resolved, moment)),
            _section("drift", lambda: _drift(context, repository, resolved, moment, cameras)),
            Section(key="compliance", reasons=("no_independent_checks",)),
            Section(key="actions", reasons=("no_source",)),
        ),
        rows=tuple(Row(
            event_id=event.event_id, camera_id=event.camera_id, place=_place(event), event_type=event.event_type,
            start=event.start_timestamp, seconds=round(event.end_video_time_s - event.start_video_time_s, 3), status=status,
            dismissal=str(reason) if reason else None, decided_at=decided_at,
        ) for event, status, decided_at, reason in rows[:_MOST_ROWS]),
        rows_not_listed=max(0, len(rows) - _MOST_ROWS), stored=sum(stored[camera] for camera in cameras),
        sources=tuple(sorted((now.sources | then.sources | decided) - listed)))


def check_report(
    context: AuthContext, repository: Repository, snapshot: ReportSnapshot, *, settings: Settings | None = None,
) -> None:
    """Refuse a report that this account may not have any more, or whose observations were deleted since.

    Call it with a freshly checked account right before a report is shown, saved, or sent.
    """
    resolved = settings or get_settings()
    _allowed(context, resolved)
    # A report made with more rights than its reader has now may hold measurements the reader may not see.
    parts = {item.key for item in snapshot.sections if item.available}
    try:
        if "models" in parts:
            authorized_comparison_reader(context, resolved)
        if "drift" in parts:
            authorized_drift_reader(context, repository, settings=resolved)
        if "availability" in parts:
            authorized_health_reader(context, resolved)
    except AuthorizationError:
        raise ReportRefused("no_right", "This account may not see all parts of this report. Make it again.") from None
    for camera in {*snapshot.cameras, *(row.camera_id for row in snapshot.rows)}:
        if not context.can_access_camera(camera):
            raise ReportRefused("camera_not_allowed", "This account may not see one of the cameras of this report any more.")
    scoped, end = repository.scoped_to(context.camera_scope), min(snapshot.period.end, snapshot.cutoff)
    stored = 0 if end <= snapshot.period.start else sum(
        scoped.event_page(EventFilter(
            camera_id=camera, start_from=snapshot.period.start, start_before=end, limit=1)).total
        for camera in snapshot.cameras)
    # New observations can arrive while old ones are deleted, so everything behind a number is also looked up by name.
    names = [*(row.event_id for row in snapshot.rows), *(snapshot.sources or ())]
    there = scoped.count_existing(names)
    if there < len(names) and repository.count_existing(names) == len(names):
        raise ReportRefused("camera_not_allowed", "This account may not see one of the cameras of this report any more.")
    if stored < snapshot.stored or there < len(names) or snapshot.sources is None and _legacy_sources_changed(scoped, snapshot):
        raise ReportRefused("source_deleted", "Observations of this report were deleted. Make the report again.")


def _legacy_sources_changed(scoped: Repository, snapshot: ReportSnapshot) -> bool:
    """A replacement may have exactly the same time and status as a deleted event."""
    if not snapshot.before.counts.total and not snapshot.rows_not_listed:
        return False
    start = snapshot.before_period.start if snapshot.before.counts.total else snapshot.period.start
    if scoped.retention_may_have_removed_events(start):
        return True
    reader = _Reader(scoped, frozenset(snapshot.cameras), snapshot.cutoff)
    reader.runs(start - timedelta(days=1))
    if snapshot.before.counts.total and reader.collect(snapshot.before_period).totals() != snapshot.before:
        return True
    return bool(snapshot.rows_not_listed and reader.collect(snapshot.period).totals() != snapshot.totals)


__all__ = ["ReportRefused", "ReportRequest", "check_report", "make_report"]
