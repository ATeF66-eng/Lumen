"""Read recorded runs and answer spatial questions about them. Nothing is analyzed again.

A run is used only when its tracks, picture size, times, and view can be trusted; otherwise the answer says
why not. Runs are combined only when camera health proves that the view stayed the same all the time.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.camera.geometry import GeometryLog, GeometryRevision
from lumen.camera.history import CameraHealthReader, HealthInterval
from lumen.config import ConfigError, LoadedConfig, load_config
from lumen.context.zones import ZoneIndex
from lumen.schemas import (
    TRUSTED_TIMESTAMP_SOURCES,
    Event,
    EventType,
    ReviewStatus,
    RunManifest,
    RunStatus,
    TimestampSource,
)
from lumen.spatial.aggregate import EventPoint, Grid, SpatialAccumulator, TimeFilter
from lumen.spatial.models import (
    UNITS,
    Coverage,
    Exclusion,
    GeometryReference,
    GridInfo,
    Quantity,
    RunCapabilities,
    SpatialMode,
    SpatialQuery,
    SpatialResult,
    SpatialSummary,
    ValidInterval,
    ZoneShape,
    ZoneValue,
)
from lumen.storage import EventFilter, Repository, StoredRun

logger = logging.getLogger(__name__)
_MAX_LINE = 4_000_000
#: A rate needs a rule that could decide in at least this share of its opportunities.
MIN_RULE_COVERAGE = 0.9
#: States of the viewpoint, from camera health, in which places are not trusted.
_DOUBTFUL_VIEWS = {"moved": "camera_moved", "unsteady": "camera_unsteady", "unverified": "view_not_confirmed"}
_TRACK_MODES = (SpatialMode.DWELL, SpatialMode.MOVEMENT, SpatialMode.CONGESTION)


def authorized_spatial_reader(
    context: AuthContext, repository: Repository, *, health: CameraHealthReader | None = None,
    positions: GeometryLog | None = None,
) -> SpatialReader:
    """Return a reader for exactly the cameras ``context`` may see.

    Needs ``runs:read`` and ``events:read``. Call it for every request with a freshly checked account. Pass the
    reader of ``authorized_health_reader`` as ``health`` for the same account, and ``geometry_log(settings)`` as
    ``positions``, so recordings keep the zones of their own time after somebody changed them.
    """
    context.require(Permission.RUNS_READ)
    context.require(Permission.EVENTS_READ)
    return SpatialReader(repository.scoped_to(context.camera_scope), health=health, positions=positions)


@dataclass
class _Run:
    """A run that passed the checks, or the reasons why it did not."""

    manifest: RunManifest
    frames: Path | None
    config: Path | None
    synthetic: bool
    clock: bool
    problems: tuple[str, ...]

    @property
    def start(self) -> datetime:
        assert self.manifest.timestamp_anchor is not None
        return self.manifest.timestamp_anchor

    @property
    def end(self) -> datetime:
        return self.start + timedelta(seconds=self.manifest.duration_s)

    @property
    def live(self) -> bool:
        return self.manifest.video_path.startswith("live://")


@dataclass
class _Answer:
    """Everything that one pass over the files gives."""

    reasons: tuple[str, ...]
    runs: list[_Run] = field(default_factory=list)
    data: SpatialAccumulator | None = None
    zones: ZoneIndex | None = None
    geometry: GeometryReference | None = None
    events_excluded: Counter[str] = field(default_factory=Counter)
    gap_cap_s: float = 0.0


def _artifact(run: StoredRun, key: str) -> Path | None:
    """Return a file of the run, never one outside its folder."""
    relative = run.manifest.outputs.get(key)
    if not relative or any(character in relative for character in ("\x00", "\\", ":")):
        return None
    try:
        root = run.output_dir.resolve()
        path = (root / relative).resolve()
        return path if path != root and path.is_relative_to(root) and path.is_file() else None
    except (OSError, RuntimeError):
        return None


def _checked(run: StoredRun, include_synthetic: bool) -> _Run:
    """Find out whether positions of this run can be trusted."""
    manifest, coverage = run.manifest, run.manifest.rule_coverage
    provenance = coverage.provenance if coverage else None
    evidence = coverage.video_evidence if coverage else None
    fake = any((model.backend or "").lower() == "fake" for model in manifest.models) or (
        provenance is not None and provenance.perception == "fake"
    )
    synthetic = fake or manifest.timestamp_source is TimestampSource.SYNTHETIC or (
        provenance is not None and provenance.input_kind == "synthetic"
    )
    frames = _artifact(run, "frames")
    problems = []
    if manifest.status is not RunStatus.COMPLETED:
        problems.append("run_not_completed")
    if frames is None:
        problems.append("no_tracks_recorded")
    if synthetic and not include_synthetic:
        problems.append("synthetic_run")
    if manifest.camera_motion is None or not manifest.camera_motion.frames_analyzed:
        problems.append("camera_motion_not_measured")
    elif manifest.camera_motion.exceeded:
        problems.append("camera_moved")
    if evidence is not None and evidence.timing == "divergent":
        problems.append("frame_times_unreliable")
    clock = (
        manifest.timestamp_source in TRUSTED_TIMESTAMP_SOURCES and manifest.timestamp_anchor is not None
        and not synthetic
    )
    return _Run(manifest, frames, _artifact(run, "config"), synthetic, clock, tuple(problems))


def _pictures(run: _Run, excluded: Counter[tuple[str, str]]) -> Iterator[tuple[float, list]]:
    """Read one picture after the other: its time, and the track and box of each person."""
    assert run.frames is not None
    with run.frames.open("rb") as handle:
        while line := handle.readline(_MAX_LINE):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row["run_id"] != run.manifest.run_id or row["camera_id"] != run.manifest.camera_id:
                    excluded["picture_of_another_run", "pictures"] += 1
                    continue
                time_s = float(row["video_time_s"])
                people = [
                    (item["track_id"], tuple(float(value) for value in item["bbox"]))
                    for item in row["detections"] if item["class_name"] == "person"
                ]
                if not np.isfinite(time_s) or time_s < 0 or any(len(box) != 4 for _, box in people):
                    raise ValueError("impossible picture")
            except (ValueError, KeyError, TypeError, RecursionError):
                excluded["unreadable_picture", "pictures"] += 1
                continue
            yield time_s, people


def _settings_of(run: _Run, positions: Sequence[GeometryRevision]) -> LoadedConfig | None:
    """Return the settings of a run with the zones it used, or ``None`` if nothing on this computer has its fingerprint.

    A run keeps its settings but not its zones. They are in their own file, or, if that was changed since, with an approved
    position of the camera. The fingerprint of the run covers both, so neither a date nor a guess decides. The original settings
    are tried too, because the copy may point to the zones relatively.
    """
    paths = [path for path in (run.config, Path(run.manifest.config_path)) if path is not None and path.is_file()]
    kept = [{"zones": item.zones} for item in reversed(positions) if item.zones is not None]
    for options in ({}, *kept):
        for path in paths:
            try:
                candidate = load_config(path, **options)
            except (ConfigError, OSError, ValueError):
                continue
            if candidate.config_hash == run.manifest.config_hash:
                return candidate
    return None


def _zones(run: _Run, positions: Sequence[GeometryRevision] = ()) -> tuple[ZoneIndex | None, str]:
    """Return the zones of a run, if they are provably the ones it used."""
    loaded = _settings_of(run, positions)
    if loaded is None:
        return None, "not_proven"
    if loaded.zones is None or not loaded.zones.zones:
        return None, "none"
    if tuple(loaded.zones.resolution) != (run.manifest.source_width, run.manifest.source_height):
        return None, "not_proven"
    return ZoneIndex(loaded.zones), "proven"


class SpatialReader:
    """Answer questions about the runs of one repository. Use :func:`authorized_spatial_reader` to create it."""

    def __init__(
        self, repository: Repository, *, health: CameraHealthReader | None = None, positions: GeometryLog | None = None,
    ) -> None:
        self._repository, self._health, self._log = repository, health, positions

    def _positions(self, camera_id: str) -> list[GeometryRevision] | None:
        """A damaged history is different from a camera with no approved positions."""
        try:
            return [] if self._log is None else self._log.history(camera_id)
        except (OSError, ValueError) as exc:
            logger.warning("%s", exc)
            return None

    # ---------- What is possible ----------

    def capabilities(self, run_id: str, *, include_synthetic: bool = False) -> RunCapabilities | None:
        """Say what one run can answer, and why not. ``None`` when this account has no such run."""
        stored = self._repository.get_run(run_id)
        if stored is None:
            return None
        run = _checked(stored, include_synthetic)
        rate = run.problems or ("choose_one_event_type",)
        return RunCapabilities(
            run_id=run_id, camera_id=run.manifest.camera_id, width=run.manifest.source_width,
            height=run.manifest.source_height, synthetic=run.synthetic, clock=run.clock,
            zones=_zones(run, self._positions(run.manifest.camera_id) or ())[1],
            modes={
                **dict.fromkeys(_TRACK_MODES, run.problems),
                SpatialMode.CONFIRMED_EVENTS: run.problems, SpatialMode.UNREVIEWED_EVENTS: run.problems,
                SpatialMode.EVENT_RATE: rate, SpatialMode.NEAR_MISSES: ("no_validated_source",),
            },
        )

    def zone_shapes(self, run_id: str) -> tuple[ZoneShape, ...]:
        """Return the outlines of the zones a run provably used, for drawing."""
        stored = self._repository.get_run(run_id)
        zones = None if stored is None else _zones(
            _checked(stored, True), self._positions(stored.manifest.camera_id) or ())[0]
        return () if zones is None else tuple(
            ZoneShape(zone_id=zone.id, name=zone.name, polygon=tuple(zone.polygon)) for zone in zones.zones
        )

    # ---------- Answers ----------

    def map(self, mode: SpatialMode, query: SpatialQuery) -> SpatialResult:
        """Return one map."""
        return self.maps(query, (mode,))[mode]

    def maps(
        self, query: SpatialQuery, modes: Sequence[SpatialMode] = tuple(SpatialMode)
    ) -> dict[SpatialMode, SpatialResult]:
        """Return several maps after reading the files once."""
        answer = self._answer(query)
        return {mode: self._result(mode, query, answer) for mode in modes}

    def summary(self, query: SpatialQuery) -> SpatialSummary:
        """Return the numbers of all maps without their cells."""
        maps = self.maps(query)
        dwell = maps[SpatialMode.DWELL]
        coverage = dwell.coverage
        return SpatialSummary(
            camera_id=query.camera_id, run_ids=dwell.run_ids, synthetic=dwell.synthetic,
            available=dwell.available, reasons=dwell.reasons,
            observed_hours=None if coverage is None else coverage.observed_s / 3600,
            person_hours=None if coverage is None else coverage.person_s / 3600,
            totals={mode: item.total for mode, item in maps.items()},
            unavailable={mode: item.reasons for mode, item in maps.items() if not item.available},
            units=dict(UNITS), zones={mode: item.zones for mode, item in maps.items() if item.zones},
            exclusions=dwell.exclusions, geometry=dwell.geometry,
        )

    # ---------- One pass over the files ----------

    def _answer(self, query: SpatialQuery) -> _Answer:
        runs = []
        for run_id in query.run_ids:
            stored = self._repository.get_run(run_id)
            # The same words for a missing run, a hidden one, and one of another camera.
            if stored is None or stored.manifest.camera_id != query.camera_id:
                return _Answer(("run_not_found",))
            runs.append(_checked(stored, query.include_synthetic))
        problems = tuple(dict.fromkeys(reason for run in runs for reason in run.problems))
        if not problems and (query.since is not None or len(runs) > 1) and not all(run.clock for run in runs):
            problems = ("no_reliable_clock",)
        if problems:
            return _Answer(problems)

        positions = self._positions(query.camera_id)
        view: HealthInterval | None = None
        if len(runs) > 1:
            runs.sort(key=lambda run: (run.start, run.manifest.run_id))
            # A steady health interval cannot overrule a human-approved change
            # between (or inside) recordings. Each recording covers [start, end).
            end = max(run.end for run in runs)
            if positions is None or any(runs[0].start < item.created_at < end for item in positions):
                return _Answer(("same_view_not_proven_between_runs",))
            view, reason = self._common_view(runs)
            if reason:
                return _Answer((reason,))
        first = runs[0].manifest
        positions = positions or []
        zones, zone_state = _zones(runs[0], positions)
        data = SpatialAccumulator(
            Grid.fit(first.source_width, first.source_height, query.columns), zones, query.occupancy_threshold
        )
        # A run sampled slower than the cap would otherwise consist of gaps only.
        slowest = min(min(run.manifest.target_fps, run.manifest.source_fps) for run in runs)
        cap = max(query.gap_cap_s, 1.5 / slowest)
        answer = _Answer((), runs, data, zones, gap_cap_s=cap)
        before: datetime | None = None
        for run in runs:
            data.begin(
                run.manifest.run_id, self._time_filter(query, run, view, before), cap,
                self._events(query, run, answer.events_excluded),
            )
            try:
                for time_s, people in _pictures(run, data.excluded):
                    data.add(time_s, people)
            except OSError as exc:
                logger.warning("a recording of tracks cannot be read: %s", type(exc).__name__)
                return _Answer(("no_tracks_recorded",))
            data.end(run.manifest.duration_s)
            if run.clock:
                before = run.end if before is None else max(before, run.end)
        if data.size_mismatch:
            return _Answer(("picture_size_mismatch",))
        if data.observed_s <= 0:
            return _Answer(("no_observed_time",), runs, data, zones, gap_cap_s=cap)
        answer.geometry = GeometryReference(
            kind="single_run" if view is None else "watched_view",
            id=f"run:{first.run_id}" if view is None else f"view:{view.session_id}:{view.start.isoformat()}",
            zones=zone_state,
            # The position of that time. A later approval never moves an older recording to the new one.
            position=next((item.revision for item in reversed(positions) if item.created_at <= runs[0].start), None)
            if runs[0].clock else None,
        )
        return answer

    def _common_view(self, runs: Sequence[_Run]) -> tuple[HealthInterval | None, str]:
        """Find one unbroken stretch of a proven view that touches every run."""
        first = runs[0].manifest
        alike = {
            (run.manifest.source_width, run.manifest.source_height, run.manifest.config_hash) for run in runs
        }
        if len(alike) > 1:
            return None, "runs_have_different_settings_or_sizes"
        if self._health is None or not all(run.live for run in runs):
            return None, "same_view_not_proven_between_runs"
        end = max(run.end for run in runs)
        steady = [
            item for item in self._health.intervals(
                runs[0].start, end + timedelta(seconds=1), camera_id=first.camera_id, kind="geometry"
            )
            if item.state == "steady"
            and all(item.start < run.end and item.end > run.start for run in runs)
        ]
        if not steady:
            return None, "same_view_not_proven_between_runs"
        return max(steady, key=lambda item: item.seconds), ""

    def _time_filter(
        self, query: SpatialQuery, run: _Run, view: HealthInterval | None, before: datetime | None
    ) -> TimeFilter:
        def seconds(moment: datetime) -> float:
            return (moment - run.start).total_seconds()

        window = query.elapsed_s
        if query.since is not None and query.until is not None:
            window = seconds(query.since), seconds(query.until)
        excluded: list[tuple[float, float, str]] = []
        if before is not None:
            excluded.append((float("-inf"), seconds(before), "overlapping_run"))
        if view is not None:
            excluded += [
                (float("-inf"), seconds(view.start), "outside_the_proven_view"),
                (seconds(view.end), float("inf"), "outside_the_proven_view"),
            ]
        elif self._health is not None and run.live and run.clock:
            excluded += [
                (seconds(item.start), seconds(item.end), _DOUBTFUL_VIEWS[item.state])
                for item in self._health.intervals(
                    run.start, run.end + timedelta(seconds=1), camera_id=run.manifest.camera_id, kind="geometry"
                )
                if item.state in _DOUBTFUL_VIEWS
            ]
        return TimeFilter(window, excluded)

    def _events(self, query: SpatialQuery, run: _Run, excluded: Counter[str]) -> list[EventPoint]:
        """Return the events of a run that have a place: the person's box when the observation was opened."""
        records: dict[tuple, list[Event]] = {}
        offset = 0
        while True:
            page, total = self._repository.list_events(
                EventFilter(run_id=run.manifest.run_id, event_type=query.event_type, limit=500, offset=offset)
            )
            offset += len(page)
            for event in page:
                records.setdefault(_event_key(event), []).append(event)
            if not page or offset >= total:
                break
        points = []
        for same in records.values():
            excluded["duplicate_event"] += len(same) - 1
            reviews = {event.review_status for event in same}
            event = next((item for item in same if item.evidence.bbox is not None), same[0])
            confirmed, dismissed = ReviewStatus.CONFIRMED in reviews, ReviewStatus.DISMISSED in reviews
            if confirmed and dismissed:
                excluded["conflicting_reviews"] += 1
            elif dismissed:
                excluded["dismissed_event"] += 1
            elif event.evidence.bbox is None:
                excluded["event_without_place"] += 1
            else:
                points.append(EventPoint(event.start_video_time_s, event.evidence.bbox, confirmed))
        return points

    # ---------- Building a result ----------

    def _result(self, mode: SpatialMode, query: SpatialQuery, answer: _Answer) -> SpatialResult:
        data, reasons = answer.data, answer.reasons
        base = {
            "mode": mode, "unit": UNITS[mode], "camera_id": query.camera_id,
            "run_ids": tuple(run.manifest.run_id for run in answer.runs) or query.run_ids,
            "synthetic": any(run.synthetic for run in answer.runs),
            "occupancy_threshold": query.occupancy_threshold, "gap_cap_s": answer.gap_cap_s or query.gap_cap_s,
        }
        if mode is SpatialMode.NEAR_MISSES:
            return SpatialResult(**base, available=False, reasons=("no_validated_source",))
        if data is None:
            return SpatialResult(**base, available=False, reasons=reasons)
        ratio, rate_reasons = _rule_coverage(query.event_type, answer.runs)
        base |= {
            "grid": GridInfo(
                columns=data.grid.columns, rows=data.grid.rows, width=data.grid.width, height=data.grid.height
            ),
            "coverage": Coverage(
                observed_s=round(data.observed_s, 3), person_s=round(data.person_s, 3),
                missing_s=round(data.missing_s, 3), pictures=data.pictures, rule_evaluated_ratio=ratio,
            ),
            "valid_intervals": tuple(_interval(item, answer.runs) for item in data.intervals),
            "valid_interval_count": data.interval_count,
            "exclusions": _exclusions(answer), "geometry": answer.geometry,
        }
        if reasons:
            return SpatialResult(**base, available=False, reasons=reasons)
        hours = data.person_s / 3600
        if mode is SpatialMode.EVENT_RATE:
            if not rate_reasons and hours < query.min_person_hours:
                rate_reasons = ("too_few_person_hours",)
            events = int(data.confirmed.sum())
            base |= {
                "numerator": Quantity(value=events, unit="events"),
                "denominator": Quantity(value=round(hours, 6), unit="person_hours"),
            }
            if rate_reasons:
                return SpatialResult(**base, available=False, reasons=rate_reasons)
            need = query.min_person_hours
            exposure = data.dwell / 3600
            rates = np.divide(
                100.0 * data.confirmed, exposure, out=np.full(exposure.shape, np.nan), where=exposure >= need
            )
            return SpatialResult(
                **base, available=True, cells=_cells(rates), total=round(100 * events / hours, 3),
                zones=_zone_values(answer.zones, {
                    name: 100 * data.zone_confirmed[name] / (seconds / 3600) if seconds / 3600 >= need else None
                    for name, seconds in data.zone_dwell.items()
                }),
            )
        cells, zones, total = {
            SpatialMode.DWELL: (data.dwell, data.zone_dwell, data.person_s),
            SpatialMode.MOVEMENT: (data.entries, data.zone_entries, data.entries.sum()),
            # Crowded cells can overlap in time, so their sum means nothing.
            SpatialMode.CONGESTION: (data.crowded, data.zone_crowded, None),
            SpatialMode.CONFIRMED_EVENTS: (data.confirmed, data.zone_confirmed, data.confirmed.sum()),
            SpatialMode.UNREVIEWED_EVENTS: (data.unreviewed, data.zone_unreviewed, data.unreviewed.sum()),
        }[mode]
        return SpatialResult(
            **base, available=True, cells=_cells(cells), zones=_zone_values(answer.zones, zones),
            total=None if total is None else round(float(total), 3),
            numerator=None if total is None else Quantity(value=round(float(total), 3), unit=UNITS[mode]),
            denominator=Quantity(value=round(data.observed_s, 3), unit="observed_seconds"),
        )


def _event_key(event: Event) -> tuple:
    """Two records with the same key describe the same observation."""
    return (
        event.event_type, event.track_id, event.zone_id, event.workstation_id,
        round(event.start_video_time_s, 3),
    )


def _rule_coverage(event_type: EventType | None, runs: Sequence[_Run]) -> tuple[float | None, tuple[str, ...]]:
    """Return the lowest share of decided opportunities, and why a rate would be unfair."""
    if event_type is None:
        return None, ("choose_one_event_type",)
    ratios, versions = [], set()
    for run in runs:
        coverage = run.manifest.rule_coverage
        rule = next((item for item in coverage.rules if item.rule_id is event_type), None) if coverage else None
        if rule is None:
            return None, ("rule_coverage_unknown",)
        if rule.readiness != "ready":
            return None, ("rule_was_not_active",)
        if rule.evaluation not in {"evaluated", "partial"}:
            return None, ("rule_had_nothing_to_decide",)
        if any(target.zone_id or target.scope in {"zone", "workstation"} for target in rule.targets):
            # The people elsewhere in the picture were never checked, so their time is no fair denominator.
            return None, ("rule_watches_only_part_of_the_view",)
        if not rule.applicable_opportunities or rule.evaluated_opportunities is None:
            return None, ("rule_coverage_unknown",)
        versions.add(rule.rule_version)
        ratios.append(rule.evaluated_opportunities / rule.applicable_opportunities)
    lowest = round(min(ratios), 4) if ratios else None
    if len(versions) > 1:
        return lowest, ("rule_changed_between_runs",)
    return lowest, ("rule_coverage_too_low",) if lowest is None or lowest < MIN_RULE_COVERAGE else ()


def _cells(values: np.ndarray) -> tuple[tuple[float | None, ...], ...]:
    return tuple(
        tuple(None if np.isnan(value) else round(float(value), 3) for value in row) for row in values
    )


def _zone_values(zones: ZoneIndex | None, values: dict) -> tuple[ZoneValue, ...]:
    if zones is None:
        return ()
    return tuple(
        ZoneValue(
            zone_id=zone.id, name=zone.name,
            value=None if values[zone.id] is None else round(float(values[zone.id]), 3),
        )
        for zone in zones.zones
    )


def _interval(item: tuple[str, float, float], runs: Sequence[_Run]) -> ValidInterval:
    run_id, start, end = item
    run = next(run for run in runs if run.manifest.run_id == run_id)
    clock = [run.start + timedelta(seconds=value) for value in (start, end)] if run.clock else [None, None]
    return ValidInterval(
        run_id=run_id, start_s=round(start, 3), end_s=round(end, 3), start=clock[0], end=clock[1]
    )


def _exclusions(answer: _Answer) -> tuple[Exclusion, ...]:
    data = answer.data
    assert data is not None
    found = [
        *(Exclusion(reason=reason, amount=round(amount, 3), unit="seconds")
          for reason, amount in data.excluded_seconds.items() if amount > 0),
        *(Exclusion(reason=reason, amount=amount, unit=unit)
          for (reason, unit), amount in data.excluded.items() if amount),
        *(Exclusion(reason=reason, amount=amount, unit="events")
          for reason, amount in answer.events_excluded.items() if amount),
    ]
    return tuple(sorted(found, key=lambda item: (item.unit, item.reason)))
