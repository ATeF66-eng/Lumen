"""The spatial map on Analytics & Reports: choose, read, compare, and download. See ``docs/SPATIAL_VIEW.md``.

The numbers come from :mod:`lumen.spatial` and the drawing from :mod:`lumen.dashboard.spatial_render`. This
module only decides what may be asked and shown.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import timedelta

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.geometry import geometry_log
from lumen.config import get_settings
from lumen.dashboard.auth import (
    current_dashboard_session_token,
    enforce_dashboard_auth,
    get_dashboard_auth_service,
)
from lumen.dashboard.camera_health import authorized_health_reader
from lumen.dashboard.components import data_table, empty_state, panel
from lumen.dashboard.data import artifact_path, event_display_title, format_wall_clock, run_label
from lumen.dashboard.i18n import t
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.spatial_render import (
    UNIT_WORDS,
    MapView,
    exposure,
    legend_html,
    map_csv,
    map_html,
    map_png,
    number,
    summary,
)
from lumen.schemas import EventType
from lumen.spatial import (
    RunCapabilities,
    SpatialMode,
    SpatialQuery,
    SpatialReader,
    SpatialResult,
    authorized_spatial_reader,
)
from lumen.storage import EventFilter, Repository, StoredRun

_KEY = "spatial_"
_MEMO_KEY = "_lumen_spatial_memo"
_MEMO_SIZE = 6
_ALL_DAYS = "All days"
_WHOLE = "Whole picture"

LAYERS = {
    SpatialMode.DWELL: ("Time spent", "Seconds of all people in each cell, added up."),
    SpatialMode.MOVEMENT: ("Movement", "How often a tracked person entered a cell. A lost track starts again."),
    SpatialMode.CONGESTION: ("Crowding", "Time with several people in the same cell."),
    SpatialMode.CONFIRMED_EVENTS: ("Confirmed observations", "Observations that a reviewer confirmed."),
    SpatialMode.UNREVIEWED_EVENTS: (
        "Observations without a decision", "Possible, not established. Review them before you conclude anything."),
    SpatialMode.EVENT_RATE: (
        "Confirmed observations per 100 person-hours", "Confirmed observations against the time people were seen."),
    SpatialMode.NEAR_MISSES: ("Near misses", ""),
}
_EVENT_LAYERS = {SpatialMode.CONFIRMED_EVENTS, SpatialMode.UNREVIEWED_EVENTS, SpatialMode.EVENT_RATE}
#: Without these, zero observations would only mean that nobody looked.
_NOBODY_LOOKED = {"rule_was_not_active", "rule_had_nothing_to_decide"}

REASONS = {
    "run_not_found": "This recording is no longer available to you.",
    "run_not_completed": "The analysis did not finish.",
    "no_tracks_recorded": "This recording has no stored positions of people, only summaries.",
    "synthetic_run": "This is a demonstration run, not a real place.",
    "camera_motion_not_measured": "Nobody measured whether the camera stood still.",
    "camera_moved": "The camera moved, so one place in the picture was not always the same place.",
    "frame_times_unreliable": "The times in this video are not reliable.",
    "picture_size_mismatch": "The positions do not fit the size of the picture.",
    "no_observed_time": "Nothing was observed in this period.",
    "no_reliable_clock": "This recording has no reliable clock.",
    "same_view_not_proven_between_runs": (
        "Nothing proves that the camera pointed at the same place in both recordings. A cell could mean two "
        "different places."),
    "runs_have_different_settings_or_sizes": (
        "The two recordings used different settings, zones, rules, or picture sizes."),
    "no_validated_source": "Lumen has no reliable source for near misses yet.",
    "choose_one_event_type": "Choose one kind of observation.",
    "too_few_person_hours": "People were seen for less than 1 hour in total. A rate would be guesswork.",
    "rule_coverage_unknown": "It is not known how much of the time this rule could decide.",
    "rule_coverage_too_low": "The rule could decide in less than 90 % of the cases.",
    "rule_was_not_active": "This rule was not active in the recording.",
    "rule_had_nothing_to_decide": "This rule had nothing to decide in the recording.",
    "rule_changed_between_runs": "The rule changed between the recordings.",
    "rule_watches_only_part_of_the_view": "This rule watches only some zones, so the time of all people is no fair base.",
    # What was left out of a map.
    "gap_between_pictures": "Pauses between pictures",
    "after_the_last_picture": "After the last picture",
    "camera_unsteady": "The camera was not steady",
    "view_not_confirmed": "The view of the camera could not be checked",
    "overlapping_run": "Counted in another recording already",
    "outside_the_proven_view": "Outside the time with a proven view",
    "repeated_or_backward_picture": "Pictures with a repeated time",
    "unreadable_picture": "Unreadable entries",
    "picture_of_another_run": "Entries of another recording",
    "person_without_track": "People without a track number",
    "track_twice_in_one_picture": "The same track twice in one picture",
    "position_outside_picture": "Positions outside the picture",
    "duplicate_event": "Repeated records of one observation",
    "dismissed_event": "Dismissed observations",
    "conflicting_reviews": "Observations with contradicting reviews",
    "event_without_place": "Observations without a place",
    "event_outside_observed_time": "Observations outside the shown time",
    "event_outside_picture": "Observations outside the picture",
}


def reason_text(code: str) -> str:
    """Say a reason of the spatial service in words."""
    return REASONS.get(code, f"{code.replace('_', ' ').capitalize()}.")


@dataclass(frozen=True)
class Period:
    """A part of one recording, in seconds from its start."""

    run_id: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Selection:
    """Everything a map depends on, so that a download can ask the same question again."""

    camera_id: str
    layer: SpatialMode
    event_type: EventType | None
    columns: int
    threshold: int
    first: Period
    second: Period | None = None

    def query(self, period: Period, *, synthetic: bool) -> SpatialQuery:
        return SpatialQuery(
            camera_id=self.camera_id, run_ids=(period.run_id,), columns=self.columns,
            occupancy_threshold=self.threshold, event_type=self.event_type,
            elapsed_s=(period.start_s, period.end_s), include_synthetic=synthetic,
        )


class SpatialSource:
    """Read maps for one checked account. Create it again for every rerun and every download."""

    def __init__(self, context: AuthContext, repository: Repository, memo: dict | None = None) -> None:
        self._synthetic = get_settings().is_public_demo
        self._context, self._memo = context, {} if memo is None else memo
        self._repository = repository.scoped_to(context.camera_scope)
        self._positions = geometry_log(get_settings())
        self._plain = authorized_spatial_reader(context, repository, positions=self._positions)
        self._watched: SpatialReader | None = None
        self._base = repository

    def run(self, run_id: str) -> StoredRun | None:
        return self._repository.get_run(run_id)

    def _reader(self, *runs: StoredRun | None) -> SpatialReader:
        """Camera health only speaks about live runs. Reading it can ask another computer, so do it rarely."""
        if self._synthetic or not any(run and run.manifest.video_path.startswith("live://") for run in runs):
            return self._plain
        if self._watched is None:
            self._watched = authorized_spatial_reader(
                self._context, self._base, health=authorized_health_reader(self._context), positions=self._positions)
        return self._watched

    def capabilities(self, run_id: str) -> RunCapabilities | None:
        return self._plain.capabilities(run_id, include_synthetic=self._synthetic)

    def outlines(self, run_id: str):
        return self._plain.zone_shapes(run_id)

    def _revision(self, run: StoredRun) -> str:
        """Change whenever the run, its positions, zones, or reviews change."""
        path = artifact_path(run, run.manifest.outputs.get("frames") or "frames.jsonl")
        parts: list = [run.manifest.model_dump_json(), None if path is None else [
            path.stat().st_mtime_ns, path.stat().st_size]]
        parts.append([(shape.zone_id, shape.name, shape.polygon) for shape in self.outlines(run.manifest.run_id)])
        offset = 0
        while True:
            page, total = self._repository.list_events(
                EventFilter(run_id=run.manifest.run_id, limit=500, offset=offset))
            parts += [(item.event_id, item.review_status, str(item.reviewed_at)) for item in page]
            offset += len(page)
            if not page or offset >= total:
                break
        return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()

    def maps(self, selection: Selection, period: Period) -> dict[SpatialMode, SpatialResult]:
        """Return all maps of a period. Live runs are always read again, because camera health may change."""
        query = selection.query(period, synthetic=self._synthetic)
        run = self.run(period.run_id)
        if run is None:
            return self._plain.maps(query)
        reader = self._reader(run)
        if reader is not self._plain:
            return reader.maps(query)
        scope = self._context.camera_scope
        key = (
            self._context.user_id, self._context.role, None if scope is None else tuple(sorted(scope)),
            query.model_dump_json(), self._revision(run),
        )
        if key not in self._memo:
            while len(self._memo) >= _MEMO_SIZE:
                self._memo.pop(next(iter(self._memo)))
            self._memo[key] = reader.maps(query)
        return self._memo[key]

    def why_not_comparable(self, selection: Selection) -> str | None:
        """Return why two periods must not be put side by side, or None."""
        first, second = selection.first, selection.second
        assert second is not None
        if first.run_id == second.run_id:
            if first.start_s < second.end_s and second.start_s < first.end_s:
                return "The two periods overlap. Choose periods that do not share time."
            return None
        both = SpatialQuery(
            camera_id=selection.camera_id, run_ids=(first.run_id, second.run_id), columns=selection.columns,
            include_synthetic=self._synthetic,
        )
        result = self._reader(self.run(first.run_id), self.run(second.run_id)).map(SpatialMode.DWELL, both)
        return None if result.available else reason_text(result.reasons[0])


def unavailable(maps: dict[SpatialMode, SpatialResult], event_type: EventType | None) -> dict[SpatialMode, str]:
    """Return the layers that must not be offered, each with its reason."""
    found = {mode: reason_text(item.reasons[0]) for mode, item in maps.items() if not item.available}
    rate = maps[SpatialMode.EVENT_RATE]
    if event_type is None or set(rate.reasons) & _NOBODY_LOOKED:
        reason = reason_text(rate.reasons[0] if rate.reasons else "choose_one_event_type")
        for mode in _EVENT_LAYERS:
            found.setdefault(mode, reason)
    return found


def _title(selection: Selection) -> str:
    name = LAYERS[selection.layer][0]
    if selection.layer in _EVENT_LAYERS and selection.event_type is not None:
        name = f"{name}: {event_display_title(selection.event_type)}"
    if selection.layer is SpatialMode.CONGESTION:
        name = f"{name}: {selection.threshold} or more people"
    return name


def _clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{rest:02d}" if minutes >= 60 else f"{minutes}:{rest:02d}"


def period_text(source: SpatialSource, period: Period) -> str:
    """Name a period by the clock if the recording has a reliable one."""
    run, capabilities = source.run(period.run_id), source.capabilities(period.run_id)
    elapsed = f"{_clock(period.start_s)} to {_clock(period.end_s)} of the recording"
    if run is None or capabilities is None or not capabilities.clock or run.manifest.timestamp_anchor is None:
        return elapsed
    start = run.manifest.timestamp_anchor
    return (
        f"{format_wall_clock(start + timedelta(seconds=period.start_s))} to "
        f"{format_wall_clock(start + timedelta(seconds=period.end_s))}"
    )


def build_views(source: SpatialSource, selection: Selection) -> list[MapView]:
    """Return one map, or two that may be compared. Raises ``ValueError`` with the reason otherwise."""
    periods = [selection.first] if selection.second is None else [selection.first, selection.second]
    if selection.second is not None and (problem := source.why_not_comparable(selection)):
        raise ValueError(problem)
    views = []
    for period in periods:
        maps = source.maps(selection, period)
        if problem := unavailable(maps, selection.event_type).get(selection.layer):
            raise ValueError(problem)
        views.append(MapView(
            _title(selection), period_text(source, period), maps[selection.layer], source.outlines(period.run_id),
            per_hour=len(periods) > 1 and selection.layer is not SpatialMode.EVENT_RATE,
        ))
    if len(views) > 1:
        left, right = (view.result for view in views)
        if (left.grid, left.unit, left.gap_cap_s) != (right.grid, right.unit, right.gap_cap_s):
            raise ValueError("The two periods were not counted in the same way.")
    return views


def export(
    kind: str, selection: Selection, repository: Repository, context: AuthContext, token: str | None
) -> bytes:
    """Build a file at the moment of the click, with the rights and the data of that moment."""
    settings = get_settings()
    if token:
        service = get_dashboard_auth_service(settings)
        if service is None:
            raise AuthorizationError(Permission.RUNS_READ)
        context = service.validate_session_token(token)
    elif settings.auth_startup_required and not settings.is_public_demo:
        # Accounts were switched on after the page was opened.
        raise AuthorizationError(Permission.RUNS_READ)
    views = build_views(SpatialSource(context, repository), selection)
    if kind == "csv":
        return map_csv(views, REASONS)
    return map_png(views, scale_max=max(view.highest for view in views))


# ---------- The panel ----------


def render_spatial_panel() -> None:
    """Show the panel. This is the only entry point for a page."""
    with panel(
        "Where it happens",
        eyebrow="Spatial map",
        description=(
            "Shows where people stood, moved, and gathered in the picture of one camera, and where observations "
            "were. It uses stored positions only and shows no camera pictures."
        ),
        key="spatial_panel",
    ):
        _panel()


@st.fragment
def _panel() -> None:
    context = enforce_dashboard_auth()
    repository = load_repository()
    try:
        source = SpatialSource(context, repository, st.session_state.setdefault(_MEMO_KEY, {}))
    except AuthorizationError:
        st.session_state.pop(_MEMO_KEY, None)
        st.info("Your account cannot open this map.")
        return
    chosen = _choose_recording(repository)
    if chosen is None:
        return
    run, others = chosen
    capabilities = source.capabilities(run.manifest.run_id)
    problems = capabilities.modes[SpatialMode.DWELL] if capabilities else ("run_not_found",)
    if problems:
        empty_state("No map for this recording", " ".join(reason_text(code) for code in problems), tone="info")
        return
    if capabilities is not None and capabilities.synthetic:
        st.warning("Illustrative data from a demonstration, not a real place.")

    selection = _choose_map(source, run)
    if selection is None:
        return
    selection = _choose_comparison(source, selection, others)
    if selection is None:
        return
    try:
        views = build_views(source, selection)
    except ValueError as problem:
        title = "These periods cannot be compared" if selection.second else "No map for this period"
        empty_state(title, str(problem), tone="info")
        return
    _show(selection, views)
    if selection.layer in _EVENT_LAYERS and run.manifest.rule_coverage is None:
        st.caption("It is not known whether this rule ran the whole time, so 0 can also mean that nobody looked.")
    _downloads(selection, repository, context)


def _choice(label: str, options: list, key: str, **more):
    """A select box that falls back to the first entry when its options changed."""
    if st.session_state.get(_KEY + key) not in options:
        # Only an assignment also reaches the page. Without it the box would show the old entry.
        st.session_state[_KEY + key] = options[0]
    return st.selectbox(label, options, key=_KEY + key, **more)


def _choose_recording(repository: Repository) -> tuple[StoredRun, list[StoredRun]] | None:
    runs = repository.list_runs(limit=200)
    if not runs:
        empty_state("No recordings", "The map appears after a recording was analyzed.")
        return None
    first, second, third = st.columns([1, 1, 2], gap="medium")
    with first:
        camera = _choice("Camera", sorted({run.manifest.camera_id for run in runs}), "camera")
    of_camera = [run for run in runs if run.manifest.camera_id == camera]
    days = sorted({f"{_moment(run):%Y-%m-%d}" for run in of_camera}, reverse=True)
    with second:
        day = _choice("Day (UTC)", [_ALL_DAYS, *days], "day", format_func=t)
    offered = {
        run.manifest.run_id: run for run in of_camera if day in (_ALL_DAYS, f"{_moment(run):%Y-%m-%d}")
    }
    with third:
        run_id = _choice(
            "Recording", list(offered), "run", format_func=lambda item: t(run_label(offered[item])),
        )
    return offered[run_id], [run for run in of_camera if run.manifest.run_id != run_id]


def _moment(run: StoredRun):
    return run.manifest.timestamp_anchor or run.manifest.started_at


def _period_key(key: str, run: StoredRun) -> str:
    return f"{_KEY}{key}_{run.manifest.run_id}"


def _split(run: StoredRun) -> None:
    """Start a comparison with the two halves of the recording, unless a part was chosen already."""
    minutes = max(run.manifest.duration_s, 1.0) / 60
    if st.session_state.get(_KEY + "compare") and (
        st.session_state.get(_period_key("period", run)) in (None, (0.0, minutes))
    ):
        st.session_state[_period_key("period", run)] = (0.0, minutes / 2)
        st.session_state[_period_key("second", run)] = (minutes / 2, minutes)


def _choose_period(run: StoredRun, key: str, label: str = "Part of the recording (minutes)") -> Period:
    length = max(run.manifest.duration_s, 1.0)
    minutes = length / 60
    name = _period_key(key, run)
    st.session_state.setdefault(name, (0.0, minutes))
    start, end = st.slider(label, 0.0, minutes, step=minutes / 100, format="%.1f", key=name)
    if end <= start:
        end = min(minutes, start + minutes / 100)
        start = max(0.0, end - minutes / 100)
    return Period(run.manifest.run_id, start * 60, length if end >= minutes else end * 60)


def _event_types(run: StoredRun) -> tuple[list[EventType], dict[str, str]]:
    """Return the kinds of observations this recording can speak about, and why others are missing."""
    coverage = run.manifest.rule_coverage
    rules = {rule.rule_id: rule for rule in coverage.rules} if coverage else {}
    offered, missing = [], {}
    for kind in EventType:
        if kind is EventType.UNEXPECTED_ABSENCE:
            missing[event_display_title(kind)] = "An absence has no place in the picture."
        elif coverage and (kind not in rules or rules[kind].readiness != "ready"):
            missing[event_display_title(kind)] = reason_text("rule_was_not_active")
        else:
            offered.append(kind)
    return offered, missing


def _choose_map(source: SpatialSource, run: StoredRun) -> Selection | None:
    period = _choose_period(run, "period")
    kinds, missing = _event_types(run)
    first, second, third = st.columns([2, 2, 1], gap="medium")
    with second:
        kind = _choice("Kind of observation", kinds, "event", format_func=lambda item: t(event_display_title(item))) if kinds else None
    with third:
        columns = _choice("Cells across", [16, 24, 32, 48, 64], "columns")
    probe = Selection(run.manifest.camera_id, SpatialMode.DWELL, kind, columns, 2, period)
    maps = source.maps(probe, period)
    blocked = unavailable(maps, kind)
    offered = [mode for mode in LAYERS if mode not in blocked]
    with first:
        layer = _choice("Show", offered, "layer", format_func=lambda mode: t(LAYERS[mode][0])) if offered else None
    # A reason that stops everything is said once.
    if layer is None:
        empty_state("No map for this period", blocked[SpatialMode.DWELL], tone="info")
        return None
    with st.expander(f"Not available here ({len(blocked) + len(missing)})"):
        for name, why in [*((LAYERS[mode][0], why) for mode, why in blocked.items()), *missing.items()]:
            st.markdown(f"**{name}.** {why}")
    threshold = 2
    if layer is SpatialMode.CONGESTION:
        threshold = int(st.number_input("People in one cell from", 2, 20, 2, key=_KEY + "threshold"))
    return replace(probe, layer=layer, threshold=threshold)


def _choose_comparison(source: SpatialSource, selection: Selection, others: list[StoredRun]) -> Selection | None:
    run = source.run(selection.first.run_id)
    if run is None:
        return None
    if not st.toggle("Compare with another period", key=_KEY + "compare", on_change=_split, args=(run,)):
        return selection
    runs = {run.manifest.run_id: run, **{item.manifest.run_id: item for item in others}}
    left, right = st.columns([1, 1], gap="medium")
    with left:
        other = _choice(
            "Second recording", list(runs), "other",
            format_func=lambda item: t("The same recording" if item == run.manifest.run_id else run_label(runs[item])),
        )
    with right:
        second = _choose_period(runs[other], "second", "Part of the second recording (minutes)")
    return replace(selection, second=second)


def _show(selection: Selection, views: list[MapView]) -> None:
    outlines = views[0].outlines
    left, right = st.columns([1, 1], gap="medium")
    with left:
        opacity = st.slider("Color strength (%)", 30, 100, 100, step=10, key=_KEY + "opacity") / 100
    with right:
        names = {shape.zone_id: f"{index}  {shape.name}" for index, shape in enumerate(outlines, start=1)}
        focus = _choice(
            "Zone", ["", *names], "zone", format_func=lambda item: names.get(item) or t(_WHOLE),
        ) if names else ""
    dark = st.context.theme.type == "dark"
    scale_max = max(view.highest for view in views)
    st.markdown(f"**{views[0].title}**")
    st.caption(LAYERS[selection.layer][1])
    for view, column in zip(views, st.columns(len(views), gap="medium"), strict=True):
        with column:
            if len(views) > 1:
                st.markdown(f"**{'Second' if view is views[1] else 'First'} period**")
            st.caption(view.period)
            st.html(map_html(view, scale_max=scale_max, dark=dark, opacity=opacity, focus=focus or None))
            st.markdown(summary(view))
            if focus:
                value = next((zone.value for zone in view.result.zones if zone.zone_id == focus), None)
                st.markdown(f"In {names[focus].split('  ', 1)[1]}: **{number(view.show(value))}** {view.unit}")
            st.caption(exposure(view))
    st.html(legend_html(views[0], scale_max=scale_max, dark=dark, opacity=opacity))
    if len(views) > 1:
        st.caption(
            "Both maps use the same scale."
            + (" Values are divided by the observed time of each period." if views[0].per_hour else ""))
    if not outlines and views[0].result.geometry and views[0].result.geometry.zones == "not_proven":
        st.caption("Zones are not shown: they, or the settings, changed after this recording was analyzed.")
    if names:
        # The marks keep an Arabic name from changing the order of the line.
        st.caption("Zones: " + ", ".join(f"\u2068{name}\u2069" for name in names.values()))
    _tables(views)


def _tables(views: list[MapView]) -> None:
    labels = ["Value"] if len(views) == 1 else ["First period", "Second period"]
    with st.expander("Show the numbers"):
        zones = [
            {"Zone": zone.name, **{
                label: number(view.show(view.result.zones[index].value)) for label, view in
                zip(labels, views, strict=True)
            }} for index, zone in enumerate(views[0].result.zones)
        ]
        if zones:
            st.caption(f"Zones, in {views[0].unit}")
            data_table(pd.DataFrame(zones), key=_KEY + "zones_table", wrap=True, alt="Value of every zone")
        rows = []
        for row, values in enumerate(zip(*(view.cells for view in views), strict=True), start=1):
            for column, cell in enumerate(zip(*values, strict=True), start=1):
                if any(cell):
                    rows.append({"Row": row, "Column": column, **dict(zip(labels, cell, strict=True))})
        rows.sort(key=lambda item: -max(item[label] or 0 for label in labels))
        unknown = sum(value is None for line in views[0].cells for value in line)
        st.caption(
            f"Cells above 0, in {views[0].unit}. Row 1 is the top, column 1 the left edge."
            + (f" {unknown} cells have not enough observed time." if unknown else ""))
        data_table(
            pd.DataFrame(rows) if rows else None, key=_KEY + "cells_table", height=300,
            columns={label: st.column_config.NumberColumn(label, format="%.1f") for label in labels},
            empty_title="All cells are 0", empty_description="The time was observed, and there was nothing to count.",
            alt="Value of every cell above zero",
        )
        left_out = [
            {"Left out": reason_text(item.reason).rstrip("."), "Amount": f"{number(item.amount)} {item.unit}",
             **({} if len(views) == 1 else {"Period": label.split()[0]})}
            for label, view in zip(labels, views, strict=True) for item in view.result.exclusions
        ]
        if left_out:
            data_table(pd.DataFrame(left_out), key=_KEY + "left_out", wrap=True, alt="What was left out, and why")


def _downloads(selection: Selection, repository: Repository, context: AuthContext) -> None:
    token = current_dashboard_session_token()

    def build(kind: str) -> Callable[[], bytes]:
        return lambda: export(kind, selection, repository, context, token)

    left, right = st.columns(2, gap="medium")
    with left:
        st.download_button(
            "Download the numbers (CSV)", build("csv"), "spatial_map.csv", "text/csv",
            key=_KEY + "csv", width="stretch", on_click="ignore",
        )
    with right:
        st.download_button(
            "Download the map (PNG)", build("png"), "spatial_map.png", "image/png",
            key=_KEY + "png", width="stretch", on_click="ignore",
        )
    st.caption("The files hold totals only: no pictures, names of people, or recordings.")


__all__ = ["REASONS", "UNIT_WORDS", "Period", "Selection", "SpatialSource", "build_views", "export",
           "reason_text", "render_spatial_panel", "unavailable"]
