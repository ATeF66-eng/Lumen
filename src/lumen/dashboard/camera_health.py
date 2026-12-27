"""Camera health for the dashboard: an access-checked reader, and the panel on System Health.

:func:`authorized_health_reader` is the way for every other module to read camera health. It checks the
permission, limits the cameras to the person's own, and refuses the public demo.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from itertools import groupby

import altair as alt
import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.health import ConditionReport, GeometryStatus, HealthCondition, Severity
from lumen.camera.history import (
    CameraHealthReader,
    CameraHealthState,
    HealthHistory,
    HealthTransition,
    history_path,
    import_json,
)
from lumen.config import Settings, get_settings
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.components import data_table, empty_state, panel, status_indicator, status_row
from lumen.dashboard.data import format_wall_clock
from lumen.dashboard.i18n import own, t
from lumen.dashboard.live_media import live_media_configuration_issue
from lumen.dashboard.theme import DARK_COLORS, LIGHT_COLORS
from lumen.schemas import utcnow
from lumen.storage import StoredRun

logger = logging.getLogger(__name__)
_PERIOD = timedelta(hours=24)
_CAMERA_KEY = "camera_health_camera"
_METRIC_KEY = "camera_health_metric"

_CONDITIONS: Mapping[str, tuple[str, str]] = {
    # condition: (what it means, what to do)
    "stream_lost": ("No pictures arrive", "Check the power, cable, and network of the camera."),
    "low_rate": ("Too few pictures arrive", "Check the network, and close programs that need much computing power."),
    "dark": ("The picture is dark", "Check the lighting. Detections are less reliable now."),
    "overexposed": ("The picture is too bright", "Check for glare, or lower the exposure of the camera."),
    "soft": ("The picture lost detail", "Look at the picture. Focus, fog, or a covered lens are possible."),
    "suspected_obstruction": ("Something may cover part of the view", "Look at the picture and clear the view."),
    "possible_freeze": ("The picture may be frozen", "Compare it with the place. If it is frozen, restart the camera."),
    "shaking": ("The camera shakes", "Tighten the mount."),
    "view_changed": ("The camera points somewhere else", "Put it back, or check the zones for the new view."),
}
_SUBJECTS = {
    **{name: words[0] for name, words in _CONDITIONS.items()},
    "availability": "Pictures", "geometry": "Viewpoint", "analysis": "AI results",
}
_REASONS = {
    "stream_lost": "no pictures arrive", "no_recent_sample": "no usable picture for a while",
    "too_dark_to_tell": "too dark to tell", "too_bright_to_tell": "too bright to tell",
    "no_reference": "still learning the normal view", "warming_up": "still learning the normal view",
    "no_usable_picture_yet": "no clear picture yet", "reconnected": "starting again after a reconnect",
    "expected_rate_unknown": "the normal rate of this camera is not known",
    "detail_lost_everywhere": "detail is missing everywhere, and the cause is not known",
    "identical_but_counting": "identical pictures: a still scene or a frozen camera",
    "reference_not_found_in_picture": "the normal view was not found in the picture",
    "reference_was_not_sharp": "the normal view has too little detail to compare",
    "too_little_detail_in_reference": "the normal view has too little detail to compare",
    "no_source_counter": "this camera does not count its pictures",
    "no_picture_arrived_yet": "no picture arrived yet",
}
_METRICS = {
    "brightness": ("Brightness", "0–255"), "contrast": ("Contrast", "0–255"),
    "sharpness": ("Detail", "variance"), "view_offset": ("Distance from the normal view", "pixels"),
    "arrival_rate": ("Pictures arriving", "per second"),
    "missing_pictures": ("Missing pictures", "share"), "frame_age": ("Age of the newest picture", "seconds"),
    "capture_to_arrival": ("From reading to checking", "ms"),
    "capture_to_processed": ("From reading to the AI result", "ms"),
    "measuring_cost": ("Cost of one check", "ms"),
}
_TREND = ("brightness", "sharpness", "arrival_rate", "view_offset", "contrast", "capture_to_processed")
_STATES = {
    "online": "arrive", "recovering": "arrive again", "stale": "late", "lost": "stopped",
    "waiting": "waiting for the first one", "steady": "as normal", "unsteady": "different for now",
    "moved": "changed", "unverified": "cannot be checked", "no_reference": "still being learned",
    "not_applicable": "not checked, because this camera may move", "producing": "arrive",
    "silent": "stopped", "not_started": "not started", "active": "started", "inactive": "ended",
    "unknown": "not known",
}
_TONES = {
    Severity.CRITICAL: "critical", Severity.WARNING: "warning", Severity.NOTICE: "info",
    Severity.UNKNOWN: "neutral", Severity.OK: "success",
}
_LABELS = {
    Severity.CRITICAL: "Not working", Severity.WARNING: "Needs attention", Severity.NOTICE: "Worth a look",
    Severity.UNKNOWN: "Not known yet", Severity.OK: "OK",
}
_ORDER = list(_TONES)


def authorized_health_reader(
    context: AuthContext, settings: Settings | None = None
) -> CameraHealthReader:
    """Return a reader for exactly the cameras ``context`` may see.

    Raises :class:`AuthorizationError` without ``runs:read``, which Guests do not have, and in the public
    demo. Call it again with a freshly checked account for every request instead of keeping the reader.
    """
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.RUNS_READ, "the public demo has no cameras")
    context.require(Permission.RUNS_READ)
    histories = [HealthHistory(history_path(resolved))]
    remote = _worker_history(resolved)
    return CameraHealthReader(histories if remote is None else [*histories, remote], context.camera_scope)


def _worker_history(settings: Settings) -> HealthHistory | None:
    """Ask the configured camera worker, which may run on another computer. It sends no pictures."""
    token = settings.live_stream_upstream_token
    if live_media_configuration_issue() or token is None:
        return None
    import httpx2 as httpx

    try:
        address = httpx.URL(settings.live_stream_upstream_url)
        if address.scheme not in {"http", "https"} or not address.host or address.userinfo:
            return None
        with httpx.Client(timeout=1.0, trust_env=False) as client:
            answer = client.get(
                address.copy_with(path="/camera-health", query=b"hours=24", fragment=None),
                headers={"Authorization": f"Bearer {token.get_secret_value()}"},
            )
        answer.raise_for_status()
        return import_json(answer.text)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.info("the camera worker sent no health: %s", type(exc).__name__)
        return None


# ---------- Words ----------


def _reason(code: str) -> str:
    return _REASONS.get(code, code.replace("_", " "))


def _ago(moment: datetime | None, now: datetime) -> str:
    if moment is None:
        return "never"
    seconds = max(0, round((now - moment).total_seconds()))
    if seconds < 90:
        return f"{seconds} s ago"
    if seconds < 5400:
        return f"{round(seconds / 60)} min ago"
    return f"{round(seconds / 3600)} h ago" if seconds < 172800 else f"{round(seconds / 86400)} days ago"


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return f"{round(seconds)} s"
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def _title(state: CameraHealthState) -> str:
    return own(state.label) if state.label == state.camera_id else f"{own(state.label)} · {own(state.camera_id)}"


def _headline(state: CameraHealthState) -> tuple[str, str]:
    """Return the label and tone of one camera."""
    if state.monitoring == "missing":
        return "Not watched any more", "warning"
    if state.monitoring == "stopped":
        return "Stopped by a person", "neutral"
    return _LABELS[state.snapshot.severity], _TONES[state.snapshot.severity]


def _urgency(state: CameraHealthState) -> tuple[int, int, str]:
    """Live trouble first, then cameras nobody watches, then the rest."""
    if state.monitoring == "missing":
        return _ORDER.index(Severity.WARNING), 1, state.camera_id
    if state.monitoring == "stopped":
        return len(_ORDER), 0, state.camera_id
    return _ORDER.index(state.snapshot.severity), 0, state.camera_id


def _active(state: CameraHealthState) -> list[ConditionReport]:
    found = [item for item in state.snapshot.conditions if item.state == "active"]
    return sorted(found, key=lambda item: _ORDER.index(item.severity))


def _view_in_doubt(state: CameraHealthState) -> bool:
    """Whether the view itself changed. A silent or dark camera says nothing about the zones."""
    geometry = state.snapshot.geometry
    return geometry.warning and (
        geometry.status is GeometryStatus.MOVED
        or geometry.reason in {"reference_not_found_in_picture", "picture_size_changed"}
    )


def _ai(state: CameraHealthState, now: datetime) -> str:
    if state.analysis == "not_started":
        return "AI: no result yet"
    if not state.is_live:
        return "AI: results were arriving" if state.analysis == "producing" else "AI: results had stopped"
    word = "results arrive" if state.analysis == "producing" else "no new results"
    last = f", last one {_ago(state.last_result_at, now)}" if state.last_result_at else ""
    return f"AI: {word}{last}"


def coalesce(changes: Sequence[HealthTransition]) -> list[tuple[HealthTransition, int]]:
    """Join repeats of the same change that follow each other. Only the panel does this."""
    groups = [
        list(items) for _, items in groupby(
            sorted(changes, key=lambda item: item.at, reverse=True),
            key=lambda item: (item.camera_id, item.source_id, item.subject, item.state, item.reason),
        )
    ]
    return [(items[0], len(items)) for items in groups]


# ---------- The panel ----------


@st.fragment(run_every=5)
def render_camera_health_panel() -> None:
    """Show cameras that Lumen watches. It refreshes by itself and leaves the rest of the page alone."""
    context = enforce_dashboard_auth()
    settings = get_settings()
    if settings.is_public_demo or not settings.camera_health_panel or not context.can(Permission.RUNS_READ):
        return
    reader, now = authorized_health_reader(context, settings), utcnow()
    states = sorted(reader.current(), key=_urgency)
    with panel(
        "Camera health",
        eyebrow="Cameras",
        description="Light, sharpness, arrival of pictures, and viewpoint of the cameras Lumen reads.",
        key="camera_health_panel",
    ):
        if not settings.camera_health_monitoring:
            st.info("Watching is turned off (LUMEN_CAMERA_HEALTH_MONITORING). Only old values are shown.")
        if not states:
            empty_state(
                "Live camera connection telemetry unavailable",
                "Worker and camera reachability are unmonitored here. "
                "Values appear when live detection runs on a camera you may see.",
                tone="info",
            )
            return
        live = [state for state in states if state.is_live]
        trouble = [
            state for state in live
            if state.snapshot.severity in {Severity.CRITICAL, Severity.WARNING, Severity.NOTICE}
        ]
        missing = sum(state.monitoring == "missing" for state in states)
        status_row((
            (f"Watched now: {len(live)}", "info" if live else "neutral"),
            (f"With a finding: {len(trouble)}", "warning" if trouble else "neutral"),
            (f"Not watched any more: {missing}", "warning" if missing else "neutral"),
        ))
        if live:
            st.markdown("**Now**")
            for state in live:
                _render_state(state, now, context)
        old = [state for state in states if not state.is_live]
        if old:
            st.markdown("**Not live · last known values**")
            for state in old:
                _render_state(state, now, context)
        _render_details(reader, states, now)
        st.caption(
            "Findings are hints about the picture. They never hide or change safety events, and send no "
            "messages. Lumen has no timetable of planned pauses, so it only shows who stopped or broke off."
        )


def _render_state(state: CameraHealthState, now: datetime, context: AuthContext) -> None:
    label, tone = _headline(state)
    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(f"**{_plain(_title(state))}**", width="content")
            status_indicator(label, tone=tone)
        word = "Updated" if state.is_live else "Last seen"
        st.caption(f"{word} {_ago(state.updated_at, now)} · {_ai(state, now)}")
        geometry = state.snapshot.geometry
        if state.monitoring == "missing":
            st.markdown("Watching broke off. Start live detection again, or check the camera worker.")
        elif state.is_live:
            for item in _active(state):
                words, step = _CONDITIONS[item.condition.value]
                since = f" for {_duration((now - item.since).total_seconds())}" if item.since else ""
                st.markdown(f"- **{words}**{since}. {step}")
            if _view_in_doubt(state) and HealthCondition.VIEW_CHANGED not in state.snapshot.active:
                st.markdown(f"- **The viewpoint cannot be confirmed**: {_reason(geometry.reason)}.")
        if _view_in_doubt(state):
            until = (
                f"The zones were last proven to fit at {format_wall_clock(geometry.trusted_until)}."
                if geometry.trusted_until and geometry.reference_origin == "approved"
                else f"The view last matched its start at {format_wall_clock(geometry.trusted_until)}."
                if geometry.trusted_until else "The view was never confirmed."
            )
            st.caption(until)
            _zone_link(state.camera_id, context)


def _zone_link(camera_id: str, context: AuthContext) -> None:
    """Point to the zones, if this person may open them."""
    if context.can(Permission.ZONES_WRITE):
        st.page_link(
            "app_pages/draw_zones.py", label=f"Check the zones of {_plain(camera_id)}", icon=":material/polyline:"
        )
    elif context.can(Permission.ZONES_READ):
        st.page_link(
            "app_pages/zones_workstations.py", label=f"See the zones of {_plain(camera_id)}",
            icon=":material/layers:",
        )
    else:
        st.caption("Ask an engineer to check the zones.")


def _plain(text: str) -> str:
    """Show names from outside literally, not as formatting."""
    return "".join(f"\\{char}" if char in "\\`*_{}[]()#+-.!|<>~$:" else char for char in text)


def _render_details(
    reader: CameraHealthReader, states: Sequence[CameraHealthState], now: datetime
) -> None:
    by_key = {f"{state.camera_id}/{state.source_id}": state for state in states}
    # After a change of access, a camera chosen earlier must not stay selected.
    if st.session_state.get(_CAMERA_KEY) not in by_key:
        st.session_state.pop(_CAMERA_KEY, None)
    with st.expander("Details and history", icon=":material/query_stats:"):
        chosen = st.selectbox(
            "Camera", list(by_key), format_func=lambda key: t(_title(by_key[key])), key=_CAMERA_KEY,
        )
        state = by_key[chosen]
        if not state.is_live:
            st.caption(f"Old values from {format_wall_clock(state.updated_at)}. They do not describe the present.")
        data_table(
            pd.DataFrame([
                {
                    "Measurement": _METRICS.get(item.name, (item.name, item.unit))[0],
                    "Value": (
                        "Unavailable" if item.value is None
                        else f"{item.value:.4g} ({_METRICS.get(item.name, (item.name, item.unit))[1]})"
                    ),
                    "Samples": item.samples,
                    "Note": _reason(item.reason) if item.reason else "",
                }
                for item in state.snapshot.metrics
            ]),
            key="camera_health_metrics", alt=f"Measurements of {_title(state)}", wrap=True,
        )
        unknown = [item for item in state.snapshot.conditions if item.state == "unknown"]
        if unknown:
            st.caption("Not known: " + "; ".join(
                f"{_SUBJECTS[item.condition.value].lower()} ({_reason(item.reason)})" for item in unknown
            ))
        since = now - _PERIOD
        _render_trend(reader, state, since, now)
        _render_coverage(reader, state, since, now)
        _render_changes(reader, state, since, now)


def _render_trend(
    reader: CameraHealthReader, state: CameraHealthState, since: datetime, now: datetime
) -> None:
    metric = st.selectbox(
        "Trend of the last 24 hours", _TREND, format_func=lambda name: t(_METRICS[name][0]), key=_METRIC_KEY,
    )
    samples = [
        item for item in reader.samples(since, now, camera_id=state.camera_id, metric=metric)
        if item.source_id == state.source_id
    ]
    if len(samples) < 2:
        st.caption("There are not enough minutes to draw a line yet.")
        return
    title, unit = _METRICS[metric]
    # A new line after every pause, so that unwatched time is not drawn as if it had been measured.
    part, rows = 0, []
    for before, item in zip([None, *samples], samples, strict=False):
        part += before is not None and item.at - before.at > timedelta(minutes=3)
        rows.append({"Time": item.at, title: item.value, "part": part, "Samples": item.samples})
    colors = DARK_COLORS if st.context.theme.type == "dark" else LIGHT_COLORS
    st.altair_chart(
        alt.Chart(pd.DataFrame(rows))
        .mark_line(color=colors["blue_dark"], strokeWidth=2, point={"size": 12, "color": colors["blue_dark"]})
        .encode(
            x=alt.X("Time:T", title=None),
            y=alt.Y(f"{title}:Q", title=f"{title} ({unit})", scale=alt.Scale(zero=metric != "brightness")),
            detail="part:N",
            tooltip=[
                alt.Tooltip("Time:T", title="Time", format="%Y-%m-%d %H:%M"),
                alt.Tooltip(f"{title}:Q", title=title, format=".2f"), alt.Tooltip("Samples:Q"),
            ],
        )
        .properties(height=200, background="transparent"),
        width="stretch", alt=f"{title} of {_title(state)} in the last 24 hours",
    )
    values = [item.value for item in samples]
    st.caption(
        f"{len(samples)} minutes measured. Lowest {min(values):.4g}, highest {max(values):.4g}, "
        f"latest {values[-1]:.4g} ({unit}). Gaps were not watched."
    )


def _render_coverage(
    reader: CameraHealthReader, state: CameraHealthState, since: datetime, now: datetime
) -> None:
    totals: dict[tuple[str, str], float] = {}
    for item in reader.intervals(since, now, camera_id=state.camera_id):
        if item.source_id == state.source_id:
            totals[item.kind, item.state] = totals.get((item.kind, item.state), 0.0) + item.seconds
    watched = sum(value for (kind, _), value in totals.items() if kind == "camera")
    st.markdown(
        f"**Measured in the last 24 hours:** watched {_duration(watched)}, "
        f"pictures arrived for {_duration(totals.get(('camera', 'arriving'), 0))}, "
        f"AI results for {_duration(totals.get(('analysis', 'producing'), 0))}, "
        f"viewpoint confirmed for {_duration(totals.get(('geometry', 'steady'), 0))}."
    )
    st.caption("Nothing is known about the time that was not watched.")


def _render_changes(
    reader: CameraHealthReader, state: CameraHealthState, since: datetime, now: datetime
) -> None:
    changes = [
        item for item in reader.transitions(since, now, camera_id=state.camera_id)
        if item.source_id == state.source_id
    ]
    data_table(
        pd.DataFrame([
            {
                "When": format_wall_clock(item.at),
                "What": _SUBJECTS.get(item.subject, item.subject),
                "Change": _STATES.get(item.state, item.state) + (f" (×{count})" if count > 1 else ""),
                "Reason": _reason(item.reason),
            }
            for item, count in coalesce(changes)[:30]
        ]) if changes else None,
        key="camera_health_changes", wrap=True, alt=f"Changes of {_title(state)} in the last 24 hours",
        empty_title="No changes", empty_description="Nothing changed in the last 24 hours.",
    )


def render_recorded_camera_state(runs: Sequence[StoredRun]) -> None:
    """Show what finished recordings know about their camera. This is history, never the present."""
    newest: dict[str, StoredRun] = {}
    for run in runs:
        newest.setdefault(run.manifest.camera_id, run)
    rows = [
        {
            "Camera": camera_id,
            "Recording ended": format_wall_clock(run.manifest.finished_at),
            "Movement in that recording": (
                "Not measured" if motion is None else "Moved" if motion.exceeded else "Stayed still"
            ),
            "Compared pictures": 0 if motion is None else motion.frames_analyzed,
        }
        for camera_id, run in newest.items()
        for motion in [run.manifest.camera_motion]
    ]
    if rows:
        with panel(
            "From finished recordings",
            eyebrow="History",
            description="The newest finished analysis of each camera. It says nothing about the camera now.",
            key="camera_health_recorded_panel",
        ):
            data_table(
                pd.DataFrame(rows), key="camera_health_recorded", wrap=True,
                alt="Camera movement in the newest finished recording of each camera",
            )
