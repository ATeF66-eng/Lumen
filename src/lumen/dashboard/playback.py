"""Play an analyzed recording with its observations on a timeline, next to the original where that is allowed.

The annotated video has fewer pictures than the original, can begin later, and can leave stretches out. What ties both
together is the time of each analyzed picture in the source, read from ``frames.jsonl``. If the files do not fit it, there is
no timeline and no comparison: a wrong one would show the wrong moment as evidence.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from pathlib import Path
from statistics import median

import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import Settings, get_settings
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.data import (
    OVERVIEW_REVIEW_TARGET_KEY,
    REVIEW_STATUS_LABELS,
    artifact_path,
    event_display_title,
    load_run_config,
)
from lumen.dashboard.evidence_media import issue_evidence, render_evidence_media
from lumen.dashboard.i18n import t
from lumen.eval.review_eligibility import is_demonstration
from lumen.ingestion.video import VideoError, read_video_metadata
from lumen.schemas import TRUSTED_TIMESTAMP_SOURCES, Event, EventType
from lumen.storage import EventFilter, Repository, StoredRun

logger = logging.getLogger(__name__)
_SCRIPT = Path(__file__).parent / "assets" / "playback.js"
_KEY = "playback_"
MOST_MARKERS = 300
#: A letter and a shape for each kind, so nobody has to tell colors apart.
_MARKS = {
    EventType.ZONE_ENTRY: "Z", EventType.RESTRICTED_ZONE_ENTRY: "R", EventType.POSSIBLE_PHONE_USE: "P",
    EventType.POSSIBLE_MISSING_PPE: "H", EventType.UNEXPECTED_ABSENCE: "A", EventType.INACTIVITY_CANDIDATE: "I"}
REASONS = {
    "live": "Live cameras do not keep an original video.", "no_right": "Your role may not watch original videos.",
    "missing": "The original video is not on this computer any more.",
    "outside": "The original is outside Lumen's upload and data folders, so it is not shown here.",
    "format": "The original is not an MP4 file, so a browser cannot show it.",
    "changed": "The original file is not the one that was analyzed.",
    "no_times": "The times of the analyzed pictures are missing.", "times_differ": "The video does not fit the times of its pictures.",
}


# ---------- Time ----------


@dataclass(frozen=True)
class Timing:
    """How the time in the annotated video and the time in the source belong together."""

    #: (second in the annotated video, second in the source). Both run equally fast from each point to the next.
    points: tuple[tuple[float, float], ...] = ()
    #: Stretches of the source without any picture in the annotated video.
    gaps: tuple[tuple[float, float], ...] = ()
    end: float = 0.0
    reason: str | None = None

    @property
    def start(self) -> float:
        return self.points[0][1] if self.points else 0.0

    def source(self, video_s: float) -> float:
        """Return the second in the source for one in the annotated video."""
        video, source = next((item for item in reversed(self.points) if item[0] <= video_s), self.points[0])
        return source + max(0.0, video_s - video)

    def video(self, source_s: float) -> float:
        """Return the second in the annotated video, or the next one after a gap."""
        for (video, source), following in zip(self.points, (*self.points[1:], None), strict=True):
            stop = float("inf") if following is None else following[0]
            if following is not None and source_s >= following[1]:
                continue
            return min(max(video, video + source_s - source), stop)
        raise AssertionError("there is always a last stretch")


def align(times: tuple[float, ...], fps: float, frames: int, *, constant: bool) -> Timing:
    """Tie the pictures of an annotated video to their times in the source.

    ``constant`` is for live recordings: their file repeats the last picture while none came, so its clock never jumps.
    """
    if len(times) < 2 or fps <= 0 or any(later <= earlier for earlier, later in zip(times, times[1:], strict=False)):
        return Timing(reason="no_times")
    usual = median(later - earlier for earlier, later in zip(times, times[1:], strict=False))
    gaps = tuple(
        (round(earlier + usual, 3), round(later, 3)) for earlier, later in zip(times, times[1:], strict=False)
        if later - earlier > max(3 * usual, 1.0))
    end = round(times[-1] + usual, 3)
    if constant:
        if abs((times[-1] - times[0]) * fps - (frames - 1)) > max(2.0, 0.02 * frames):
            return Timing(reason="times_differ")
        return Timing(((0.0, round(times[0], 3)),), gaps, end)
    if abs(frames - len(times)) > 2:
        return Timing(reason="times_differ")
    points = [(0.0, round(times[0], 3))]
    for index, moment in enumerate(times):
        video, source = points[-1]
        # Half a picture is as exact as a video can be.
        if abs(source + index / fps - video - moment) > usual / 2:
            points.append((round(index / fps, 3), round(moment, 3)))
    if len(points) > max(20, 4 * len(gaps) + len(times) // 5):
        # The file runs faster or slower than the source all the time. Nothing can be tied to it.
        return Timing(reason="times_differ")
    return Timing(tuple(points), gaps, end)


@lru_cache(maxsize=16)
def _timing(frames: Path, video: Path, constant: bool, _changed: tuple[int, int]) -> Timing:
    try:
        with frames.open(encoding="utf-8") as handle:
            times = tuple(float(json.loads(line)["video_time_s"]) for line in handle if line.strip())
        found = read_video_metadata(video)
    except (OSError, ValueError, KeyError, TypeError, VideoError):
        return Timing(reason="no_times")
    return align(times, found.fps, found.frame_count, constant=constant)


def timing_of(run: StoredRun, video: Path) -> Timing:
    """Read how the annotated video of a run belongs to its source. Holds times only, never a picture."""
    frames = artifact_path(run, run.manifest.outputs.get("frames"))
    if frames is None:
        return Timing(reason="no_times")
    try:
        changed = frames.stat().st_mtime_ns, video.stat().st_mtime_ns
    except OSError:
        return Timing(reason="no_times")
    return _timing(frames, video, run.manifest.video_path.startswith("live://"), changed)


# ---------- The original ----------


def original_of(run: StoredRun, context: AuthContext, settings: Settings) -> tuple[Path | None, str | None]:
    """Return the original video for somebody who may watch it, or why there is none.

    It has no blur, so it needs a right of its own. A manifest can name any path, so only Lumen's own folders are served.
    """
    manifest = run.manifest
    if "://" in manifest.video_path:
        return None, "live"
    if not context.can(Permission.RUNS_ORIGINAL) or not context.can_access_camera(manifest.camera_id):
        return None, "no_right"
    path = Path(manifest.video_path)
    try:
        path = path.resolve(strict=True)
    except OSError:
        return None, "missing"
    folders = (settings.effective_output_dir / "uploads", settings.data_root)
    if not any(path.is_relative_to(folder.resolve()) for folder in folders):
        return None, "outside"
    if path.suffix.lower() != ".mp4":
        return None, "format"
    try:
        found = read_video_metadata(path)
    except VideoError:
        return None, "missing"
    same = (found.width, found.height) == (manifest.source_width, manifest.source_height)
    return (path, None) if same and abs(found.fps - manifest.source_fps) < 0.01 else (None, "changed")


# ---------- The player ----------


@dataclass(frozen=True)
class Marker:
    event_id: str
    at: float
    until: float
    label: str
    mark: str
    kind: str


def markers_of(events: list[Event], timing: Timing) -> tuple[Marker, ...]:
    """Return the observations inside the video, in order of time."""
    found = [Marker(
        event.event_id, round(event.start_video_time_s, 3), round(event.end_video_time_s, 3),
        f"{event_display_title(event.event_type)} · {REVIEW_STATUS_LABELS[event.review_status]}", _MARKS[event.event_type],
        event.event_type.value) for event in events]
    return tuple(sorted(
        (item for item in found if timing.start <= item.at <= timing.end), key=lambda item: (item.at, item.event_id)))


def clock(seconds: float) -> str:
    """Write a time in a video, with tenths."""
    tenths = round(max(0.0, seconds) * 10)
    hours, rest = divmod(tenths, 36_000)
    return (f"{hours}:" if hours else "") + f"{rest // 600:02d}:{rest % 600 / 10:04.1f}"


def player_html(
    video: tuple[str, str, str], original: tuple[str, str, str] | None, timing: Timing, markers: tuple[Marker, ...],
    *, label: str, starts_at: str | None, timezone: str, focus: str | None,
) -> str:
    """Return the player. Addresses and proofs are made by the server; everything else is escaped."""
    length = max(0.001, timing.end - timing.start)

    def place(second: float) -> str:
        return f"{100 * min(1.0, max(0.0, (second - timing.start) / length)):.3f}%"

    config = escape(json.dumps({
        "video": video, "original": original, "points": timing.points, "gaps": timing.gaps, "start": timing.start,
        "end": timing.end, "wall": starts_at, "timezone": timezone, "focus": focus,
        "markers": [{"id": item.event_id, "at": item.at, "label": item.label} for item in markers],
    }), quote=True)
    marks = "".join(
        f'<button type="button" tabindex="-1" class="lumen-play__mark" data-kind="{escape(item.kind)}" data-index="{index}" '
        f'style="left:{place(item.at)}" title="{escape(f"{item.label} · {clock(item.at)}", quote=True)}">{item.mark}</button>'
        for index, item in enumerate(markers))
    gaps = "".join(
        f'<span class="lumen-play__gap" style="left:{place(first)};width:{100 * (last - first) / length:.3f}%" '
        f'title="No pictures from {clock(first)} to {clock(last)}"></span>' for first, last in timing.gaps)
    compare = '<button type="button" data-do="compare" aria-pressed="false">Compare with original</button>' if original else ""
    second = '<video playsinline muted preload="metadata" data-original hidden aria-label="Original video"></video>' if original else ""
    return f"""
<div class="lumen-play" data-lumen-playback data-config="{config}" role="group" aria-label="{escape(label, quote=True)}">
  <div class="lumen-play__videos">
    <video playsinline preload="metadata" data-main aria-label="{escape(label, quote=True)}"></video>{second}
  </div>
  <div class="lumen-play__track">{gaps}
    <input type="range" min="{timing.start}" max="{timing.end}" step="0.1" value="{timing.start}" aria-label="Time in the video">
    <div class="lumen-play__marks">{marks}</div>
  </div>
  <div class="lumen-play__bar">
    <button type="button" data-do="play">Play</button>
    <button type="button" data-do="previous">Previous observation</button>
    <button type="button" data-do="next">Next observation</button>
    {compare}
    <span>In the video <b data-elapsed>{clock(timing.start)}</b></span>
    <span data-wall-box hidden>At the site <b data-wall></b></span>
  </div>
  <p role="status" aria-live="polite"></p>
</div>"""


_STYLE = """<style>
.lumen-play__videos { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 8px; }
.lumen-play video { width: 100%; border-radius: 12px; background: #000; }
.lumen-play video[hidden] { display: none; }
.lumen-play__track { position: relative; margin: 34px 0 8px; }
.lumen-play__track input { width: 100%; margin: 0; accent-color: var(--lumen-blue); }
.lumen-play__marks { position: absolute; inset: -30px 0 auto; height: 26px; }
.lumen-play__mark { position: absolute; width: 24px; height: 24px; padding: 0; transform: translateX(-50%); border: 1px solid var(--lumen-line);
  border-radius: 50%; background: var(--lumen-surface); color: var(--lumen-ink); font-size: 12px; cursor: pointer; }
.lumen-play__mark[data-kind="restricted_zone_entry"], .lumen-play__mark[data-kind="possible_missing_ppe"] { border-radius: 4px; }
.lumen-play__mark[aria-current="true"] { border: 2px solid var(--lumen-amber); z-index: 1; }
.lumen-play__gap { position: absolute; top: 0; bottom: 0; pointer-events: none;
  background: repeating-linear-gradient(45deg, var(--lumen-amber) 0 3px, transparent 3px 7px); opacity: .7; }
.lumen-play__bar { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
.lumen-play__bar button { min-height: 40px; padding: 0 14px; border: 1px solid var(--lumen-line); border-radius: 20px;
  background: var(--lumen-surface); color: var(--lumen-ink); cursor: pointer; }
.lumen-play__bar button:disabled { opacity: .5; cursor: default; }
.lumen-play :is(button, input):focus-visible { outline: 3px solid var(--lumen-amber); outline-offset: 2px; }
.lumen-play p { min-height: 1.4em; margin: 6px 0 0; }
@media (max-width: 640px) { .lumen-play__videos { grid-auto-flow: row; } }
</style>"""


def render_playback(repository: Repository, run: StoredRun, *, key: str, focus: str | None = None) -> None:
    """Show the annotated video of a run with its observations. ``focus`` is the observation to begin at."""
    settings, manifest = get_settings(), run.manifest
    video = artifact_path(run, manifest.outputs.get("annotated_video"))
    label = f"Annotated run video for run {manifest.run_id}"
    if video is None:
        st.caption("This recording is no longer available.")
        return
    context = None if settings.is_public_demo else enforce_dashboard_auth()
    timing = timing_of(run, video)
    issued = None if context is None else issue_evidence(video, permission=Permission.RUNS_READ, camera_id=manifest.camera_id)
    if context is None or issued is None or timing.reason is not None:
        render_evidence_media(video, alt=label, permission=Permission.RUNS_READ, camera_id=manifest.camera_id)
        if timing.reason is not None and context is not None:
            st.caption(f"No timeline: {REASONS[timing.reason]}")
        return
    scoped, events, total = repository.scoped_to(context.camera_scope), [], 0
    if context.can(Permission.EVENTS_READ):
        page = scoped.event_page(EventFilter(run_id=manifest.run_id, limit=MOST_MARKERS))
        events, total = page.events, page.total
    markers = markers_of(events, timing)
    original, problem = original_of(run, context, settings)
    second = None
    if original is not None:
        second = issue_evidence(original, permission=Permission.RUNS_ORIGINAL, camera_id=manifest.camera_id)
    trusted = manifest.timestamp_source in TRUSTED_TIMESTAMP_SOURCES and manifest.timestamp_anchor is not None and not (
        is_demonstration(run))
    st.html(_STYLE)
    st.html(
        player_html(
            issued, second, timing, markers, label=label, timezone=settings.site_timezone, focus=focus,
            starts_at=manifest.timestamp_anchor.isoformat() if trusted and manifest.timestamp_anchor else None,
        ) + f"<script>{_SCRIPT.read_text(encoding='utf-8')}</script>", unsafe_allow_javascript=True)
    notes = ["Arrow keys move the time line, N and P go to the next and previous observation, and K plays or pauses."]
    if not trusted:
        notes.append("The real time of this recording is not known.")
    if timing.gaps:
        shown = ", ".join(f"{clock(first)}–{clock(last)}" for first, last in timing.gaps[:5])
        notes.append(f"No pictures were analyzed during {shown}{' and more' if len(timing.gaps) > 5 else ''}.")
    if total > len(events):
        notes.append(f"The time line shows {len(events):,} of {total:,} observations.")
    if second is None:
        notes.append(f"No comparison with the original: {REASONS[problem or 'missing']}")
    else:
        config = load_run_config(run)
        blurred = config is not None and config.evidence.head_blur.enabled
        notes.append("The original has no boxes" + (" and is not blurred." if blurred else "."))
    st.caption(" ".join(notes))
    if markers:
        _render_open(run, markers, key)


def _render_open(run: StoredRun, markers: tuple[Marker, ...], key: str) -> None:
    """Offer the way back to the review of one observation."""
    by_id = {item.event_id: item for item in markers}
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    chosen = left.selectbox(
        "Observation on the time line", list(by_id), key=f"{_KEY}{key}_event",
        format_func=lambda item: t(f"{by_id[item].mark} · {clock(by_id[item].at)} · {by_id[item].label}"))
    if right.button("Open in review", key=f"{_KEY}{key}_open", width="stretch"):
        st.session_state[OVERVIEW_REVIEW_TARGET_KEY] = (run.manifest.run_id, chosen)
        st.switch_page("app_pages/events_review.py")


__all__ = ["MOST_MARKERS", "REASONS", "Marker", "Timing", "align", "clock", "markers_of", "original_of", "render_playback", "timing_of"]
