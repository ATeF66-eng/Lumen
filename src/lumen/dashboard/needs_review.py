"""The "Needs review" list on Events & Review: what to look at first to improve the models.

The list is optional and only suggests an order. The normal queue, the review form, and every stored decision stay
as they are. A chosen list stays the same while somebody works through it, and each observation is read again, with
the rights of the moment, before it is shown.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import require_backend_permission
from lumen.dashboard.camera_health import authorized_health_reader
from lumen.dashboard.components import data_table, empty_state, panel
from lumen.dashboard.data import (
    OVERVIEW_REVIEW_TARGET_KEY,
    REVIEW_STATUS_LABELS,
    RunSource,
    artifact_path,
    event_display_title,
    event_time_label,
    run_source,
)
from lumen.dashboard.event_search import FIND_REQUEST_KEY
from lumen.dashboard.i18n import own, t
from lumen.dashboard.model_comparison import authorized_comparison_reader
from lumen.eval.review_eligibility import export_for_training, read_sides
from lumen.eval.review_priority import (
    Condition,
    Knowledge,
    ReviewItem,
    ReviewList,
    choose,
)
from lumen.schemas import Event, EventType, ReviewStatus
from lumen.storage import EventFilter, Repository, StorageError, StoredRun

_KEY = "needs_review_"
_QUEUE_KEY = "events_review_queue"
_NORMAL, _SUGGESTED = "In order of time", "Needs review"
_FIND = "Find in all recordings"
_LIST_KEY = "_lumen_needs_review"
_DONE_KEY = "_lumen_needs_review_done"
_NEWS_KEY = "_lumen_needs_review_news"
#: The newest observations of each status that are looked at.
_LIMIT = 2000
_REAL = {RunSource.RECORDED_ML, RunSource.RECORDED_REHEARSAL, RunSource.LIVE}
_SUBJECTS = {"active", "inactive", "moved", "unsteady"}

Detail = Callable[[Event, StoredRun], bool]


def choose_queue() -> str:
    """Ask for the queue: "normal", "suggested", or "find". A direct link opens the normal one, a search the last."""
    if OVERVIEW_REVIEW_TARGET_KEY in st.session_state:
        st.session_state[_QUEUE_KEY] = _NORMAL
    elif FIND_REQUEST_KEY in st.session_state:
        st.session_state[_QUEUE_KEY] = _FIND
    chosen = st.segmented_control(
        "Queue", [_NORMAL, _SUGGESTED, _FIND], format_func=t, default=_NORMAL, key=_QUEUE_KEY,
        help="The suggested list helps the models most. It never changes the normal queue.",
    )
    return {_SUGGESTED: "suggested", _FIND: "find"}.get(chosen, "normal")


def _newest(repository: Repository, status: ReviewStatus) -> tuple[list[Event], int]:
    events: list[Event] = []
    cursor, total = None, 0
    while len(events) < _LIMIT:
        page = repository.event_page(EventFilter(review_status=status, limit=500), cursor)
        events += page.events
        total, cursor = page.total, page.next_cursor
        if cursor is None:
            break
    return events[:_LIMIT], total


def _conditions(auth: AuthContext, events: list[Event]):
    """Return changes that camera health noticed, and the times it was watching."""
    moments = [event.start_timestamp for event in events if event.start_timestamp is not None]
    if not moments:
        return None, ()
    since, until = min(moments) - timedelta(hours=1), max(moments) + timedelta(seconds=1)
    try:
        reader = authorized_health_reader(auth)
        changes = [
            Condition(item.camera_id, item.at, item.subject) for item in reader.transitions(since, until, limit=_LIMIT)
            if item.state in _SUBJECTS and not (item.state == "inactive" and item.previous != "active")
        ]
        watched = tuple(
            (item.camera_id, item.start, item.end) for item in reader.intervals(since, until, kind="camera"))
    except (AuthorizationError, ValueError):
        return None, ()
    return changes, watched


def _disagreed(auth: AuthContext) -> frozenset[str] | None:
    """Return events on which two compared models differ. Only people who manage models may read comparisons."""
    try:
        results = authorized_comparison_reader(auth).all()
    except AuthorizationError:
        return None
    usable = [item for item in results if item.candidate is not None]
    return frozenset(
        example.source.event_id for result in usable for example in result.examples if example.source.event_id
    ) if usable else None


def build_list(repository: Repository, auth: AuthContext, *, uncertain: bool = False) -> tuple[ReviewList, int, int]:
    """Choose from what this account may see. Returns the list, and how many observations were looked at and exist."""
    require_backend_permission(auth, Permission.EVENTS_READ)
    waiting, total = _newest(repository, ReviewStatus.PENDING)
    if uncertain:
        more, extra = _newest(repository, ReviewStatus.UNCERTAIN)
        waiting, total = [*waiting, *more], total + extra
    decided = [
        event for status in (ReviewStatus.CONFIRMED, ReviewStatus.DISMISSED)
        for event in _newest(repository, status)[0]
    ]
    runs = {run_id: repository.get_run(run_id) for run_id in {event.run_id for event in (*waiting, *decided)}}
    real = {run_id for run_id, run in runs.items() if run is not None and run_source(run) in _REAL}
    conditions, watched = _conditions(auth, waiting)

    def usable(event: Event) -> str | None:
        run = runs[event.run_id]
        if run is None:
            return "the recording was deleted"
        if event.run_id not in real:
            return "it comes from a demonstration, not from a camera"
        paths = [event.evidence.clip_path, *event.evidence.keyframe_paths]
        if any(path and artifact_path(run, path) is not None for path in paths):
            return None
        return "its pictures were deleted or never saved"

    chosen = choose(
        waiting,
        Knowledge(
            # Decisions about made-up detections say nothing about a real camera.
            decided=[event for event in decided if event.run_id in real],
            heights={run_id: run.manifest.source_height for run_id, run in runs.items() if run is not None},
            conditions=conditions, watched=watched, disagreed=_disagreed(auth),
        ),
        usable=usable,
    )
    return chosen, len(waiting), total


def render_needs_review(repository: Repository, auth: AuthContext, show_detail: Detail) -> None:
    """Show the list and the chosen observation. ``show_detail`` is the page's own evidence and review form."""
    uncertain = st.toggle("Also offer observations marked Uncertain", key=f"{_KEY}uncertain")
    scope = auth.camera_scope
    key = (auth.user_id, auth.role, None if scope is None else tuple(sorted(scope)), uncertain)
    refresh = st.button("Suggest again", key=f"{_KEY}refresh", icon=":material/refresh:")
    stored = st.session_state.get(_LIST_KEY)
    if refresh or stored is None or stored[0] != key:
        with st.spinner("Choosing"):
            stored = key, build_list(repository, auth, uncertain=uncertain)
        st.session_state[_LIST_KEY] = stored
        st.session_state[_DONE_KEY] = set()
    chosen, looked_at, total = stored[1]
    if looked_at < total:
        st.caption(f"Chosen from the newest {looked_at:,} of {total:,} waiting observations.")

    open_items, changed, surprises = _still_open(repository, chosen)
    if changed:
        # Start over without the click that led here. It was meant for an observation that is no longer open, and
        # the form of the next one has the same buttons.
        st.session_state[_NEWS_KEY] = surprises
        st.rerun()
    for text in st.session_state.pop(_NEWS_KEY, []):
        st.warning(text)
    restricted = repository.review_counts_by_type().get(EventType.RESTRICTED_ZONE_ENTRY.value, {})
    if waiting := restricted.get(ReviewStatus.PENDING, 0):
        st.info(
            f"{waiting} restricted zone observation{'s wait' if waiting > 1 else ' waits'} for a decision. "
            "This list does not sort by danger. Use the normal queue for urgent ones.")
    if not open_items:
        empty_state(
            "Nothing to suggest", "No waiting observation has evidence to decide on, or you finished this list. "
            "Choose Suggest again for a new one.", tone="info")
    else:
        _show_item(repository, open_items, chosen, show_detail)
    _render_choice(chosen)
    _render_eligibility(repository, auth)


def _still_open(
    repository: Repository, chosen: ReviewList
) -> tuple[list[tuple[ReviewItem, Event]], bool, list[str]]:
    """Read every item again. What was decided or deleted meanwhile leaves the list and is never overwritten."""
    done = st.session_state.setdefault(_DONE_KEY, set())
    items, surprises, known = [], [], len(done)
    for item in chosen.items:
        before = item.event
        if before.event_id in done:
            continue
        now = repository.get_event(before.event_id)
        if now is None:
            done.add(before.event_id)
            continue
        if (now.review_status, now.reviewed_at) != (before.review_status, before.reviewed_at):
            done.add(before.event_id)
            surprises.append(
                f"Somebody else marked \u201c{event_display_title(now.event_type)}\u201d "
                f"({event_time_label(now)}) as {REVIEW_STATUS_LABELS[now.review_status]} meanwhile. "
                "That decision was kept, and nothing of yours was saved for it.")
            continue
        items.append((item, now))
    return items, len(done) > known, surprises


def _show_item(
    repository: Repository, items: list[tuple[ReviewItem, Event]], chosen: ReviewList, show_detail: Detail
) -> None:
    by_id = {event.event_id: (item, event) for item, event in items}
    if st.session_state.get(f"{_KEY}item") not in by_id:
        st.session_state[f"{_KEY}item"] = next(iter(by_id))

    def label(event_id: str) -> str:
        item, event = by_id[event_id]
        return t(
            f"{event_display_title(event.event_type)} · {own(event.camera_id)} · {event_time_label(event)}"
            + (" · by chance" if item.random else ""))

    with panel(
        "Suggested observations", eyebrow="Needs review", key=f"{_KEY}panel",
        description="Decisions about these teach the models most. The order says nothing about danger or people.",
    ):
        st.caption(f"{len(items)} of {len(chosen.items)} left, chosen from {chosen.waiting:,} waiting incidents.")
        selected = st.selectbox("Observation", list(by_id), format_func=label, key=f"{_KEY}item")
        item, event = by_id[selected]
        st.markdown("**Why this one**")
        if item.random:
            st.markdown("- It was drawn by chance, so that ordinary cases are checked too.")
        for reason in item.reasons:
            st.markdown(f"- {reason.text}")
        if not item.reasons and not item.random:
            st.markdown("- Nothing stands out. It adds variety to the list.")
        if item.records > 1:
            st.caption(f"{item.records} records show this incident. One decision here covers only this record.")
        if item.unknown:
            st.caption(f"Not known: {'; '.join(item.unknown)}.")
    run = repository.get_run(event.run_id)
    if run is None:
        empty_state("Selected event unavailable", "The recording may have been purged.", tone="warning")
        return
    if show_detail(event, run):
        latest = repository.get_event(event.event_id)
        if latest is None or latest.reviewed_at != event.reviewed_at:
            st.session_state[_DONE_KEY].add(event.event_id)
        st.rerun()


def _render_choice(chosen: ReviewList) -> None:
    with st.expander("How the list was chosen"):
        st.caption(
            "Points for each finding, less for repeated cameras, kinds, and times of day, and at most 4 alike. "
            "One in five is drawn by chance. Compare the columns to see what the list favors.")
        names = {kind.value: event_display_title(kind) for kind in EventType}
        rows = [
            {
                "": names.get(value, value), "All waiting": f"{share:.0%}", "Suggested": f"{picked:.0%}",
                "By chance": "–" if lucky is None else f"{lucky:.0%}",
            }
            for _, value, share, picked, lucky in chosen.mix
        ]
        data_table(pd.DataFrame(rows) if rows else None, key=f"{_KEY}mix", wrap=True,
                   alt="Share of kinds and cameras among waiting, suggested, and randomly drawn incidents")
        if chosen.left_out:
            data_table(
                pd.DataFrame([
                    {"Not offered because": reason, "Incidents": count} for reason, count in chosen.left_out.items()]),
                key=f"{_KEY}left_out", wrap=True, alt="Incidents that were not offered")


def _render_eligibility(repository: Repository, auth: AuthContext) -> None:
    if not auth.can(Permission.PIPELINE_RUN):
        return
    with panel(
        "What the decisions can teach", eyebrow="Training images", key=f"{_KEY}eligible",
        description=(
            "Counts the images of decided observations that may be used for training. Nothing is copied, trained, "
            "or switched."),
    ):
        if not st.button("Count usable images", key=f"{_KEY}count"):
            return
        settings = get_settings()
        output = settings.effective_output_dir.resolve()
        try:
            require_backend_permission(auth, Permission.PIPELINE_RUN)
            with st.spinner("Looking at the images"):
                result = export_for_training(
                    repository, None, sides=read_sides(output / "review-training/split.json"),
                    base=settings.data_root / "external/review_base", cache=output / "model-comparisons")
        except (StorageError, PermissionError, ValueError, OSError) as exc:
            st.error(f"Not counted: {exc}")
            return
        names = {"phone": "Phones", "ppe": "Helmets and vests", "person": "People"}
        data_table(
            pd.DataFrame([
                {"Model": name, "Usable images": result.images.get(model, 0)} for model, name in names.items()]),
            key=f"{_KEY}usable", wrap=True, alt="Usable training images per model")
        if result.skipped:
            data_table(
                pd.DataFrame([
                    {"Not used because": reason, "Images or observations": count}
                    for reason, count in sorted(result.skipped.items())]),
                key=f"{_KEY}unusable", wrap=True, alt="Images that are not used for training, by reason")


__all__ = ["build_list", "choose_queue", "render_needs_review"]
