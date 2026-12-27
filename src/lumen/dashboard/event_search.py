"""Search the observations of all recordings with filters that can be combined. The queue of one analysis is unchanged."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.config import get_settings
from lumen.dashboard.components import data_table, empty_state, panel
from lumen.dashboard.data import (
    REVIEW_STATUS_LABELS,
    event_display_title,
    event_location_label,
    event_time_label,
)
from lumen.dashboard.i18n import own, t, words_of
from lumen.dashboard.search import LONGEST, Choice, local_time
from lumen.schemas import Event, EventType, ReviewStatus
from lumen.storage import Repository, StoredRun
from lumen.storage.repository import EventCursor

#: Another part of Lumen puts a :class:`Choice` here and opens Events & Review.
FIND_REQUEST_KEY = "events_find_request"
_STATE_KEY = "events_find_state"
_PAGE = 50
Detail = Callable[[Event, StoredRun], bool]


@dataclass
class _State:
    """What one account searches in this browser session."""

    owner: tuple[Any, ...]
    choice: Choice = field(default_factory=Choice)
    #: Grows when filters change from outside their boxes, so the boxes start with the new values.
    version: int = 0
    offset: int = 0
    cursors: dict[int, EventCursor | None] = field(default_factory=lambda: {0: None})
    #: The open observation. It stays open while filters and pages change.
    selected: str | None = None

    def use(self, choice: Choice, *, outside: bool = False) -> None:
        if choice != self.choice:
            self.choice, self.offset, self.cursors = choice, 0, {0: None}
        self.version += outside


def _state(auth: AuthContext) -> _State:
    """Return the search of this account. Somebody else, or other cameras, start with an empty one."""
    scope = auth.camera_scope
    owner = (auth.user_id, auth.role, None if scope is None else tuple(sorted(scope)))
    state = st.session_state.get(_STATE_KEY)
    if not isinstance(state, _State) or state.owner != owner:
        state = st.session_state[_STATE_KEY] = _State(owner)
    request = st.session_state.pop(FIND_REQUEST_KEY, None)
    if isinstance(request, Choice):
        state.use(request, outside=True)
        state.selected = None
    return state


def _run_name(run: StoredRun, timezone: str) -> str:
    return f"{run.manifest.camera_id} · {local_time(run.manifest.started_at, timezone)}"


def _pick(place: Any, label: str, options: list[Any], value: Any, everything: str, key: str, name: Callable[[Any], str],
          help: str | None = None) -> Any:
    """Draw a box whose first entry sets no filter."""
    choices = ["", *options]
    return place.selectbox(
        label, choices, choices.index(value) if value in options else 0, key=key, help=help,
        format_func=lambda item: name(item) if item else t(everything)) or None


def _boxes(repository: Repository, state: _State, timezone: str) -> tuple[Choice, dict[str, StoredRun]]:
    """Draw the filters and return what they say now. Only what the account may see can be chosen."""
    old, key = state.choice, f"events_find_{state.version}_"
    runs = {run.manifest.run_id: run for run in repository.list_runs(limit=200)}
    if old.run and old.run not in runs and (run := repository.get_run(old.run)) is not None:
        runs[old.run] = run
    text = st.text_input(
        "Words", old.text, max_chars=LONGEST, key=f"{key}text", placeholder="helmet confirmed 2026-12-25",
        help="Kinds, review states, days, cameras, zones, and numbers of observations or recordings, in English or Arabic. "
             "Every word must fit.")
    one, two, three = st.columns(3, gap="medium")
    first = one.date_input("From day", old.first, key=f"{key}first")
    last = one.date_input("Until day", old.last, key=f"{key}last", help="The whole day counts.")
    kind = _pick(two, "Event type", list(EventType), old.kind, "All types", f"{key}kind",
                 lambda item: t(event_display_title(item)))
    status = _pick(
        two, "Review status", list(ReviewStatus), old.status, "All statuses", f"{key}status", words_of(REVIEW_STATUS_LABELS))
    camera = _pick(three, "Camera", repository.camera_ids(), old.camera, "All cameras", f"{key}camera", str)
    # Another camera has other zones and recordings, so their boxes are other ones.
    zone = _pick(three, "Zone", repository.zone_ids(camera), old.zone, "All zones", f"{key}zone_{camera}", str)
    ids = [run_id for run_id, run in runs.items() if camera in (None, run.manifest.camera_id)]
    run = _pick(
        st, "Recording", ids, old.run, "All recordings", f"{key}run_{camera}", lambda item: _run_name(runs[item], timezone),
        help="The newest 200. Search for a number or a day to find older ones.")
    return Choice(text.strip(), first, last, camera, run, zone, kind, status), runs


def _active(state: _State, runs: dict[str, StoredRun], timezone: str) -> None:
    """Show every filter that is set, each with its own way out."""
    active = state.choice.active(lambda run_id: _run_name(runs[run_id], timezone) if run_id in runs else run_id)
    if not active:
        st.caption("No filters are set.")
        return

    def drop(name: str) -> None:
        state.use(replace(state.choice, **{name: getattr(Choice(), name)}), outside=True)

    with st.container(horizontal=True, key="events_find_active"):
        for name, label in active.items():
            st.button(label, key=f"events_find_drop_{name}", icon=":material/close:", on_click=drop, args=(name,),
                      help="Remove this filter")
        st.button("Clear all filters", key="events_find_clear", type="tertiary", on_click=lambda: state.use(Choice(), outside=True))


def render_event_search(repository: Repository, auth: AuthContext, show_detail: Detail) -> None:
    """Show the search. ``show_detail`` is the page's own evidence and review form."""
    timezone, state = get_settings().site_timezone, _state(auth)
    with panel("Find observations", eyebrow="All recordings", key="events_find_panel", description=(
            f"Days are days on the clock of {timezone}. Observations without a real time only appear while no day is set.")):
        choice, runs = _boxes(repository, state, timezone)
        if choice.first and choice.last and choice.last < choice.first:
            st.error("The last day is before the first.")
            return
        state.use(choice)
        _active(state, runs, timezone)
        filters = choice.filters(timezone, _PAGE)
        while state.offset and state.offset not in state.cursors:
            state.offset -= _PAGE
        page = repository.event_page(filters, state.cursors[state.offset])
        while state.offset and not page.events:
            state.offset -= _PAGE
            page = repository.event_page(filters, state.cursors[state.offset])
        if page.next_cursor is not None:
            state.cursors[state.offset + _PAGE] = page.next_cursor
        shown = {event.event_id: event for event in page.events}
        # Read the open one again: it may be on another page, or not fit the filters any more, or not be allowed any more.
        still = repository.get_event(state.selected) if state.selected else None
        if still is None:
            state.selected = next(iter(shown), None)
        elif still.event_id not in shown:
            shown = {still.event_id: still, **shown}
        st.markdown(f"**{page.total:,} observation{'' if page.total == 1 else 's'}**")
        if not page.events:
            empty_state("Nothing fits", "Remove a filter, or use other words.", tone="info")
        if not shown:
            return
        _render_list(state, page.events, shown, page.total, page.next_cursor is not None)
    event = shown[state.selected]
    run = repository.get_run(event.run_id)
    if run is None:
        empty_state("Selected event unavailable", "The recording may have been purged.", tone="warning")
        return
    if show_detail(event, run):
        ids = [item.event_id for item in page.events]
        if event.event_id in ids and choice.status is not None:
            # The decision takes it out of this list, so go on with the next one.
            left = ids[ids.index(event.event_id) + 1:] or ids[:ids.index(event.event_id)]
            state.selected = left[0] if left else None
        st.rerun()


def _render_list(state: _State, events: list[Event], shown: dict[str, Event], total: int, more: bool) -> None:
    here = {event.event_id for event in events}

    def label(event_id: str) -> str:
        event = shown[event_id]
        return t(f"{event_display_title(event.event_type)} · {own(event.camera_id)} · {event_time_label(event)}"
                 + ("" if event_id in here else " · not in this list"))

    ids = list(shown)
    # The key changes with the list, so the box always starts with the open observation.
    chosen = st.selectbox(
        "Open observation", ids, ids.index(state.selected) if state.selected in ids else 0, format_func=label,
        key=f"events_find_open_{state.version}_{state.offset}_{hash((state.choice, tuple(ids)))}")
    state.selected = chosen
    if not events:
        return
    data_table(pd.DataFrame([{
        "Observation": f"{'▸ ' if event.event_id == chosen else ''}{event_display_title(event.event_type)}",
        "Status": REVIEW_STATUS_LABELS[event.review_status], "Location": event_location_label(event),
        "Camera": event.camera_id, "Time": event_time_label(event),
    } for event in events]), key="events_find_table", wrap=True, height=268 if len(events) > 5 else None,
        alt="Observations that fit the filters. A triangle marks the open one.")
    if state.offset or more:
        def turn(by: int) -> None:
            state.offset += by

        back, place, on = st.columns([1, 2, 1], vertical_alignment="center")
        back.button("Previous page", key="events_find_back", disabled=not state.offset, on_click=turn, args=(-_PAGE,))
        place.caption(f"Showing {state.offset + 1:,}–{state.offset + len(events):,} of {total:,}")
        on.button("Next page", key="events_find_next", disabled=not more, on_click=turn, args=(_PAGE,))


__all__ = ["FIND_REQUEST_KEY", "render_event_search"]
