"""Search and go anywhere with Ctrl+K or Cmd+K, or with the button that phones show too."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.data import OVERVIEW_REVIEW_TARGET_KEY, event_display_title, event_time_label
from lumen.dashboard.event_search import FIND_REQUEST_KEY
from lumen.dashboard.i18n import own
from lumen.dashboard.registry import PageDefinition, permission_for_page
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.search import LONGEST, Choice, find, local_time
from lumen.schemas import Event

_KEY = "lumen_palette_"
_MORE = 20
_STYLE = """<style>
/* As high as the header of Streamlit, and below its menu. On a phone the open menu lies over it, and so does its button to close. */
.st-key-lumen_palette { position: fixed; top: 9px; right: 172px; z-index: 999990; width: auto; }
.st-key-lumen_palette button { height: 40px; min-height: 40px; padding: 0 16px; border-radius: 20px; }
@media (max-width: 640px) {
  .st-key-lumen_palette { right: 132px; }
  .st-key-lumen_palette button { width: 40px; padding: 0; overflow: hidden; }
  /* Out of sight, but still the name of the button for a screen reader. */
  .st-key-lumen_palette button [data-testid="stMarkdownContainer"] { position: absolute; width: 1px; height: 1px; overflow: hidden;
    clip-path: inset(50%); }
  .st-key-lumen_palette button kbd { display: none; }
}
.st-key-lumen_palette_box { gap: 4px; }
[class*="st-key-lumen_palette_hit_"] button { min-height: 40px; padding: 6px 12px; justify-content: flex-start; text-align: start; }
[class*="st-key-lumen_palette_hit_"] button > * { justify-content: flex-start; width: 100%; }
</style>"""


def _open(slug: str, pages: Sequence[PageDefinition]) -> None:
    page = next((item for item in pages if item.slug == slug), None)
    if page is not None:
        st.switch_page(f"app_pages/{page.module_name}.py")


def _event_text(event: Event) -> str:
    return f"{event_display_title(event.event_type)} · {own(event.camera_id)} · {event_time_label(event)}"


def render_palette(context: AuthContext, pages: Sequence[PageDefinition]) -> None:
    """Draw the button. ``pages`` are the visible pages of this account's own menu."""
    st.html(_STYLE)
    with st.container(key="lumen_palette"):
        clicked = st.button("Search", key=f"{_KEY}open", icon=":material/search:", shortcut="Mod+K", help="Search and go anywhere")
    if clicked:
        # A new number for every opening, so the box never starts with an older search.
        st.session_state[f"{_KEY}count"] = st.session_state.get(f"{_KEY}count", 0) + 1
        _dialog(tuple(pages))


@st.dialog("Search Lumen", width="large")
def _dialog(menu: tuple[PageDefinition, ...]) -> None:
    render_search(menu)


def render_search(menu: tuple[PageDefinition, ...]) -> None:
    """Draw the box and its results."""
    # The dialog can stay open for long. The account, its role, and its cameras are read again for every search and click.
    context, settings = enforce_dashboard_auth(), get_settings()
    pages = tuple(page for page in menu if context.can(permission_for_page(page.slug)))
    count = st.session_state.get(f"{_KEY}count", 0)
    with st.container(key=f"{_KEY}box"):
        query = st.text_input(
            "Pages, cameras, recordings, and observations", key=f"{_KEY}query_{count}", max_chars=LONGEST, live=True,
            placeholder="missing helmet 2026-12-25", autocomplete="off").strip()
        more = st.session_state.get(f"{_KEY}more", (None, 0))
        most = _MORE if more == (query, count) else 0
        found = find(
            context, load_repository(), pages, query, timezone=settings.site_timezone,
            most_runs=max(5, most), most_events=max(8, most))
        # The script waits until the results belong to what was typed before Enter opens the first one.
        st.html(f'<span class="lumen-palette-for" data-query="{escape(query, quote=True)}" hidden></span>')
        number = 0

        def hit(label: str, icon: str) -> bool:
            nonlocal number
            number += 1
            return st.button(label, key=f"{_KEY}hit_{number}", icon=icon, type="tertiary", width="stretch")

        review = context.can(Permission.EVENTS_READ) and any(page.slug == "events-review" for page in pages)
        if found.nothing:
            st.info("Nothing found. Try a camera name, a kind of observation, or a day such as 2026-12-25.")
        for page in found.pages:
            if hit(page.title, page.icon):
                _open(page.slug, pages)
        if found.cameras and review:
            st.caption("Cameras")
            for camera in found.cameras:
                if hit(f"Observations of {camera}", ":material/videocam:"):
                    st.session_state[FIND_REQUEST_KEY] = Choice(camera=camera)
                    _open("events-review", pages)
        if found.runs and review:
            st.caption(f"Recordings · {found.runs_total:,}")
            for run in found.runs:
                manifest = run.manifest
                if hit(f"{own(manifest.camera_id)} · {local_time(manifest.started_at, settings.site_timezone)}", ":material/movie:"):
                    st.session_state[FIND_REQUEST_KEY] = Choice(run=manifest.run_id)
                    _open("events-review", pages)
        if found.events and review:
            st.caption(f"Observations · {found.events_total:,}")
            for event in found.events:
                if hit(_event_text(event), ":material/fact_check:"):
                    st.session_state[OVERVIEW_REVIEW_TARGET_KEY] = (event.run_id, event.event_id)
                    _open("events-review", pages)
            if hit(f"See all {found.events_total:,} with filters", ":material/filter_list:"):
                st.session_state[FIND_REQUEST_KEY] = Choice(text=query)
                _open("events-review", pages)
        if not most and (found.runs_total > len(found.runs) or found.events_total > len(found.events)):
            st.button("Show more here", key=f"{_KEY}more_button", on_click=st.session_state.__setitem__,
                      args=(f"{_KEY}more", (query, count)))


__all__ = ["render_palette"]
