"""Let people order and hide the cards of their overview. What waits for a decision always stays on top."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard import preferences
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.camera_health import authorized_health_reader
from lumen.dashboard.components import panel
from lumen.dashboard.i18n import own
from lumen.dashboard.preferences import CardChoice
from lumen.dashboard.registry import PAGES, TOOL_PAGES, permission_for_page
from lumen.dashboard.report_schedules import authorized_report_inbox
from lumen.dashboard.runtime import load_repository

_KEY = "overview_layout_"
_DRAFT = f"{_KEY}draft"
_STYLE = """<style>
[class*="st-key-overview_layout_row_"] { flex-wrap: nowrap; }
[class*="st-key-overview_layout_row_"] > :first-child { flex: 1 1 auto; min-width: 0; }
[class*="st-key-overview_layout_up_"] button, [class*="st-key-overview_layout_down_"] button { min-height: 40px; padding: 0 14px; }
@media (max-width: 640px) {
  /* Only the arrow is seen. The word stays the name of the button for a screen reader. */
  :is([class*="st-key-overview_layout_up_"], [class*="st-key-overview_layout_down_"]) [data-testid="stMarkdownContainer"] {
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
}
</style>"""


@dataclass(frozen=True)
class Card:
    """A card people may choose. The list below is the whole list: a saved name that is not in it means nothing."""

    id: str
    title: str
    needs: Permission
    #: Whether it is there before anybody chooses.
    usual: bool = True


CARDS = (
    Card("numbers", "Review numbers", Permission.RUNS_READ), Card("attention", "Needs attention", Permission.EVENTS_READ),
    Card("recent", "Recent analyses", Permission.RUNS_READ), Card("cameras", "Cameras now", Permission.RUNS_READ, usual=False),
    Card("reports", "Your scheduled reports", Permission.EVENTS_READ, usual=False),
    Card("shortcuts", "Shortcuts", Permission.RUNS_READ, usual=False),
)
_BY_ID = {card.id: card for card in CARDS}


def layout_of(context: AuthContext, saved: Sequence[CardChoice] | None) -> tuple[CardChoice, ...]:
    """Return the order for this account as it is now.

    Unknown names and cards the role may not see are left out. Cards that are new since the order was saved come last, shown
    only if they are usual ones.
    """
    allowed = {card.id for card in CARDS if context.can(card.needs)}
    found = {item.id: item for item in reversed(saved or ()) if item.id in allowed}
    order = [found[item.id] for item in dict.fromkeys(CardChoice(id=entry.id) for entry in saved or ()) if item.id in found]
    order += [CardChoice(id=card.id, shown=card.usual) for card in CARDS if card.id in allowed and card.id not in found]
    return tuple(order)


def moved(layout: tuple[CardChoice, ...], card_id: str, by: int) -> tuple[CardChoice, ...]:
    """Move one card up or down. At the end it stays where it is."""
    items = list(layout)
    place = next(index for index, item in enumerate(items) if item.id == card_id)
    target = min(max(0, place + by), len(items) - 1)
    items.insert(target, items.pop(place))
    return tuple(items)


def _owner(context: AuthContext) -> tuple[str | None, str]:
    return context.user_id, context.role.value


def _draft(context: AuthContext) -> tuple[CardChoice, ...] | None:
    """Return what is being tried out. A draft of somebody else in the same browser is dropped."""
    kept = st.session_state.get(_DRAFT)
    if kept is None:
        return None
    if kept[0] != _owner(context):
        del st.session_state[_DRAFT]
        return None
    return kept[1]


def _set_draft(context: AuthContext, layout: tuple[CardChoice, ...] | None) -> None:
    if layout is None:
        st.session_state.pop(_DRAFT, None)
    else:
        st.session_state[_DRAFT] = (_owner(context), layout)


# ---------- Optional cards ----------


def _cameras(context: AuthContext) -> None:
    with panel("Cameras now", key="overview_cameras_panel"):
        states = [state for state in authorized_health_reader(context, get_settings()).current() if state.is_live]
        if not states:
            st.caption("No camera is being watched right now.")
        for state in states:
            trouble = [item for item in state.snapshot.conditions if item.state == "active"]
            st.write(f"**{own(state.camera_id)}** · " + (f"{len(trouble)} open finding{'s' * (len(trouble) > 1)}" if trouble else "No findings"))
        st.page_link("app_pages/system_health.py", label="Open System Health")


def _reports(context: AuthContext) -> None:
    with panel("Your scheduled reports", key="overview_reports_panel"):
        if context.user_id is None:
            st.caption("Sign in with a personal account to have an inbox.")
            return
        entries = authorized_report_inbox(context, load_repository(), get_settings()).entries()
        st.write(f"**{len(entries)}** report{'' if len(entries) == 1 else 's'} in your inbox" if entries else "Your inbox is empty.")
        st.page_link("app_pages/scheduled_reports.py", label="Open Scheduled Reports")


def _shortcuts(context: AuthContext) -> None:
    with panel("Shortcuts", key="overview_shortcuts_panel"):
        pages = [page for page in (*PAGES, *TOOL_PAGES) if page.slug != "overview" and context.can(permission_for_page(page.slug))]
        columns = st.columns(3, gap="small")
        for index, page in enumerate(pages):
            with columns[index % 3]:
                st.page_link(f"app_pages/{page.module_name}.py", label=page.title, icon=page.icon)


_OPTIONAL: dict[str, Callable[[AuthContext], None]] = {"cameras": _cameras, "reports": _reports, "shortcuts": _shortcuts}


# ---------- The page ----------


def render_cards(context: AuthContext, own: Mapping[str, Callable[[], None]]) -> None:
    """Draw the cards in the order of this account. ``own`` draws the cards whose numbers the page already has."""
    if get_settings().is_public_demo:
        for card in CARDS:
            if card.usual and card.id in own:
                own[card.id]()
        return
    draft = _draft(context)
    layout = layout_of(context, draft if draft is not None else preferences.load(context).overview)
    if draft is not None:
        st.info("This is a preview. Nothing is saved yet.", icon=":material/visibility:")
    for item in layout:
        if not item.shown:
            continue
        if item.id in own:
            own[item.id]()
        elif item.id in _OPTIONAL:
            _OPTIONAL[item.id](context)
    _render_editor(context, layout, editing=draft is not None)


def _render_editor(context: AuthContext, layout: tuple[CardChoice, ...], *, editing: bool) -> None:
    def change(new: tuple[CardChoice, ...] | None) -> None:
        # The role can have changed since the page was drawn, so ask again before anything is kept.
        now = enforce_dashboard_auth()
        _set_draft(now, None if new is None else layout_of(now, new))

    def toggle(card_id: str) -> None:
        shown = bool(st.session_state[f"{_KEY}show_{card_id}"])
        change(tuple(item.model_copy(update={"shown": shown}) if item.id == card_id else item for item in layout))

    with st.expander("Arrange this page", expanded=editing, icon=":material/dashboard_customize:"):
        st.html(_STYLE)
        st.caption("What waits for a decision always stays at the top. The other cards are yours to order and hide.")
        for place, item in enumerate(layout):
            card = _BY_ID[item.id]
            with st.container(horizontal=True, vertical_alignment="center", key=f"{_KEY}row_{item.id}"):
                # The value goes into the key's state first, because the same box shows different layouts over time.
                st.session_state[f"{_KEY}show_{item.id}"] = item.shown
                st.checkbox(card.title, key=f"{_KEY}show_{item.id}", on_change=toggle, args=(item.id,))
                st.button("Up", key=f"{_KEY}up_{item.id}", icon=":material/arrow_upward:", disabled=place == 0,
                          help=f"Move {card.title} up", on_click=lambda card_id=item.id: change(moved(layout, card_id, -1)))
                st.button("Down", key=f"{_KEY}down_{item.id}", icon=":material/arrow_downward:", disabled=place == len(layout) - 1,
                          help=f"Move {card.title} down", on_click=lambda card_id=item.id: change(moved(layout, card_id, 1)))
        remember = preferences.can_remember(context)
        with st.container(horizontal=True, key=f"{_KEY}actions"):
            if st.button("Save", type="primary", key=f"{_KEY}save", disabled=not editing or not remember):
                now = enforce_dashboard_auth()
                preferences.save(now, {"overview": [item.model_dump() for item in layout_of(now, layout)]})
                _set_draft(now, None)
                st.rerun()
            if st.button("Cancel", key=f"{_KEY}cancel", disabled=not editing):
                _set_draft(context, None)
                st.rerun()
            if st.button("Restore the usual order", key=f"{_KEY}usual"):
                if remember:
                    preferences.save(enforce_dashboard_auth(), {"overview": None})
                _set_draft(context, None)
                st.rerun()
        if not remember:
            st.caption("Without a personal account this only lasts until you close the page.")


__all__ = ["CARDS", "Card", "layout_of", "moved", "render_cards"]
