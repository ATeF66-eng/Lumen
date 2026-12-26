"""A short tour of the pages somebody can open, one card at a time. It explains and points, and never does anything itself."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.dashboard import preferences
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.registry import PageDefinition

_KEY = "lumen_tour_"
_STATE = f"{_KEY}state"


@dataclass(frozen=True)
class Step:
    """One explanation, and the control it is about."""

    id: str
    #: Page the control is on. The step is left out for people who cannot open it. ``None`` is any page.
    page: str | None
    title: str
    text: str
    #: Key of the control. It gets a frame if it is on the page.
    points_at: str | None = None
    needs: Permission | None = None


STEPS = (
    Step("overview", "overview", "What waits for you",
         "The first card says how many observations nobody decided about yet. Its button opens them.", "overview_pending_action",
         Permission.EVENTS_READ),
    Step("search", None, "Find anything",
         "Press Ctrl+K, or Cmd+K on a Mac, or use this button. Type a camera, a day, or a word such as helmet.", "lumen_palette"),
    Step("find", "events-review", "Find an observation",
         "“In order of time” shows one analysis. “Find in all recordings” combines days, cameras, zones, and kinds, and shows every "
         "filter that is set.", "events_review_queue", Permission.EVENTS_READ),
    Step("evidence", "events-review", "Look at the evidence",
         "The clip and the pictures show what the rule saw. The observation is a candidate: the models can be wrong. The card "
         "appears when an observation is open.", "evidence-card", Permission.EVENTS_READ),
    Step("decide", "events-review", "Decide",
         "Confirm, dismiss, or say that you are not sure, with a note. Your decision is kept with your name, and it teaches the "
         "models.", "review-card", Permission.EVENTS_REVIEW),
    Step("dash", None, "What a dash means",
         "“–” or “Not available” means that Lumen does not know. It is never the same as zero. No observations do not prove "
         "that nothing happened: the camera or the rule may have been off."),
    Step("reports", "analytics-reports", "Reports",
         "Choose a shift, a day, a week, or a month. The report says what was counted, what was left out, and why.",
         "report_panel", Permission.RUNS_READ),
    Step("live", "live-monitoring", "Live view",
         "People with the right to it see the camera here. This tour does not start any camera, and you do not have to.",
         "live_safety_alerts", Permission.LIVE_WATCH),
)


def steps_for(context: AuthContext, pages: Sequence[PageDefinition]) -> tuple[Step, ...]:
    """Return the steps about things this account can open now."""
    slugs = {page.slug for page in pages}
    return tuple(step for step in STEPS if (step.page is None or step.page in slugs) and (
        step.needs is None or context.can(step.needs)))


def _running(context: AuthContext) -> str | None:
    """Return the step that is open. One of somebody else in the same browser does not count."""
    kept = st.session_state.get(_STATE)
    if kept is not None and kept[0] != (context.user_id, context.role.value):
        del st.session_state[_STATE]
        return None
    return kept[1] if kept else None


def _open(context: AuthContext, step: Step | None) -> None:
    if step is None:
        st.session_state.pop(_STATE, None)
    else:
        st.session_state[_STATE] = (context.user_id, context.role.value), step.id


def _remember(context: AuthContext, **changes: object) -> None:
    if preferences.can_remember(context):
        preferences.save(context, changes)


def render_tour(context: AuthContext, pages: Sequence[PageDefinition], here: str) -> None:
    """Draw the open step above the page. ``here`` is the page that is open."""
    steps = steps_for(context, pages)
    current = _running(context)
    # On the page with the visitor's own camera nothing may distract, and leaving it would stop the camera.
    if current is None or not steps or here == "try-lumen":
        return
    # A step can disappear when the role changes. Then the tour goes on with the first one.
    place = next((index for index, step in enumerate(steps) if step.id == current), 0)
    step = steps[place]
    if step.points_at is not None and step.page in (None, here):
        # A still frame. There is nothing to calm down for people who asked for less motion.
        st.html(f"<style>.st-key-{step.points_at} {{ outline: 3px solid var(--lumen-amber); outline-offset: 4px; border-radius: 16px; }}</style>")
    with st.container(border=True, key=f"{_KEY}card"):
        st.markdown(f"**{step.title}** · {place + 1} of {len(steps)}")
        st.write(step.text)
        elsewhere = next((page for page in pages if page.slug == step.page and step.page != here), None)
        with st.container(horizontal=True, key=f"{_KEY}actions"):
            if elsewhere is not None and st.button(f"Go to {elsewhere.title}", key=f"{_KEY}go", type="primary"):
                st.switch_page(f"app_pages/{elsewhere.module_name}.py")
            if st.button("Back", key=f"{_KEY}back", disabled=place == 0):
                _turn(steps[place - 1])
            last = place == len(steps) - 1
            if st.button("Finish" if last else "Next", key=f"{_KEY}next", type="secondary" if elsewhere else "primary"):
                _finish() if last else _turn(steps[place + 1])
            if st.button("Later", key=f"{_KEY}later", help="Go on from here another time"):
                now = enforce_dashboard_auth()
                _remember(now, tour_step=step.id, tour_done=False)
                _open(now, None)
                st.rerun()
            if not last and st.button("Skip the tour", key=f"{_KEY}skip", type="tertiary"):
                _finish()


def _turn(step: Step) -> None:
    now = enforce_dashboard_auth()
    _remember(now, tour_step=step.id)
    _open(now, step)
    st.rerun()


def _finish() -> None:
    now = enforce_dashboard_auth()
    _remember(now, tour_step=None, tour_done=True)
    _open(now, None)
    st.rerun()


def render_tour_start(context: AuthContext, pages: Sequence[PageDefinition]) -> None:
    """Draw the way into the tour in the sidebar. New accounts get a short invitation."""
    steps = steps_for(context, pages)
    if not steps or _running(context) is not None:
        return
    kept = preferences.load(context)
    first_time = preferences.can_remember(context) and not kept.tour_done and kept.tour_step is None
    if first_time:
        st.caption(f"New here? A tour in {len(steps)} short steps shows where things are.")
    step = next((item for item in steps if item.id == kept.tour_step), steps[0])
    if st.button("Go on with the tour" if kept.tour_step else "Take the tour", key=f"{_KEY}start", icon=":material/tour:"):
        _open(context, step)
        st.rerun()
    if first_time and st.button("No, thanks", key=f"{_KEY}no", type="tertiary"):
        _finish()


__all__ = ["STEPS", "Step", "render_tour", "render_tour_start", "steps_for"]
