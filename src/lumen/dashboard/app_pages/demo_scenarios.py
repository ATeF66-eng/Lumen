"""Demo Mode Scenarios page — small made-up situations that show how Lumen decides."""

from __future__ import annotations

import streamlit as st

from lumen.auth.rbac import Permission
from lumen.dashboard.auth import require_dashboard_access
from lumen.dashboard.components import empty_state, panel, render_page_header
from lumen.dashboard.i18n import t
from lumen.dashboard.registry import DEMO_PAGES
from lumen.demo.guided import (
    FPS,
    NOTICE,
    SCENARIOS,
    as_picture,
    result_of,
    scene_svg,
    timeline_svg,
)

PAGE = next(page for page in DEMO_PAGES if page.slug == "demo-scenarios")
# Only widgets hold the state, so Streamlit forgets it as soon as another page is open.
_KEY = "demo_scenarios_"


def render() -> None:
    """Render the scenarios. Nothing here reads or writes data of a site."""
    require_dashboard_access(Permission.RUNS_READ)
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, notice=NOTICE, show_logo=True, scene="blocks")
    chosen = st.pills(
        "Scenario", [item.id for item in SCENARIOS], key=f"{_KEY}which",
        format_func=lambda item: t(next(one.title for one in SCENARIOS if one.id == item)))
    scenario = next((item for item in SCENARIOS if item.id == chosen), None)
    if scenario is None:
        st.caption("Choose one. Each takes about a minute.")
        return
    result, problem = result_of(scenario)
    if result is None:
        empty_state("Not available here", problem or "", tone="warning")
        return
    with panel(scenario.title, eyebrow="Simulated scenario", description=scenario.objective, key="demo_scenarios_panel"):
        time_key = f"{_KEY}time_{scenario.id}"
        restart, leave = st.columns(2, gap="small")
        restart.button("Start again", key=f"{_KEY}restart", icon=":material/replay:", width="stretch",
                       on_click=st.session_state.__setitem__, args=(time_key, 0.0))
        leave.button("Leave the scenario", key=f"{_KEY}leave", icon=":material/close:", width="stretch",
                     on_click=st.session_state.__setitem__, args=(f"{_KEY}which", None))
        picture, text = st.columns([3, 2], gap="medium")
        with picture:
            at = st.slider("Time in seconds", 0.0, float(result.moments[-1].at), step=1 / FPS, key=time_key, format="%.1f")
            moment = min(result.moments, key=lambda item: abs(item.at - at))
            st.html(as_picture(scene_svg(scenario, result, moment)))
            if result.found:
                st.html(as_picture(timeline_svg(result, moment.at)))
                st.caption("Light: the rule saw it and waited. Dark: the observation was open.")
        with text:
            st.markdown("**Try it**")
            for number, step in enumerate(scenario.steps, 1):
                st.markdown(f"{number}. {step}")
            st.markdown("**What to expect**")
            st.write(scenario.expected)
            st.markdown("**Calculated from the made-up signals**")
            for name, value in result.numbers:
                st.markdown(f"- {name}: **{value}**")
            st.markdown("**Why**")
            st.write(scenario.explanation)


if __name__ == "__main__":
    render()
