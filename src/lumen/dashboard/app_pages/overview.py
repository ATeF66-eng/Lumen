"""Overview page for operational triage across recorded runs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import require_dashboard_access
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
)
from lumen.dashboard.data import (
    OVERVIEW_REVIEW_TARGET_KEY,
    observation_row,
    recorded_ml_runs,
    review_counts,
    run_location_names,
    run_overview_rows,
    scoped_events,
)
from lumen.dashboard.illustrations import illustration
from lumen.dashboard.overview_layout import render_cards
from lumen.dashboard.runtime import load_repository
from lumen.schemas import Event, ReviewStatus

RECENT_CANDIDATE_LIMIT = 10
_REVIEW_PAGE = "app_pages/events_review.py"


def _open_review(event: Event | None = None) -> None:
    # The destination initializes its widget keys before creating any controls.
    st.session_state[OVERVIEW_REVIEW_TARGET_KEY] = (
        (event.run_id, event.event_id) if event is not None else (None, None)
    )
    st.switch_page(_REVIEW_PAGE)


def render() -> None:
    """Render actionable observations before pipeline diagnostics."""
    auth = require_dashboard_access(Permission.RUNS_READ)
    repository = load_repository()
    runs = repository.list_runs(limit=200)
    public_demo = get_settings().is_public_demo
    scope = runs if public_demo else recorded_ml_runs(runs)
    render_page_header(
        "Overview",
        "Review candidate observations and recent recorded video analyses.",
        eyebrow="Operations",
        status_label="Public synthetic demo" if public_demo else "Recorded analysis",
        status_tone="warning" if public_demo else "info",
        show_logo=True,
    )
    if not runs:
        illustration("video")
        empty_state("No runs recorded", "Candidate observations appear after a video is processed.")
        if not public_demo and auth.can(Permission.PIPELINE_RUN):
            st.page_link("app_pages/upload_run.py", label="Upload & Run")
        return

    counts = dict.fromkeys(ReviewStatus, 0)
    for run in scope:
        for status, total in review_counts(repository, run_id=run.manifest.run_id).items():
            counts[status] += total
    pending = counts[ReviewStatus.PENDING]
    confirmed = counts[ReviewStatus.CONFIRMED]
    dismissed = counts[ReviewStatus.DISMISSED]
    uncertain = counts[ReviewStatus.UNCERTAIN]
    cameras = {run.manifest.camera_id for run in scope}
    candidates, _ = scoped_events(
        repository, scope, review_status=ReviewStatus.PENDING, limit=RECENT_CANDIDATE_LIMIT,
    )
    can_inspect = public_demo or auth.can(Permission.EVENTS_READ)

    if candidates:
        headline = (
            "1 candidate observation awaits human review"
            if pending == 1
            else f"{pending} candidate observations await human review"
        )
        action = "Review" if not public_demo and auth.can(Permission.EVENTS_REVIEW) else "Inspect"
        with panel(headline, key="overview_pending_action"):
            if can_inspect and st.button(
                f"{action} pending events ({pending})", key="overview_review_cta", type="primary"
            ):
                _open_review(candidates[0])
    else:
        with panel(
            "Review queue clear" if scope else "No recorded ML analyses available",
            key="overview_pending_action",
        ):
            if scope:
                illustration("clear")
                st.caption(
                    "No observations are awaiting review for these analyses."
                    if any(counts.values())
                    else "No candidate observations were generated for these analyses."
                )
            if can_inspect and st.button("Open Events & Review", key="overview_review_cta"):
                _open_review()

    def numbers() -> None:
        kpi_row(
            (
                KpiCard("Pending review", pending),
                KpiCard(
                    "Reviewed outcomes",
                    confirmed + dismissed + uncertain,
                    context=f"Confirmed: {confirmed} · Dismissed: {dismissed} · Uncertain: {uncertain}",
                ),
                KpiCard(
                    "Illustrative sources" if public_demo else "Recorded video sources analyzed",
                    len(cameras),
                    context=f"Distinct sources across {len(scope)} recent analyses.",
                ),
            ),
            key_prefix="overview_kpi",
        )

    def attention() -> None:
        if candidates:
            with panel("Needs attention", key="overview_recent_events_panel"):
                runs_by_id = {run.manifest.run_id: run for run in runs}
                locations = {}
                rows = []
                for event in candidates:
                    if event.run_id not in locations:
                        run = runs_by_id.get(event.run_id) or repository.get_run(event.run_id)
                        locations[event.run_id] = run_location_names(run) if run is not None else None
                    rows.append(observation_row(event, locations[event.run_id]))
                data_table(
                    pd.DataFrame(rows),
                    key="overview_recent_events_table",
                    alt="Recent observations awaiting review",
                    wrap=True,
                )

    def recent() -> None:
        with st.expander("Recent analyses", expanded=False):
            st.caption("Event counts reflect what each run emitted. Filter by run in Events & Review.")
            data_table(
                pd.DataFrame(run_overview_rows(scope)) if scope else None,
                key="overview_runs_table",
                alt="Recent Lumen pipeline runs",
            )

    render_cards(auth, {"numbers": numbers, "attention": attention, "recent": recent})


if __name__ == "__main__":
    render()
