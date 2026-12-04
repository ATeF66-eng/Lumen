"""Overview page — site summary from persisted runs and candidate events."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.dashboard.components import (
    KpiCard,
    data_table,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
    status_row,
)
from lumen.dashboard.data import (
    candidate_event_rows,
    is_synthetic_run,
    review_counts,
    run_overview_rows,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository
from lumen.schemas import ReviewStatus
from lumen.storage import EventFilter

PAGE = next(page for page in PAGES if page.slug == "overview")
RECENT_CANDIDATE_LIMIT = 10


def _render_empty_overview() -> None:
    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label="No runs recorded",
        status_tone="warning",
    )
    kpi_row(
        (
            KpiCard(
                "Recorded runs",
                value=None,
                unavailable_reason="No runs persisted in the repository yet.",
            ),
            KpiCard(
                "Cameras observed",
                value=None,
                unavailable_reason="Run `lumen demo` or `lumen run` to record camera runs.",
            ),
            KpiCard(
                "Pending candidates",
                value=None,
                unavailable_reason="Event candidates appear after a pipeline run.",
            ),
            KpiCard(
                "Reviewed outcomes",
                value=None,
                unavailable_reason="Human review decisions appear after events are reviewed.",
            ),
        ),
        key_prefix="overview_empty_kpi",
    )
    render_standard_section(
        "Recorded runs",
        "Pipeline runs stored in the local Lumen repository.",
        empty_title="No runs yet",
        empty_message=(
            "Run `lumen demo` or `lumen run` to process a recorded video and populate "
            "runs, candidate events, and evidence."
        ),
        empty_tone="info",
        eyebrow="Repository",
        key="overview_runs_empty",
    )
    render_standard_section(
        "Recent event candidates",
        "Newest rule-generated candidate observations across all recorded runs.",
        empty_title="No event candidates",
        empty_message=(
            "Candidate observations appear after a run writes events to the repository. "
            "No candidate is fabricated."
        ),
        eyebrow="Review queue",
        key="overview_events_empty",
    )


def render() -> None:
    """Render the Overview page from the Lumen repository."""
    repository = load_repository()
    runs = repository.list_runs(limit=200)
    if not runs:
        _render_empty_overview()
        return

    counts = review_counts(repository)
    total_events = sum(counts.values())
    pending = counts[ReviewStatus.PENDING]
    confirmed = counts[ReviewStatus.CONFIRMED]
    dismissed = counts[ReviewStatus.DISMISSED]
    uncertain = counts[ReviewStatus.UNCERTAIN]
    reviewed = confirmed + dismissed + uncertain
    cameras = sorted({run.manifest.camera_id for run in runs})
    has_synthetic = any(is_synthetic_run(run) for run in runs)

    status_label = (
        "Repository connected · includes synthetic demo runs"
        if has_synthetic
        else "Repository connected · local runs"
    )
    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=status_label,
        status_tone="warning" if has_synthetic else "success",
        notice=(
            "Synthetic demo runs use fake perception backends for offline verification; "
            "candidate events remain suggestions until reviewed by a person."
            if has_synthetic
            else "Candidate observations only. Open Events & Review to inspect evidence and record decisions."
        ),
    )

    status_row(
        (
            ("Database: ok", "success"),
            (f"Runs: {len(runs)}", "info"),
            (
                f"Pending review: {pending}",
                "warning" if pending > 0 else "success",
            ),
        )
    )

    kpi_row(
        (
            KpiCard(
                "Recorded runs",
                value=len(runs),
                context=f"Latest run: {runs[0].manifest.run_id}",
            ),
            KpiCard(
                "Cameras observed",
                value=len(cameras),
                context=", ".join(cameras),
            ),
            KpiCard(
                "Pending candidates",
                value=pending,
                context=f"{pending} of {total_events} total candidates awaiting review.",
                tone="warning" if pending > 0 else "success",
                tone_label="Needs review" if pending > 0 else "Queue clear",
            ),
            KpiCard(
                "Reviewed outcomes",
                value=reviewed,
                context=f"Confirmed: {confirmed} · Dismissed: {dismissed} · Uncertain: {uncertain}",
                tone="info" if reviewed > 0 else "neutral",
                tone_label="Audited" if reviewed > 0 else None,
            ),
        ),
        key_prefix="overview_kpi",
    )

    with panel(
        "Recorded runs",
        eyebrow="Pipeline runs",
        description="Newest runs persisted in the repository. Select an active run from the sidebar or Events & Review.",
        key="overview_runs_panel",
    ):
        run_rows = run_overview_rows(runs, repository)
        data_table(
            pd.DataFrame(run_rows) if run_rows else None,
            key="overview_runs_table",
            empty_title="No runs persisted",
            empty_description="Run `lumen demo` or `lumen run` to record a run.",
            alt="Recorded Lumen pipeline runs",
        )

    recent_events, total_matching = repository.list_events(
        EventFilter(limit=RECENT_CANDIDATE_LIMIT)
    )
    with panel(
        "Recent event candidates",
        eyebrow="Review queue preview",
        description=(
            "Newest candidate observations across all runs. Candidates are rule outputs, "
            "not verdicts — open Events & Review to inspect evidence and record decisions."
        ),
        key="overview_recent_events_panel",
    ):
        rows = candidate_event_rows(recent_events)
        data_table(
            pd.DataFrame(rows) if rows else None,
            columns={
                "Video time (s)": st.column_config.NumberColumn("Video time (s)", format="%.1f s"),
            },
            key="overview_recent_events_table",
            empty_title="No event candidates recorded",
            empty_description="No runs have emitted candidate events yet.",
            alt="Recent candidate events across recorded runs",
        )
        if total_matching > len(recent_events):
            st.caption(
                f"Showing newest {len(recent_events)} of {total_matching} candidates. "
                "Open Events & Review to filter and review all candidates."
            )


if __name__ == "__main__":
    render()
