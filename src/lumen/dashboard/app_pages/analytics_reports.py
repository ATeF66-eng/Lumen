"""Analytics & Reports page — review precision, candidate breakdown, and runtime charts."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
)
from lumen.dashboard.data import (
    candidate_event_rows,
    is_synthetic_run,
    load_frame_timings,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import (
    active_run,
    get_run_runtime,
    load_repository,
    render_run_selector,
)
from lumen.dashboard.theme import COLOR_TOKENS
from lumen.eval import evaluate_reviews, render_review_table
from lumen.storage import EventFilter

PAGE = next(page for page in PAGES if page.slug == "analytics-reports")

_REVIEW_DOMAIN = ["pending", "confirmed", "dismissed", "uncertain"]
_REVIEW_RANGE = [
    COLOR_TOKENS.amber,
    COLOR_TOKENS.mint_ink,
    COLOR_TOKENS.coral_ink,
    COLOR_TOKENS.blue,
]


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f}%"


def render() -> None:
    """Render the Analytics & Reports page from repository and run artifacts."""
    repository = load_repository()
    runs = repository.list_runs(limit=200)

    if not runs:
        render_page_header(
            PAGE.title,
            PAGE.purpose,
            eyebrow=PAGE.group,
            status_label="No runs recorded",
            status_tone="warning",
            show_logo=True,
        )
        render_standard_section(
            "Review precision",
            "Per-rule precision computed from confirmed and dismissed human decisions.",
            empty_title="No runs or events yet",
            empty_message=(
                "Run `lumen demo` or `lumen run` and review candidates in Events & Review "
                "to populate precision and timeline analytics."
            ),
            empty_tone="info",
            eyebrow="Evaluation",
            key="analytics_no_runs",
        )
        render_standard_section(
            "Stored operational reports",
            "Automated report archive and scheduled exports.",
            empty_title="Report archive unavailable",
            empty_message=(
                "Generate offline Markdown reports with `lumen eval report` and `lumen eval reviews`."
            ),
            eyebrow="Reports",
            key="analytics_no_reports",
        )
        return

    scope_col, run_col = st.columns([1.0, 2.0], gap="medium")
    with scope_col:
        scope = st.segmented_control(
            "Analytics scope",
            options=["Selected run", "All runs"],
            default="Selected run",
            key="analytics_scope",
        )
    selected_run = None
    with run_col:
        selected_run = render_run_selector(
            runs,
            key="analytics_run_selector",
            label="Active run (for run scope & frame latency)",
        ) or active_run(runs)
    assert selected_run is not None

    scoped_run_id = None if scope == "All runs" else selected_run.manifest.run_id
    synthetic = (
        any(is_synthetic_run(run) for run in runs)
        if scoped_run_id is None
        else is_synthetic_run(selected_run)
    )
    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Includes synthetic demo runs" if synthetic else "Measured repository & runtime data"
        ),
        status_tone="warning" if synthetic else "success",
        notice=(
            "Metrics reflect candidate events, human review outcomes, and frame processing cost. "
            "No worker productivity or individual performance scores are computed."
        ),
        show_logo=True,
    )

    reviews = evaluate_reviews(repository, run_id=scoped_run_id)
    overall = reviews.overall
    total_candidates = overall.pending + overall.confirmed + overall.dismissed + overall.uncertain

    kpi_row(
        (
            KpiCard(
                "Total candidates",
                value=total_candidates,
                context="All runs" if scoped_run_id is None else f"Run {scoped_run_id}",
            ),
            KpiCard(
                "Decided (confirmed + dismissed)",
                value=overall.decided,
                context=f"Confirmed: {overall.confirmed} · Dismissed: {overall.dismissed}",
            ),
            KpiCard(
                "Review precision",
                value=None if overall.precision is None else f"{overall.precision * 100.0:.1f}%",
                context="Confirmed / (confirmed + dismissed); excludes pending and uncertain.",
                unavailable_reason="Record at least one Confirm or Dismiss decision to compute precision.",
            ),
            KpiCard(
                "Pending / Uncertain",
                value=f"{overall.pending} / {overall.uncertain}",
                context="Excluded from precision denominator.",
            ),
        ),
        key_prefix="analytics_kpi",
    )

    events, total_events = repository.list_events(
        EventFilter(run_id=scoped_run_id, limit=1000)
    )

    chart_col, precision_col = st.columns(2, gap="large")
    with chart_col, panel(
        "Candidates by rule & review status",
        eyebrow="Distribution",
        description="Sample counts grouped by candidate rule type and current review status.",
        key="analytics_distribution_panel",
    ):
        if events:
            counts_df = pd.DataFrame(
                [
                    {
                        "Rule": event.event_type.value,
                        "Review status": event.review_status.value,
                    }
                    for event in events
                ]
            )
            grouped = (
                counts_df.groupby(["Rule", "Review status"], as_index=False)
                .size()
                .rename(columns={"size": "Candidates"})
            )
            bar_chart = (
                alt.Chart(grouped)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Rule:N", title="Candidate rule", axis=alt.Axis(labelAngle=-15)),
                    y=alt.Y("Candidates:Q", title="Candidate count", axis=alt.Axis(tickMinStep=1)),
                    color=alt.Color(
                        "Review status:N",
                        scale=alt.Scale(domain=_REVIEW_DOMAIN, range=_REVIEW_RANGE),
                        title="Review status",
                    ),
                    tooltip=["Rule:N", "Review status:N", "Candidates:Q"],
                )
                .properties(height=280)
            )
            st.altair_chart(
                bar_chart,
                width="stretch",
                alt="Candidate counts grouped by rule type and review status",
            )
            st.caption(f"Sample size: {len(events)} of {total_events} candidate(s).")
        else:
            empty_state(
                "No candidate events in scope",
                "No candidate events exist for the selected scope.",
                tone="info",
            )

    with precision_col, panel(
        "Review precision by rule",
        eyebrow="lumen.eval.reviews",
        description=(
            "Precision = confirmed / (confirmed + dismissed). "
            "Pending and uncertain reviews stay outside the denominator."
        ),
        key="analytics_precision_panel",
    ):
        rule_rows = [
            {
                "Rule": rule.rule_id,
                "Pending": rule.pending,
                "Confirmed": rule.confirmed,
                "Dismissed": rule.dismissed,
                "Uncertain": rule.uncertain,
                "Decided": rule.decided,
                "Precision": _fmt_pct(rule.precision),
            }
            for rule in (*reviews.rules, reviews.overall)
        ]
        data_table(
            pd.DataFrame(rule_rows),
            key="analytics_precision_table",
            alt="Per-rule review counts and precision",
        )
        st.download_button(
            "Download review precision (Markdown)",
            data=(
                "# Review precision\n\n"
                f"Scope: {scoped_run_id or 'all runs'}\n\n"
                f"{render_review_table(reviews)}\n"
            ),
            file_name=f"review_precision_{scoped_run_id or 'all'}.md",
            mime="text/markdown",
            key="analytics_download_reviews",
            width="content",
        )

    runtime_eval = get_run_runtime(selected_run)
    frames_path = selected_run.output_dir / (selected_run.manifest.outputs.get("frames") or "frames.jsonl")
    frame_timings = load_frame_timings(frames_path if frames_path.is_file() else None)

    with panel(
        f"Runtime latency trend ({selected_run.manifest.run_id})",
        eyebrow="Perception cost",
        description=(
            "Per-frame perception latency (ms) over video time (s) from `frames.jsonl`. "
            "Excludes model loading and video encoding."
        ),
        key="analytics_latency_panel",
    ):
        if frame_timings:
            timing_df = pd.DataFrame(frame_timings)
            latency_chart = (
                alt.Chart(timing_df)
                .mark_line(color=COLOR_TOKENS.blue_dark, strokeWidth=2)
                .encode(
                    x=alt.X("video_time_s:Q", title="Video time (s)"),
                    y=alt.Y("processing_ms:Q", title="Processing latency (ms)"),
                    tooltip=[
                        alt.Tooltip("frame_index:Q", title="Frame"),
                        alt.Tooltip("video_time_s:Q", title="Video time (s)", format=".2f"),
                        alt.Tooltip("processing_ms:Q", title="Latency (ms)", format=".2f"),
                    ],
                )
                .properties(height=240)
            )
            st.altair_chart(
                latency_chart,
                width="stretch",
                alt=f"Per-frame processing latency in milliseconds for run {selected_run.manifest.run_id}",
            )
            st.caption(
                f"Samples: {runtime_eval.frame_latency.count} frames · "
                f"p50: {'n/a' if runtime_eval.frame_latency.p50_ms is None else f'{runtime_eval.frame_latency.p50_ms:.2f} ms'} · "
                f"p95: {'n/a' if runtime_eval.frame_latency.p95_ms is None else f'{runtime_eval.frame_latency.p95_ms:.2f} ms'}"
            )
        else:
            empty_state(
                "No frame timing series",
                "Per-frame `processing_ms` samples were not found in `frames.jsonl` for this run.",
                tone="info",
            )

    with panel(
        "Chronological candidate timeline",
        eyebrow="Activity log",
        description="Persisted candidate observations ordered chronologically for the selected scope.",
        key="analytics_timeline_panel",
    ):
        ordered_events = sorted(
            events,
            key=lambda item: (
                item.start_timestamp.isoformat() if item.start_timestamp is not None else "",
                item.start_video_time_s,
                item.event_id,
            ),
        )
        timeline_rows = candidate_event_rows(ordered_events)
        data_table(
            pd.DataFrame(timeline_rows) if timeline_rows else None,
            columns={
                "Video time (s)": st.column_config.NumberColumn("Video time (s)", format="%.1f s"),
            },
            key="analytics_timeline_table",
            empty_title="No candidate activity recorded",
            empty_description="No events match the selected scope.",
            alt="Chronological candidate timeline",
        )

    render_standard_section(
        "Ground-truth evaluation & report archive",
        "Stored offline benchmark reports against COCO, MOT, or event ground truth.",
        empty_title="Report archive not connected",
        empty_message=(
            "Ground-truth evaluation requires `--coco-gt`, `--mot-gt`, or `--events-gt` inputs "
            "via `lumen eval report` or `lumen bench`. No stored report archive exists in Phase 1."
        ),
        eyebrow="Offline evaluation",
        key="analytics_reports_unavailable",
    )


if __name__ == "__main__":
    render()
