"""Analytics & Reports page — review precision, candidate breakdown, and runtime charts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import (
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
)
from lumen.dashboard.data import (
    REVIEW_STATUS_LABELS,
    RunSource,
    artifact_path,
    candidate_event_rows,
    event_display_title,
    load_frame_timings,
    recorded_ml_runs,
    run_label,
    run_source,
    run_source_notice,
    scoped_events,
)
from lumen.dashboard.i18n import t
from lumen.dashboard.illustrations import illustration
from lumen.dashboard.model_drift import render_drift_panel
from lumen.dashboard.registry import PAGES
from lumen.dashboard.report_panel import render_report_panel
from lumen.dashboard.runtime import (
    get_run_runtime,
    load_repository,
    render_run_selector,
)
from lumen.dashboard.spatial_map import render_spatial_panel
from lumen.dashboard.theme import DARK_COLORS, LIGHT_COLORS
from lumen.eval import evaluate_reviews, render_review_table
from lumen.eval.review_eligibility import export_for_training, read_sides
from lumen.eval.review_training import new_export_dir
from lumen.schemas import EventType, ReviewStatus
from lumen.storage import Repository, StorageError, StoredRun

PAGE = next(page for page in PAGES if page.slug == "analytics-reports")

_REVIEW_DOMAIN = [REVIEW_STATUS_LABELS[status] for status in ReviewStatus]
_REVIEW_COLORS = ("amber", "mint_ink", "coral_ink", "blue")


def _chart_colors() -> Mapping[str, str]:
    """Return the palette that stands out on the current background."""
    return DARK_COLORS if st.context.theme.type == "dark" else LIGHT_COLORS


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f}%"


def _render_training_export(repository: Repository, auth_ctx: AuthContext) -> None:
    """Let an engineer turn every reviewed event into training images on this computer."""
    if (
        get_settings().is_public_demo or repository.read_only
        or not auth_ctx.can(Permission.PIPELINE_RUN)
    ):
        return
    with panel(
        "Training images from reviews",
        eyebrow="Improve the models",
        description=(
            "Collects clean images from every event you confirmed or dismissed, with labels that "
            "follow your decision. The files stay on this computer and can show people's faces."
        ),
        key="analytics_training_panel",
    ):
        if not st.button("Prepare training images", key="analytics_export_training"):
            return
        try:
            require_backend_permission(auth_ctx, Permission.PIPELINE_RUN)
            with st.spinner("Preparing images"):
                settings = get_settings()
                output = settings.effective_output_dir
                result = export_for_training(
                    repository, new_export_dir(output),
                    sides=read_sides(output / "review-training/split.json"),
                    base=settings.data_root / "external/review_base", cache=output / "model-comparisons",
                )
            auth_service = get_dashboard_auth_service() if auth_ctx.is_authenticated else None
            if auth_service is not None and not auth_service.read_only:
                auth_service.record_audit_event(
                    actor=auth_ctx, action="reviews.exported", outcome="success",
                    target_type="review_training",
                    target_id=result.out_dir.name if result.out_dir else None,
                    metadata={"images": sum(result.images.values())}, fail_closed=False,
                )
        except (StorageError, PermissionError, ValueError, OSError) as exc:
            st.error(f"Not exported: {exc}")
            return
        if result.out_dir is None:
            st.info(
                "There are no training images yet. Review events recorded from now on, and choose "
                "what was wrong when you dismiss one."
            )
        else:
            counts = ", ".join(f"{count} {model}" for model, count in sorted(result.images.items()))
            st.success(f"Saved {counts} image(s).")
            st.code(str(result.out_dir), language=None)
        if result.skipped:
            data_table(
                pd.DataFrame(
                    [
                        {"Left out because": reason, "Count": count}
                        for reason, count in sorted(result.skipped.items())
                    ]
                ),
                key="analytics_training_skipped",
                alt="Reviewed events or images left out of the export, by reason",
            )


def render() -> None:
    """Render the Analytics & Reports page from repository and run artifacts."""
    auth_ctx = require_dashboard_access(Permission.RUNS_READ)
    repository = load_repository()
    runs = repository.list_runs(limit=200)
    render_page_header(
        PAGE.title,
        "Review outcomes, candidate activity, and recorded processing performance.",
        eyebrow=PAGE.group,
        show_logo=True,
        scene="surface",
    )
    if not runs:
        illustration("video")
        empty_state("No analyses available", "Analytics appear after a recording is processed.")
        return
    _render_analytics(repository, runs)
    render_report_panel()
    render_spatial_panel()
    render_drift_panel()
    _render_training_export(repository, auth_ctx)


def _render_analytics(repository: Repository, runs: list[StoredRun]) -> None:
    public_demo = get_settings().is_public_demo
    operational = recorded_ml_runs(runs)
    all_label = "All illustrative runs" if public_demo else "All recent recorded ML runs"
    scope_col, run_col = st.columns([1, 2], gap="medium")
    with scope_col:
        scope = st.segmented_control(
            "Review scope", options=["Selected run", all_label], format_func=t,
            default="Selected run", key="analytics_scope",
        )
    with run_col:
        selected_run = render_run_selector(runs, key="analytics_run_selector", label="Analysis")
    if scope == all_label:
        review_runs = runs if public_demo else operational
        scope_label = all_label
        if public_demo:
            st.warning("Illustrative workflow results from the public demonstration.")
    elif selected_run is not None:
        review_runs = [selected_run]
        scope_label = run_label(selected_run)
        if run_source(selected_run) is not RunSource.RECORDED_ML:
            st.warning(run_source_notice(selected_run))
    else:
        st.info("Choose a recorded analysis or explicitly select an illustrative workflow run.")
        return
    if not review_runs:
        st.info("No completed recorded ML analyses are available for this scope.")
        return

    reviews = evaluate_reviews(
        repository, run_ids=[run.manifest.run_id for run in review_runs],
    )
    overall = reviews.overall
    total_candidates = overall.pending + overall.confirmed + overall.dismissed + overall.uncertain

    kpi_row(
        (
            KpiCard(
                "Total candidates",
                value=total_candidates,
                context=scope_label,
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

    events, total_events = scoped_events(repository, review_runs, limit=1000)

    with panel(
        "Candidates by rule & review status",
        eyebrow="Distribution",
        description="Sample counts grouped by candidate rule type and current review status.",
        key="analytics_distribution_panel",
    ):
        if events:
            counts_df = pd.DataFrame(
                [
                    {
                        "Rule": t(event_display_title(event.event_type)),
                        "Review status": t(REVIEW_STATUS_LABELS[event.review_status]),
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
                    x=alt.X("Candidates:Q", title=t("Candidate count"), axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("Rule:N", title=None, axis=alt.Axis(labelLimit=240)),
                    color=alt.Color(
                        "Review status:N",
                        scale=alt.Scale(domain=[t(name) for name in _REVIEW_DOMAIN], range=[_chart_colors()[name] for name in _REVIEW_COLORS]),
                        title=t("Review status"),
                    ),
                    tooltip=[
                        alt.Tooltip("Rule:N", title=t("Rule")),
                        alt.Tooltip("Review status:N", title=t("Review status")),
                        alt.Tooltip("Candidates:Q", title=t("Candidate count")),
                    ],
                )
                .properties(height=280, background="transparent")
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

    with panel(
        "Review precision by rule",
        eyebrow="Human review outcomes",
        description=(
            "Precision = confirmed / (confirmed + dismissed). "
            "Pending and uncertain reviews stay outside the denominator."
        ),
        key="analytics_precision_panel",
    ):
        display_rules = tuple(
            replace(rule, rule_id=event_display_title(EventType(rule.rule_id)))
            for rule in reviews.rules
        )
        display_reviews = replace(
            reviews, rules=display_rules, overall=replace(overall, rule_id="All rules"),
        )
        if overall.precision is None:
            st.info("Precision is unavailable until at least one candidate is confirmed or dismissed.")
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
            for rule in (*display_reviews.rules, display_reviews.overall)
        ]
        data_table(
            pd.DataFrame(rule_rows),
            key="analytics_precision_table",
            wrap=True,
            alt="Per-rule review counts and precision",
        )
        st.download_button(
            "Download review precision (Markdown)",
            data=(
                "# Review precision\n\n"
                f"Scope: {scope_label}\n\n"
                f"{render_review_table(display_reviews)}\n"
            ),
            file_name="review_precision.md",
            mime="text/markdown",
            key="analytics_download_reviews",
            width="content",
        )

    if selected_run in review_runs and selected_run in operational:
        runtime_eval = get_run_runtime(selected_run)
        frames_path = artifact_path(
            selected_run,
            selected_run.manifest.outputs.get("frames") or "frames.jsonl",
        )
        frame_timings = load_frame_timings(frames_path)

        with panel(
            "Frame processing latency",
            eyebrow="Perception cost",
            description=(
                f"{run_label(selected_run)}. Per-frame perception time across the recording. "
                "Excludes model loading and video encoding."
            ),
            key="analytics_latency_panel",
        ):
            if frame_timings:
                timing_df = pd.DataFrame(frame_timings)
                latency_chart = (
                    alt.Chart(timing_df)
                    .mark_line(color=_chart_colors()["blue_dark"], strokeWidth=2)
                    .encode(
                        x=alt.X("video_time_s:Q", title=t("Video time (s)")),
                        y=alt.Y("processing_ms:Q", title=t("Processing latency (ms)")),
                        tooltip=[
                            alt.Tooltip("frame_index:Q", title=t("Frame")),
                            alt.Tooltip("video_time_s:Q", title=t("Video time (s)"), format=".2f"),
                            alt.Tooltip("processing_ms:Q", title=t("Latency (ms)"), format=".2f"),
                        ],
                    )
                    .properties(height=240, background="transparent")
                )
                st.altair_chart(
                    latency_chart,
                    width="stretch",
                    alt="Per-frame processing latency in milliseconds",
                )
                st.caption(
                    f"Samples: {runtime_eval.frame_latency.count} frames · "
                    f"p50: {'n/a' if runtime_eval.frame_latency.p50_ms is None else f'{runtime_eval.frame_latency.p50_ms:.2f} ms'} · "
                    f"p95: {'n/a' if runtime_eval.frame_latency.p95_ms is None else f'{runtime_eval.frame_latency.p95_ms:.2f} ms'}"
                )
            else:
                empty_state(
                    "No frame timing series",
                    "This analysis has no recorded per-frame timings.",
                    tone="info",
                )

    elif selected_run in review_runs:
        st.caption("Recorded ML performance charts require a completed real-model analysis.")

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

    st.caption("Review reports can be downloaded above. A stored report archive is unavailable.")


if __name__ == "__main__":
    render()
