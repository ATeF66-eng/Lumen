"""System Health page — repository diagnostics, runtime latency, models, and camera motion."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import require_dashboard_access
from lumen.dashboard.camera_health import render_camera_health_panel, render_recorded_camera_state
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    status_indicator,
    status_row,
)
from lumen.dashboard.data import (
    RunSource,
    format_wall_clock,
    model_display_name,
    recorded_ml_runs,
    redact_database_url,
    run_source,
    run_source_notice,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import (
    get_run_runtime,
    load_repository,
    render_run_selector,
)
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL

PAGE = next(page for page in PAGES if page.slug == "system-health")


def render() -> None:
    """Render the System Health page."""
    require_dashboard_access(Permission.RUNS_READ)
    repository = load_repository()
    settings = get_settings()
    public_demo = settings.is_public_demo
    runs = repository.list_runs(limit=200)

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Read-only public demo · synthetic diagnostics"
            if public_demo
            else "Repository accessible"
        ),
        status_tone="warning" if public_demo else "info",
        notice=(
            (
                f"{PUBLIC_DEMO_LABEL}. Diagnostics describe the synthetic replay environment."
            )
            if public_demo
            else (
                "Database and completed-run diagnostics are measured here. "
                "Live Monitoring shows the state of the configured video feed."
            )
        ),
        show_logo=True,
        scene="pulse",
    )
    if public_demo:
        st.caption(PUBLIC_DEMO_FOOTNOTE)

    status_row(
        (
            ("Database: ok", "success"),
            (f"Recorded ML runs: {len(recorded_ml_runs(runs))}", "info"),
            (
                "Live event ingestion: configured"
                if settings.live_ingestion_enabled and not public_demo
                else "Live event ingestion: disabled",
                "neutral",
            ),
        )
    )

    show_camera_health = settings.camera_health_panel and not public_demo
    if show_camera_health:
        render_camera_health_panel()
        render_recorded_camera_state(recorded_ml_runs(runs))

    with panel(
        "Repository & service connectivity",
        eyebrow="Storage & API",
        description="Repository access and monitoring coverage.",
        key="system_health_db_panel",
    ):
        status_indicator(
            "Database: ok",
            tone="success",
            detail=(
                "Connected to the isolated read-only synthetic demo repository."
                if public_demo
                else "The dashboard successfully read the run catalog."
            ),
        )
        st.caption("Live-camera availability is shown in Live Monitoring when frames arrive.")
        if not public_demo:
            with st.expander("Technical details"):
                st.text(f"Repository: {redact_database_url(settings.database_url)}")
                st.caption(f"Recent run records loaded: {len(runs)}")
        empty_state(
            "API intentionally disabled" if public_demo else "API health unmonitored here",
            (
                "The Lumen API refuses to start in public demonstration mode so write "
                "endpoints cannot be exposed."
                if public_demo
                else (
                    "This page has no API availability check."
                )
            ),
            tone="info",
        )

    selected_run = render_run_selector(
        runs, key="system_health_run_selector", label="Historical analysis",
    )
    if selected_run is None:
        st.info("Select a stored analysis to view its processing diagnostics.")
    else:
        if run_source(selected_run) is not RunSource.RECORDED_ML:
            st.warning(run_source_notice(selected_run))
            st.caption("The figures below describe this run only, including any test processing.")
        manifest = selected_run.manifest
        runtime = get_run_runtime(selected_run)

        kpi_row(
            (
                KpiCard(
                    "Wall-clock throughput",
                    value=(
                        None
                        if runtime.processing_fps is None
                        else f"{runtime.processing_fps:.1f} fps"
                    ),
                    context=(
                        f"{runtime.processed_frames} frames in {runtime.wall_clock_s:.2f}s"
                        if runtime.wall_clock_s is not None
                        else None
                    ),
                    unavailable_reason="Elapsed duration unavailable.",
                ),
                KpiCard(
                    "Frame latency p50",
                    value=(
                        None
                        if runtime.frame_latency.p50_ms is None
                        else f"{runtime.frame_latency.p50_ms:.2f} ms"
                    ),
                    context=f"{runtime.frame_latency.count} frame samples",
                    unavailable_reason="No frame timing samples were recorded.",
                ),
                KpiCard(
                    "Frame latency p95",
                    value=(
                        None
                        if runtime.frame_latency.p95_ms is None
                        else f"{runtime.frame_latency.p95_ms:.2f} ms"
                    ),
                    context=f"Device: {manifest.device}",
                    unavailable_reason="No frame timing samples were recorded.",
                ),
                KpiCard(
                    "Peak process memory",
                    value=(
                        None if runtime.peak_rss_mb is None else f"{runtime.peak_rss_mb:.1f} MB"
                    ),
                    context=f"Status: {manifest.status.value}",
                    unavailable_reason="Process memory was not reported for this run.",
                ),
            ),
            key_prefix="system_health_kpi",
        )

        models_col, stages_col = st.columns(2, gap="large")
        with models_col, panel(
            "Models used in run",
            eyebrow="Model provenance",
            description="Model name, version, backend, and processing device.",
            key="system_health_models_panel",
        ):
            model_rows = [
                {
                    "Name": model_display_name(model.name),
                    "Version": model.version or "n/a",
                    "Backend": model.backend or "n/a",
                    "Device": model.device or "n/a",
                }
                for model in manifest.models
            ]
            data_table(
                pd.DataFrame(model_rows) if model_rows else None,
                key="system_health_models_table",
                empty_title="No model records",
                empty_description="Run manifest did not record model metadata.",
                alt="Models recorded in the selected run manifest",
            )

        with stages_col, panel(
            "Per-stage perception latency",
            eyebrow="Stage breakdown",
            description="Time spent in the detection, tracking, and pose stages.",
            key="system_health_stages_panel",
        ):
            stage_rows = [
                {
                    "Stage": stage.replace("_", " ").title(),
                    "Samples": stats.count,
                    "p50 (ms)": "n/a" if stats.p50_ms is None else f"{stats.p50_ms:.2f}",
                    "p95 (ms)": "n/a" if stats.p95_ms is None else f"{stats.p95_ms:.2f}",
                }
                for stage, stats in runtime.stage_latency.items()
            ]
            data_table(
                pd.DataFrame(stage_rows) if stage_rows else None,
                key="system_health_stages_table",
                empty_title="No stage timings recorded",
                empty_description="This run did not record stage timings.",
                alt="Per-stage perception latency breakdown",
            )

        with panel(
            "Static camera motion diagnostics",
            eyebrow="Camera stability",
            description="Global inter-frame pixel motion monitored during the run.",
            key="system_health_motion_panel",
        ):
            motion = manifest.camera_motion
            if motion is None:
                empty_state(
                    "No camera motion metrics",
                    "This run did not record camera stability measurements.",
                    tone="info",
                )
            else:
                status_indicator(
                    (
                        "Camera motion exceeded threshold"
                        if motion.exceeded
                        else "Camera static within threshold"
                    ),
                    tone="warning" if motion.exceeded else "success",
                    detail=(
                        f"Threshold {motion.threshold_px:.2f} px · "
                        f"{motion.frames_with_motion}/{motion.frames_analyzed} frames over threshold"
                    ),
                )
                motion_df = pd.DataFrame(
                    [
                        {
                            "Expected static": "yes" if motion.expected_static else "no",
                            "Threshold (px)": round(motion.threshold_px, 2),
                            "Frames analyzed": motion.frames_analyzed,
                            "Frames over threshold": motion.frames_with_motion,
                            "Median (px)": (
                                None
                                if motion.median_motion_px is None
                                else round(motion.median_motion_px, 3)
                            ),
                            "p95 (px)": (
                                None
                                if motion.p95_motion_px is None
                                else round(motion.p95_motion_px, 3)
                            ),
                            "Max (px)": (
                                None
                                if motion.max_motion_px is None
                                else round(motion.max_motion_px, 3)
                            ),
                        }
                    ]
                )
                data_table(
                    motion_df,
                    key="system_health_motion_table",
                    alt="Camera motion summary for the selected run",
                )

    inventory_runs = runs if public_demo else recorded_ml_runs(runs)
    with panel(
        "Recorded source inventory",
        eyebrow="Cameras",
        description="Camera metadata from the latest stored run for each camera.",
        key="system_health_cameras_panel",
    ):
        camera_rows = []
        seen_cameras: set[str] = set()
        for run in inventory_runs:
            cam_id = run.manifest.camera_id
            if cam_id in seen_cameras:
                continue
            seen_cameras.add(cam_id)
            camera_rows.append(
                {
                    "Camera id": cam_id,
                    "Latest run at": format_wall_clock(run.manifest.started_at),
                    "Resolution": f"{run.manifest.source_width}x{run.manifest.source_height}",
                    "Source FPS": round(run.manifest.source_fps, 1),
                }
            )
        data_table(
            pd.DataFrame(camera_rows) if camera_rows else None,
            key="system_health_cameras_table",
            empty_title="No recorded source metadata available",
            empty_description="Source details appear after a recording is processed.",
            alt="Cameras observed across stored runs",
        )
        if not show_camera_health:
            empty_state(
                "Live camera connection telemetry unavailable",
                "Worker and camera reachability are unmonitored here. "
                "Live Monitoring shows stream delivery independently of live event ingestion.",
                tone="warning",
            )


if __name__ == "__main__":
    render()
