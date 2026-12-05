"""System Health page — repository diagnostics, runtime latency, models, and camera motion."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.config import get_settings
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
    format_wall_clock,
    redact_database_url,
    review_counts,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import (
    active_run,
    get_run_runtime,
    load_repository,
    render_run_selector,
)
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL

PAGE = next(page for page in PAGES if page.slug == "system-health")


def render() -> None:
    """Render the System Health page."""
    repository = load_repository()
    settings = get_settings()
    public_demo = settings.is_public_demo
    runs = repository.list_runs(limit=200)
    counts = review_counts(repository)
    audit_entries = repository.list_recent_audit(limit=500)

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Read-only public demo · synthetic diagnostics"
            if public_demo
            else "Repository healthy · live camera telemetry unavailable"
        ),
        status_tone="warning" if public_demo else "info",
        notice=(
            (
                f"{PUBLIC_DEMO_LABEL}. Database locations, filesystem paths, and credentials "
                "are hidden. This is not an industrial pilot."
            )
            if public_demo
            else (
                "Database and completed-run runtime diagnostics are measured directly. "
                "Live camera heartbeats and streaming service endpoints are unavailable in Phase 1."
            )
        ),
        show_logo=True,
    )
    if public_demo:
        st.caption(PUBLIC_DEMO_FOOTNOTE)

    status_row(
        (
            ("Database: ok", "success"),
            (f"Runs: {len(runs)}", "info"),
            (f"Events: {sum(counts.values())}", "info"),
            ("Live ingestion service: not connected", "warning"),
        )
    )

    with panel(
        "Repository & service connectivity",
        eyebrow="Storage & API",
        description="Direct repository connection status (D-007) and local runtime configuration.",
        key="system_health_db_panel",
    ):
        status_indicator(
            "Database: ok",
            tone="success",
            detail=(
                "Connected to the isolated read-only synthetic demo repository."
                if public_demo
                else f"Connected to {redact_database_url(settings.database_url)}"
            ),
        )
        st.caption(
            f"Persisted runs: {len(runs)} · Events: {sum(counts.values())} · "
            f"Recent audit rows loaded: {len(audit_entries)}"
        )
        empty_state(
            "API intentionally disabled" if public_demo else "Live backend service health endpoint not polled",
            (
                "The Lumen API refuses to start in public demonstration mode so write "
                "endpoints cannot be exposed."
                if public_demo
                else (
                    "The dashboard reads the shared repository directly rather than polling a remote "
                    "API service. Start `lumen serve` separately when API access is required."
                )
            ),
            tone="info",
        )

    if not runs:
        with panel(
            "Run runtime & camera motion",
            eyebrow="Run diagnostics",
            description="Throughput, latency, memory, and camera stability from stored runs.",
            key="system_health_no_runs",
        ):
            empty_state(
                "No runs available for runtime diagnostics",
                "Run `lumen demo` or `lumen run` to record runtime throughput, stage latencies, "
                "memory RSS, and static-camera motion metrics.",
                tone="info",
            )
    else:
        selected_run = render_run_selector(
            runs,
            key="system_health_run_selector",
            label="Inspect run health",
        ) or active_run(runs)
        assert selected_run is not None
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
                    unavailable_reason="No `processing_ms` samples in frames.jsonl.",
                ),
                KpiCard(
                    "Frame latency p95",
                    value=(
                        None
                        if runtime.frame_latency.p95_ms is None
                        else f"{runtime.frame_latency.p95_ms:.2f} ms"
                    ),
                    context=f"Device: {manifest.device}",
                    unavailable_reason="No `processing_ms` samples in frames.jsonl.",
                ),
                KpiCard(
                    "Peak process RSS",
                    value=(
                        None if runtime.peak_rss_mb is None else f"{runtime.peak_rss_mb:.1f} MB"
                    ),
                    context=f"Status: {manifest.status.value}",
                    unavailable_reason="RSS was not reported for this run.",
                ),
            ),
            key_prefix="system_health_kpi",
        )

        models_col, stages_col = st.columns(2, gap="large")
        with models_col, panel(
            "Models used in run",
            eyebrow="Model provenance",
            description="Explicit model name, version, backend, and device recorded in manifest.json.",
            key="system_health_models_panel",
        ):
            model_rows = [
                {
                    "Name": model.name,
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
            description="Detector, tracker, pose, and auxiliary stage latencies from frames.jsonl.",
            key="system_health_stages_panel",
        ):
            stage_rows = [
                {
                    "Stage": stage,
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
                empty_description="Per-stage timings were not present in `frames.jsonl`.",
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
                    "This run manifest does not include `camera_motion` statistics.",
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

    with panel(
        "Camera inventory & live connection state",
        eyebrow="Cameras",
        description="Cameras observed in stored runs alongside live telemetry availability.",
        key="system_health_cameras_panel",
    ):
        camera_rows = []
        seen_cameras: set[str] = set()
        for run in runs:
            cam_id = run.manifest.camera_id
            if cam_id in seen_cameras:
                continue
            seen_cameras.add(cam_id)
            camera_rows.append(
                {
                    "Camera id": cam_id,
                    "Latest run": run.manifest.run_id,
                    "Latest run at": format_wall_clock(run.manifest.started_at),
                    "Resolution": f"{run.manifest.source_width}x{run.manifest.source_height}",
                    "Source FPS": round(run.manifest.source_fps, 1),
                    "Live connection": "Unavailable (offline Phase 1)",
                }
            )
        data_table(
            pd.DataFrame(camera_rows) if camera_rows else None,
            key="system_health_cameras_table",
            empty_title="No cameras observed in runs",
            empty_description="Run `lumen demo` or `lumen run` to register run camera metadata.",
            alt="Cameras observed across stored runs",
        )
        empty_state(
            "Live camera connection telemetry unavailable",
            "Live RTSP heartbeats, stream uptime, and reconnection telemetry require a live "
            "camera ingestion service not present in Phase 1.",
            tone="warning",
        )


if __name__ == "__main__":
    render()
