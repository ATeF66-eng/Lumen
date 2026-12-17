"""Live camera detection and recorded annotated playback."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import current_dashboard_session_token, require_dashboard_access
from lumen.dashboard.components import (
    KpiCard,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
)
from lumen.dashboard.data import (
    TIMESTAMP_SOURCE_LABELS,
    RunSource,
    artifact_path,
    format_wall_clock,
    load_run_config,
    recorded_ml_runs,
    run_source,
    run_source_notice,
)
from lumen.dashboard.evidence_media import render_evidence_media
from lumen.dashboard.live_media import issue_live_media
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository, render_run_selector

PAGE = next(page for page in PAGES if page.slug == "live-monitoring")


_LIVE_PLAYER = Path(__file__).resolve().parents[1] / "assets" / "live-camera.js"


def render_live_feed(grant: tuple[str, str] | None) -> None:
    """Render a compact status until the browser decodes frames from its one stream."""
    if grant is None:
        st.info("Live feed unavailable", icon=":material/videocam_off:")
        return
    path, proof = map(escape, grant)
    script = _LIVE_PLAYER.read_text(encoding="utf-8")
    st.html(
        f'<div id="lumen-live-camera" data-path="{path}" data-proof="{proof}">'
        '<p role="status">Checking live feed…</p>'
        '<canvas hidden aria-label="Live camera with Lumen detections" role="img" '
        'style="width:100%;max-height:600px;object-fit:contain;border-radius:12px"></canvas>'
        f"</div><script>{script}</script>",
        unsafe_allow_javascript=True,
    )


def render() -> None:
    """Render the Live Monitoring page."""
    context = require_dashboard_access(Permission.RUNS_READ)
    repository = load_repository()
    runs = [
        run for run in repository.list_runs(limit=200)
        if not run.manifest.video_path.startswith("live://")
    ]
    settings = get_settings()
    token = current_dashboard_session_token() if context.is_authenticated else None
    grant = issue_live_media(token) if token is not None else None

    render_page_header(
        PAGE.title,
        "View live camera frames when available and replay annotated video analyses.",
        eyebrow=PAGE.group,
        show_logo=True,
    )
    render_live_feed(grant)
    if (
        grant is None
        and settings.dashboard_camera_preview_enabled
        and not settings.is_public_demo
        and st.checkbox("Open local camera preview", help="Visual feed only, without AI overlays.")
    ):
        st.html(
            '<img id="lumen-local-preview" hidden alt="Local camera preview" '
            'style="width:100%;max-height:440px;object-fit:contain">'
            '<p id="lumen-preview-status" role="status">Checking local preview…</p>'
            '<script>(() => {'
            'const image = document.getElementById("lumen-local-preview");'
            'if (image.src) return;'
            'const status = document.getElementById("lumen-preview-status");'
            'image.onload = () => {image.hidden = false; status.hidden = true;};'
            'image.onerror = () => {image.hidden = true;'
            'status.textContent = "Local camera preview unavailable";};'
            'image.src = "/camera/video";'
            '})();</script>',
            unsafe_allow_javascript=True,
        )
    if recorded_ml_runs(runs):
        st.caption("Recorded analysis available")

    if not runs:
        render_standard_section(
            "Recorded playback",
            "Annotated recordings from completed analyses.",
            empty_title="No recorded analyses available",
            empty_message="Annotated playback appears after a recording is processed.",
            empty_tone="info",
            eyebrow="Recorded video",
            key="live_monitoring_no_runs",
        )
        return
    selected_run = render_run_selector(
        runs, key="live_monitoring_run_selector", label="Recording to replay",
    )
    if selected_run is None:
        st.info("Select a recording to inspect its annotated playback.")
        return

    manifest = selected_run.manifest
    app_cfg = load_run_config(selected_run)
    annotated_path = artifact_path(selected_run, manifest.outputs.get("annotated_video"))
    blur = app_cfg.evidence.head_blur if app_cfg is not None else None
    head_blur_enabled = blur.enabled and blur.apply_to_annotated_video if blur is not None else None

    with panel(
        "Recorded annotated run video",
        eyebrow="Offline playback",
        description=(
            "Pre-rendered annotated video from the selected run. Track IDs shown in overlays "
            "are temporary and per-run; they are never person identities."
        ),
        key="live_monitoring_playback_panel",
    ):
        if run_source(selected_run) is not RunSource.RECORDED_ML:
            st.warning(run_source_notice(selected_run))
        if annotated_path is not None:
            render_evidence_media(
                annotated_path,
                alt=f"Annotated recorded video for run {manifest.run_id} on camera {manifest.camera_id}",
                permission=Permission.RUNS_READ,
            )
            blur_label = "Unknown" if head_blur_enabled is None else (
                "Enabled" if head_blur_enabled else "Disabled"
            )
            st.caption(
                f"Privacy head blur · {blur_label}  |  "
                f"Time source · {TIMESTAMP_SOURCE_LABELS[manifest.timestamp_source]}"
            )
        else:
            empty_state(
                "No annotated video artifact",
                "Annotated playback is unavailable for this analysis.",
                tone="warning",
            )

    kpi_row(
        (
            KpiCard(
                "Recorded source",
                value=manifest.camera_id,
                context=run_source(selected_run).value,
            ),
            KpiCard(
                "Resolution & FPS",
                value=f"{manifest.source_width}x{manifest.source_height}",
                context=f"Source {manifest.source_fps:.1f} fps · target {manifest.target_fps:.1f} fps",
            ),
            KpiCard(
                "Recorded frames",
                value=manifest.processed_frames,
                context=f"Duration {manifest.duration_s:.1f}s · {format_wall_clock(manifest.started_at)}",
            ),
            KpiCard(
                "Privacy head blur",
                value=(
                    None
                    if head_blur_enabled is None
                    else ("Enabled" if head_blur_enabled else "Disabled")
                ),
                tone="success" if head_blur_enabled else ("warning" if head_blur_enabled is False else "neutral"),
                tone_label=(
                    "Blur active"
                    if head_blur_enabled
                    else ("Blur off" if head_blur_enabled is False else None)
                ),
                unavailable_reason="Privacy settings were not recorded for this analysis.",
            ),
        ),
        key_prefix="live_monitoring_kpi",
    )



if __name__ == "__main__":
    render()
