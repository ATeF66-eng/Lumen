"""Upload & Run page — upload a video directly in the dashboard and inspect pipeline outputs."""

from __future__ import annotations

from pathlib import Path
from time import monotonic

import pandas as pd
import streamlit as st

import lumen.dashboard.demo_data as demo_data
from lumen.auth.audit import add_security_audit_in_session
from lumen.auth.rbac import Permission
from lumen.config import ConfigError, get_settings
from lumen.context.zones import ZoneError
from lumen.dashboard.auth import (
    current_auth_context,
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
    status_indicator,
)
from lumen.dashboard.data import (
    REVIEW_STATUS_LABELS,
    REVIEW_STATUS_TONES,
    TIMESTAMP_SOURCE_LABELS,
    RunSource,
    artifact_path,
    candidate_event_rows,
    event_label,
    event_time_label,
    format_confidence,
    run_source,
    run_source_notice,
)
from lumen.dashboard.evidence_media import render_evidence_media
from lumen.dashboard.pipeline_config import WINDOWS_SAFETY_CONFIG
from lumen.dashboard.registry import TOOL_PAGES
from lumen.dashboard.review_reasons import (
    REASON_REQUIRED,
    dismissal_reason_select,
    note_with_reason,
)
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.upload_runner import (
    AUTO_UPLOAD_PRESET,
    commit_validated_upload,
    default_uploads_dir,
    discover_presets,
    discover_run_configs,
    discover_zone_catalog,
    estimated_upload_samples,
    execute_uploaded_run,
    find_repo_root,
    persist_uploaded_file,
    prepare_uploaded_config,
    probe_uploaded_video,
    upload_content_signature,
)
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL
from lumen.events.coverage import RuleCoverageBlocked
from lumen.ingestion.video import VideoError
from lumen.perception.base import PerceptionError
from lumen.schemas import ReviewStatus, RunManifest
from lumen.storage import EventFilter, Repository, StorageError, StoredRun

PAGE = next(page for page in TOOL_PAGES if page.slug == "upload-run")

_UPLOAD_SIG_KEY = "upload_run_file_sig"
_UPLOAD_PATH_KEY = "upload_run_saved_path"
_UPLOAD_ID_KEY = "upload_run_upload_id"
_LAST_RUN_ID_KEY = "upload_run_last_run_id"
_BLOCKED_MESSAGE_KEY = "upload_run_blocked_message"
_FLASH_KEY = "upload_run_flash"


def _render_run_results(repository: Repository, stored_run: StoredRun) -> None:
    manifest: RunManifest = stored_run.manifest
    events, event_total = repository.list_events(EventFilter(run_id=manifest.run_id, limit=200))
    elapsed_s = (manifest.finished_at - manifest.started_at).total_seconds()
    source = run_source(stored_run)

    with panel(
        "Latest run results",
        eyebrow=source.value,
        description=(
            f"Camera {manifest.camera_id} · {manifest.processed_frames} processed frames · "
            f"device {manifest.device}. Track IDs are temporary and per-run."
        ),
        key="upload_run_results_panel",
    ):
        if source is not RunSource.RECORDED_ML:
            st.warning(run_source_notice(stored_run))
        kpi_row(
            (
                KpiCard(
                    "Frames processed",
                    value=manifest.processed_frames,
                    context=f"{manifest.source_width}x{manifest.source_height} @ {manifest.target_fps:.1f} fps",
                ),
                KpiCard(
                    "Candidate events",
                    value=event_total,
                    context=(
                        "Observations ready for human review."
                        if event_total <= len(events)
                        else f"Showing the first {len(events)} of {event_total}."
                    ),
                    tone="warning" if event_total else "success",
                    tone_label="Candidates available" if event_total else "No candidates",
                ),
                KpiCard(
                    "Test processing time" if source is RunSource.WORKFLOW_TEST else "Processing time",
                    value=f"{elapsed_s:.1f}s",
                    context=(
                        f"Clip duration {manifest.duration_s:.1f}s · "
                        f"{TIMESTAMP_SOURCE_LABELS[manifest.timestamp_source]}"
                    ),
                ),
                KpiCard(
                    "Compute device",
                    value=manifest.device,
                    context=f"Status: {manifest.status.value}",
                    tone="info",
                    tone_label="Local run",
                ),
            ),
            key_prefix="upload_results_kpi",
        )

        annotated_path = artifact_path(stored_run, manifest.outputs.get("annotated_video"))
        if annotated_path is not None:
            st.markdown("**Annotated video**")
            render_evidence_media(
                annotated_path,
                alt=f"Annotated video for {manifest.run_id}",
                permission=Permission.RUNS_READ,
            )
        else:
            empty_state(
                "Annotated video unavailable",
                "No annotated MP4 file was written for this run.",
                tone="warning",
            )

        if not events:
            empty_state(
                "No candidate events triggered",
                "The pipeline completed with 0 candidate events matching the configured rules.",
                tone="info",
            )
            return

        st.markdown("**Candidate events & inline clip review**")
        rows = candidate_event_rows(events)
        data_table(pd.DataFrame(rows), height=220, key="upload_events_table")

        event_map = {ev.event_id: ev for ev in events}
        selected_id = st.selectbox(
            "Select candidate event to inspect clip and review",
            options=list(event_map.keys()),
            format_func=lambda eid: event_label(event_map[eid]),
            key="upload_event_selector",
        )
        ev = event_map[selected_id]

        clip_col, review_col = st.columns([1.2, 1.0], gap="large")
        with clip_col:
            clip_record = repository.get_clip(ev.event_id)
            clip_path = repository.resolve_clip_path(clip_record) if clip_record is not None else None
            if clip_path is None:
                clip_path = artifact_path(stored_run, ev.evidence.clip_path)
            if clip_path is not None:
                render_evidence_media(clip_path, alt=f"Evidence clip for {ev.event_id}")
            else:
                empty_state(
                    "No clip attached",
                    "This event did not emit a standalone MP4 clip.",
                    tone="info",
                )
            if ev.evidence.keyframe_paths:
                kfs = [
                    p
                    for p in (artifact_path(stored_run, rel) for rel in ev.evidence.keyframe_paths)
                    if p is not None
                ]
                if kfs:
                    kf_cols = st.columns(min(3, len(kfs)))
                    for idx, kf in enumerate(kfs):
                        with kf_cols[idx % len(kf_cols)]:
                            render_evidence_media(kf, alt=f"Keyframe for {ev.event_id}")

        with review_col:
            status_indicator(
                REVIEW_STATUS_LABELS[ev.review_status],
                tone=REVIEW_STATUS_TONES[ev.review_status],
            )
            st.caption(
                f"Type: `{ev.event_type.value}` · Time: {event_time_label(ev)} · "
                f"Confidence: {format_confidence(ev.confidence)}"
            )
            st.write(ev.explanation)
            auth_ctx = current_auth_context() or require_dashboard_access(Permission.PIPELINE_RUN)
            if not auth_ctx.can(Permission.EVENTS_REVIEW):
                st.info(
                    f"Event review requires Operator, Engineer, or Admin (role: `{auth_ctx.role.value}`).",
                    icon=":material/lock:",
                )
            else:
                note = st.text_area(
                    "Review rationale (required)",
                    key=f"upload_review_note_{ev.event_id}_{ev.review_status.value}",
                    placeholder="Write a brief reason for Confirm, Dismiss, or Uncertain.",
                )
                reason = dismissal_reason_select(ev, key=f"upload_review_reason_{ev.event_id}")
                b_cols = st.columns(3)
                for col, label, status_target, btn_key in (
                    (b_cols[0], "Confirm", ReviewStatus.CONFIRMED, "upload_btn_confirm"),
                    (b_cols[1], "Dismiss", ReviewStatus.DISMISSED, "upload_btn_dismiss"),
                    (b_cols[2], "Uncertain", ReviewStatus.UNCERTAIN, "upload_btn_uncertain"),
                ):
                    with col:
                        if st.button(label, key=btn_key, width="stretch"):
                            note = note_with_reason(note, status_target, reason)
                            if not note.strip():
                                st.error("Enter a brief rationale before submitting.")
                                continue
                            if status_target is ReviewStatus.DISMISSED and reason is None:
                                st.error(REASON_REQUIRED)
                                continue
                            require_backend_permission(auth_ctx, Permission.EVENTS_REVIEW)
                            repository.review_event(
                                ev.event_id,
                                status_target,
                                note=note.strip(),
                                dismissal_reason=(
                                    reason if status_target is ReviewStatus.DISMISSED else None
                                ),
                                actor=auth_ctx.actor_label,
                            )
                            if auth_ctx.is_authenticated:
                                auth_service = get_dashboard_auth_service()
                                if auth_service is not None and not auth_service.read_only:
                                    auth_service.record_audit_event(
                                        actor=auth_ctx,
                                        action="event.reviewed",
                                        outcome="success",
                                        target_type="event",
                                        target_id=ev.event_id,
                                        metadata={"review_status": status_target.value},
                                        fail_closed=False,
                                    )
                            st.session_state[_FLASH_KEY] = (
                                f"Event {ev.event_id} marked {status_target.value}."
                            )
                            st.rerun()


def render() -> None:
    """Render the interactive upload page, or a read-only public-demo explanation."""
    auth_ctx = require_dashboard_access(Permission.PIPELINE_RUN, allow_public_demo=True)
    if get_settings().is_public_demo:
        render_page_header(
            PAGE.title,
            "Uploading, running the pipeline, reviewing candidates, and database maintenance "
            "are disabled in the read-only public demonstration.",
            eyebrow=PAGE.group,
            status_label="Read-only public demonstration",
            status_tone="warning",
            notice=PUBLIC_DEMO_LABEL,
            show_logo=True,
            scene="film",
        )
        st.info(
            "This hosted demonstration replays four predetermined synthetic camera runs. "
            "It does not accept uploads, execute inference, record reviews, or expose "
            "repository maintenance controls.",
            icon=":material/lock:",
        )
        st.caption(PUBLIC_DEMO_FOOTNOTE)
        return

    if not get_settings().raw_upload_allowed:
        st.info("Raw uploads are disabled pending owner approval.")
        return

    repository = load_repository()
    repo_root = find_repo_root()

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label="Interactive Local Pipeline",
        status_tone="accent",
        notice=(
            "Upload a local video file (.mp4, .avi, .mov, .mkv, .webm), run Lumen detection/tracking "
            "directly from the browser, and inspect annotated videos and candidate clips immediately."
        ),
        show_logo=True,
        scene="film",
    )

    flash = st.session_state.pop(_FLASH_KEY, None)
    if flash:
        st.success(flash, icon=":material/check_circle:")

    with panel(
        "1. Upload video clip",
        eyebrow="Source media",
        description=(
            "Uploads are disabled when privacy lock is enabled. In unlocked local "
            "development, originals are stored outside run artifacts under "
            "`<output_dir.name>-raw-development/` and are never sent externally."
        ),
        key="upload_video_panel",
    ):
        uploaded = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            key="upload_video_widget",
        )
        video_path: Path | None = None
        video_meta = None
        if uploaded is not None:
            payload = uploaded.getvalue()
            sig = upload_content_signature(
                uploaded.name,
                payload,
                file_id=getattr(uploaded, "file_id", None),
            )
            try:
                video_path, video_meta = commit_validated_upload(
                    st.session_state,
                    name=uploaded.name,
                    data=payload,
                    sig=sig,
                    uploads_dir=default_uploads_dir(),
                    sig_key=_UPLOAD_SIG_KEY,
                    path_key=_UPLOAD_PATH_KEY,
                    id_key=_UPLOAD_ID_KEY,
                    persist_fn=persist_uploaded_file,
                    validator=probe_uploaded_video,
                )
            except VideoError as exc:
                st.error(f"Could not decode uploaded video: {exc}")
            except (ValueError, OSError) as exc:
                st.error(f"Could not save uploaded video: {exc}")
            else:
                kpi_row(
                    (
                        KpiCard(
                            "Uploaded clip",
                            value=uploaded.name,
                            context=f"{uploaded.size / (1024 * 1024):.1f} MB",
                        ),
                        KpiCard(
                            "Native resolution",
                            value=f"{video_meta.width}x{video_meta.height}",
                            context="Used for zone coordinate matching.",
                        ),
                        KpiCard(
                            "Source FPS & frames",
                            value=f"{video_meta.fps:.1f} fps",
                            context=f"{video_meta.frame_count} frames ({video_meta.duration_s:.1f}s)",
                        ),
                    ),
                    key_prefix="upload_probe_kpi",
                )

    with panel(
        "2. Configure & run pipeline",
        eyebrow="Detection, tracking & rules",
        description="Select a pipeline configuration and optional zones.",
        key="upload_config_panel",
    ):
        configs = discover_run_configs(repo_root)
        if not configs:
            empty_state(
                "No YAML configs found",
                "Expected run configurations under `configs/`.",
                tone="warning",
            )
            return

        config_labels = {
            str(path): path.relative_to(repo_root).as_posix()
            if path.is_relative_to(repo_root)
            else str(path)
            for path in configs
        }
        safety_config = str(repo_root / "configs" / WINDOWS_SAFETY_CONFIG)
        if safety_config in config_labels:
            config_labels[safety_config] = "Final config: person, pose, phone, PPE"
        presets = discover_presets(repo_root)
        zones_catalog = discover_zone_catalog(repo_root)
        zone_labels: dict[str, str] = {
            "__keep__": "Keep zones from selected YAML config",
            "__none__": "None (disable zone polygons)",
        }
        for z_path, z_file in zones_catalog:
            rel = z_path.relative_to(repo_root).as_posix() if z_path.is_relative_to(repo_root) else str(z_path)
            zone_labels[str(z_path)] = (
                f"{rel} [{z_file.resolution[0]}x{z_file.resolution[1]} · {len(z_file.zones)} zone(s)]"
            )

        cfg_cols = st.columns(2)
        with cfg_cols[0]:
            selected_cfg = st.selectbox(
                "Pipeline config YAML",
                options=list(config_labels.keys()),
                format_func=lambda key: config_labels[key],
                key="upload_config_select",
            )
            safety_pipeline = selected_cfg == safety_config
            camera_id = st.text_input(
                "Camera ID", placeholder="Use the camera ID from YAML", key="upload_camera_id",
            )
            zones_choice = st.selectbox(
                "Zones YAML override",
                options=list(zone_labels.keys()),
                format_func=lambda key: zone_labels[key],
                key="upload_zones_select",
            )
        with cfg_cols[1]:
            preset_choice = None
            if not safety_pipeline:
                preset_choice = st.selectbox(
                    "Pipeline preset",
                    options=[AUTO_UPLOAD_PRESET, "", *presets],
                    format_func=lambda val: {
                        AUTO_UPLOAD_PRESET: "Automatic",
                        "": "None (use config as-is)",
                        "occluded_people": "Occluded people",
                    }.get(val, val),
                    key="upload_preset_select",
                )
            max_frames_val = st.number_input(
                "Max sampled frames (0 = entire clip)",
                min_value=0,
                max_value=50000,
                value=0,
                step=25,
                key="upload_max_frames",
            )
            start_time_str = st.text_input(
                "Optional start time (ISO UTC, e.g. 2026-12-05T08:00:00Z)",
                value="",
                key="upload_start_time",
            )

        opt_cols = st.columns(2)
        with opt_cols[0]:
            auto_res = st.checkbox(
                "Auto-fit resolution / skip mismatched zones",
                value=True,
                key="upload_auto_res",
            )
        use_fake = False
        if not safety_pipeline:
            with opt_cols[1]:
                use_fake = st.checkbox(
                    "Use fake backends for workflow testing",
                    help="Runs the workflow with test outputs in place of model inference.",
                    value=False,
                    key="upload_use_fake",
                )

        run_disabled = video_path is None
        if st.button(
            "Run Pipeline on Uploaded Video",
            type="primary",
            disabled=run_disabled,
            key="upload_run_submit_btn",
            width="stretch",
        ):
            require_backend_permission(auth_ctx, Permission.PIPELINE_RUN)
            st.session_state.pop(_LAST_RUN_ID_KEY, None)
            st.session_state.pop(_BLOCKED_MESSAGE_KEY, None)
            assert video_path is not None
            assert video_meta is not None
            progress = st.progress(0, text="Preparing pipeline…")
            try:
                loaded_cfg, adj_notes = prepare_uploaded_config(
                    Path(selected_cfg),
                    preset_name=preset_choice or None,
                    camera_id=camera_id,
                    zones_choice=zones_choice,
                    video_resolution=(video_meta.width, video_meta.height),
                    video_fps=video_meta.fps,
                    auto_match_resolution=auto_res,
                    use_fake_backend=use_fake,
                    repo_root=repo_root,
                )
                for note in adj_notes:
                    st.info(note)
                frame_limit = int(max_frames_val) if max_frames_val > 0 else None
                expected = estimated_upload_samples(
                    video_meta, loaded_cfg.config.ingestion.target_fps, frame_limit,
                )
                last_update = monotonic()

                def update_progress(count: int, video_time_s: float) -> None:
                    nonlocal last_update
                    now = monotonic()
                    if count == 1 or count == expected or now - last_update >= 0.15:
                        if expected is None:
                            percent = 0
                            label = f"Processed {count:,} samples · {video_time_s:.1f}s of video"
                        else:
                            percent = min(99, count * 100 // expected)
                            label = f"Processed {count:,} of ~{expected:,} samples"
                            if count >= expected:
                                label = f"Finalizing results · {count:,} samples processed"
                        progress.progress(percent, text=label)
                        last_update = now

                result = execute_uploaded_run(
                    video_path=video_path,
                    loaded_config=loaded_cfg,
                    repository=repository,
                    start_time=start_time_str.strip() or None,
                    max_frames=frame_limit,
                    use_fake_backend=use_fake,
                    on_progress=update_progress,
                )
            except RuleCoverageBlocked as exc:
                progress.empty()
                st.session_state[_LAST_RUN_ID_KEY] = exc.run_id
                st.session_state[_BLOCKED_MESSAGE_KEY] = str(exc)
            except (ConfigError, ZoneError, VideoError, PerceptionError, StorageError, ValueError, OSError) as exc:
                progress.empty()
                st.error(f"Pipeline run failed: {exc}")
            else:
                progress.progress(100, text=f"Complete · {result.processed_frames:,} samples processed")
                if auth_ctx.is_authenticated:
                    auth_service = get_dashboard_auth_service()
                    if auth_service is not None and not auth_service.read_only:
                        auth_service.record_audit_event(
                            actor=auth_ctx,
                            action="pipeline.run_completed",
                            outcome="success",
                            target_type="run",
                            target_id=result.run_id,
                            metadata={
                                "camera_id": loaded_cfg.config.camera.id,
                                "processed_frames": result.processed_frames,
                            },
                            fail_closed=False,
                        )
                st.session_state[_LAST_RUN_ID_KEY] = result.run_id
                st.session_state[_FLASH_KEY] = (
                    f"Analysis completed with {result.processed_frames} processed frames and "
                    f"{result.event_count} candidate event(s)."
                )
                st.rerun()

    target_run_id = st.session_state.get(_LAST_RUN_ID_KEY)
    blocked_message = st.session_state.get(_BLOCKED_MESSAGE_KEY)
    if blocked_message:
        st.error(blocked_message)
    elif isinstance(target_run_id, str):
        stored = repository.get_run(target_run_id)
        if stored is not None:
            coverage = stored.manifest.rule_coverage
            if coverage is not None and coverage.outcome == "blocked":
                st.error(stored.manifest.error or "Safety preflight blocked this run.")
            else:
                _render_run_results(repository, stored)

    if auth_ctx.can(Permission.RETENTION_PURGE):
        with st.expander("Database maintenance (clear persisted runs)", expanded=False):
            st.caption(
                "Clears all persisted runs, candidate events, clip records, machine telemetry, and "
                "event audit entries from the configured database so you can start a clean test session."
            )
            confirm_clear = st.checkbox(
                "Confirm clearing all persisted runs and events from the database",
                value=False,
                key="upload_confirm_clear_db",
            )
            if st.button(
                "Clear Database",
                disabled=not confirm_clear,
                key="upload_clear_db_btn",
            ):
                require_backend_permission(auth_ctx, Permission.RETENTION_PURGE)
                auth_service = get_dashboard_auth_service() if auth_ctx.is_authenticated else None
                shared_db = (
                    auth_service is not None
                    and auth_service._database.engine is repository.database.engine
                )
                if auth_ctx.is_authenticated and auth_service is not None and auth_service.read_only:
                    st.error("Security audit log is read-only; refusing database clear.")
                    st.stop()

                def _clear_audit_hook(session: object) -> None:
                    add_security_audit_in_session(
                        session,  # type: ignore[arg-type]
                        actor_user_id=auth_ctx.user_id,
                        actor_label=auth_ctx.actor_label,
                        action="admin.clear_database",
                        outcome="success",
                        target_type="database",
                        target_id="operational_runs",
                        request_id=auth_ctx.request_id,
                        source_ip=auth_ctx.source_ip,
                    )

                removed = repository.clear_all(
                    session_hook=_clear_audit_hook if shared_db else None
                )
                if auth_ctx.is_authenticated and auth_service is not None and not shared_db:
                    auth_service.record_audit_event(
                        actor=auth_ctx,
                        action="admin.clear_database",
                        outcome="success",
                        target_type="database",
                        target_id="operational_runs",
                        metadata={"runs_removed": removed},
                        fail_closed=True,
                    )
                if demo_data.DEFAULT_DEMO_SESSION_PATH.is_file():
                    demo_data.DEFAULT_DEMO_SESSION_PATH.unlink(missing_ok=True)
                st.session_state.pop(_LAST_RUN_ID_KEY, None)
                st.session_state.pop(_BLOCKED_MESSAGE_KEY, None)
                st.session_state[_FLASH_KEY] = (
                    f"Database cleared ({removed} run(s) removed). Upload a new video above."
                )
                st.rerun()


if __name__ == "__main__":
    render()
