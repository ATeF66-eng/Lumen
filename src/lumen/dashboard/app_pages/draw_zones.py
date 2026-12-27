"""Draw Zones page — click video frames in the browser to author and save zone YAML files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

import lumen.dashboard.zone_editor as zone_editor
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role
from lumen.config import _has_user_symlink_component, get_settings
from lumen.context.zones import ZoneError, read_zones_file, write_zones_file
from lumen.dashboard.auth import (
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.camera_geometry import render_camera_geometry
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
)
from lumen.dashboard.i18n import own, t
from lumen.dashboard.registry import TOOL_PAGES
from lumen.dashboard.upload_runner import (
    commit_validated_upload,
    default_uploads_dir,
    find_repo_root,
    persist_uploaded_file,
    probe_uploaded_video,
    upload_content_signature,
)
from lumen.dashboard.usb_panel import _camera_run
from lumen.dashboard.zone_canvas_component import mount_zone_drawer
from lumen.dashboard.zone_editor import (
    CameraSnapshot,
    build_zones_file_from_raw,
    encode_zone_frame,
    extract_first_frame_png_b64,
    render_zones_preview_rgb,
    zones_to_serializable,
)
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL
from lumen.ingestion.usb_camera import list_cameras
from lumen.ingestion.video import VideoError
from lumen.schemas import ZoneKind

PAGE = next(page for page in TOOL_PAGES if page.slug == "draw-zones")

_UPLOAD_SIG_KEY = "draw_zones_upload_sig"
_UPLOAD_PATH_KEY = "draw_zones_upload_path"
_UPLOAD_ID_KEY = "draw_zones_upload_id"
_SEED_NONCE_KEY = "draw_zones_seed_nonce"
_SEED_ZONES_KEY = "draw_zones_seed_zones"
_FLASH_KEY = "draw_zones_flash"
_LIVE_FRAME_KEY = "draw_zones_live_frame"
_CANVAS_SOURCE_KEY = "draw_zones_canvas_source"


def _recorded_controls(repo_root: Path) -> tuple[Path | None, str, str]:
    with panel(
        "1. Select source video frame & camera target",
        eyebrow="Native coordinate frame",
        description="Zones are always authored in exact native video pixel dimensions.",
        key="draw_zones_source_panel",
    ):
        src_cols = st.columns(2, gap="large")
        with src_cols[0]:
            uploaded = st.file_uploader(
                "Upload a video frame source (optional)",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                key="draw_zones_uploader",
            )
            if uploaded is not None:
                payload = uploaded.getvalue()
                sig = upload_content_signature(
                    uploaded.name,
                    payload,
                    file_id=getattr(uploaded, "file_id", None),
                )
                try:
                    commit_validated_upload(
                        st.session_state,
                        name=uploaded.name,
                        data=payload,
                        sig=sig,
                        uploads_dir=default_uploads_dir(),
                        sig_key=_UPLOAD_SIG_KEY,
                        path_key=_UPLOAD_PATH_KEY,
                        id_key=_UPLOAD_ID_KEY,
                        mirror_keys=(
                            (
                                "upload_run_file_sig",
                                "upload_run_saved_path",
                                "upload_run_upload_id",
                            ),
                        ),
                        persist_fn=persist_uploaded_file,
                        validator=probe_uploaded_video,
                    )
                except VideoError as exc:
                    st.error(f"Could not decode uploaded video: {exc}")
                except (ValueError, OSError) as exc:
                    st.error(f"Could not save uploaded video: {exc}")

        available_videos = zone_editor.discover_source_videos(repo_root)
        active_upload_raw = st.session_state.get("upload_run_saved_path")
        if isinstance(active_upload_raw, str):
            active_upload_path = Path(active_upload_raw)
            if (
                "\x00" not in active_upload_raw
                and not active_upload_path.is_symlink()
                and not _has_user_symlink_component(active_upload_path)
                and active_upload_path.is_file()
            ):
                up_path = active_upload_path.resolve()
                if up_path not in available_videos:
                    available_videos.insert(0, up_path)

        with src_cols[1]:
            if not available_videos:
                selected_video = None
                st.caption("Upload a clip on the left or under Upload & Run to load its first frame.")
            else:
                labels = {
                    str(p): (
                        p.relative_to(repo_root).as_posix()
                        if p.is_relative_to(repo_root)
                        else p.name
                    )
                    for p in available_videos
                }
                default_idx = 0
                if isinstance(active_upload_raw, str):
                    resolved_up = str(Path(active_upload_raw).resolve())
                    if resolved_up in labels:
                        default_idx = list(labels.keys()).index(resolved_up)
                chosen_video_str = st.selectbox(
                    "Choose uploaded or local clip",
                    options=list(labels.keys()),
                    index=default_idx,
                    format_func=lambda key: labels[key],
                    key="draw_zones_video_select",
                )
                selected_video = Path(chosen_video_str)

            meta_cols = st.columns(2)
            with meta_cols[0]:
                camera_id = st.text_input("Camera ID", value="cam01", key="draw_zones_camera_id")
            with meta_cols[1]:
                out_stem = st.text_input(
                    "Output filename (under configs/zones/)",
                    value="cam01.yaml",
                    key="draw_zones_filename",
                )

    return selected_video, camera_id, out_stem


def _camera_snapshot(account: AuthContext) -> CameraSnapshot | None:
    with panel("1. Capture a calibration frame", key="draw_zones_camera_panel"):
        refresh = st.button("Refresh cameras", key="draw_zones_refresh_cameras")
        if refresh or "lumen_usb_devices" not in st.session_state:
            try:
                st.session_state.lumen_usb_devices = list_cameras()
                st.session_state.pop("lumen_usb_device_error", None)
            except VideoError as exc:
                st.session_state.lumen_usb_devices = ()
                st.session_state.lumen_usb_device_error = str(exc)
        if error := st.session_state.get("lumen_usb_device_error"):
            st.warning(error)
        device = st.selectbox(
            "Windows camera", st.session_state.lumen_usb_devices, index=None,
            format_func=lambda item: item.label, key="draw_zones_windows_camera",
        )
        if device is None:
            return None
        st.caption(f"Camera ID {device.camera_id}")
        capture_failed = False
        if st.button("Capture frame", type="primary", key="draw_zones_capture_frame"):
            status = st.empty()

            def show_countdown(seconds_left: int) -> None:
                if seconds_left:
                    status.info(f"Opening camera. Capturing in {seconds_left} s…")
                else:
                    status.info("Waiting for a fresh camera frame…")

            try:
                frame = _camera_run().capture_calibration_frame(
                    account, device, on_countdown=show_countdown,
                )
                st.session_state[_LIVE_FRAME_KEY] = CameraSnapshot(
                    device, account.user_id, uuid4().hex, encode_zone_frame(frame),
                )
            except (VideoError, OSError, ValueError, PermissionError) as exc:
                capture_failed = True
                st.error(f"Could not capture a calibration frame: {exc}")
            finally:
                status.empty()
        snapshot = st.session_state.get(_LIVE_FRAME_KEY)
        if (
            isinstance(snapshot, CameraSnapshot)
            and snapshot.device == device
            and snapshot.user_id == account.user_id
        ):
            _, width, height = snapshot.image
            if capture_failed:
                st.caption("The previous frame is available in the canvas below.")
            else:
                st.success(f"Frame captured at {width} × {height}. Draw your zones below.")
            return snapshot
        return None


def render() -> None:
    """Render the interactive browser Zone Drawing page."""
    auth_ctx = require_dashboard_access(Permission.ZONES_WRITE, allow_public_demo=True)
    if get_settings().is_public_demo:
        render_page_header(
            PAGE.title,
            "Zone drawing and YAML writes are disabled in the read-only public demonstration.",
            eyebrow=PAGE.group,
            status_label="Read-only public demonstration",
            status_tone="warning",
            notice=PUBLIC_DEMO_LABEL,
            show_logo=True,
            scene="pencil",
        )
        st.info(
            "This hosted demonstration does not accept zone edits or write YAML files.",
            icon=":material/lock:",
        )
        st.caption(PUBLIC_DEMO_FOOTNOTE)
        return

    repo_root = find_repo_root()
    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label="Interactive Polygon Authoring",
        status_tone="accent",
        notice=(
            "Left-click points directly on the calibration frame, right-click or press Finish Polygon "
            "to close each shape, then save it for the selected recording or camera."
        ),
        show_logo=True,
        scene="pencil",
    )

    flash = st.session_state.pop(_FLASH_KEY, None)
    if flash:
        st.success(flash, icon=":material/check_circle:")

    if _SEED_NONCE_KEY not in st.session_state:
        st.session_state[_SEED_NONCE_KEY] = 0
    if _SEED_ZONES_KEY not in st.session_state:
        st.session_state[_SEED_ZONES_KEY] = []

    settings = get_settings()
    allow_usb = (
        settings.dashboard_usb_camera
        and settings.deployment_profile == "local"
        and sys.platform == "win32"
        and auth_ctx.is_authenticated
        and auth_ctx.role is Role.ADMIN
    )
    if not allow_usb:
        st.session_state.pop(_LIVE_FRAME_KEY, None)
    source_choice = (
        st.radio("Frame source", ("Recorded video", "Live camera"), horizontal=True, format_func=t)
        if allow_usb
        else "Recorded video"
    )
    selected_video = None
    live_camera = source_choice == "Live camera"
    if live_camera:
        snapshot = _camera_snapshot(auth_ctx)
        if snapshot is None:
            return
        camera_id = snapshot.device.camera_id
        out_stem = None
        frame_b64, native_w, native_h = snapshot.image
        source_label = snapshot.device.label
        source_key = f"usb:{camera_id}:{snapshot.capture_id}"
    else:
        selected_video, camera_id, out_stem = _recorded_controls(repo_root)
        if selected_video is None or not selected_video.is_file():
            empty_state(
                "No video selected",
                "Upload a clip above or in Upload & Run to load its first frame.",
                tone="info",
            )
            return
        try:
            frame_b64, native_w, native_h = extract_first_frame_png_b64(selected_video)
        except (VideoError, ValueError, OSError) as exc:
            st.error(f"Could not extract frame 0 from {selected_video.name}: {exc}")
            return
        source_label = selected_video.name
        source_key = f"video:{selected_video}:{camera_id}"

    dest_path = zone_editor.safe_zone_output_path(camera_id or "cam01", filename=out_stem)
    if st.session_state.get(_CANVAS_SOURCE_KEY) != source_key:
        st.session_state[_CANVAS_SOURCE_KEY] = source_key
        st.session_state[_SEED_ZONES_KEY] = []
        st.session_state[_SEED_NONCE_KEY] += 1
        if live_camera and dest_path.is_file():
            try:
                saved = read_zones_file(dest_path)
                if saved.camera_id == camera_id and saved.resolution == (native_w, native_h):
                    st.session_state[_SEED_ZONES_KEY] = zones_to_serializable(saved.zones)
            except ZoneError as exc:
                st.warning(f"Could not load this camera's saved zones: {exc}")

    kpi_row(
        (
            KpiCard("Source", value=own(source_label), context="Calibration frame"),
            KpiCard(
                "Native resolution",
                value=f"{native_w}x{native_h}",
                context="Click points map 1:1 to native pixels.",
            ),
            KpiCard(
                "Target YAML",
                value=own(dest_path.name),
                context="Saved under configs/zones/.",
            ),
        ),
        key_prefix="draw_zones_kpi",
    )

    with panel(
        "2. Draw polygons on the calibration frame",
        eyebrow="Interactive canvas",
        description=(
            "Left-click vertices, right-click (or click Finish polygon) to close a shape. "
            "You can also load an existing YAML file below to append or edit."
        ),
        key="draw_zones_canvas_panel",
    ):
        existing_files = sorted(
            p for p in (repo_root / "configs" / "zones").glob("*.yaml") if p.is_file()
        )
        load_cols = st.columns([2, 1, 1])
        with load_cols[0]:
            existing_options = [""] + [str(p) for p in existing_files]
            load_choice = st.selectbox(
                "Existing zones YAML (optional load)",
                options=existing_options,
                format_func=lambda v: t("Start empty") if not v else Path(v).name,
                key="draw_zones_existing_select",
            )
        with load_cols[1]:
            if st.button(
                "Load into canvas",
                disabled=not load_choice,
                key="draw_zones_load_existing_btn",
                width="stretch",
            ):
                try:
                    loaded_zf = read_zones_file(Path(load_choice))
                except ZoneError as exc:
                    st.error(f"Failed to load {Path(load_choice).name}: {exc}")
                else:
                    if live_camera and (
                        loaded_zf.camera_id != camera_id or loaded_zf.resolution != (native_w, native_h)
                    ):
                        st.error("Choose zones saved for this camera at the current resolution.")
                    else:
                        if loaded_zf.resolution != (native_w, native_h):
                            st.warning(
                                f"Loaded zones are {loaded_zf.resolution[0]}x{loaded_zf.resolution[1]} "
                                f"and this frame is {native_w}x{native_h}. Check the polygon coordinates."
                            )
                        st.session_state[_SEED_ZONES_KEY] = zones_to_serializable(loaded_zf.zones)
                        st.session_state[_SEED_NONCE_KEY] += 1
                        st.rerun()
        with load_cols[2]:
            if st.button("Reset canvas", key="draw_zones_clear_canvas_btn", width="stretch"):
                st.session_state[_SEED_ZONES_KEY] = []
                st.session_state[_SEED_NONCE_KEY] += 1
                st.rerun()

        seed_zones = list(st.session_state.get(_SEED_ZONES_KEY, []))
        seed_sig_raw = (
            f"{source_key}:{native_w}x{native_h}:{st.session_state[_SEED_NONCE_KEY]}:"
            f"{hashlib.sha1(json.dumps(seed_zones, sort_keys=True).encode()).hexdigest()[:8]}"
        )
        canvas_result = mount_zone_drawer(
            image_b64=frame_b64,
            native_w=native_w,
            native_h=native_h,
            seed_zones=seed_zones,
            seed_sig=seed_sig_raw,
            initial_kind=ZoneKind.WORK_AREA.value,
        )

    raw_payload = None
    if canvas_result is not None:
        raw_payload = getattr(canvas_result, "zones_payload", None)
        if raw_payload is None and isinstance(canvas_result, dict):
            raw_payload = canvas_result.get("zones_payload")

    drawn_zones: list[dict] = seed_zones
    if isinstance(raw_payload, str) and raw_payload.strip():
        try:
            parsed = json.loads(raw_payload)
            if isinstance(parsed, list):
                drawn_zones = parsed
        except json.JSONDecodeError:
            pass

    with panel(
        f"3. Review & save YAML ({len(drawn_zones)} polygon(s))",
        eyebrow="Validation & export",
        description="Polygons are validated with Shapely before writing to configs/zones/.",
        key="draw_zones_save_panel",
    ):
        if drawn_zones:
            rows = [
                {
                    "Zone id": z.get("id", ""),
                    "Name": z.get("name", ""),
                    "Kind": z.get("kind", "work_area"),
                    "Vertices": len(z.get("polygon", [])),
                    "Emit entry": "yes" if z.get("emit_entry", True) else "no",
                }
                for z in drawn_zones
            ]
            data_table(pd.DataFrame(rows), height=180, key="draw_zones_summary_table")
        else:
            empty_state(
                "No closed polygons yet",
                "Left-click at least 3 vertices on the video frame above and right-click (or press Finish polygon).",
                tone="info",
            )

        save_cols = st.columns([2, 1])
        with save_cols[0]:
            st.caption(f"Output path: `{dest_path}`")
        with save_cols[1]:
            if st.button(
                "Save Zones YAML",
                type="primary",
                disabled=not drawn_zones,
                key="draw_zones_save_btn",
                width="stretch",
            ):
                try:
                    require_backend_permission(auth_ctx, Permission.ZONES_WRITE)
                    zones_file = build_zones_file_from_raw(
                        camera_id=camera_id,
                        resolution=(native_w, native_h),
                        raw_zones=drawn_zones,
                    )
                    write_zones_file(dest_path, zones_file)
                except (ZoneError, ValueError, OSError, PermissionError) as exc:
                    st.error(f"Cannot save zones YAML: {exc}")
                else:
                    if auth_ctx.is_authenticated:
                        auth_service = get_dashboard_auth_service()
                        if auth_service is not None and not auth_service.read_only:
                            auth_service.record_audit_event(
                                actor=auth_ctx,
                                action="config.zones_saved",
                                outcome="success",
                                target_type="zones",
                                target_id=dest_path.name,
                                metadata={
                                    "camera_id": camera_id,
                                    "zone_count": len(zones_file.zones),
                                },
                                fail_closed=False,
                            )
                    st.session_state["draw_zones_last_saved"] = str(dest_path)
                    st.session_state[_SEED_ZONES_KEY] = zones_to_serializable(zones_file.zones)
                    st.session_state[_FLASH_KEY] = (
                        f"Saved {len(zones_file.zones)} zone(s) to {dest_path.name}. "
                        + (
                            "The next live detection run loads these zones for this camera."
                            if live_camera
                            else "Select it under Zones YAML override in Upload & Run."
                        )
                    )
                    st.rerun()

        last_saved = st.session_state.get("draw_zones_last_saved")
        if selected_video is not None and isinstance(last_saved, str) and Path(last_saved).is_file():
            try:
                saved_zf = read_zones_file(Path(last_saved))
                if (saved_zf.camera_id == camera_id
                        and saved_zf.resolution == (native_w, native_h) and saved_zf.zones):
                    preview_rgb = render_zones_preview_rgb(selected_video, saved_zf.zones)
                    st.image(
                        preview_rgb,
                        caption=f"Saved geometry preview ({Path(last_saved).name})",
                    )
            except (ZoneError, VideoError):
                pass

    render_camera_geometry(
        auth_ctx, camera_id or "cam01", frame_b64, dest_path, drawn_zones, source="live_frame" if live_camera else "recording")


if __name__ == "__main__":
    render()
