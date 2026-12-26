"""Live camera controls and private previews for the dashboard."""

from __future__ import annotations

from time import monotonic

import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role
from lumen.config import get_settings
from lumen.dashboard.auth import current_dashboard_session_token, enforce_dashboard_auth
from lumen.dashboard.registry import GUEST_PAGE
from lumen.dashboard.usb_camera import SAVE_INTERVAL_SECONDS
from lumen.dashboard.usb_media import issue_usb_media, render_live_player
from lumen.dashboard.usb_session import CameraSession
from lumen.dashboard.usb_worker import STALE_DETECTION_SECONDS
from lumen.ingestion.usb_camera import list_cameras
from lumen.ingestion.video import VideoError

_PREVIEW_STYLE = """
<style>
.lumen-camera {
    display: grid;
    place-items: center;
    aspect-ratio: 16 / 9;
    overflow: hidden;
    border-radius: 0.75rem;
    background: #111b2a;
    color: #e3edf8;
}
</style>
"""


@st.cache_resource
def _camera_run() -> CameraSession:
    """Share one camera session across authorized viewers."""
    return CameraSession()


def live_detection_running() -> bool:
    """Whether live detection is using the graphics card."""
    return _camera_run().running


@st.fragment(run_every=0.5)
def _preview() -> None:
    account = enforce_dashboard_auth()
    run = _camera_run()
    preview = run.preview
    if not account.is_authenticated or not account.can(Permission.LIVE_WATCH):
        st.stop()
    if not account.can_access_camera(preview.camera_id):
        st.caption("No assigned Windows camera is active.")
        return
    detection = preview.detection
    if run.running and run.stopping:
        label = "Saving results…"
    elif detection is not None and monotonic() - detection.completed_at < STALE_DETECTION_SECONDS:
        rate = f" · {detection.fps:.1f} FPS" if detection.fps else ""
        label = f"Live detection{rate} · {detection.detections} objects in view"
    elif run.running:
        label = preview.status
    else:
        label = preview.status
    st.caption(label)
    token = current_dashboard_session_token()
    if run.running and run.has_video and not run.stopping and token is not None:
        # The browser streams frames itself. Reruns send the same player, which stays mounted.
        grant = issue_usb_media(token, run)
        if grant is not None:
            seconds = get_settings().live_replay_seconds if account.can(Permission.RUNS_READ) else 0
            render_live_player(grant, look_back=seconds)
            return
    st.html(f"{_PREVIEW_STYLE}<div class='lumen-camera'><span>Camera preview</span></div>")


def _admin_controls(account: AuthContext) -> None:
    st.subheader("Camera connection")
    st.caption("Detects people, body pose, phones, helmets and safety vests.")
    if (
        st.button("Refresh cameras", icon=":material/refresh:")
        or "lumen_usb_devices" not in st.session_state
    ):
        try:
            st.session_state.lumen_usb_devices = list_cameras()
            st.session_state.pop("lumen_usb_device_error", None)
        except VideoError as exc:
            st.session_state.lumen_usb_devices = ()
            st.session_state.lumen_usb_device_error = str(exc)
    if error := st.session_state.get("lumen_usb_device_error"):
        st.warning(error)
    devices = st.session_state.lumen_usb_devices
    selected = st.selectbox(
        "Windows camera",
        devices,
        index=None,
        format_func=lambda device: device.label,
        placeholder="Select the phone camera",
    )
    if selected is not None:
        st.caption(f"Camera ID {selected.camera_id}")
    run = _camera_run()
    run.prepare(account)
    if st.button("Start live detection", type="primary", disabled=selected is None):
        try:
            run.start(account, selected)
        except ValueError as exc:
            st.warning(str(exc))
    if st.button("Stop and save", icon=":material/stop_circle:"):
        run.stop(account)
    _model_status()
    st.caption(
        "Live detections appear on the video. Detection runs until you select Stop and save. "
        f"Results are saved every {SAVE_INTERVAL_SECONDS // 60} minutes."
    )
    st.caption("Phone candidates appear immediately. Phone-use alerts require a sustained match near a hand.")


@st.fragment(run_every=0.5)
def _model_status() -> None:
    account = enforce_dashboard_auth()
    if account.is_authenticated and account.role is Role.ADMIN:
        st.caption(_camera_run().preview.model_status)


def render_usb_panel(account: AuthContext) -> None:
    """Show the site camera to people who may watch it, and point everybody to their own camera."""
    if not account.is_authenticated:
        return
    watch, own = account.can(Permission.LIVE_WATCH), account.can(Permission.LIVE_OWN_CAMERA)
    if watch:
        _render_shared_camera(account)
    if own:
        with st.container(border=True):
            if not watch:
                st.subheader("Your camera")
            st.caption(
                "Try detection with the camera of this phone or computer. Nothing is recorded and no "
                "alerts are sent."
            )
            st.page_link("app_pages/try_lumen.py", label="Open Try Lumen", icon=GUEST_PAGE.icon)


def _render_shared_camera(account: AuthContext) -> None:
    if account.role is Role.ADMIN:
        video, controls = st.columns([3, 2], gap="large")
        with controls, st.container(border=True):
            _admin_controls(account)
        with video, st.container(border=True):
            st.subheader("Live camera")
            _preview()
    else:
        with st.container(border=True):
            _preview()
        st.page_link(
            "app_pages/events_review.py",
            label="Open alert review",
            icon=":material/fact_check:",
        )
