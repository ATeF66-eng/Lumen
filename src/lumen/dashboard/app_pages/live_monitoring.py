"""Live camera detection and recent safety alerts."""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import (
    current_dashboard_session_token,
    enforce_dashboard_auth,
    require_dashboard_access,
)
from lumen.dashboard.components import panel, render_page_header
from lumen.dashboard.data import (
    OVERVIEW_REVIEW_TARGET_KEY,
    REVIEW_STATUS_LABELS,
    event_display_title,
    format_wall_clock,
)
from lumen.dashboard.live_media import (
    issue_live_media,
    live_delivery_health,
    live_media_configuration_issue,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.usb_panel import render_usb_panel
from lumen.demo.templates import severity_for_event
from lumen.storage import Repository

PAGE = next(page for page in PAGES if page.slug == "live-monitoring")


_LIVE_PLAYER = Path(__file__).resolve().parents[1] / "assets" / "live-camera.js"


def render_live_feed(
    grant: tuple[str, str] | None, *, configuration_issue: str | None = None,
) -> None:
    """Render a compact status until the browser decodes frames from its one stream."""
    if grant is None:
        st.info("Live feed unavailable", icon=":material/videocam_off:")
        st.caption(configuration_issue or "Live camera delivery is currently unavailable.")
        return
    path, proof = map(escape, grant)
    script = _LIVE_PLAYER.read_text(encoding="utf-8")
    st.html(
        f'<div id="lumen-live-camera" data-path="{path}" data-proof="{proof}">'
        '<p role="status">Connecting to live camera…</p>'
        '<p data-offline hidden>Live camera delivery is currently unavailable.</p>'
        '<canvas hidden aria-label="Live camera with Lumen detections" role="img" '
        'style="width:100%;max-height:600px;object-fit:contain;border-radius:12px"></canvas>'
        f"</div><script>{script}</script>",
        unsafe_allow_javascript=True,
    )


@st.fragment(run_every=10)
def render_live_alerts(repository: Repository) -> None:
    """Refresh persisted candidates without reconnecting the camera player."""
    context = enforce_dashboard_auth()
    if not context.is_authenticated or not context.can(Permission.EVENTS_READ):
        return
    repository = repository.scoped_to(context.camera_scope)
    with panel("Live safety alerts", key="live_safety_alerts"):
        st.caption("Recent candidate observations and their current review status.")
        if context.camera_scope is None and (health := live_delivery_health()):
            st.caption(health)
        events = repository.recent_live_events()
        if not events:
            st.info("No live safety observations have been received.")
        for event in events:
            clip = repository.get_clip(event.event_id)
            clip_path = repository.resolve_clip_path(clip) if clip is not None else None
            evidence = clip_path is not None and clip_path.is_file()
            details, action = st.columns([4, 1], vertical_alignment="center")
            details.markdown(f"**{event_display_title(event.event_type)}**")
            details.caption(
                f"{severity_for_event(event.event_type).title()} severity · "
                f"{event.camera_id} · {format_wall_clock(event.start_timestamp)} · "
                f"{REVIEW_STATUS_LABELS[event.review_status]} · "
                f"{'Evidence available' if evidence else 'Evidence unavailable'}"
            )
            if action.button("Open observation", key=f"live_alert_{event.event_id}"):
                st.session_state[OVERVIEW_REVIEW_TARGET_KEY] = (event.run_id, event.event_id)
                st.switch_page("app_pages/events_review.py")


def render() -> None:
    """Render the Live Monitoring page."""
    context = require_dashboard_access(Permission.RUNS_READ)
    token = current_dashboard_session_token() if context.is_authenticated else None
    grant = issue_live_media(token) if token is not None else None

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        show_logo=True,
    )
    settings = get_settings()
    if settings.dashboard_usb_camera and sys.platform == "win32" and not settings.is_public_demo:
        render_usb_panel(context)
    else:
        with panel("Live AI Camera", key="live_monitoring_camera"):
            render_live_feed(grant, configuration_issue=live_media_configuration_issue())
    if context.can(Permission.EVENTS_READ):
        st.page_link("app_pages/events_review.py", label="Review historical analyses")
    if context.is_authenticated and not get_settings().is_public_demo:
        render_live_alerts(load_repository())


if __name__ == "__main__":
    render()
