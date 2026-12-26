"""Try Lumen: the product trial with the visitor's own camera.

This page is for people outside the site too. It never opens the repository and shows nothing about
cameras, recordings, workers, events, or settings of the site.
"""

from __future__ import annotations

import streamlit as st

from lumen.auth.rbac import Permission
from lumen.dashboard.auth import current_dashboard_session_token, require_dashboard_access
from lumen.dashboard.components import empty_state, panel, render_page_header
from lumen.dashboard.guest_camera import guest_service, render_guest_camera
from lumen.dashboard.registry import GUEST_PAGE

PAGE = GUEST_PAGE


def render() -> None:
    """Render the camera, the privacy notice, and short instructions."""
    account = require_dashboard_access(Permission.LIVE_OWN_CAMERA, allow_public_demo=False)
    render_page_header(
        "Live AI Detection", PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="camera"
    )
    # Before the camera, because it must be readable before anyone starts it.
    st.info(
        "Your camera frames are sent to the computer running Lumen for real-time AI detection. Lumen "
        "does not save your images, recordings, or detection history. No audio is collected.",
        icon=":material/lock:",
    )
    token = current_dashboard_session_token()
    if token is None or not render_guest_camera(account, token):
        empty_state(
            "Your camera cannot be used here",
            "Detection for visitors is turned off, or this page was opened without a Lumen account.",
        )
        return
    how, privacy = st.columns(2, gap="large")
    with how, panel("How it works", key="try_lumen_how"):
        minutes = max(1, round(guest_service().choices().session_seconds / 60))
        st.markdown(
            "1. Press **Start my camera** and allow it in your browser.\n"
            "2. Step back until your head and chest are visible.\n"
            "3. Hold a phone, or put on a helmet or vest, and watch the boxes.\n\n"
            f"Only a few people can use detection at once, usually for {minutes} minutes. If somebody "
            "is before you, you get a number, and your camera stays off until it is your turn."
        )
        st.caption("Detections can be wrong. A box is a guess by the AI, not a fact.")
    with privacy, panel("Your privacy", key="try_lumen_privacy"):
        st.markdown(
            "- Only you see your camera. The people who run Lumen see how many visitors there are, "
            "not their pictures.\n"
            "- When the address starts with https, pictures are encrypted on the way.\n"
            "- Pictures stay in memory for moments and are then gone. There is no face recognition.\n"
            "- The camera goes off when you press Stop, leave this page, or lock your phone.\n"
            "- Ask other people before they come into the picture."
        )


if __name__ == "__main__":
    render()
