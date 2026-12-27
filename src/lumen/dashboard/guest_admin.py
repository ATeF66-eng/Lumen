"""Visitor-detection controls for administrators, shown on Settings & Access.

Administrators see counts, speeds, and problems. There is deliberately no way to see a visitor's
picture, detections, or account name here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pandas as pd
import psutil
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard import inference_resources as resources
from lumen.dashboard.auth import (
    enforce_dashboard_auth,
    get_dashboard_auth_service,
    require_backend_permission,
)
from lumen.dashboard.components import data_table, panel
from lumen.dashboard.guest_camera import guest_camera_available, guest_report, guest_service
from lumen.dashboard.guest_settings import GuestChoices
from lumen.dashboard.i18n import own, t, words_of

logger = logging.getLogger(__name__)
_FLASH_KEY = "guest_admin_flash"
_QUALITY = {"auto": "Automatic", "low": "Low", "medium": "Medium", "high": "High"}
_MODES = {
    "isolated": "Separate models for every visitor (default)",
    "shared": "One set of models for all visitors (optional)",
}
_STATES = {
    None: "Open", "disabled": "Closed", "paused": "Paused",
    "training": "Waiting for training", "live": "Waiting for the site camera",
    "memory": "Not enough free memory",
}


def _number(value: float | None, unit: str, digits: int = 0) -> str:
    return "Not measured yet" if value is None else f"{value:.{digits}f} {unit}"


def _apply(action: str, change: Callable[[], Any], done: str) -> None:
    """Check the permission again, make one change, and record it without personal details."""
    auth = enforce_dashboard_auth()
    try:
        require_backend_permission(auth, Permission.GUESTS_MANAGE)
        change()
        service = get_dashboard_auth_service() if auth.is_authenticated else None
        if service is not None and not service.read_only:
            service.record_audit_event(
                actor=auth, action=action, outcome="success", target_type="guests",
                target_id="visitor-camera", fail_closed=False,
            )
    except (PermissionError, ValueError, OSError) as exc:
        st.error(f"Not done: {exc}")
    else:
        st.session_state[_FLASH_KEY] = done
        st.rerun(scope="app")


@st.fragment(run_every=3)
def _status() -> None:
    auth = enforce_dashboard_auth()
    if not auth.is_authenticated or not auth.can(Permission.GUESTS_MANAGE):
        st.stop()
    report, service = guest_report(), guest_service()
    columns = st.columns(4)
    columns[0].metric("State", _STATES[report["blocked"]])
    columns[1].metric("Using detection", f"{report['active']} of {report['capacity']}")
    columns[2].metric("Waiting", report["waiting"])
    columns[3].metric("Reserved", report["reserved"])
    if report["memory_problem"]:
        st.warning(report["memory_problem"], icon=":material/memory:")

    for index, turn in enumerate(report["turns"], start=1):
        text, action = st.columns([3, 1], vertical_alignment="center")
        minutes, seconds = divmod(round(turn["seconds_left"]), 60)
        text.markdown(
            f"**Visitor {index}** · {turn['fps']:.1f} pictures per second · {minutes}:{seconds:02d} left"
        )
        if action.button("End this turn", key=f"guest_end_{turn['started']}", width="stretch"):
            _apply(
                "guests.turn_ended",
                lambda started=turn["started"]: service.desk.end_by_admin(started),
                "The turn was ended.",
            )

    buttons = st.columns(3)
    if report["paused"]:
        if buttons[0].button("Continue letting visitors in", key="guest_resume", width="stretch"):
            _apply("guests.resumed", lambda: setattr(service.desk, "paused", False), "Visitors can start again.")
    elif buttons[0].button(
        "Pause", key="guest_pause", width="stretch",
        help="Running turns finish. Nobody new starts until you continue or Lumen restarts.",
    ):
        _apply("guests.paused", lambda: setattr(service.desk, "paused", True), "No new turns start.")
    if buttons[1].button(
        "Clear reservations", key="guest_clear_reserved", width="stretch",
        disabled=not report["reserved"],
        help="Give places that were offered but not used to the next person.",
    ):
        _apply("guests.reservations_cleared", service.desk.clear_reservations, "Reservations cleared.")
    if buttons[2].button(
        "Clear the line", key="guest_clear_line", width="stretch",
        disabled=not (report["waiting"] or report["reserved"]),
    ):
        _apply("guests.line_cleared", service.desk.clear_line, "The line is empty.")

    with st.expander("Measurements"):
        card, totals = resources.gpu_status(), report["totals"]
        ram = psutil.virtual_memory()
        rows = {
            "Models": report["models"] or "Not loaded yet",
            "Running as": _MODES[report["mode"]],
            "Loading the models": _number(report["load_seconds"], "s", 1),
            "First result after the start": _number(report["first_result_seconds"], "s", 1),
            "Work per picture": _number(report["median_milliseconds"], "ms"),
            "Stopping": _number(report["stop_seconds"], "s", 1),
            "Pictures received / finished": f"{totals['received']} / {totals['processed']}",
            "Pictures replaced by newer ones / refused": f"{totals['dropped']} / {totals['rejected']}",
            "Traffic in / out": f"{totals['bytes_in'] / 2**20:.1f} / {totals['bytes_out'] / 2**20:.1f} MB",
            "Memory used": f"{ram.percent:.0f}% · {resources.free_memory_mb() / 1024:.1f} GB can still be reserved",
            "Processor": f"{psutil.cpu_percent():.0f}%",
            "Graphics card": (
                "Cannot be measured here" if card is None
                else f"{own(card['name'])} · {card['load']:.0f}% busy · "
                f"{float(card['free_mb']) / 1024:.1f} of {float(card['total_mb']) / 1024:.1f} GB free"
            ),
            "Failures since the start": (
                ", ".join(f"{name}: {count}" for name, count in report["failures"].items()) or "None"
            ),
        }
        data_table(
            pd.DataFrame({"Measurement": list(rows), "Value": [t(str(value)) for value in rows.values()]}),
            key="guest_measurements",
            alt="Visitor detection measurements of the last turns",
        )
        st.caption(f"From the last {report['recent_turns']} turns. Kept in memory only.")
        if report["last_problem"]:
            st.caption("Last problem, for administrators only:")
            st.code(report["last_problem"], language="text")


def _choices_form(choices: GuestChoices) -> None:
    with st.form("guest_choices_form"):
        left, right = st.columns(2, gap="large")
        with left:
            enabled = st.toggle("Visitors can use detection", choices.enabled, key="guest_enabled")
            minutes = st.number_input(
                "Length of a turn (minutes)", 1, 120, max(1, round(choices.session_seconds / 60)),
                key="guest_minutes",
            )
            quality = st.selectbox(
                "Picture quality at the start", list(_QUALITY), key="guest_quality",
                index=list(_QUALITY).index(choices.default_quality), format_func=words_of(_QUALITY),
            )
            during_live = st.toggle(
                "Let visitors in while the site camera runs", choices.during_live,
                key="guest_during_live",
                help="Off is safer: visitors and the site camera share one graphics card.",
            )
        with right:
            queue = st.toggle("Visitors can wait in a line", choices.queue_enabled, key="guest_queue")
            size = st.number_input("Longest line", 1, 200, choices.queue_max_size, key="guest_queue_size")
            reservation = st.number_input(
                "Seconds to start when it is your turn", 10, 300, choices.reservation_seconds,
                key="guest_reservation",
            )
            cooldown = st.number_input(
                "Pause between two turns of one person (seconds)", 0, 3600, choices.cooldown_seconds,
                key="guest_cooldown",
            )
        mode = st.radio(
            "Models", list(_MODES), key="guest_mode", index=list(_MODES).index(choices.inference_mode),
            format_func=words_of(_MODES),
            help="With one set, visitors share a process. Pictures and tracking stay separate.",
        )
        if st.form_submit_button("Save", type="primary", key="guest_save"):
            seconds = choices.session_seconds if minutes == max(
                1, round(choices.session_seconds / 60)) else int(minutes) * 60
            updated = GuestChoices(
                enabled=enabled, session_seconds=seconds, queue_enabled=queue,
                queue_max_size=int(size), reservation_seconds=int(reservation),
                cooldown_seconds=int(cooldown), default_quality=quality, during_live=during_live,
                inference_mode=mode,
            )
            _apply("guests.settings_changed", lambda: guest_service().change(updated), "Saved.")
    st.caption(
        "These apply at once, and turns that already run keep their end. The number of visitors at the "
        f"same time ({get_settings().guest_cameras}) is set with LUMEN_GUEST_CAMERAS and needs a restart."
    )


def render_guest_admin(auth: AuthContext) -> None:
    """Render the visitor section, or explain why it is off."""
    if not auth.is_authenticated or not auth.can(Permission.GUESTS_MANAGE):
        return
    with panel(
        "Visitor detection",
        eyebrow="Product trial",
        description=(
            "People with a Guest account try detection with their own camera on the Try Lumen page. "
            "You never see their pictures."
        ),
        key="settings_guest_panel",
    ):
        if not guest_camera_available():
            st.info(
                "Visitor detection is off in this installation. It needs LUMEN_DASHBOARD_USB_CAMERA=true "
                "and LUMEN_GUEST_CAMERAS of at least 1, then a restart.",
                icon=":material/info:",
            )
            return
        if flash := st.session_state.pop(_FLASH_KEY, None):
            st.success(flash)
        _status()
        with st.expander("Settings", icon=":material/tune:"):
            _choices_form(guest_service().choices())
