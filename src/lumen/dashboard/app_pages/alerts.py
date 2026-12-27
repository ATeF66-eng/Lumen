"""Alerts page — connect Telegram and choose which events send a message."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import pandas as pd
import streamlit as st

from lumen.alerts import (
    TITLES,
    AlertError,
    AlertRules,
    Telegram,
    format_alert,
    load_rules,
    recent_alerts,
    save_rules,
    send_test,
    telegram,
)
from lumen.alerts import Alert as LiveAlert
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import (
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import data_table, empty_state, panel, render_page_header
from lumen.dashboard.i18n import t, words_of
from lumen.dashboard.illustrations import illustration
from lumen.dashboard.registry import TOOL_PAGES
from lumen.schemas import EventType, utcnow

PAGE = next(page for page in TOOL_PAGES if page.slug == "alerts")
_FLASH_KEY = "alerts_flash"
_CHATS_KEY = "alerts_found_chats"
_LANGUAGES = {"en": "English", "ar": "العربية"}
_STATUS = {"sent": "Sent", "held": "Held back (repeat)", "failed": "Not sent"}


def _apply(auth: AuthContext, action: str, change: Callable[[], None], done: str) -> None:
    """Run one change, record it, and show the result after the page reloads."""
    try:
        require_backend_permission(auth, Permission.ALERTS_MANAGE)
        change()
        service = get_dashboard_auth_service() if auth.is_authenticated else None
        if service is not None and not service.read_only:
            service.record_audit_event(
                actor=auth, action=action, outcome="success", target_type="alerts",
                fail_closed=False,
            )
    except (AlertError, PermissionError, OSError) as exc:
        st.error(f"Not done: {exc}")
    else:
        st.session_state[_FLASH_KEY] = done
        st.rerun()


@st.cache_data(ttl=300, show_spinner=False)
def _bot_name(_client: Telegram, token_id: int) -> str:
    return _client.bot_name()


def _render_setup() -> None:
    with panel(
        "Create a Telegram bot",
        eyebrow="Setup",
        description="The bot sends the alerts. It is free and takes about two minutes.",
        key="alerts_setup_panel",
    ):
        st.markdown(
            "1. In Telegram, open **@BotFather**, send `/newbot`, and follow its two questions.\n"
            "2. Open the file `.env` in the Lumen folder and add the line below with the token that "
            "BotFather gives you.\n"
            "3. Close the Lumen window and start Lumen again. Then come back to this page."
        )
        st.code("LUMEN_TELEGRAM_BOT_TOKEN=your-token", language="bash")
        st.caption(
            "Anyone with the token can control the bot, so keep it private. If it leaks, send "
            "/revoke to BotFather."
        )


def _render_connect(client: Telegram, rules: AlertRules, auth: AuthContext) -> None:
    settings = get_settings()
    with panel("Connect a chat", eyebrow="Setup", key="alerts_connect_panel"):
        token = settings.telegram_bot_token
        try:
            bot = _bot_name(client, hash(token))
        except AlertError as exc:
            st.error(str(exc))
            return
        st.markdown(
            f"In Telegram, open **@{bot}** and send it any message. For a group, add the bot to the "
            "group. Then press **Find chats**."
        )
        if st.button("Find chats", key="alerts_find"):
            try:
                st.session_state[_CHATS_KEY] = client.chats()
            except AlertError as exc:
                st.error(str(exc))
                return
        chats: dict[int, str] | None = st.session_state.get(_CHATS_KEY)
        if chats is None:
            return
        if not chats:
            st.info("No message has arrived yet. Write to the bot, then press Find chats again.")
            return
        st.caption("Anyone can write to a bot, so connect only a chat you recognize.")
        chosen = st.selectbox("Chat", list(chats), format_func=chats.__getitem__, key="alerts_chat")
        if st.button("Connect and turn on alerts", type="primary", key="alerts_connect"):
            connected = rules.model_copy(
                update={"enabled": True, "chat_id": chosen, "chat_name": chats[chosen]}
            )

            def connect() -> None:
                send_test(settings, connected)
                save_rules(settings, connected)
                st.session_state.pop(_CHATS_KEY, None)

            _apply(auth, "alerts.connected", connect, "Connected. A test message is in the chat.")


def _render_rules(rules: AlertRules, auth: AuthContext) -> None:
    settings = get_settings()
    with panel(
        f"Alerts go to {rules.chat_name}",
        eyebrow="On" if rules.enabled else "Off",
        description="For the live camera and videos on Upload & Run. Changes apply at once.",
        key="alerts_rules_panel",
    ):
        with st.form("alerts_form", border=False):
            enabled = st.toggle("Send alerts", value=rules.enabled, key="alerts_enabled")
            types = st.multiselect(
                "Send a message for", list(EventType), default=rules.event_types,
                format_func=words_of(TITLES["en"]), key="alerts_types",
            )
            repeat, language = st.columns(2)
            minutes = repeat.number_input(
                "Wait before repeating (minutes)", 1, 240, rules.repeat_minutes,
                key="alerts_repeat",
                help="The same event type on the same camera, or in the same video, is held back "
                "during this time and counted in the next message. Videos use the time in the video.",
            )
            chosen = language.selectbox(
                "Language", list(_LANGUAGES), index=list(_LANGUAGES).index(rules.language),
                format_func=words_of(_LANGUAGES), key="alerts_language",
            )
            summaries = st.toggle(
                "Send a summary of the repeats", value=rules.summaries, key="alerts_summaries",
                help="Off: repeats are only counted in the next alert. On: when the waiting time is over, one more message says how "
                "many there were and from when to when. Missing helmets and missing vests are then counted apart.",
            )
            saved = st.form_submit_button("Save", type="primary", key="alerts_save")
        if saved:
            updated = rules.model_copy(update={
                "enabled": enabled, "event_types": types, "repeat_minutes": int(minutes),
                "language": chosen, "summaries": summaries,
            })
            _apply(auth, "alerts.changed", lambda: save_rules(settings, updated), "Saved.")
        example = LiveAlert(
            EventType.POSSIBLE_MISSING_PPE, "camera", "Camera 1", utcnow(),
            missing_items=("helmet",),
        )
        st.caption("Example message")
        st.code(format_alert(example, rules.language), language=None)
        test, disconnect = st.columns(2)
        if test.button("Send a test message", key="alerts_test", width="stretch"):
            _apply(auth, "alerts.tested", lambda: send_test(settings, rules), "Test message sent.")
        if disconnect.button("Disconnect this chat", key="alerts_disconnect", width="stretch"):
            off = rules.model_copy(update={"enabled": False, "chat_id": None, "chat_name": ""})
            _apply(
                auth, "alerts.disconnected", lambda: save_rules(settings, off), "Disconnected.",
            )


def _render_log() -> None:
    entries = recent_alerts(get_settings())
    with panel("Latest alerts", eyebrow="History", key="alerts_log_panel"):
        if not entries:
            illustration("quiet")
            empty_state("No alerts yet", "They appear here when Lumen sees an event live or in an uploaded video.")
            return
        data_table(
            pd.DataFrame([
                {
                    "Time": f"{datetime.fromisoformat(item['at']).astimezone():%Y-%m-%d %H:%M:%S}",
                    "Event": TITLES["en"][EventType(item["event_type"])],
                    "Camera or video": item["camera"],
                    "Result": _STATUS.get(item["status"], item["status"]),
                    "Reason": t(item["detail"]),
                }
                for item in entries
            ]),
            key="alerts_log",
            wrap=True,
            alt="Latest alerts and whether each one was sent",
        )


def render() -> None:
    """Render the alert connection, choices, and history."""
    auth = require_dashboard_access(Permission.ALERTS_MANAGE, allow_public_demo=True)
    settings = get_settings()
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="signal")
    if settings.is_public_demo:
        empty_state("Not available in the public demo", "Alerts need your own Lumen and camera.")
        return
    if flash := st.session_state.pop(_FLASH_KEY, None):
        st.success(flash)
    client = telegram(settings)
    rules = load_rules(settings)
    if client is None:
        _render_setup()
    elif rules.chat_id is None:
        _render_connect(client, rules, auth)
    else:
        _render_rules(rules, auth)
    _render_log()


if __name__ == "__main__":
    render()
