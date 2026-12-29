"""Live alerts: sent at once, repeats held back, failures visible, and no secrets anywhere."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx2 as httpx
import pytest
from streamlit.testing.v1 import AppTest

from lumen import alerts
from lumen.alerts import (
    Alert,
    AlertError,
    AlertRules,
    AlertSender,
    Telegram,
    format_alert,
    load_rules,
    recent_alerts,
    save_rules,
)
from lumen.auth.rbac import Permission, Role, has_permission
from lumen.config import Settings, get_settings
from lumen.schemas import EventType

TOKEN = "123456:secret-token"
PAGE = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages/alerts.py"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    value = Settings(
        _env_file=None, demo_mode="normal", output_dir=tmp_path, telegram_bot_token=TOKEN
    )
    save_rules(value, AlertRules(enabled=True, chat_id=7, chat_name="Safety", repeat_minutes=10))
    return value


def phone(camera: str = "cam1", **values) -> Alert:
    return Alert(
        EventType.POSSIBLE_PHONE_USE, camera, "Line 1", datetime(2026, 1, 2, 8, tzinfo=UTC), **values
    )


class Service:
    """A stand-in for Telegram that replays answers and records requests."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.sent: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.startswith(f"/bot{TOKEN}/")
        self.sent.append(json.loads(request.content))
        status, body = self.answers.pop(0) if self.answers else (200, {"ok": True, "result": {}})
        if status == 0:
            raise httpx.ConnectError(f"cannot reach {request.url}")
        return httpx.Response(status, json=body)

    def client(self) -> Telegram:
        return Telegram(TOKEN, transport=httpx.MockTransport(self))


def sender(settings: Settings, service: Service, clock=lambda: 0.0, waits=None) -> AlertSender:
    return AlertSender(
        settings, client=service.client(), clock=clock,
        wait=(waits if waits is not None else []).append,
    )



@pytest.fixture(autouse=True)
def _local_development_media(monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_repeats_are_held_and_counted_in_the_next_message(settings: Settings) -> None:
    service, now = Service(), [0.0]
    send = sender(settings, service, clock=lambda: now[0])
    send(phone())
    send(phone())
    send(phone())
    send(phone(camera="cam2"))
    send.flush(5)
    assert len(service.sent) == 2
    now[0] = 601.0
    send(phone())
    send.flush(5)
    assert "since the last alert: 2" in service.sent[-1]["text"]
    assert [item["status"] for item in recent_alerts(settings)].count("held") == 2


def test_choices_apply_while_detection_runs(settings: Settings) -> None:
    service = Service()
    send = sender(settings, service)
    rules = load_rules(settings)
    for change in ({"enabled": False}, {"chat_id": None}, {"event_types": []}):
        save_rules(settings, rules.model_copy(update=change))
        send(phone())
    assert service.sent == []
    save_rules(settings, rules)
    send(phone())
    send.flush(5)
    assert service.sent[0]["chat_id"] == 7


def test_network_trouble_is_retried_and_a_lasting_error_is_shown(settings, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    waits: list[float] = []
    service = Service(
        (0, None), (429, {"ok": False, "parameters": {"retry_after": 3}}), (200, {"ok": True}),
        (403, {"ok": False}),
    )
    send = sender(settings, service, waits=waits)
    send(phone())
    send(phone(camera="cam2"))
    send.flush(5)
    assert waits == [5.0, 3.0]
    failed, sent = recent_alerts(settings)
    assert sent["status"] == "sent"
    assert "Unblock it" in failed["detail"]
    # A failed alert must not silence the next one.
    send(phone(camera="cam2"))
    send.flush(5)
    assert recent_alerts(settings)[0]["status"] == "sent"
    assert TOKEN not in caplog.text
    assert TOKEN not in "".join(path.read_text("utf-8") for path in settings.output_dir.rglob("*.*"))


def test_an_alert_waiting_when_detection_stops_is_reported(settings: Settings) -> None:
    from threading import Event

    blocked = Event()
    send = AlertSender(
        settings, client=Service((0, None)).client(), wait=lambda _: blocked.wait(5)
    )
    send(phone())
    send(phone(camera="cam2"))
    send.flush(0.3)
    blocked.set()
    details = [item["detail"] for item in recent_alerts(settings)]
    assert details.count("Detection stopped before it was sent.") == 2


def test_detection_survives_a_broken_alert_folder(settings: Settings, monkeypatch) -> None:
    def broken(_):
        raise OSError("disk")

    monkeypatch.setattr(alerts, "load_rules", broken)
    sender(settings, Service())(phone())


@pytest.mark.parametrize("language", ["en", "ar"])
def test_messages_are_careful_and_complete(language) -> None:
    alert = Alert(
        EventType.POSSIBLE_MISSING_PPE, "cam1", "Line 1", datetime.now(UTC), zone_id="press",
        missing_items=("helmet",),
    )
    text = format_alert(alert, language)
    assert "Line 1" in text and "press" in text
    assert ("Check it before you act" if language == "en" else "تحقق منه") in text
    assert set(alerts.TITLES[language]) == set(EventType)


def test_chats_are_found_and_a_bad_token_is_explained() -> None:
    service = Service((200, {"ok": True, "result": [
        {"message": {"chat": {"id": 5, "first_name": "Sara"}, "text": "hi"}},
        {"my_chat_member": {"chat": {"id": -9, "title": "Safety team"}}}, {"poll": {}},
    ]}), (401, {"ok": False}))
    assert service.client().chats() == {5: "Sara", -9: "Safety team"}
    with pytest.raises(AlertError, match="rejected the bot token") as error:
        service.client().bot_name()
    assert TOKEN not in str(error.value)


@pytest.fixture
def page(tmp_path: Path, database_url: str, repository, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield lambda: AppTest.from_file(str(PAGE), default_timeout=60).run()
    get_settings.cache_clear()


def test_page_explains_setup_then_connects_and_disconnects(page, monkeypatch) -> None:
    assert [role for role in Role if has_permission(role, Permission.ALERTS_MANAGE)] == [Role.ADMIN]
    app = page()
    assert not app.exception
    assert "LUMEN_TELEGRAM_BOT_TOKEN=your-token" in app.code[0].value

    monkeypatch.setenv("LUMEN_TELEGRAM_BOT_TOKEN", TOKEN)
    get_settings.cache_clear()
    sent: list[int] = []
    monkeypatch.setattr(Telegram, "bot_name", lambda self: "lumen_bot")
    monkeypatch.setattr(Telegram, "chats", lambda self: {5: "Sara"})
    monkeypatch.setattr(Telegram, "send", lambda self, chat, text: sent.append(chat))
    app = page()
    app.button(key="alerts_find").click().run()
    app.button(key="alerts_connect").click().run()
    assert not app.exception
    rules = load_rules(get_settings())
    assert (rules.enabled, rules.chat_id, sent) == (True, 5, [5])

    app.toggle(key="alerts_enabled").set_value(False)
    app.button(key="alerts_save").click().run()
    assert not load_rules(get_settings()).enabled
    app.button(key="alerts_disconnect").click().run()
    assert not app.exception
    assert load_rules(get_settings()).chat_id is None


def test_a_failed_test_message_does_not_connect(page, monkeypatch) -> None:
    def refuse(self, chat, text):
        raise AlertError("The bot may not write to this chat.")

    monkeypatch.setenv("LUMEN_TELEGRAM_BOT_TOKEN", TOKEN)
    get_settings.cache_clear()
    monkeypatch.setattr(Telegram, "bot_name", lambda self: "lumen_bot")
    monkeypatch.setattr(Telegram, "chats", lambda self: {5: "Sara"})
    monkeypatch.setattr(Telegram, "send", refuse)
    app = page()
    app.button(key="alerts_find").click().run()
    app.button(key="alerts_connect").click().run()
    assert "may not write" in app.error[0].value
    assert not load_rules(get_settings()).enabled


def test_uploaded_videos_alert_with_their_name_and_video_time(
    settings, repository, tmp_path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from lumen.config import load_config
    from lumen.dashboard import upload_runner
    from lumen.events import EventKey, OpenedEvent

    service = Service()
    monkeypatch.setattr(upload_runner, "get_settings", lambda: settings)
    monkeypatch.setattr(alerts, "telegram", lambda _: service.client())
    senders: list[AlertSender] = []

    class Recorded(AlertSender):
        def __init__(self, *args, **values) -> None:
            super().__init__(*args, **values)
            senders.append(self)

    monkeypatch.setattr(upload_runner, "AlertSender", Recorded)

    def run(**kwargs):
        if kwargs["on_event_opened"] is None:
            return SimpleNamespace()
        # Ten minutes of video pass in an instant, so only video time can release a repeat.
        for index, second in enumerate((65.0, 90.0, 700.0)):
            kwargs["on_event_opened"](OpenedEvent(
                event_id=f"evt-{index}", key=EventKey(rule_id="possible_phone_use", track_id=index),
                event_type=EventType.POSSIBLE_PHONE_USE, start_video_time_s=second,
            ))
        return SimpleNamespace()

    monkeypatch.setattr(upload_runner, "run_ingestion", run)
    stored = tmp_path / "20261223T190000Z_0123456789abcdef_line_1.mp4"
    loaded = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
    values = {"video_path": stored, "loaded_config": loaded, "repository": repository}
    for _ in range(2):
        upload_runner.execute_uploaded_run(**values)
        senders[-1]._thread.join(timeout=10)
        assert not senders[-1]._thread.is_alive()
    texts = [item["text"] for item in service.sent]
    assert len(texts) == 4  # The second run starts fresh.
    assert "Video: line_1.mp4\nTime in the video: 1:05" in texts[0]
    assert "11:40" in texts[1] and "since the last alert: 1" in texts[1]

    upload_runner.execute_uploaded_run(**values, use_fake_backend=True)
    assert len(service.sent) == 4
