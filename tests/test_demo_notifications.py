"""Tests for D3 NotificationDispatcher, backends, phone-style preview, and Alert Center UI."""

from __future__ import annotations

import io
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.demo import (
    DEMO_START_TIME,
    ConsoleNotificationBackend,
    FileFeedNotificationBackend,
    NotificationDispatcher,
    TelegramNotificationBackend,
    build_phone_preview_html,
    format_alert_message,
    read_notification_feed,
    seed_demo_manifest,
)
from lumen.schemas import EventType
from lumen.storage import Repository
from tests.helpers import make_event

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


def _sample_message(language: str = "en"):
    event = make_event(
        event_id="ev-notify-1",
        event_type=EventType.POSSIBLE_PHONE_USE,
        start_timestamp=DEMO_START_TIME + timedelta(seconds=5),
        duration_s=3.0,
    )
    return format_alert_message(
        event,
        display_name="Assembly Bench 01",
        area="Assembly Hall A",
        language="ar" if language == "ar" else "en",
    )


def test_console_and_file_feed_backends_dispatch_and_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        stream = io.StringIO()
        feed_path = tmp_path / "notifications_feed.jsonl"
        msg_en = _sample_message("en")

        dispatcher = NotificationDispatcher(
            [
                ConsoleNotificationBackend(enabled=True, stream=stream),
                FileFeedNotificationBackend(feed_path, enabled=True),
                TelegramNotificationBackend(),  # OFF by default
            ]
        )
        results = dispatcher.dispatch(msg_en, simulated=True)
        assert [res.backend for res in results] == ["console", "file_feed", "telegram"]
        assert [res.status for res in results] == ["sent", "sent", "skipped"]
        assert "OFF by default" in results[2].detail

        console_out = stream.getvalue()
        assert "SIMULATED / DEMO REPLAY" in console_out
        assert "Candidate for review" in console_out

        feed_records = read_notification_feed(feed_path)
        assert len(feed_records) == 1
        assert feed_records[0].event_id == "ev-notify-1"
        assert feed_records[0].simulated is True
    finally:
        get_settings.cache_clear()


def test_telegram_backend_stays_off_by_default_and_uses_env_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msg = _sample_message("en")
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.delenv("LUMEN_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("LUMEN_TELEGRAM_CHAT_ID", raising=False)
    get_settings.cache_clear()
    try:
        called: list[tuple[str, dict[str, Any]]] = []

        def fake_transport(url: str, payload: dict[str, Any]) -> tuple[int, str]:
            called.append((url, payload))
            return 200, '{"ok":true}'

        default_tg = TelegramNotificationBackend(transport=fake_transport)
        assert default_tg.enabled is False
        assert default_tg.send(msg).status == "skipped"
        assert called == []

        enabled_no_creds = TelegramNotificationBackend(enabled=True, transport=fake_transport)
        assert enabled_no_creds.configured is False
        assert enabled_no_creds.send(msg).status == "skipped"
        assert called == []

        monkeypatch.setenv("LUMEN_TELEGRAM_BOT_TOKEN", "12345:secret-token")
        monkeypatch.setenv("LUMEN_TELEGRAM_CHAT_ID", "-100999")
        monkeypatch.setenv("LUMEN_DEVELOPMENT_EXTERNAL_TRANSFER", "1")
        get_settings.cache_clear()
        enabled_with_creds = TelegramNotificationBackend(enabled=True, transport=fake_transport)
        assert enabled_with_creds.configured is True
        res = enabled_with_creds.send(msg, simulated=True)
        assert res.status == "sent"
        assert len(called) == 1
        assert called[0][0].startswith("https://api.telegram.org/bot12345:secret-token/sendMessage")
        assert "[SIMULATED / DEMO REPLAY]" in called[0][1]["text"]
        assert "Candidate for review" in called[0][1]["text"]
    finally:
        get_settings.cache_clear()


def test_phone_preview_html_renders_en_and_ar_rtl() -> None:
    html_en = build_phone_preview_html(_sample_message("en"), simulated=True)
    assert "DEMO REPLAY" in html_en
    assert 'dir="ltr"' in html_en
    assert "Candidate for review" in html_en

    html_ar = build_phone_preview_html(_sample_message("ar"), simulated=True)
    assert 'dir="rtl"' in html_ar
    assert "مرشح للمراجعة البشرية" in html_ar


def test_alert_center_dispatches_to_file_feed_in_apptest(
    tmp_path: Path, repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "demo.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "demo_id": "notify-ui",
                "timeline_start": "2026-12-05T08:00:00Z",
                "loop_duration_s": 24.0,
                "cameras": [
                    {
                        "id": "cam_1",
                        "display_name": "Bay 1",
                        "area": "North Hall",
                        "video_path": "missing_1.mp4",
                        "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                        "loop_length_s": 24.0,
                        "offset_s": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    seed_dir = tmp_path / "seed_notify"
    seed_demo_manifest(
        manifest_path=manifest_path,
        output_dir=seed_dir,
        fallback_synthetic=True,
        repository=repository,
    )
    feed_file = tmp_path / "notifications_feed.jsonl"
    monkeypatch.setattr(
        "lumen.dashboard.demo_data.DEFAULT_DEMO_SESSION_PATH",
        seed_dir / "demo_session.json",
    )
    monkeypatch.setattr(
        "lumen.demo.notifications.DEFAULT_NOTIFICATION_FEED_PATH",
        feed_file,
    )
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/demo_alert_center.py").run(timeout=60)
        assert not at.exception
        end_btn = next(b for b in at.button if b.key == "demo_alert_end_btn")
        at = end_btn.click().run(timeout=60)
        assert not at.exception
        assert "Lumen Alert Preview" in " ".join(el.value for el in at.html)

        btn = next(b for b in at.button if b.key == "demo_notify_dispatch_btn")
        at = btn.click().run(timeout=60)
        assert not at.exception
        records = read_notification_feed(feed_file)
        assert len(records) == 1
        assert "DEMO REPLAY" in " ".join(el.value for el in at.html)
    finally:
        get_settings.cache_clear()


def test_public_mode_skips_console_file_feed_and_telegram_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    msg = _sample_message("en")
    stream = io.StringIO()
    feed_path = tmp_path / "public_feed.jsonl"
    telegram_calls: list[tuple[str, dict[str, Any]]] = []

    def fake_transport(url: str, payload: dict[str, Any]) -> tuple[int, str]:
        telegram_calls.append((url, payload))
        return 200, '{"ok":true}'

    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    get_settings.cache_clear()
    try:
        console = ConsoleNotificationBackend(enabled=True, stream=stream)
        file_feed = FileFeedNotificationBackend(feed_path, enabled=True)
        telegram = TelegramNotificationBackend(
            enabled=True,
            bot_token="12345:test-token",
            chat_id="-100999",
            transport=fake_transport,
        )

        console_res = console.send(msg, simulated=True)
        file_res = file_feed.send(msg, simulated=True)
        tg_res = telegram.send(msg, simulated=True)

        assert console_res.status == "skipped"
        assert "public demonstration" in console_res.detail.lower()
        assert file_res.status == "skipped"
        assert "public demonstration" in file_res.detail.lower()
        assert tg_res.status == "skipped"
        assert "public demonstration" in tg_res.detail.lower()

        dispatcher = NotificationDispatcher([console, file_feed, telegram])
        batch = dispatcher.dispatch(msg, simulated=True)
        assert [res.status for res in batch] == ["skipped", "skipped", "skipped"]
        assert stream.getvalue() == ""
        assert not feed_path.exists()
        assert telegram_calls == []
    finally:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
        get_settings.cache_clear()

    # Missing LUMEN_DEMO_MODE also defaults safely to public mode and skips dispatch.
    missing_stream = io.StringIO()
    missing_console = ConsoleNotificationBackend(enabled=True, stream=missing_stream)
    try:
        missing_res = missing_console.send(msg, simulated=True)
        assert missing_res.status == "skipped"
        assert "public demonstration" in missing_res.detail.lower()
        assert missing_stream.getvalue() == ""
    finally:
        get_settings.cache_clear()

    # Explicit normal mode preserves console dispatch behavior.
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        normal_stream = io.StringIO()
        normal_console = ConsoleNotificationBackend(enabled=True, stream=normal_stream)
        normal_res = normal_console.send(msg, simulated=True)
        assert normal_res.status == "sent"
        assert "SIMULATED / DEMO REPLAY" in normal_stream.getvalue()
    finally:
        get_settings.cache_clear()
