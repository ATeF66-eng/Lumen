"""Pluggable notification backends and phone-style preview builder for Demo Mode (D3)."""

from __future__ import annotations

import html
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO

from lumen.config import get_settings
from lumen.demo.templates import LanguageCode, RenderedAlertMessage
from lumen.schemas import LumenModel, utcnow

logger = logging.getLogger(__name__)

DEFAULT_NOTIFICATION_FEED_PATH = Path("outputs/demo_seed/notifications_feed.jsonl")

TelegramTransport = Callable[[str, dict[str, Any]], tuple[int, str]]


class DeliveryResult(LumenModel):
    """Outcome emitted by one notification backend send attempt."""

    backend: str
    status: Literal["sent", "skipped", "error"]
    detail: str
    dispatched_at: datetime
    event_id: str
    language: LanguageCode
    simulated: bool = True


class NotificationFeedRecord(LumenModel):
    """Append-only record written by :class:`FileFeedNotificationBackend`."""

    dispatched_at: datetime
    backend: str
    event_id: str
    camera_id: str
    area: str
    severity: str
    language: LanguageCode
    title: str
    body: str
    disclaimer: str
    timestamp_label: str
    rtl: bool
    simulated: bool = True


class NotificationBackend(Protocol):
    """Interface for dispatching candidate alert messages without tight coupling."""

    @property
    def name(self) -> str: ...

    @property
    def enabled(self) -> bool: ...

    def send(
        self,
        message: RenderedAlertMessage,
        *,
        simulated: bool = True,
    ) -> DeliveryResult: ...


class ConsoleNotificationBackend:
    """Write formatted candidate notifications to a text stream and structured logger."""

    def __init__(self, *, enabled: bool = True, stream: TextIO | None = None) -> None:
        self._enabled = bool(enabled)
        self._stream = stream

    @property
    def name(self) -> str:
        return "console"

    @property
    def enabled(self) -> bool:
        return self._enabled

    def send(
        self,
        message: RenderedAlertMessage,
        *,
        simulated: bool = True,
    ) -> DeliveryResult:
        now = utcnow()
        if not self._enabled:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail="Console backend disabled.",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        if get_settings().is_public_demo:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail="Console dispatch is disabled in the public demonstration.",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        prefix = "[SIMULATED / DEMO REPLAY] " if simulated else ""
        line = (
            f"{prefix}[{message.severity.upper()}] {message.title} | "
            f"{message.body} ({message.disclaimer}) [{message.timestamp_label}]"
        )
        if self._stream is not None:
            self._stream.write(line + "\n")
            self._stream.flush()
        logger.info(
            "demo notification console preview",
            extra={
                "context": {
                    "event_id": message.event_id,
                    "severity": message.severity,
                    "language": message.language,
                    "simulated": simulated,
                }
            },
        )
        return DeliveryResult(
            backend=self.name,
            status="sent",
            detail=line,
            dispatched_at=now,
            event_id=message.event_id,
            language=message.language,
            simulated=simulated,
        )


class FileFeedNotificationBackend:
    """Append candidate notification records to a local JSONL file read by the dashboard."""

    def __init__(
        self,
        feed_path: Path = DEFAULT_NOTIFICATION_FEED_PATH,
        *,
        enabled: bool = True,
    ) -> None:
        self.feed_path = Path(feed_path)
        self._enabled = bool(enabled)

    @property
    def name(self) -> str:
        return "file_feed"

    @property
    def enabled(self) -> bool:
        return self._enabled

    def send(
        self,
        message: RenderedAlertMessage,
        *,
        simulated: bool = True,
    ) -> DeliveryResult:
        now = utcnow()
        if not self._enabled:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail="File feed backend disabled.",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        if get_settings().is_public_demo:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail="File feed writes are disabled in the public demonstration.",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        record = NotificationFeedRecord(
            dispatched_at=now,
            backend=self.name,
            event_id=message.event_id,
            camera_id=message.camera_id,
            area=message.area,
            severity=message.severity,
            language=message.language,
            title=message.title,
            body=message.body,
            disclaimer=message.disclaimer,
            timestamp_label=message.timestamp_label,
            rtl=message.rtl,
            simulated=simulated,
        )
        self.feed_path.parent.mkdir(parents=True, exist_ok=True)
        with self.feed_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(record.model_dump_json() + "\n")
        return DeliveryResult(
            backend=self.name,
            status="sent",
            detail=f"Appended to {self.feed_path.name}",
            dispatched_at=now,
            event_id=message.event_id,
            language=message.language,
            simulated=simulated,
        )


def _default_telegram_transport(url: str, payload: dict[str, Any]) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")


class TelegramNotificationBackend:
    """Optional Telegram Bot API adapter — strictly OFF by default unless opted in."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        bot_token: str | None = None,
        chat_id: str | None = None,
        transport: TelegramTransport | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._bot_token = (
            bot_token if bot_token is not None else os.getenv("LUMEN_TELEGRAM_BOT_TOKEN")
        )
        self._chat_id = (
            chat_id if chat_id is not None else os.getenv("LUMEN_TELEGRAM_CHAT_ID")
        )
        self._transport = transport or _default_telegram_transport

    @property
    def name(self) -> str:
        return "telegram"

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def configured(self) -> bool:
        """Return true only when both Telegram bot token and chat id are non-empty."""
        return bool(self._bot_token and self._bot_token.strip()) and bool(
            self._chat_id and self._chat_id.strip()
        )

    def send(
        self,
        message: RenderedAlertMessage,
        *,
        simulated: bool = True,
    ) -> DeliveryResult:
        now = utcnow()
        if not self._enabled:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail="Telegram backend is OFF by default.",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        settings = get_settings()
        if not settings.external_transfer_allowed:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail=(
                    "Network dispatch is disabled in the public demonstration."
                    if settings.is_public_demo else "Network dispatch is disabled pending owner approval."
                ),
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        if not self.configured:
            return DeliveryResult(
                backend=self.name,
                status="skipped",
                detail=(
                    "Set LUMEN_TELEGRAM_BOT_TOKEN and LUMEN_TELEGRAM_CHAT_ID "
                    "to enable Telegram dispatch."
                ),
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )

        assert self._bot_token is not None and self._chat_id is not None
        banner = "[SIMULATED / DEMO REPLAY]\n" if simulated else ""
        text = (
            f"{banner}[{message.severity.upper()}] {message.title}\n"
            f"{message.body}\n"
            f"{message.disclaimer}\n"
            f"Time: {message.timestamp_label}"
        )
        url = f"https://api.telegram.org/bot{self._bot_token.strip()}/sendMessage"
        try:
            code, resp_text = self._transport(
                url,
                {
                    "chat_id": self._chat_id.strip(),
                    "text": text,
                    "disable_web_page_preview": True,
                },
            )
        except Exception as exc:
            return DeliveryResult(
                backend=self.name,
                status="error",
                detail=f"Telegram send failed: {exc}",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        if 200 <= code < 300:
            return DeliveryResult(
                backend=self.name,
                status="sent",
                detail=f"Telegram API responded {code}",
                dispatched_at=now,
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )
        return DeliveryResult(
            backend=self.name,
            status="error",
            detail=f"Telegram API error ({code}): {resp_text[:120]}",
            dispatched_at=now,
            event_id=message.event_id,
            language=message.language,
            simulated=simulated,
        )


class NotificationDispatcher:
    """Fan out a rendered candidate alert across configured notification backends."""

    def __init__(self, backends: Sequence[NotificationBackend]) -> None:
        self._backends = tuple(backends)

    def dispatch(
        self,
        message: RenderedAlertMessage,
        *,
        simulated: bool = True,
    ) -> list[DeliveryResult]:
        """Deliver ``message`` across every backend, recording sent/skipped/error states."""
        if get_settings().is_public_demo:
            now = utcnow()
            return [
                DeliveryResult(
                    backend=getattr(backend, "name", "unknown"),
                    status="skipped",
                    detail="Notification dispatch is disabled in the public demonstration.",
                    dispatched_at=now,
                    event_id=message.event_id,
                    language=message.language,
                    simulated=simulated,
                )
                for backend in self._backends
            ]
        return [backend.send(message, simulated=simulated) for backend in self._backends]


def read_notification_feed(
    feed_path: Path = DEFAULT_NOTIFICATION_FEED_PATH,
    *,
    limit: int = 20,
) -> list[NotificationFeedRecord]:
    """Read recent persisted notifications newest-first, ignoring corrupt lines."""
    path = Path(feed_path)
    if not path.is_file():
        return []
    records: list[NotificationFeedRecord] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for raw in lines:
        if not raw.strip():
            continue
        try:
            records.append(NotificationFeedRecord.model_validate_json(raw))
        except ValueError:
            continue
    records.reverse()
    return records[:limit]


def _severity_pill_style(severity: str) -> tuple[str, str]:
    if severity == "high":
        return "#FCECE9", "#A63A26"
    if severity == "medium":
        return "#FFF6E5", "#8A5A00"
    return "#EAF2FF", "#3F7FE6"


def build_phone_preview_html(
    message: RenderedAlertMessage,
    *,
    simulated: bool = True,
    feed_entries: Sequence[NotificationFeedRecord] = (),
) -> str:
    """Render a Brand-Kit mobile messenger mockup previewing EN/AR candidate notifications."""
    bg_pill, fg_pill = _severity_pill_style(message.severity)
    direction = "rtl" if message.rtl else "ltr"
    align = "right" if message.rtl else "left"
    sim_pill = (
        '<span style="font-size:10px;font-weight:800;padding:2px 7px;border-radius:999px;'
        'background:#FFF6E5;color:#8A5A00;border:1px solid #F2D399;">DEMO REPLAY</span>'
        if simulated
        else ""
    )
    history_html = ""
    for item in list(feed_entries)[:3]:
        h_bg, h_fg = _severity_pill_style(item.severity)
        h_dir = "rtl" if item.rtl else "ltr"
        h_align = "right" if item.rtl else "left"
        history_html += (
            f'<div dir="{h_dir}" style="background:#FFFFFF;border:1px solid #E8EFFA;'
            f'border-radius:12px;padding:8px 10px;margin-top:6px;text-align:{h_align};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">'
            f'<span style="font-size:10px;font-weight:800;padding:1px 6px;border-radius:999px;'
            f'background:{h_bg};color:{h_fg};">{html.escape(item.severity.upper())}</span>'
            f'<span style="font-size:10px;color:#66728F;">{html.escape(item.timestamp_label)}</span>'
            f"</div>"
            f'<div style="font-size:12px;font-weight:700;color:#33415F;margin-top:4px;">'
            f"{html.escape(item.title)}</div>"
            f'<div style="font-size:11px;color:#66728F;margin-top:2px;">'
            f"{html.escape(item.disclaimer)}</div>"
            f"</div>"
        )

    return f"""
    <div style="max-width:340px;margin:0 auto;background:#1F2B43;border-radius:28px;padding:12px;box-shadow:0 12px 28px rgba(31,43,67,0.18);">
      <div style="background:#FAFCFF;border-radius:20px;overflow:hidden;border:1px solid #E8EFFA;">
        <div style="background:#33415F;color:#FFFFFF;padding:10px 14px;display:flex;align-items:center;justify-content:space-between;">
          <div>
            <div style="font-size:13px;font-weight:800;">Lumen Alert Preview</div>
            <div style="font-size:10.5px;color:#D6E2FA;">Operator Mobile Channel</div>
          </div>
          {sim_pill}
        </div>
        <div style="padding:12px;background:#F2F7FF;">
          <div dir="{direction}" style="background:#FFFFFF;border:1px solid #D6E2FA;border-radius:14px;padding:11px 12px;text-align:{align};box-shadow:0 2px 6px rgba(51,65,95,0.06);">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
              <span style="font-size:10.5px;font-weight:800;padding:2px 8px;border-radius:999px;background:{bg_pill};color:{fg_pill};">{html.escape(message.severity.upper())}</span>
              <span style="font-size:10.5px;color:#66728F;">{html.escape(message.timestamp_label)}</span>
            </div>
            <div style="font-size:13.5px;font-weight:800;color:#33415F;">{html.escape(message.title)}</div>
            <div style="font-size:12.5px;color:#33415F;margin-top:4px;line-height:1.45;">{html.escape(message.body)}</div>
            <div style="margin-top:8px;padding-top:6px;border-top:1px dashed #E8EFFA;font-size:11px;font-weight:700;color:#8A5A00;">{html.escape(message.disclaimer)}</div>
          </div>
          {f'<div style="margin-top:10px;font-size:10.5px;font-weight:800;color:#66728F;text-transform:uppercase;letter-spacing:0.04em;">Recent file feed</div>{history_html}' if history_html else ''}
        </div>
      </div>
    </div>
    """
