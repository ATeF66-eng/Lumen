"""Send a Telegram message the moment Lumen sees a possible event, live or in an uploaded video.

Messages hold the event type, camera or video name, zone, and time. They never hold pictures, worker names, or
worker IDs. Sending happens on its own thread, so a slow network never slows detection down.
"""

from __future__ import annotations

import json
import logging
import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lumen.config import Settings, get_settings
from lumen.schemas import EventType, utcnow

if TYPE_CHECKING:
    import httpx2 as httpx

logger = logging.getLogger(__name__)
# Telegram addresses contain the bot's secret token, and the HTTP client logs every address.
for _name in ("httpx2", "httpcore2", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_API = "https://api.telegram.org"
_MAX_AGE_S = 600.0
_LOG_LINES = 500
_MAX_WAITING = 100
_log_lock = Lock()

Language = Literal["en", "ar"]

TITLES: dict[Language, dict[EventType, str]] = {
    "en": {
        EventType.POSSIBLE_PHONE_USE: "Possible phone use",
        EventType.POSSIBLE_MISSING_PPE: "Possible missing PPE",
        EventType.RESTRICTED_ZONE_ENTRY: "Person in a restricted zone",
        EventType.UNEXPECTED_ABSENCE: "Workstation may be empty",
        EventType.ZONE_ENTRY: "Person entered a zone",
        EventType.INACTIVITY_CANDIDATE: "Possible inactivity",
    },
    "ar": {
        EventType.POSSIBLE_PHONE_USE: "احتمال استخدام هاتف",
        EventType.POSSIBLE_MISSING_PPE: "احتمال نقص معدات الوقاية",
        EventType.RESTRICTED_ZONE_ENTRY: "شخص داخل منطقة محظورة",
        EventType.UNEXPECTED_ABSENCE: "قد تكون محطة العمل خالية",
        EventType.ZONE_ENTRY: "دخول شخص إلى منطقة",
        EventType.INACTIVITY_CANDIDATE: "احتمال عدم حركة",
    },
}
_WORDS: dict[Language, dict[str, str]] = {
    "en": {
        "camera": "Camera", "video": "Video", "position": "Time in the video", "time": "Time",
        "zone": "Zone", "missing": "Missing",
        "helmet": "helmet", "vest": "vest",
        "check": "This can be wrong. Check it before you act.",
        "more": "Similar events since the last alert: {count}",
        "test": "Test from Lumen. Alerts will arrive in this chat.",
    },
    "ar": {
        "camera": "الكاميرا", "video": "الفيديو", "position": "الوقت في الفيديو",
        "time": "الوقت", "zone": "المنطقة", "missing": "الناقص",
        "helmet": "الخوذة", "vest": "السترة",
        "check": "قد يكون التنبيه خاطئًا. تحقق منه قبل اتخاذ أي إجراء.",
        "more": "أحداث مشابهة منذ آخر تنبيه: {count}",
        "test": "رسالة تجريبية من Lumen. ستصل التنبيهات إلى هذه المحادثة.",
    },
}


class AlertError(RuntimeError):
    """A delivery problem in words an administrator can act on."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class AlertRules(BaseModel):
    """What an administrator chose on the Alerts page. Holds no secret."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    chat_id: int | None = None
    chat_name: str = ""
    language: Language = "en"
    event_types: list[EventType] = Field(default_factory=lambda: [
        EventType.POSSIBLE_PHONE_USE, EventType.POSSIBLE_MISSING_PPE,
        EventType.RESTRICTED_ZONE_ENTRY, EventType.UNEXPECTED_ABSENCE,
    ])
    repeat_minutes: int = Field(default=10, ge=1, le=240)


@dataclass(frozen=True)
class Alert:
    """One event as it starts. For an uploaded video, the camera name is the video's name."""

    event_type: EventType
    camera_id: str
    camera_name: str
    at: datetime
    zone_id: str | None = None
    missing_items: tuple[str, ...] = ()
    video_time_s: float | None = None
    created: float = field(default_factory=monotonic)

    @property
    def key(self) -> tuple[str, EventType, str | None]:
        """Alerts with the same key count as repeats."""
        return self.camera_id, self.event_type, self.zone_id


def _folder(settings: Settings) -> Path:
    return settings.effective_output_dir / "alerts"


def load_rules(settings: Settings) -> AlertRules:
    """Read the saved choices. Anything unreadable keeps alerts off."""
    path = _folder(settings) / "settings.json"
    for _ in range(5):
        try:
            return AlertRules.model_validate_json(path.read_text(encoding="utf-8"))
        except PermissionError:
            # Windows refuses for a moment while the file is being replaced.
            sleep(0.02)
        except (OSError, ValidationError, UnicodeDecodeError):
            break
    return AlertRules()


def save_rules(settings: Settings, rules: AlertRules) -> None:
    """Save the choices. Live detection uses them from the next event."""
    path = _folder(settings) / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(rules.model_dump_json(indent=2) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05)


def _record(settings: Settings, alert: Alert, status: str, detail: str = "") -> None:
    path = _folder(settings) / "log.jsonl"
    line = json.dumps({
        "at": utcnow().isoformat(), "event_type": alert.event_type.value,
        "camera": alert.camera_name, "status": status, "detail": detail,
    }, ensure_ascii=False)
    with _log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        if len(lines) >= 2 * _LOG_LINES:
            path.write_text("\n".join(lines[-_LOG_LINES:]) + "\n", encoding="utf-8")
        with path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")


def recent_alerts(settings: Settings, limit: int = 20) -> list[dict[str, Any]]:
    """Return the newest delivery results first."""
    try:
        lines = (_folder(settings) / "log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    entries: deque[dict[str, Any]] = deque(maxlen=limit)
    for line in lines[-limit:]:
        try:
            entries.appendleft(json.loads(line))
        except ValueError:
            continue
    return list(entries)


def format_alert(alert: Alert, language: Language, held: int = 0) -> str:
    """Write the message. Times use the clock of this computer."""
    words = _WORDS[language]
    lines = [f"⚠️ {TITLES[language][alert.event_type]}"]
    if alert.video_time_s is None:
        lines.append(f"{words['camera']}: {alert.camera_name}")
        lines.append(f"{words['time']}: {alert.at.astimezone():%Y-%m-%d %H:%M:%S}")
    else:
        minutes, seconds = divmod(int(alert.video_time_s), 60)
        lines.append(f"{words['video']}: {alert.camera_name}")
        lines.append(f"{words['position']}: {minutes}:{seconds:02d}")
    if alert.zone_id:
        lines.append(f"{words['zone']}: {alert.zone_id}")
    if alert.missing_items:
        items = ", ".join(words.get(item, item) for item in alert.missing_items)
        lines.append(f"{words['missing']}: {items}")
    if held:
        lines.append(words["more"].format(count=held))
    return "\n".join([*lines, "", words["check"]])


class Telegram:
    """The three Telegram calls Lumen needs. Errors never contain the token."""

    def __init__(
        self, token: str, *, transport: httpx.BaseTransport | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings
        self._token = token
        self._transport = transport

    def _call(self, method: str, body: dict[str, Any]) -> Any:
        if not (self._settings or get_settings()).external_transfer_allowed:
            raise AlertError("Telegram transfers are disabled pending owner approval.")
        # Imported here, because the live page must also open without the HTTP client.
        import httpx2 as httpx

        try:
            with httpx.Client(timeout=15.0, transport=self._transport, trust_env=False) as client:
                response = client.post(f"{_API}/bot{self._token}/{method}", json=body)
            data = response.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            logger.warning("Telegram request failed: %s", type(exc).__name__)
            raise AlertError(
                "Telegram could not be reached. Check the internet.", retry_after=5.0
            ) from None
        if response.status_code == 200 and isinstance(data, dict) and data.get("ok"):
            return data.get("result")
        if response.status_code == 429:
            wait = (data.get("parameters") or {}).get("retry_after", 30)
            raise AlertError("Telegram asked Lumen to slow down.", retry_after=float(wait))
        if response.status_code >= 500:
            raise AlertError("Telegram has a problem.", retry_after=10.0)
        raise AlertError({
            400: "Telegram did not find this chat. Connect it again.",
            401: "Telegram rejected the bot token. Check LUMEN_TELEGRAM_BOT_TOKEN.",
            403: "The bot may not write to this chat. Unblock it or add it to the group again.",
            404: "Telegram rejected the bot token. Check LUMEN_TELEGRAM_BOT_TOKEN.",
            409: "Another program is using this bot. Create a separate bot for Lumen.",
        }.get(response.status_code, f"Telegram refused the message ({response.status_code})."))

    def bot_name(self) -> str:
        """Check the token and return the bot's user name."""
        return str(self._call("getMe", {})["username"])

    def chats(self) -> dict[int, str]:
        """Return chats that wrote to the bot in the last 24 hours."""
        found: dict[int, str] = {}
        for update in self._call("getUpdates", {"timeout": 0}) or []:
            message = update.get("message") or update.get("my_chat_member") or {}
            chat = message.get("chat")
            if chat:
                name = chat.get("title") or " ".join(
                    part for part in (chat.get("first_name"), chat.get("last_name")) if part
                )
                found[int(chat["id"])] = name or chat.get("username") or str(chat["id"])
        return found

    def send(self, chat_id: int, text: str) -> None:
        """Send one plain-text message."""
        self._call("sendMessage", {"chat_id": chat_id, "text": text})


def telegram(settings: Settings) -> Telegram | None:
    """Return a client when an administrator configured a bot token."""
    token = settings.telegram_bot_token
    if token is None or not settings.external_transfer_allowed:
        return None
    return Telegram(token.get_secret_value(), settings=settings)


def send_test(settings: Settings, rules: AlertRules) -> None:
    """Send a harmless message to the connected chat."""
    client = telegram(settings)
    if client is None or rules.chat_id is None:
        raise AlertError("Connect a chat first.")
    client.send(rules.chat_id, _WORDS[rules.language]["test"])


class AlertSender:
    """Queue alerts from detection, hold repeats, and deliver the rest."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Telegram | None = None,
        clock: Callable[[], float] = monotonic,
        wait: Callable[[float], None] = sleep,
    ) -> None:
        self._settings = settings
        self._client = client if client is not None else telegram(settings)
        self._clock = clock
        self._wait = wait
        self._queue: Queue[tuple[Alert, AlertRules, int] | None] = Queue()
        self._last: dict[tuple, float] = {}
        self._held: dict[tuple, int] = {}
        self._thread: Thread | None = None
        self._sending: Alert | None = None

    def __call__(self, alert: Alert) -> None:
        """Take one alert. Never raises and never waits for the network."""
        try:
            self._accept(alert)
        except Exception:
            logger.exception("alert could not be queued")

    def _accept(self, alert: Alert) -> None:
        if self._client is None:
            return
        rules = load_rules(self._settings)
        if not rules.enabled or rules.chat_id is None or alert.event_type not in rules.event_types:
            return
        # Videos are analyzed faster or slower than they were filmed, so repeats use video time.
        now = self._clock() if alert.video_time_s is None else alert.video_time_s
        last = self._last.get(alert.key)
        if last is not None and now - last < rules.repeat_minutes * 60:
            self._held[alert.key] = self._held.get(alert.key, 0) + 1
            _record(self._settings, alert, "held", "Repeat")
            return
        if self._queue.qsize() >= _MAX_WAITING:
            _record(self._settings, alert, "failed", "Too many alerts were waiting.")
            return
        self._last[alert.key] = now
        self._queue.put_nowait((alert, rules, self._held.pop(alert.key, 0)))
        if self._thread is None:
            self._thread = Thread(target=self._deliver, name="lumen-alerts", daemon=True)
            self._thread.start()

    def _deliver(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            alert, rules, held = item
            self._sending = alert
            try:
                self._deliver_one(alert, rules, held)
            except Exception:
                logger.exception("alert delivery failed")
            finally:
                self._sending = None
                self._queue.task_done()

    def _deliver_one(self, alert: Alert, rules: AlertRules, held: int) -> None:
        assert self._client is not None and rules.chat_id is not None
        while True:
            if not load_rules(self._settings).enabled:
                _record(self._settings, alert, "failed", "Alerts were turned off.")
                return
            try:
                self._client.send(rules.chat_id, format_alert(alert, rules.language, held))
            except AlertError as exc:
                # A late alert about something long over would only mislead.
                if (
                    exc.retry_after is not None
                    and monotonic() - alert.created + exc.retry_after < _MAX_AGE_S
                ):
                    self._wait(exc.retry_after)
                    continue
                _record(self._settings, alert, "failed", str(exc))
                # Let the next event of this kind try again at once.
                self._last.pop(alert.key, None)
                return
            _record(self._settings, alert, "sent")
            return

    def finish(self) -> None:
        """Take no more alerts. Waiting ones are still delivered while the program runs."""
        if self._thread is not None:
            self._queue.put(None)

    def flush(self, timeout: float) -> None:
        """Give waiting alerts a moment before the process ends, then log what was lost."""
        end = monotonic() + timeout
        while self._queue.unfinished_tasks and monotonic() < end:
            sleep(0.05)
        lost = [self._sending] if self._sending is not None else []
        while True:
            try:
                item = self._queue.get_nowait()
            except Empty:
                break
            if item is not None:
                lost.append(item[0])
            self._queue.task_done()
        for alert in lost:
            _record(self._settings, alert, "failed", "Detection stopped before it was sent.")
