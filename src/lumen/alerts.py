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
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lumen.config import Settings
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
#: A summary that was given up this often waits for the next alert of its group, whatever else works meanwhile.
_MOST_ROUNDS = 5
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
        "summary": "Summary: {title}", "count": "More events, held back", "between": "Between",
        "why": "Repeats within {minutes} minutes are sent as one summary.",
        "test": "Test from Lumen. Alerts will arrive in this chat.",
    },
    "ar": {
        "camera": "الكاميرا", "video": "الفيديو", "position": "الوقت في الفيديو",
        "time": "الوقت", "zone": "المنطقة", "missing": "الناقص",
        "helmet": "الخوذة", "vest": "السترة",
        "check": "قد يكون التنبيه خاطئًا. تحقق منه قبل اتخاذ أي إجراء.",
        "more": "أحداث مشابهة منذ آخر تنبيه: {count}",
        "summary": "ملخص: {title}", "count": "أحداث أخرى لم تُرسل وحدها", "between": "بين",
        "why": "التكرار خلال {minutes} دقيقة يُرسل في ملخص واحد.",
        "test": "رسالة تجريبية من Lumen. ستصل التنبيهات إلى هذه المحادثة.",
    },
}


class AlertError(RuntimeError):
    """A delivery problem in words an administrator can act on.

    With ``retry_after`` it can pass by itself. ``uncertain`` means that Telegram may have taken the message all the same.
    """

    def __init__(self, message: str, *, retry_after: float | None = None, uncertain: bool = False) -> None:
        super().__init__(message)
        self.retry_after, self.uncertain = retry_after, uncertain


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
    #: Off: repeats are only counted in the next alert, as always. On: they also get a summary once it is quiet, and missing
    #: helmets and missing vests are separate groups.
    summaries: bool = False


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


@dataclass(frozen=True)
class Held:
    """Repeats of one group that were not sent. ``first`` and ``last`` are the first and the newest of them."""

    count: int
    first: Alert
    last: Alert
    #: How often telling them was given up, and when it was tried first.
    rounds: int = 0
    tried_at: float | None = None
    #: The chat that did not take them. They are not offered to it again by themselves.
    stopped_by: int | None = None

    def plus(self, other: Held) -> Held:
        """Join what was held before with what was held later."""
        return replace(self, count=self.count + other.count, last=other.last)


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


def format_summary(held: Held, language: Language, minutes: int) -> str:
    """Write what was held back: how many, from when to when, and why. No pictures and no names."""
    words, alert = _WORDS[language], held.last

    def moment(item: Alert) -> str:
        if item.video_time_s is None:
            return f"{item.at.astimezone():%Y-%m-%d %H:%M:%S}"
        return "{}:{:02d}".format(*divmod(int(item.video_time_s), 60))

    lines = [f"\U0001f4cb {words['summary'].format(title=TITLES[language][alert.event_type])}",
             f"{words['camera' if alert.video_time_s is None else 'video']}: {alert.camera_name}"]
    if alert.zone_id:
        lines.append(f"{words['zone']}: {alert.zone_id}")
    if alert.missing_items:
        lines.append(f"{words['missing']}: {', '.join(words.get(item, item) for item in alert.missing_items)}")
    lines.append(f"{words['count']}: {held.count}")
    lines.append(f"{words['between']}: {moment(held.first)} \u2013 {moment(held.last)}")
    return "\n".join([*lines, words["why"].format(minutes=minutes), "", words["check"]])


class Telegram:
    """The three Telegram calls Lumen needs. Errors never contain the token."""

    def __init__(self, token: str, *, transport: httpx.BaseTransport | None = None) -> None:
        self._token = token
        self._transport = transport

    def _call(self, method: str, body: dict[str, Any]) -> Any:
        # Imported here, because the live page must also open without the HTTP client.
        import httpx2 as httpx

        try:
            with httpx.Client(timeout=15.0, transport=self._transport) as client:
                response = client.post(f"{_API}/bot{self._token}/{method}", json=body)
            data = response.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            logger.warning("Telegram request failed: %s", type(exc).__name__)
            raise AlertError(
                "Telegram could not be reached. Check the internet.", retry_after=5.0,
                # Without a connection nothing was sent. After that nobody knows.
                uncertain=isinstance(exc, httpx.TransportError) and not isinstance(
                    exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.UnsupportedProtocol)),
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
    return None if token is None or settings.is_public_demo else Telegram(token.get_secret_value())


def send_test(settings: Settings, rules: AlertRules) -> None:
    """Send a harmless message to the connected chat."""
    client = telegram(settings)
    if client is None or rules.chat_id is None:
        raise AlertError("Connect a chat first.")
    client.send(rules.chat_id, _WORDS[rules.language]["test"])


@dataclass(frozen=True)
class _Message:
    """An alert that waits to be sent, or, with ``summary``, only what was held back after one."""

    alert: Alert
    held: Held | None = None
    summary: bool = False


class AlertSender:
    """Queue alerts from detection, hold repeats, and deliver the rest.

    The first alert of a group goes out at once. A group is one camera or video, one kind, and one zone or workstation. What
    repeats within the chosen time is held and counted. It is told in the next alert of the group or, if summaries are on, in a
    summary when the time is over. Nothing is counted twice: what one message told, the next one does not.

    A summary the chat refuses, or that could not be sent for ten minutes, is not tried again and again. Its number is told with
    the next alert of the group. It gets another try before that only when the chat was changed or took something else.
    """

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
        self._queue: Queue[_Message | None] = Queue()
        # Detection adds, and the thread that sends takes away.
        self._lock = Lock()
        self._last: dict[tuple, float] = {}
        self._held: dict[tuple, Held] = {}
        self._thread: Thread | None = None
        self._sending: _Message | None = None

    def __call__(self, alert: Alert) -> None:
        """Take one alert. Never raises and never waits for the network."""
        try:
            self._accept(alert)
        except Exception:
            logger.exception("alert could not be queued")

    @staticmethod
    def _group(alert: Alert, rules: AlertRules) -> tuple:
        return (*alert.key, alert.missing_items) if rules.summaries else alert.key

    def _accept(self, alert: Alert) -> None:
        if self._client is None:
            return
        rules = load_rules(self._settings)
        if not rules.enabled or rules.chat_id is None or alert.event_type not in rules.event_types:
            return
        group = self._group(alert, rules)
        # Videos are analyzed faster or slower than they were filmed, so repeats use video time.
        now = self._clock() if alert.video_time_s is None else alert.video_time_s
        if alert.video_time_s is not None:
            self.release(video_time_s=now)
        with self._lock:
            last = self._last.get(group)
            if last is not None and now - last < rules.repeat_minutes * 60:
                one = Held(1, alert, alert)
                self._held[group] = self._held[group].plus(one) if group in self._held else one
                _record(self._settings, alert, "held", "Repeat")
                return
            if self._queue.qsize() >= _MAX_WAITING:
                _record(self._settings, alert, "failed", "Too many alerts were waiting.")
                return
            self._last[group] = now
            self._queue.put_nowait(_Message(alert, self._held.pop(group, None)))
        if self._thread is None:
            self._thread = Thread(target=self._deliver, name="lumen-alerts", daemon=True)
            self._thread.start()

    def release(self, *, video_time_s: float | None = None, everything: bool = False) -> None:
        """Queue a summary for every group whose time is over, or for all when detection ends."""
        if not self._held:
            return
        rules = load_rules(self._settings)
        if not rules.enabled or not rules.summaries or rules.chat_id is None:
            return
        with self._lock:
            for group, held in list(self._held.items()):
                filmed = held.last.video_time_s is not None
                now = video_time_s if filmed else self._clock()
                over = now is not None and now - self._last.get(group, 0.0) >= rules.repeat_minutes * 60
                if not (everything or over) or self._queue.qsize() >= _MAX_WAITING or held.stopped_by == rules.chat_id:
                    # Without room it stays held and gets its turn later. After a refusal it waits for the next alert.
                    continue
                del self._held[group]
                if held.last.event_type in rules.event_types:
                    self._queue.put_nowait(_Message(held.last, held, summary=True))

    def _give_back(self, message: _Message, chat_id: int, began: float) -> None:
        """Hold again what a message could not tell, so the next one does. It keeps its age and how often it was tried."""
        if message.held is None:
            return
        old = message.held
        held = replace(old, rounds=old.rounds + 1, tried_at=began if old.tried_at is None else old.tried_at, stopped_by=chat_id)
        with self._lock:
            group = self._group(message.alert, load_rules(self._settings))
            self._held[group] = held.plus(self._held[group]) if group in self._held else held

    def _works_again(self, chat_id: int) -> None:
        """The chat took a message. What it did not take before gets one more try, but not without end."""
        with self._lock:
            for group, held in self._held.items():
                if held.stopped_by == chat_id and held.rounds < _MOST_ROUNDS:
                    self._held[group] = replace(held, stopped_by=None)

    def _deliver(self) -> None:
        while True:
            try:
                message = self._queue.get(timeout=1.0)
            except Empty:
                try:
                    self.release()
                except Exception:
                    logger.exception("alert summaries failed")
                continue
            if message is None:
                self._queue.task_done()
                return
            self._sending = message
            try:
                self._deliver_one(message)
            except Exception:
                logger.exception("alert delivery failed")
            finally:
                self._sending = None
                self._queue.task_done()

    def _deliver_one(self, message: _Message) -> None:
        assert self._client is not None
        alert, held = message.alert, message.held
        # The age of a summary counts from its first try, also when it is tried again later.
        tried_at = held.tried_at if held is not None else None
        began = alert.created if not message.summary else monotonic() if tried_at is None else tried_at
        while True:
            # What is right now counts, not what was chosen when the alert began to wait.
            rules = load_rules(self._settings)
            problem = ("Alerts were turned off." if not rules.enabled or rules.chat_id is None
                       else "This kind of alert was turned off." if alert.event_type not in rules.event_types else "")
            if problem:
                _record(self._settings, alert, "failed", problem)
                return
            assert rules.chat_id is not None
            try:
                if message.summary and held is not None:
                    self._client.send(rules.chat_id, format_summary(held, rules.language, rules.repeat_minutes))
                else:
                    self._client.send(rules.chat_id, format_alert(alert, rules.language, held.count if held else 0))
            except AlertError as exc:
                if message.summary and held is not None and exc.uncertain:
                    # An alert may come twice rather than not at all. A summary is only a number and is never told twice.
                    _record(self._settings, alert, "failed",
                            f"Telegram gave no answer. The summary of {held.count} held back may have arrived. It is not sent again.")
                    return
                # A late alert about something long over would only mislead.
                if (
                    exc.retry_after is not None
                    and monotonic() - began + exc.retry_after < _MAX_AGE_S
                ):
                    self._wait(exc.retry_after)
                    continue
                _record(self._settings, alert, "failed", str(exc) if not message.summary or held is None else (
                    f"{exc} The {held.count} held back are told with the next alert."))
                self._give_back(message, rules.chat_id, began)
                if not message.summary:
                    # Let the next event of this kind try again at once.
                    with self._lock:
                        self._last.pop(self._group(alert, rules), None)
                return
            _record(self._settings, alert, "sent", f"Summary of {held.count} held back" if message.summary and held else "")
            self._works_again(rules.chat_id)
            return

    def finish(self) -> None:
        """Take no more alerts. Waiting ones are still delivered while the program runs."""
        if self._thread is not None:
            self.release(everything=True)
            self._queue.put(None)

    def flush(self, timeout: float) -> None:
        """Give waiting alerts a moment before the process ends, then log what was lost."""
        self.release(everything=True)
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
                lost.append(item)
            self._queue.task_done()
        for message in lost:
            _record(self._settings, message.alert, "failed", "Detection stopped before it was sent.")
