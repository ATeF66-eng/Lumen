"""Find pages, cameras, recordings, and observations that one account may open.

Everything goes through the account's own page list and its scoped repository, so what somebody may not see is neither found
nor counted. Names of workers, notes, and file paths are never searched. No search is stored outside the browser session.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.dashboard.data import REVIEW_STATUS_LABELS, event_display_title
from lumen.dashboard.registry import PageDefinition
from lumen.reporting.period import daily
from lumen.reporting.words import WORDS
from lumen.schemas import Event, EventType, ReviewStatus
from lumen.storage import EventFilter, Repository, StoredRun
from lumen.storage.repository import SearchWord

MOST_WORDS = 6
LONGEST = 80
#: What people may type for a page besides its English title. Only pages of the own menu are looked at.
_PAGE_WORDS = {
    "overview": "نظرة عامة الرئيسية home", "live-monitoring": "المراقبة المباشرة كاميرا مباشر live camera",
    "detection-tracking": "الكشف والتتبع فيديو video", "events-review": "الأحداث والمراجعة ملاحظات observations",
    "zones-workstations": "المناطق ومحطات العمل", "analytics-reports": "التحليلات والتقارير تقرير report",
    "system-health": "حالة النظام صحة الكاميرات", "settings-access": "الإعدادات والصلاحيات حسابات accounts",
    "upload-run": "رفع وتشغيل تحليل فيديو video", "draw-zones": "رسم المناطق", "rule-builder": "القواعد إعداد rules",
    "scheduled-reports": "التقارير المجدولة تقرير inbox", "assistant": "المساعد شات chat",
    "train-models": "تدريب النماذج model", "alerts": "التنبيهات تليجرام telegram", "workers": "العمال عامل بطاقات tags",
    "try-lumen": "جرب كاميرتك تجربة camera", "demo-camera-wall": "عرض الكاميرات تجريبي", "demo-alert-center": "مركز التنبيهات تجريبي",
    "demo-feature-map": "خريطة المزايا", "demo-scenarios": "سيناريوهات تجريبية محاكاة simulation",
}


def fold(text: str) -> str:
    """Make spellings equal that people mix: capitals, Arabic vowel signs, and the forms of Alef, Yeh, and Teh Marbuta."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char) and char != "\u0640")
    return plain.casefold().translate(str.maketrans("ٱىةؤئ", "ايهوي"))


def words_of(query: str) -> tuple[str, ...]:
    """Split what somebody typed. Very long texts are cut, so a search stays small."""
    return tuple(query[:LONGEST].split()[:MOST_WORDS])


def _has(text: str, word: str) -> bool:
    folded, wanted = fold(text), fold(word)
    # "الهاتف" also finds "هاتف".
    return wanted in folded or (len(wanted) > 4 and wanted.startswith("ال") and wanted[2:] in folded)


_TYPE_TEXTS = {kind: f"{event_display_title(kind)} {' '.join(WORDS[kind.value])}" for kind in EventType}
_STATUS_TEXTS = {status: f"{REVIEW_STATUS_LABELS[status]} {' '.join(WORDS[status.value])}" for status in ReviewStatus}


def search_word(word: str, timezone: str) -> SearchWord:
    """Say what one word can mean for an observation: a kind, a review status, a day, or a part of a name or number."""
    day = None
    with suppress(ValueError, OverflowError):
        day = daily(date.fromisoformat(word), timezone)
    long_enough = len(fold(word)) >= 3
    return SearchWord(
        text=word, event_types=tuple(kind for kind, text in _TYPE_TEXTS.items() if long_enough and _has(text, word)),
        statuses=tuple(status for status, text in _STATUS_TEXTS.items() if long_enough and _has(text, word)),
        start=day.start if day else None, before=day.end if day else None)


@dataclass(frozen=True)
class Found:
    """What fits a search. Totals count only what the account may see."""

    pages: tuple[PageDefinition, ...] = ()
    cameras: tuple[str, ...] = ()
    runs: tuple[StoredRun, ...] = ()
    runs_total: int = 0
    events: tuple[Event, ...] = ()
    events_total: int = 0

    @property
    def nothing(self) -> bool:
        return not (self.pages or self.cameras or self.runs or self.events)


def find(
    context: AuthContext, repository: Repository, pages: Sequence[PageDefinition], query: str, *, timezone: str = "UTC",
    most_runs: int = 5, most_events: int = 8,
) -> Found:
    """Search for one account. ``pages`` are the ones its menu has. Without a query only pages are offered."""
    words = words_of(query)
    if not words:
        return Found(pages=tuple(pages))
    hits = tuple(page for page in pages if all(
        _has(f"{page.title} {_PAGE_WORDS.get(page.slug, '')}", word) for word in words))
    cameras: tuple[str, ...] = ()
    runs: tuple[list[StoredRun], int] = ([], 0)
    events: list[Event] = []
    total = 0
    scoped = repository.scoped_to(context.camera_scope)
    looked = tuple(search_word(word, timezone) for word in words)
    if context.can(Permission.RUNS_READ):
        cameras = tuple(camera for camera in scoped.camera_ids() if all(_has(camera, word) for word in words))[:5]
        runs = scoped.search_runs(looked, limit=min(most_runs, 50))
    if context.can(Permission.EVENTS_READ):
        page = scoped.event_page(EventFilter(words=looked, limit=min(most_events, 50)))
        events, total = page.events, page.total
    return Found(hits, cameras, tuple(runs[0]), runs[1], tuple(events), total)


# ---------- Filters ----------


@dataclass(frozen=True)
class Choice:
    """The filters somebody set for observations. They live in the browser session and never in an address."""

    text: str = ""
    first: date | None = None
    last: date | None = None
    camera: str | None = None
    run: str | None = None
    zone: str | None = None
    kind: EventType | None = None
    status: ReviewStatus | None = None

    def filters(self, timezone: str, limit: int) -> EventFilter:
        """Turn the choice into a query. Days are days on the clock of the site, and the last one counts whole."""
        def start(day: date) -> datetime:
            return daily(day, timezone).start

        return EventFilter(
            camera_id=self.camera, run_id=self.run, zone_id=self.zone, event_type=self.kind, review_status=self.status,
            start_from=start(self.first) if self.first else None,
            start_before=start(self.last + timedelta(days=1)) if self.last else None,
            words=tuple(search_word(word, timezone) for word in words_of(self.text)), limit=limit)

    def active(self, run_name: Callable[[str], str], zone_name: Callable[[str], str] = str) -> dict[str, str]:
        """Return a label for every filter that is set, by the name of its field."""
        found = {
            "text": f"Words: {self.text}" if self.text.strip() else "",
            "first": f"From {self.first:%Y-%m-%d}" if self.first else "", "last": f"Until {self.last:%Y-%m-%d}" if self.last else "",
            "camera": f"Camera: {self.camera}" if self.camera else "", "run": f"Recording: {run_name(self.run)}" if self.run else "",
            "zone": f"Zone: {zone_name(self.zone)}" if self.zone else "",
            "kind": event_display_title(self.kind) if self.kind else "",
            "status": REVIEW_STATUS_LABELS[self.status] if self.status else ""}
        return {name: text for name, text in found.items() if text}


def local_time(moment: datetime, timezone: str) -> str:
    return f"{moment.astimezone(ZoneInfo(timezone)):%Y-%m-%d %H:%M}"


__all__ = ["Choice", "Found", "find", "fold", "local_time", "search_word", "words_of"]
