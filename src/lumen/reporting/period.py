"""Periods on the clock of the site, as half-open stretches of real time.

A period begins at its first moment and ends right before the first moment of the next one, so nothing counts twice and
nothing falls between. Days with a change of the clock have 23 or 25 hours, and a report says so.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import ConfigDict, model_validator

from lumen.schemas import LumenModel

Kind = Literal["shift", "daily", "weekly", "monthly", "custom"]
WeekStart = Literal["monday", "saturday", "sunday"]
_FIRST_DAY: dict[str, int] = {"monday": 0, "saturday": 5, "sunday": 6}


class Period(LumenModel):
    """One stretch of time, with the clock it was chosen on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Kind
    timezone: str
    #: What the clock at the site shows. Without an offset, because people say it like that.
    start_local: datetime
    end_local: datetime
    start: datetime
    end: datetime
    name: str = ""

    @model_validator(mode="after")
    def _forward(self) -> Period:
        if self.start >= self.end:
            raise ValueError("a period must end after it starts")
        return self

    @property
    def hours(self) -> float:
        """Real hours that pass, also when the clock changes."""
        return (self.end - self.start).total_seconds() / 3600

    @property
    def clock_changes(self) -> bool:
        """Whether the clock is set forward or back inside the period."""
        shown = (self.end_local - self.start_local).total_seconds() / 3600
        return abs(shown - self.hours) > 1e-9


def to_utc(local: datetime, zone: ZoneInfo) -> datetime:
    """Return the moment at which a clock on the wall first shows a time.

    A time that is skipped when the clock goes forward means the moment of the change. A time that comes twice when it goes
    back means the first one. So the end of a period is always the start of the next.
    """
    aware = local.replace(tzinfo=zone, fold=0)
    moment = aware.astimezone(UTC)
    back = moment.astimezone(zone).replace(tzinfo=None)
    if back != local:
        # Skipped: the first moment after the change. Both offsets are known, and the later one applies from then on.
        before, after = aware.utcoffset(), local.replace(tzinfo=zone, fold=1).utcoffset()
        assert before is not None and after is not None
        low, high = local - max(before, after), local - min(before, after)
        while high - low > timedelta(seconds=1):
            middle = low + (high - low) / 2
            shown = middle.replace(tzinfo=UTC).astimezone(zone).replace(tzinfo=None)
            low, high = (middle, high) if shown < local else (low, middle)
        return high.replace(microsecond=0, tzinfo=UTC)
    return moment


def _period(kind: Kind, start: datetime, end: datetime, zone: str, name: str = "") -> Period:
    clock = ZoneInfo(zone)
    return Period(kind=kind, timezone=zone, start_local=start, end_local=end, start=to_utc(start, clock),
                  end=to_utc(end, clock), name=name)


def daily(day: date, zone: str) -> Period:
    start = datetime.combine(day, time())
    return _period("daily", start, start + timedelta(days=1), zone)


def shift(day: date, hours: str, zone: str, name: str = "") -> Period:
    """Return a shift that begins on ``day``, such as ``22:00-06:00``. One that ends earlier ends on the next day."""
    first, last = (time.fromisoformat(part) for part in hours.split("-"))
    start, end = datetime.combine(day, first), datetime.combine(day, last)
    return _period("shift", start, end if end > start else end + timedelta(days=1), zone, name)


def weekly(day: date, zone: str, first_day: WeekStart = "monday") -> Period:
    """Return the week that holds ``day``."""
    start = datetime.combine(day - timedelta(days=(day.weekday() - _FIRST_DAY[first_day]) % 7), time())
    return _period("weekly", start, start + timedelta(days=7), zone)


def monthly(day: date, zone: str) -> Period:
    """Return the calendar month that holds ``day``."""
    start = datetime(day.year, day.month, 1)
    return _period("monthly", start, _next_month(start), zone)


def _next_month(start: datetime) -> datetime:
    return datetime(start.year + start.month // 12, start.month % 12 + 1, 1)


def custom(start: datetime, end: datetime, zone: str) -> Period:
    """Return a stretch between two times of the clock on the wall."""
    return _period("custom", start.replace(tzinfo=None), end.replace(tzinfo=None), zone)


def previous(period: Period) -> Period:
    """Return the period to compare with: the one before of the same kind."""
    start = period.start_local
    if period.kind == "monthly":
        before = datetime(start.year - (start.month == 1), (start.month - 2) % 12 + 1, 1)
        return _period("monthly", before, start, period.timezone)
    if period.kind == "custom":
        length = period.end_local - period.start_local
        return _period("custom", start - length, start, period.timezone)
    back = timedelta(days=7 if period.kind == "weekly" else 1)
    return _period(period.kind, start - back, period.end_local - back, period.timezone, period.name)
