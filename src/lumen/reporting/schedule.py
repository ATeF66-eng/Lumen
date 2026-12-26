"""When a report is due. A schedule only says when, for whom, and about what; it holds no numbers of a report."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import ConfigDict, Field, model_validator

from lumen.reporting.period import Period, WeekStart, daily, monthly, shift, weekly
from lumen.reporting.words import Language
from lumen.schemas import LumenModel

ScheduleKind = Literal["shift", "daily", "weekly", "monthly"]
Status = Literal["active", "paused", "disabled"]
#: Fields that decide which periods there are. After a change of one, only periods that end later count.
TIMING = ("kind", "timezone", "shift_hours", "week_starts", "grace_minutes")
#: A worker that was off for longer than this many periods does not look further back.
MOST_MISSED = 40


class Plan(LumenModel):
    """What a person fills in."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=80)
    kind: ScheduleKind
    timezone: str
    shift_hours: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d-([01]\d|2[0-3]):[0-5]\d$")
    shift_name: str = Field(default="", max_length=60)
    week_starts: WeekStart = "monday"
    #: Time for people to decide after the period ended. The report knows everything until then.
    grace_minutes: int = Field(default=120, ge=0, le=4320)
    #: After a break of the worker, how many of the newest periods are still made. The older ones are noted as missed.
    catch_up: int = Field(default=1, ge=1, le=7)
    #: ``None`` is every camera the reader may see.
    cameras: tuple[str, ...] | None = None
    #: Account ids. Everybody gets an own report with only the own cameras.
    recipients: tuple[str, ...] = Field(min_length=1, max_length=20)
    language: Language = "en"
    #: Name of a chat an administrator allowed for notices, or nothing.
    notify: str | None = None
    keep_days: int = Field(default=14, ge=1, le=90)

    @model_validator(mode="after")
    def _complete(self) -> Plan:
        ZoneInfo(self.timezone)
        if (self.kind == "shift") != (self.shift_hours is not None):
            raise ValueError("a shift needs its hours, and nothing else has them")
        if len(set(self.recipients)) != len(self.recipients) or self.cameras == ():
            raise ValueError("choose every recipient once, and at least one camera")
        return self


class Schedule(Plan):
    """One revision of a schedule. A change makes a new one, and the older stay as they were."""

    schedule_id: str
    revision: int = Field(ge=1)
    #: The account in whose name reports are made. It is checked again every time.
    owner_id: str
    status: Status = "active"
    #: Only periods that become due after this moment.
    after: datetime
    changed_at: datetime
    changed_by: str


@dataclass(frozen=True)
class Occurrence:
    """One period and the moment its report is made."""

    period: Period
    due: datetime


def _period(plan: Plan, day: date) -> Period:
    if plan.kind == "shift":
        assert plan.shift_hours is not None
        return shift(day, plan.shift_hours, plan.timezone, plan.shift_name)
    if plan.kind == "weekly":
        return weekly(day, plan.timezone, plan.week_starts)
    return (monthly if plan.kind == "monthly" else daily)(day, plan.timezone)


def _step(plan: Plan, period: Period, by: int) -> Period:
    """Return the next period, or the one before."""
    day = period.start_local.date()
    if plan.kind == "monthly":
        month = day.year * 12 + day.month - 1 + by
        return _period(plan, date(month // 12, month % 12 + 1, 1))
    return _period(plan, day + timedelta(days=by * (7 if plan.kind == "weekly" else 1)))


def _occurrence(plan: Plan, period: Period) -> Occurrence:
    # Added to the real time, so the grace is as long as it says, also when the clock changes.
    return Occurrence(period, period.end + timedelta(minutes=plan.grace_minutes))


def _back(plan: Plan, now: datetime) -> Iterator[Occurrence]:
    """Yield everything that is due, newest first."""
    period = _step(plan, _period(plan, now.astimezone(ZoneInfo(plan.timezone)).date()), 1)
    while True:
        found = _occurrence(plan, period)
        if found.due <= now:
            yield found
        period = _step(plan, period, -1)


def upcoming(plan: Plan, now: datetime, count: int = 3) -> tuple[Occurrence, ...]:
    """Return the next moments at which a report is made, with what it is about."""
    period, found = next(_back(plan, now)).period, []
    while len(found) < count:
        period = _step(plan, period, 1)
        found.append(_occurrence(plan, period))
    return tuple(found)


def due(plan: Plan, after: datetime, now: datetime) -> tuple[Occurrence, ...]:
    """Return what became due after one moment and until another, newest first and limited in number."""
    found: list[Occurrence] = []
    for item in _back(plan, now):
        if item.due <= after or len(found) == MOST_MISSED:
            return tuple(found)
        found.append(item)
    raise AssertionError("there is always an earlier period")


__all__ = ["MOST_MISSED", "TIMING", "Occurrence", "Plan", "Schedule", "due", "upcoming"]
