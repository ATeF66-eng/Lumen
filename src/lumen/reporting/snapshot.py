"""What a report holds. It is made once and never changed; every view and file is made from it alone."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal

from pydantic import ConfigDict, Field

from lumen.reporting.period import Period
from lumen.schemas import EventType, LumenModel, ReviewStatus

REPORT_SCHEMA_VERSION = "1.0"


class _ReportModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Counts(_ReportModel):
    """Observations by what reviewers decided until the cutoff. A share is ``None`` when there is nothing to divide by."""

    confirmed: int = 0
    dismissed: int = 0
    pending: int = 0
    uncertain: int = 0

    @property
    def total(self) -> int:
        return self.confirmed + self.dismissed + self.pending + self.uncertain

    @property
    def decided(self) -> int:
        return self.confirmed + self.dismissed

    @property
    def precision(self) -> float | None:
        """Confirmed of decided. It says nothing about what was missed."""
        return self.confirmed / self.decided if self.decided else None

    @property
    def decided_share(self) -> float | None:
        return self.decided / self.total if self.total else None


class TypeLine(_ReportModel):
    """One kind of observation, and how long its rule could watch."""

    event_type: EventType
    counts: Counts
    #: Camera-hours in which the rule was ready. ``None`` when recordings do not say. 0 means nobody watched.
    watched_hours: float | None
    #: Share of its opportunities in which the rule could decide, where recordings measured it.
    judged_share: float | None


class CameraLine(_ReportModel):
    camera_id: str
    counts: Counts
    #: Recorded time, where overlapping recordings count once.
    hours: float
    recordings: int


class PlaceLine(_ReportModel):
    """One zone or workstation of one camera. ``place`` is ``None`` for observations without one."""

    camera_id: str
    place: str | None
    counts: Counts


class Totals(_ReportModel):
    """The numbers of one period."""

    counts: Counts
    #: Hours that passed at the site until the cutoff.
    elapsed_hours: float
    #: Recorded hours of all cameras together.
    camera_hours: float
    recordings: int

    @property
    def per_camera_hour(self) -> float | None:
        return self.counts.total / self.camera_hours if self.camera_hours else None


class Exclusion(_ReportModel):
    """Something that is not in the numbers, and why."""

    code: str
    recordings: int = 0
    observations: int = 0


class Value(_ReportModel):
    """One number of an optional section. ``None`` is unknown."""

    name: str
    value: float | None
    unit: Literal["hours", "share", "count", "version", "text"]
    text: str = ""


class SectionLine(_ReportModel):
    subject: str
    values: tuple[Value, ...]


class Section(_ReportModel):
    """Numbers another part of Lumen measured. Without them there is a reason and no zero."""

    key: Literal["availability", "presence", "models", "drift", "rules", "compliance", "actions"]
    reasons: tuple[str, ...] = ()
    lines: tuple[SectionLine, ...] = ()

    @property
    def available(self) -> bool:
        return bool(self.lines)


class Row(_ReportModel):
    """One observation. No person, picture, note, or path."""

    event_id: str
    camera_id: str
    place: str | None
    event_type: EventType
    start: datetime
    seconds: float
    status: ReviewStatus
    dismissal: str | None = None
    decided_at: datetime | None = None


class ReportSnapshot(_ReportModel):
    """A complete report. The same question with the same cutoff gives the same snapshot."""

    schema_version: Literal["1.0"] = REPORT_SCHEMA_VERSION
    period: Period
    #: Nothing recorded, observed, or decided after this moment is in the numbers.
    cutoff: datetime
    #: Whether the period was over at the cutoff.
    finished: bool
    cameras: tuple[str, ...]
    totals: Totals
    before_period: Period
    before: Totals
    #: Why the two periods cannot simply be compared.
    before_problems: tuple[str, ...] = ()
    types: tuple[TypeLine, ...]
    by_camera: tuple[CameraLine, ...]
    by_place: tuple[PlaceLine, ...]
    #: Observations of any time whose newest decision was made inside the period.
    decisions_made: int
    #: Observations of the period that were decided more than once. The newest decision counts.
    decided_again: int
    exclusions: tuple[Exclusion, ...]
    sections: tuple[Section, ...]
    rows: tuple[Row, ...]
    rows_not_listed: int = 0
    #: How many observations the storage held for this scope, to notice later deletions.
    stored: int = Field(ge=0)
    #: Every other observation behind a number of this report: of the period before, of decisions, and rows that are not listed.
    #: Older reports do not know them.
    sources: tuple[str, ...] | None = None

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json(
            exclude={"sources"} if self.sources is None else None).encode("utf-8")).hexdigest()

    def section(self, key: str) -> Section | None:
        return next((item for item in self.sections if item.key == key), None)
