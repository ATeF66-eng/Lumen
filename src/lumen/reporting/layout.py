"""Arrange a snapshot into texts and tables once. The page, the PDF, and the Excel file only draw them."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from lumen.reporting.snapshot import Counts, ReportSnapshot, Section, Totals, Value
from lumen.reporting.words import WORDS, Language, reason, word

CellKind = Literal["text", "count", "number", "share", "time"]


@dataclass(frozen=True)
class Cell:
    """A value with its kind. ``None`` is unknown and shown as a dash, never as zero."""

    value: str | int | float | datetime | None
    kind: CellKind = "text"

    def text(self) -> str:
        if self.value is None:
            return "–"
        if isinstance(self.value, datetime):
            return f"{self.value:%Y-%m-%d %H:%M}"
        if self.kind == "share":
            return f"{float(self.value) * 100:.1f}%"  # type: ignore[arg-type]
        if self.kind == "number":
            return f"{float(self.value):,.2f}"  # type: ignore[arg-type]
        return f"{self.value:,}" if isinstance(self.value, int) else str(self.value)


@dataclass(frozen=True)
class Table:
    key: str
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Layout:
    language: Language
    title: str
    #: Label and text of the head of the report.
    head: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    tables: tuple[Table, ...]
    #: Single observations. Too long to print, so only the Excel file has them.
    details: Table = field(default=Table("details", "", (), ()))

    @property
    def rtl(self) -> bool:
        return self.language == "ar"


def _ltr(text: str) -> str:
    """Keep dates and codes in their order inside a line of the other direction."""
    return f"\u2066{text}\u2069"


def own_direction(text: str) -> str:
    """Let a name keep its own direction, whatever is around it."""
    arabic = any(unicodedata.bidirectional(char) in {"R", "AL"} for char in text)
    return f"{chr(0x2067 if arabic else 0x2066)}{text}\u2069"


def _span(start: datetime, end: datetime) -> str:
    return _ltr(f"{start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M}")


def _text(value: str) -> Cell:
    return Cell(value)


def _count(value: int | None) -> Cell:
    return Cell(value, "count")


def _number(value: float | None) -> Cell:
    return Cell(value, "number")


def _share(value: float | None) -> Cell:
    return Cell(value, "share")


def _review(counts: Counts) -> tuple[Cell, ...]:
    return (_count(counts.total), _count(counts.confirmed), _count(counts.dismissed), _count(counts.pending),
            _count(counts.uncertain), _share(counts.precision), _share(counts.decided_share))


_REVIEW = ("observations", "confirmed", "dismissed", "pending", "uncertain", "precision", "decided_share")


def _summary(snapshot: ReportSnapshot, language: Language) -> Table:
    def column(totals: Totals) -> dict[str, Cell]:
        return {
            **dict(zip(_REVIEW, _review(totals.counts), strict=True)), "elapsed_hours": _number(totals.elapsed_hours),
            "camera_hours": _number(totals.camera_hours), "recordings": _count(totals.recordings),
            "per_camera_hour": _number(totals.per_camera_hour)}

    now, before = column(snapshot.totals), column(snapshot.before)
    rows = [(_text(word(key, language)), now[key], before[key]) for key in now]
    rows += [(_text(word("decisions_made", language)), _count(snapshot.decisions_made), Cell(None)),
             (_text(word("decided_again", language)), _count(snapshot.decided_again), Cell(None))]
    start = snapshot.before_period
    notes = [f"{word('before', language)}: {_span(start.start_local, start.end_local)}"]
    notes += [reason(code, language) for code in snapshot.before_problems]
    return Table("summary", word("summary", language), tuple(word(key, language) for key in ("measure", "now", "before")),
                 tuple(rows), tuple(notes))


def _value(value: Value, language: Language) -> Cell:
    if value.unit == "text":
        return _text(word(f"finding_{value.text}", language) if f"finding_{value.text}" in WORDS else value.text)
    if value.unit == "version":
        return _text(word("installed", language)) if value.value is None else _count(int(value.value))
    if value.value is None:
        return Cell(None)
    return {"hours": _number, "share": _share}.get(value.unit, lambda item: _count(int(item)))(value.value)


def _section(section: Section, language: Language) -> Table:
    title = word(section.key, language)
    notes = tuple(dict.fromkeys(reason(code, language) for code in section.reasons))
    if not section.available:
        return Table(section.key, f"{title}: {word('unavailable', language)}", (), (), notes)
    names = [value.name for value in section.lines[0].values]
    return Table(
        section.key, title, (word("subject", language), *(word(name, language) for name in names)),
        tuple((_text(line.subject), *(_value(value, language) for value in line.values)) for line in section.lines), notes)


def arrange(snapshot: ReportSnapshot, language: Language) -> Layout:
    """Turn a snapshot into the texts and tables of one language."""
    period, zone = snapshot.period, ZoneInfo(snapshot.period.timezone)

    def local(moment: datetime) -> datetime:
        return moment.astimezone(zone).replace(tzinfo=None)

    def heads(*keys: str) -> tuple[str, ...]:
        return tuple(word(key, language) for key in keys)

    kind = word(period.kind, language) + (f" · {own_direction(period.name)}" if period.name else "")
    head = (
        (word("period", language), f"{kind} · {_span(period.start_local, period.end_local)}"),
        (word("clock", language), _ltr(period.timezone)),
        (word("cutoff", language), _ltr(f"{local(snapshot.cutoff):%Y-%m-%d %H:%M}")),
        (word("cameras", language), ("، " if language == "ar" else ", ").join(map(own_direction, snapshot.cameras)) or word(
            "no_cameras", language)),
    )
    warnings = []
    if not snapshot.finished:
        warnings.append(word("not_finished_period", language))
    if period.clock_changes:
        warnings.append(word("clock_changes", language, hours=f"{period.hours:g}"))
    tables = [
        _summary(snapshot, language),
        Table("by_type", word("by_type", language), heads("kind", *_REVIEW, "watched_hours", "judged_share"), tuple(
            (_text(word(item.event_type.value, language)), *_review(item.counts), _number(item.watched_hours),
             _share(item.judged_share)) for item in snapshot.types)),
        Table("by_camera", word("by_camera", language), heads("camera", *_REVIEW, "hours", "recordings"), tuple(
            (_text(item.camera_id), *_review(item.counts), _number(item.hours), _count(item.recordings))
            for item in snapshot.by_camera)),
        Table("by_place", word("by_place", language), heads("camera", "place", *_REVIEW), tuple(
            (_text(item.camera_id), _text(item.place or word("no_place", language)), *_review(item.counts))
            for item in snapshot.by_place)),
        *(_section(section, language) for section in snapshot.sections),
        Table("excluded", word("excluded", language), heads("reason", "recordings", "observations"), tuple(
            (_text(reason(item.code, language)), _count(item.recordings), _count(item.observations))
            for item in snapshot.exclusions), () if snapshot.exclusions else (word("nothing_excluded", language),)),
        Table("definitions", word("definitions", language), heads("measure", "definition"), tuple(
            (_text(word(key, language)), _text(word(f"def_{key}", language))) for key in (
                "observations", "precision", "decided_share", "decisions_made", "decided_again", "elapsed_hours",
                "camera_hours", "watched_hours"))),
    ]
    details = Table(
        "details", word("details", language),
        heads("start", "start_utc", "camera", "place", "kind", "seconds", "status", "dismissal", "decided_at", "event_id"),
        tuple((
            Cell(local(row.start), "time"), Cell(row.start.replace(tzinfo=None), "time"), _text(row.camera_id),
            _text(row.place or word("no_place", language)), _text(word(row.event_type.value, language)), _number(row.seconds),
            _text(word(row.status.value, language)), Cell(word(row.dismissal, language) if row.dismissal else None),
            Cell(local(row.decided_at) if row.decided_at else None, "time"), _text(row.event_id)) for row in snapshot.rows),
        (word("not_listed", language, count=f"{snapshot.rows_not_listed:,}"),) if snapshot.rows_not_listed else ())
    return Layout(language, word("title", language), head, tuple(warnings), tuple(tables), details)


def plain_rows(table: Table) -> list[dict[str, str]]:
    """Return a table as texts, for the page."""
    return [dict(zip(table.headers, (cell.text() for cell in row), strict=True)) for row in table.rows]


def width_hint(table: Table, column: int, texts: Sequence[str] = ()) -> int:
    """Return how many characters a column needs, at most 60."""
    found = [len(table.headers[column]), *(len(row[column].text()) for row in table.rows), *map(len, texts)]
    return min(60, max(found))
