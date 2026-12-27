"""Keep and read camera-health summaries. No picture, detection, or name of a person is ever stored.

The process that owns a camera writes one small SQLite file, ``<output>/camera-health/health.db``. Every
other part of Lumen reads through :class:`CameraHealthReader`, which knows which cameras it may show.

What can be told apart:

* the camera sends pictures, or it does not (``camera``);
* the AI delivers results, or it does not (``analysis``);
* somebody stopped watching on purpose (``stopped``), or watching broke off (``missing``).

Time without any ``camera`` interval was not watched. It is not known whether the camera worked then.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import ValidationError

from lumen.camera.health import (
    Availability,
    CameraHealthSnapshot,
    GeometryStatus,
    HealthCondition,
    Severity,
)
from lumen.config import Settings
from lumen.schemas import ensure_utc, utcnow

logger = logging.getLogger(__name__)
_VERSION = 1
#: Watching counts as broken off when nothing was written for this long.
MISSING_AFTER_S = 20.0
#: A pause between two writes longer than this is not covered, for example while the computer slept.
_GAP_S = 30.0
_SAMPLE_EVERY_S = 60.0
_PRUNE_EVERY_S = 3600.0
_MAX_ROWS = 20_000
_SAMPLED = (
    "brightness", "contrast", "sharpness", "view_offset", "arrival_rate", "missing_pictures",
    "capture_to_processed",
)
_TABLES = ("sessions", "transitions", "intervals", "samples")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, source_id TEXT NOT NULL,
    label TEXT NOT NULL, kind TEXT NOT NULL, started_at REAL NOT NULL, updated_at REAL NOT NULL,
    ended_at REAL, end_reason TEXT, analysis TEXT NOT NULL, last_result_at REAL, snapshot TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_camera ON sessions (camera_id, started_at);
CREATE TABLE IF NOT EXISTS transitions (
    session_id TEXT NOT NULL, camera_id TEXT NOT NULL, source_id TEXT NOT NULL, at REAL NOT NULL,
    subject TEXT NOT NULL, previous TEXT, state TEXT NOT NULL, reason TEXT NOT NULL, severity TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS transitions_camera ON transitions (camera_id, at);
CREATE TABLE IF NOT EXISTS intervals (
    session_id TEXT NOT NULL, camera_id TEXT NOT NULL, source_id TEXT NOT NULL, kind TEXT NOT NULL,
    state TEXT NOT NULL, start_at REAL NOT NULL, end_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS intervals_camera ON intervals (camera_id, end_at);
CREATE TABLE IF NOT EXISTS samples (
    session_id TEXT NOT NULL, camera_id TEXT NOT NULL, source_id TEXT NOT NULL, at REAL NOT NULL,
    metric TEXT NOT NULL, value REAL NOT NULL, unit TEXT NOT NULL, samples INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS samples_camera ON samples (camera_id, at);
"""

AnalysisState = Literal["not_started", "producing", "silent"]
Monitoring = Literal["live", "stopped", "missing"]
IntervalKind = Literal["camera", "analysis", "geometry"]
Scope = frozenset[str] | None


def history_path(settings: Settings) -> Path:
    """Where the summaries of this installation are."""
    return settings.effective_output_dir / "camera-health" / "health.db"


@dataclass(frozen=True)
class CameraHealthState:
    """The newest state of one camera and source.

    Only ``monitoring == "live"`` describes the present. Everything else is the last thing that was known.
    """

    session_id: str
    camera_id: str
    source_id: str
    label: str
    kind: str
    monitoring: Monitoring
    started_at: datetime
    updated_at: datetime
    ended_at: datetime | None
    end_reason: str | None
    analysis: AnalysisState
    last_result_at: datetime | None
    snapshot: CameraHealthSnapshot

    @property
    def is_live(self) -> bool:
        return self.monitoring == "live"


@dataclass(frozen=True)
class HealthTransition:
    """One change: of a condition, the availability, the viewpoint, or the AI."""

    at: datetime
    camera_id: str
    source_id: str
    session_id: str
    subject: str
    previous: str | None
    state: str
    reason: str
    severity: Severity


@dataclass(frozen=True)
class HealthInterval:
    """A stretch of time that was really watched, and its state."""

    camera_id: str
    source_id: str
    session_id: str
    kind: IntervalKind
    state: str
    start: datetime
    end: datetime

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


@dataclass(frozen=True)
class HealthSample:
    """The median of one measurement over about a minute."""

    at: datetime
    camera_id: str
    source_id: str
    metric: str
    value: float
    unit: str
    samples: int


@dataclass(frozen=True)
class GeometryWarning:
    """Places in the picture may not mean what they meant when the zones were drawn."""

    camera_id: str
    source_id: str
    status: GeometryStatus
    reason: str
    reference_origin: str | None
    trusted_from: datetime | None
    trusted_until: datetime | None
    live: bool
    as_of: datetime


class HealthHistory:
    """The rows, without any idea of who may see them. Use :class:`CameraHealthReader` to show them."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._memory: sqlite3.Connection | None = None

    @classmethod
    def from_export(cls, rows: dict[str, list[dict[str, Any]]]) -> HealthHistory:
        """Rebuild rows that another process sent."""
        history = cls(Path(":memory:"))
        history._memory = sqlite3.connect(":memory:", check_same_thread=False)
        history._memory.row_factory = sqlite3.Row
        history._memory.executescript(_SCHEMA)
        for table in _TABLES:
            columns = [row["name"] for row in history._memory.execute(f"PRAGMA table_info({table})")]
            history._memory.executemany(
                f"INSERT INTO {table} VALUES ({', '.join('?' * len(columns))})",
                [tuple(row[name] for name in columns) for row in rows[table][:_MAX_ROWS]],
            )
        return history

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """One short transaction. The file is closed afterwards, so it can be backed up or deleted."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2.0)) as connection, connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _VERSION:
                raise sqlite3.DatabaseError("camera health was written by a newer Lumen")
            if version < _VERSION:
                connection.executescript(f"{_SCHEMA} PRAGMA user_version = {_VERSION};")
            yield connection

    def read(self, sql: str, values: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """Read rows. Without a file there are none, and reading never creates one."""
        if self._memory is not None:
            return self._memory.execute(sql, values).fetchall()
        if not self.path.is_file():
            return []
        address = f"{self.path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(address, uri=True, timeout=2.0)) as connection:
            connection.row_factory = sqlite3.Row
            if connection.execute("PRAGMA user_version").fetchone()[0] != _VERSION:
                return []
            return connection.execute(sql, values).fetchall()

    def prune(self, before: datetime) -> None:
        """Delete everything older than ``before``."""
        limit = before.timestamp()
        with self.write() as connection:
            connection.execute("DELETE FROM sessions WHERE updated_at < ?", (limit,))
            connection.execute("DELETE FROM transitions WHERE at < ?", (limit,))
            connection.execute("DELETE FROM intervals WHERE end_at < ?", (limit,))
            connection.execute("DELETE FROM samples WHERE at < ?", (limit,))

    def export(self, since: datetime, until: datetime) -> dict[str, list[dict[str, Any]]]:
        """Return the rows of a time range as plain data, newest first and limited in number."""
        first, last = since.timestamp(), until.timestamp()
        queries = {
            "sessions": "updated_at >= ? AND started_at <= ? ORDER BY updated_at DESC",
            "transitions": "at >= ? AND at <= ? ORDER BY at DESC",
            "intervals": "end_at >= ? AND start_at <= ? ORDER BY end_at DESC",
            "samples": "at >= ? AND at <= ? ORDER BY at DESC",
        }
        return {
            table: [
                dict(row) for row in self.read(
                    f"SELECT * FROM {table} WHERE {where} LIMIT {_MAX_ROWS}", (first, last)
                )
            ]
            for table, where in queries.items()
        }


class HealthRecorder:
    """Write the health of one camera while it is watched. Trouble with the file never reaches the camera."""

    def __init__(
        self, history: HealthHistory, camera_id: str, source_id: str, *, label: str, kind: str,
        retention: timedelta, clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._history, self._clock, self._retention = history, clock, retention
        self._names = uuid4().hex, camera_id, source_id
        self._label, self._kind = label[:200], kind
        self._started = clock().timestamp()
        self._states: dict[str, str] = {}
        self._open: dict[str, tuple[str, float]] = {}
        self._written = self._sampled = self._pruned = float("-inf")
        self._warned = False

    def due(self, snapshot: CameraHealthSnapshot, analysis: AnalysisState, every_s: float) -> bool:
        """Whether something changed, or the last write is long enough ago."""
        now = self._clock().timestamp()
        return bool(self._changes(snapshot, analysis)) or not 0 <= now - self._written < every_s

    def record(
        self, snapshot: CameraHealthSnapshot, analysis: AnalysisState,
        last_result_at: datetime | None, *, end_reason: str | None = None,
    ) -> bool:
        """Write the present state. Return whether that worked."""
        now = self._clock().timestamp()
        changes = self._changes(snapshot, analysis)
        intervals = self._intervals(snapshot, analysis)
        contiguous = 0 <= now - self._written <= _GAP_S
        try:
            with self._history.write() as connection:
                connection.execute(
                    "INSERT INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT (session_id) DO UPDATE "
                    "SET updated_at = excluded.updated_at, ended_at = excluded.ended_at, "
                    "end_reason = excluded.end_reason, analysis = excluded.analysis, "
                    "last_result_at = excluded.last_result_at, snapshot = excluded.snapshot",
                    (
                        *self._names, self._label, self._kind, self._started, now,
                        now if end_reason else None, end_reason, analysis,
                        last_result_at.timestamp() if last_result_at else None, snapshot.model_dump_json(),
                    ),
                )
                connection.executemany(
                    "INSERT INTO transitions VALUES (?,?,?,?,?,?,?,?,?)",
                    [(*self._names, now, *change) for change in changes],
                )
                opened = dict(self._open)
                for kind, state in intervals.items():
                    before = opened.get(kind)
                    if before is not None and contiguous:
                        connection.execute(
                            "UPDATE intervals SET end_at = ? WHERE session_id = ? AND kind = ? AND start_at = ?",
                            (now, self._names[0], kind, before[1]),
                        )
                    if before is None or not contiguous or before[0] != state:
                        connection.execute(
                            "INSERT INTO intervals VALUES (?,?,?,?,?,?,?)", (*self._names, kind, state, now, now)
                        )
                        opened[kind] = state, now
                sample = now - self._sampled >= _SAMPLE_EVERY_S
                if sample:
                    connection.executemany(
                        "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)",
                        [
                            (*self._names, now, item.name, item.value, item.unit, item.samples)
                            for item in snapshot.metrics
                            if item.name in _SAMPLED and item.value is not None and item.samples
                        ],
                    )
            if now - self._pruned >= _PRUNE_EVERY_S:
                self._history.prune(self._clock() - self._retention)
                self._pruned = now
        except (sqlite3.Error, OSError) as exc:
            if not self._warned:
                logger.warning("camera health cannot be saved: %s", type(exc).__name__)
            self._warned = True
            return False
        # Remember only what is really stored, so a failed write is made up for by the next one.
        self._warned, self._open, self._written = False, opened, now
        if sample:
            self._sampled = now
        self._states.update({subject: state for subject, _, state, _, _ in changes})
        return True

    def _changes(
        self, snapshot: CameraHealthSnapshot, analysis: AnalysisState
    ) -> list[tuple[str, str | None, str, str, str]]:
        """List (subject, previous, state, reason, severity) of everything that changed."""
        changes = []

        def add(subject: str, state: str, reason: str, severity: Severity) -> None:
            before = self._states.get(subject)
            if before != state:
                changes.append((subject, before, state, reason, severity.value))

        lost = snapshot.availability is Availability.LOST
        add(
            "availability", snapshot.availability.value,
            snapshot.condition(HealthCondition.STREAM_LOST).reason,
            Severity.CRITICAL if lost else Severity.OK,
        )
        add("geometry", snapshot.geometry.status.value, snapshot.geometry.reason,
            Severity.WARNING if snapshot.geometry.warning else Severity.OK)
        add("analysis", analysis, f"results_{analysis}", Severity.OK)
        for item in snapshot.conditions:
            # From "unknown" to "fine" is not news, unless there was a finding before.
            if item.state == "active" or item.condition.value in self._states:
                add(item.condition.value, item.state, item.reason, item.severity)
        return changes

    def _intervals(self, snapshot: CameraHealthSnapshot, analysis: AnalysisState) -> dict[str, str]:
        if snapshot.availability is Availability.STALE:
            # Too early to call it an outage. Keep the state of before.
            camera = self._open.get("camera", ("arriving", 0.0))[0]
        else:
            online = snapshot.availability in {Availability.ONLINE, Availability.RECOVERING}
            camera = "arriving" if online else "not_arriving"
        return {"camera": camera, "analysis": analysis, "geometry": snapshot.geometry.status.value}


def _when(value: float | None) -> datetime | None:
    return None if value is None else datetime.fromtimestamp(value, UTC)


class CameraHealthReader:
    """Read camera health for one person. Rows of other cameras never leave the database.

    ``scope`` has the meaning of ``AuthContext.camera_scope``: ``None`` is every camera. Create a new reader
    for every request, from a freshly checked account, so a change of access counts at once.
    """

    def __init__(
        self, histories: Sequence[HealthHistory], scope: Scope, *, clock: Callable[[], datetime] = utcnow
    ) -> None:
        self._histories, self._scope, self._clock = tuple(histories), scope, clock

    def _rows(self, table: str, where: str, values: Sequence[Any], camera_id: str | None) -> list[sqlite3.Row]:
        if self._scope is not None and (not self._scope or (camera_id and camera_id not in self._scope)):
            return []
        cameras = [camera_id] if camera_id else sorted(self._scope or ())
        if cameras:
            where = f"camera_id IN ({', '.join('?' * len(cameras))}) AND {where}"
        rows: list[sqlite3.Row] = []
        for history in self._histories:
            try:
                rows += history.read(f"SELECT * FROM {table} WHERE {where}", [*cameras, *values])
            except (sqlite3.Error, OSError) as exc:
                logger.warning("camera health cannot be read: %s", type(exc).__name__)
        return rows

    @staticmethod
    def _range(since: datetime, until: datetime) -> tuple[float, float]:
        first, last = ensure_utc(since), ensure_utc(until)
        assert first is not None and last is not None
        if first >= last:
            raise ValueError("since must be before until")
        return first.timestamp(), last.timestamp()

    def current(self) -> list[CameraHealthState]:
        """Return the newest state of every camera and source, live ones and old ones."""
        now = self._clock().timestamp()
        newest: dict[tuple[str, str], sqlite3.Row] = {}
        for row in sorted(
            self._rows("sessions", "1 = 1 ORDER BY updated_at DESC LIMIT 1000", (), None),
            key=lambda item: item["started_at"],
        ):
            newest[row["camera_id"], row["source_id"]] = row
        states = []
        for row in newest.values():
            try:
                snapshot = CameraHealthSnapshot.model_validate_json(row["snapshot"])
            except ValidationError:
                logger.warning("a camera health summary has an unknown format")
                continue
            # A time in the future comes from a clock that was changed. It proves nothing about now.
            fresh = -2 <= now - row["updated_at"] <= MISSING_AFTER_S
            monitoring: Monitoring = (
                "stopped" if row["ended_at"] is not None and row["end_reason"] == "stopped"
                else "live" if fresh and row["ended_at"] is None else "missing"
            )
            states.append(CameraHealthState(
                row["session_id"], row["camera_id"], row["source_id"], row["label"], row["kind"],
                monitoring, _when(row["started_at"]), _when(row["updated_at"]), _when(row["ended_at"]),
                row["end_reason"], row["analysis"], _when(row["last_result_at"]), snapshot,
            ))
        return sorted(states, key=lambda item: (item.camera_id, item.source_id))

    def transitions(
        self, since: datetime, until: datetime, *, camera_id: str | None = None, limit: int = 200
    ) -> list[HealthTransition]:
        """Return changes in a time range, newest first."""
        if not 1 <= limit <= _MAX_ROWS:
            raise ValueError(f"limit must be between 1 and {_MAX_ROWS}")
        rows = self._rows(
            "transitions", f"at >= ? AND at < ? ORDER BY at DESC LIMIT {int(limit)}",
            self._range(since, until), camera_id,
        )
        rows.sort(key=lambda row: row["at"], reverse=True)
        return [
            HealthTransition(
                _when(row["at"]), row["camera_id"], row["source_id"], row["session_id"], row["subject"],
                row["previous"], row["state"], row["reason"], Severity(row["severity"]),
            )
            for row in rows[:limit]
        ]

    def intervals(
        self, since: datetime, until: datetime, *, camera_id: str | None = None,
        kind: IntervalKind | None = None,
    ) -> list[HealthInterval]:
        """Return the watched stretches inside a time range, cut to it. Gaps between them were not watched."""
        first, last = self._range(since, until)
        rows = self._rows(
            "intervals", "end_at > ? AND start_at < ?" + (" AND kind = ?" if kind else "")
            + f" ORDER BY end_at DESC LIMIT {_MAX_ROWS}",
            (first, last, *([kind] if kind else [])), camera_id,
        )
        return sorted(
            (
                HealthInterval(
                    row["camera_id"], row["source_id"], row["session_id"], row["kind"], row["state"],
                    _when(max(first, row["start_at"])), _when(min(last, row["end_at"])),
                )
                for row in rows
            ),
            key=lambda item: (item.camera_id, item.source_id, item.kind, item.start),
        )

    def samples(
        self, since: datetime, until: datetime, *, camera_id: str, metric: str
    ) -> list[HealthSample]:
        """Return one measurement of one camera over time, oldest first."""
        rows = self._rows(
            "samples", f"at >= ? AND at < ? AND metric = ? ORDER BY at DESC LIMIT {_MAX_ROWS}",
            (*self._range(since, until), metric), camera_id,
        )
        rows.sort(key=lambda row: row["at"])
        return [
            HealthSample(
                _when(row["at"]), row["camera_id"], row["source_id"], row["metric"], row["value"],
                row["unit"], row["samples"],
            )
            for row in rows
        ]

    def moved_after(self, camera_id: str, moment: datetime) -> bool:
        """Whether the camera was seen in another view after a moment, and not back in its own one since, by the same session."""
        last: dict[str, sqlite3.Row] = {}
        for row in sorted(
            self._rows("intervals", "kind = 'geometry' AND state IN ('moved', 'steady') AND end_at > ?",
                       (moment.timestamp(),), camera_id),
            key=lambda item: item["start_at"],
        ):
            last[row["session_id"]] = row
        return any(row["state"] == "moved" for row in last.values())

    def geometry_warnings(self) -> list[GeometryWarning]:
        """Return cameras whose view changed or could not be checked, live or when last watched."""
        return [
            GeometryWarning(
                state.camera_id, state.source_id, geometry.status, geometry.reason,
                geometry.reference_origin, geometry.trusted_from, geometry.trusted_until,
                state.is_live, state.updated_at,
            )
            for state in self.current()
            if (geometry := state.snapshot.geometry).warning
        ]


def export_json(history: HealthHistory, since: datetime, until: datetime) -> str:
    """The wire format between a camera worker and the dashboard."""
    return json.dumps({"version": _VERSION, "rows": history.export(since, until)})


def import_json(text: str) -> HealthHistory:
    """Read what :func:`export_json` wrote. Raises ``ValueError`` for anything else."""
    try:
        data = json.loads(text)
        if data["version"] != _VERSION:
            raise ValueError("unknown camera health version")
        return HealthHistory.from_export(data["rows"])
    except (KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        raise ValueError("unreadable camera health") from exc


__all__ = [
    "CameraHealthReader", "CameraHealthState", "GeometryWarning", "HealthHistory", "HealthInterval",
    "HealthRecorder", "HealthSample", "HealthTransition", "export_json", "history_path", "import_json",
]
