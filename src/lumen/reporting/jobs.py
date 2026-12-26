"""Remember schedules, their jobs, and the reports waiting in inboxes. It knows nothing about who may do what.

Everything is in one small SQLite file, ``<output>/report-schedules/jobs.db``. Each step is one transaction that locks the
file, so of two workers exactly one gets a job, and a computer that stops in the middle leaves no half of a report.
"""

from __future__ import annotations

import hashlib
import sqlite3
import zlib
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4

from lumen.reporting.period import Period
from lumen.reporting.schedule import Schedule, due
from lumen.reporting.snapshot import ReportSnapshot

_VERSION = 1
#: A worker that says nothing for this long is taken for dead. Another one may take its job.
LEASE_S = 900
#: Waits before the second, third, ... attempt. After the last one a job has failed.
BACKOFF_S = (60, 300, 900, 3600)
MOST_ATTEMPTS = len(BACKOFF_S) + 1
KEEP_HISTORY_DAYS = 90
_SCHEMA = """
CREATE TABLE IF NOT EXISTS schedules (
    schedule_id TEXT NOT NULL, revision INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY (schedule_id, revision)
);
CREATE TABLE IF NOT EXISTS progress (name TEXT PRIMARY KEY, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    key TEXT PRIMARY KEY, schedule_id TEXT NOT NULL, revision INTEGER NOT NULL, kind TEXT NOT NULL,
    destination TEXT NOT NULL, period TEXT NOT NULL, due REAL NOT NULL, state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, next_at REAL NOT NULL, lease TEXT, lease_until REAL,
    sending INTEGER NOT NULL DEFAULT 0, reason TEXT NOT NULL DEFAULT '', created REAL NOT NULL, finished REAL
);
CREATE INDEX IF NOT EXISTS jobs_open ON jobs (state, next_at);
CREATE INDEX IF NOT EXISTS jobs_schedule ON jobs (schedule_id, due);
CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY, schedule_id TEXT NOT NULL, user_id TEXT NOT NULL, name TEXT NOT NULL,
    language TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL, digest TEXT NOT NULL, body BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_user ON reports (user_id, created);
"""

JobKind = Literal["inbox", "notice"]
State = Literal["waiting", "running", "done", "failed", "missed", "cancelled", "unknown"]


class ScheduleConflict(ValueError):
    """Somebody else changed the schedule in the meantime."""


@dataclass(frozen=True)
class Job:
    """One report for one person, or one notice to one chat."""

    key: str
    schedule_id: str
    revision: int
    kind: JobKind
    #: Account id, or the name of a chat.
    destination: str
    period: Period
    due: datetime
    state: State
    attempts: int
    next_at: datetime
    lease: str | None
    reason: str
    finished: datetime | None


@dataclass(frozen=True)
class InboxEntry:
    """A report that waits for one person, without its content."""

    report_id: str
    schedule_id: str
    user_id: str
    name: str
    language: str
    created: datetime
    expires: datetime
    digest: str


def job_key(schedule: Schedule, period: Period, kind: JobKind, destination: str) -> str:
    """Name an execution. The same one always has the same name, so it can exist only once."""
    parts = (schedule.schedule_id, str(schedule.revision), period.start.isoformat(), period.end.isoformat(), kind, destination)
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _time(value: float) -> datetime:
    return datetime.fromtimestamp(value, UTC)


def _job(row: sqlite3.Row) -> Job:
    return Job(
        row["key"], row["schedule_id"], row["revision"], row["kind"], row["destination"],
        Period.model_validate_json(row["period"]), _time(row["due"]), row["state"], row["attempts"], _time(row["next_at"]),
        row["lease"], row["reason"], None if row["finished"] is None else _time(row["finished"]))


class JobStore:
    """The file, one transaction at a time."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / "jobs.db"

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Python must not begin transactions by itself: reading first and locking later would let two workers read the same.
        with closing(sqlite3.connect(self.path, timeout=10.0, isolation_level=None)) as connection:
            connection.row_factory = sqlite3.Row
            # Deleted reports are overwritten, not only forgotten.
            connection.execute("PRAGMA secure_delete = ON")
            connection.execute("BEGIN IMMEDIATE")
            try:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version > _VERSION:
                    raise sqlite3.DatabaseError("report schedules were written by a newer Lumen")
                if version < _VERSION:
                    for statement in _SCHEMA.split(";"):
                        connection.execute(statement)
                    connection.execute(f"PRAGMA user_version = {_VERSION}")
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def _read(self, sql: str, values: Sequence[object] = ()) -> list[sqlite3.Row]:
        """Read rows. Without a file there are none, and reading never creates one."""
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)) as connection:
            connection.row_factory = sqlite3.Row
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _VERSION:
                raise sqlite3.DatabaseError("report schedules were written by a newer Lumen")
            if version < _VERSION:
                return []
            return connection.execute(sql, values).fetchall()

    def copy_to(self, folder: Path) -> JobStore:
        """Copy schedules and jobs for a trial, without the reports of anybody."""
        copy = JobStore(folder)
        with copy._write():
            pass
        if self.path.is_file():
            with (closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)) as source,
                  copy._write() as target):
                for table in ("schedules", "progress", "jobs"):
                    rows = source.execute(f"SELECT * FROM {table}").fetchall()
                    if rows:
                        target.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)
        return copy

    # ---------- Schedules ----------

    @staticmethod
    def _current(connection: sqlite3.Connection, schedule_id: str) -> Schedule | None:
        row = connection.execute(
            "SELECT body FROM schedules WHERE schedule_id = ? ORDER BY revision DESC LIMIT 1", (schedule_id,)).fetchone()
        return None if row is None else Schedule.model_validate_json(row["body"])

    def schedules(self) -> list[Schedule]:
        """Return the newest revision of every schedule."""
        rows = self._read(
            "SELECT body FROM schedules s WHERE revision = (SELECT MAX(revision) FROM schedules WHERE schedule_id = "
            "s.schedule_id) ORDER BY schedule_id")
        return [Schedule.model_validate_json(row["body"]) for row in rows]

    def schedule(self, schedule_id: str) -> Schedule | None:
        return next((item for item in self.schedules() if item.schedule_id == schedule_id), None)

    def save(self, schedule: Schedule) -> None:
        """Add the next revision. Of two people who change the same one, the second has to look again."""
        with self._write() as connection:
            newest = self._current(connection, schedule.schedule_id)
            if schedule.revision != (newest.revision if newest else 0) + 1:
                raise ScheduleConflict("This schedule was changed in the meantime. Look at it again.")
            connection.execute("INSERT INTO schedules VALUES (?, ?, ?)", (
                schedule.schedule_id, schedule.revision, schedule.model_dump_json()))

    # ---------- Jobs ----------

    @staticmethod
    def _add(
        connection: sqlite3.Connection, schedule: Schedule, period: Period, due_at: datetime, kind: JobKind, destination: str,
        now: datetime, *, state: State = "waiting", reason: str = "",
    ) -> None:
        connection.execute(
            "INSERT OR IGNORE INTO jobs (key, schedule_id, revision, kind, destination, period, due, state, next_at, reason, "
            "created, finished) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (job_key(schedule, period, kind, destination), schedule.schedule_id, schedule.revision, kind, destination,
             period.model_dump_json(), due_at.timestamp(), state, now.timestamp(), reason, now.timestamp(),
             None if state == "waiting" else now.timestamp()))

    def plan(self, now: datetime) -> int:
        """Write down every job that became due. Returns how many periods are new."""
        found = 0
        for known in self.schedules():
            if known.status != "active":
                continue
            with self._write() as connection:
                schedule = self._current(connection, known.schedule_id)
                assert schedule is not None
                if schedule.status != "active":
                    continue
                row = connection.execute("SELECT at FROM progress WHERE name = ?", (schedule.schedule_id,)).fetchone()
                after = max(schedule.after, _time(row["at"])) if row else schedule.after
                items = due(schedule, after, now)
                if not items:
                    continue
                for place, item in enumerate(items):
                    made = place < schedule.catch_up
                    for user in schedule.recipients:
                        self._add(connection, schedule, item.period, item.due, "inbox", user, now,
                                  state="waiting" if made else "missed", reason="" if made else "worker_was_off")
                found += len(items)
                connection.execute(
                    "INSERT INTO progress VALUES (?, ?) ON CONFLICT (name) DO UPDATE SET at = excluded.at",
                    (schedule.schedule_id, items[0].due.timestamp()))
        return found

    def claim(self, now: datetime) -> tuple[Job, Schedule] | None:
        """Take one job that nobody else has. The schedule is the newest one, not the one of the time of planning."""
        moment = now.timestamp()
        with self._write() as connection:
            # Whoever had these is gone. A notice that was on its way may have arrived, so nobody sends it again.
            connection.execute(
                "UPDATE jobs SET state = 'unknown', reason = 'stopped_while_sending', finished = ?, lease = NULL "
                "WHERE state = 'running' AND lease_until <= ? AND sending = 1", (moment, moment))
            connection.execute(
                "UPDATE jobs SET state = 'failed', reason = 'worker_stopped', finished = ?, lease = NULL "
                "WHERE state = 'running' AND lease_until <= ? AND attempts >= ?", (moment, moment, MOST_ATTEMPTS))
            connection.execute(
                "UPDATE jobs SET state = 'waiting', reason = 'worker_stopped', next_at = ?, lease = NULL "
                "WHERE state = 'running' AND lease_until <= ?", (moment, moment))
            while True:
                row = connection.execute(
                    "SELECT * FROM jobs WHERE state = 'waiting' AND next_at <= ? ORDER BY due, key LIMIT 1", (moment,)).fetchone()
                if row is None:
                    return None
                schedule = self._current(connection, row["schedule_id"])
                problem = self._stale(schedule, row["kind"], row["destination"])
                if problem is not None:
                    connection.execute("UPDATE jobs SET state = 'cancelled', reason = ?, finished = ? WHERE key = ?", (
                        problem, moment, row["key"]))
                    continue
                assert schedule is not None
                connection.execute(
                    "UPDATE jobs SET state = 'running', attempts = attempts + 1, lease = ?, lease_until = ?, sending = 0 "
                    "WHERE key = ?", (uuid4().hex, moment + LEASE_S, row["key"]))
                return _job(connection.execute("SELECT * FROM jobs WHERE key = ?", (row["key"],)).fetchone()), schedule

    @staticmethod
    def _stale(schedule: Schedule | None, kind: str, destination: str) -> str | None:
        if schedule is None or schedule.status != "active":
            return "schedule_paused" if schedule is not None and schedule.status == "paused" else "schedule_ended"
        wanted = schedule.recipients if kind == "inbox" else (schedule.notify,)
        return None if destination in wanted else "recipient_removed"

    @staticmethod
    def _mine(connection: sqlite3.Connection, job: Job) -> bool:
        """Whether the job still belongs to this worker. One that was slow may have lost it."""
        return connection.execute(
            "SELECT 1 FROM jobs WHERE key = ? AND state = 'running' AND lease = ?", (job.key, job.lease)).fetchone() is not None

    def deliver(self, job: Job, snapshot: ReportSnapshot, now: datetime) -> bool:
        """Put a report into an inbox and end its job, both or neither. Returns whether it was still wanted."""
        with self._write() as connection:
            if not self._mine(connection, job):
                return False
            schedule = self._current(connection, job.schedule_id)
            problem = self._stale(schedule, job.kind, job.destination)
            if problem is not None or schedule is None:
                connection.execute(
                    "UPDATE jobs SET state = 'cancelled', reason = ?, finished = ?, lease = NULL WHERE key = ?",
                    (problem, now.timestamp(), job.key))
                return False
            connection.execute("INSERT OR REPLACE INTO reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                job.key[:32], job.schedule_id, job.destination, schedule.name, schedule.language, now.timestamp(),
                (now + timedelta(days=schedule.keep_days)).timestamp(), snapshot.digest,
                zlib.compress(snapshot.model_dump_json().encode("utf-8"))))
            connection.execute(
                "UPDATE jobs SET state = 'done', reason = '', finished = ?, lease = NULL WHERE key = ?", (now.timestamp(), job.key))
            if schedule.notify is not None:
                # One notice for each period, however many people get a report.
                seen = connection.execute(
                    "SELECT 1 FROM jobs WHERE schedule_id = ? AND kind = 'notice' AND destination = ? AND period = ?",
                    (job.schedule_id, schedule.notify, job.period.model_dump_json())).fetchone()
                if seen is None:
                    self._add(connection, schedule, job.period, job.due, "notice", schedule.notify, now)
            return True

    def sending(self, job: Job) -> bool:
        """Write down that a notice is about to leave. If the worker stops now, nobody knows whether it arrived."""
        with self._write() as connection:
            return connection.execute(
                "UPDATE jobs SET sending = 1 WHERE key = ? AND state = 'running' AND lease = ?", (job.key, job.lease)).rowcount == 1

    def end(self, job: Job, state: State, reason: str, now: datetime) -> None:
        with self._write() as connection:
            if self._mine(connection, job):
                connection.execute(
                    "UPDATE jobs SET state = ?, reason = ?, finished = ?, lease = NULL, sending = 0 WHERE key = ?",
                    (state, reason, now.timestamp(), job.key))

    def again(self, job: Job, reason: str, now: datetime, *, wait_s: float = 0.0) -> None:
        """Try a job once more later, or give up after the last attempt."""
        if job.attempts >= MOST_ATTEMPTS:
            self.end(job, "failed", reason, now)
            return
        wait = max(wait_s, BACKOFF_S[job.attempts - 1])
        with self._write() as connection:
            if self._mine(connection, job):
                connection.execute(
                    "UPDATE jobs SET state = 'waiting', reason = ?, next_at = ?, lease = NULL, sending = 0 WHERE key = ?",
                    (reason, now.timestamp() + wait, job.key))

    def retry(self, key: str, now: datetime) -> bool:
        """Start a failed job over. Nothing else can be started over, so nothing is delivered twice."""
        with self._write() as connection:
            return connection.execute(
                "UPDATE jobs SET state = 'waiting', attempts = 0, next_at = ?, finished = NULL WHERE key = ? AND state = 'failed'",
                (now.timestamp(), key)).rowcount == 1

    def jobs(self, schedule_id: str, limit: int = 50) -> list[Job]:
        """Return the newest jobs of a schedule."""
        return [_job(row) for row in self._read(
            "SELECT * FROM jobs WHERE schedule_id = ? ORDER BY due DESC, kind, destination LIMIT ?", (schedule_id, limit))]

    # ---------- Inboxes ----------

    def inbox(self, user_id: str | None, now: datetime) -> list[InboxEntry]:
        """Return what waits for one account, newest first. ``None`` is for the worker that cleans up."""
        rows = self._read(
            "SELECT report_id, schedule_id, user_id, name, language, created, expires, digest FROM reports "
            "WHERE (? IS NULL OR user_id = ?) AND expires > ? ORDER BY created DESC, report_id LIMIT ?",
            (user_id, user_id, now.timestamp(), -1 if user_id is None else 500))
        return [InboxEntry(
            row["report_id"], row["schedule_id"], row["user_id"], row["name"], row["language"], _time(row["created"]),
            _time(row["expires"]), row["digest"]) for row in rows]

    def report(self, report_id: str, user_id: str, now: datetime) -> ReportSnapshot | None:
        """Return the content of a report for its own reader, or nothing."""
        rows = self._read("SELECT body FROM reports WHERE report_id = ? AND user_id = ? AND expires > ?", (
            report_id, user_id, now.timestamp()))
        return ReportSnapshot.model_validate_json(zlib.decompress(rows[0]["body"])) if rows else None

    def remove(self, report_id: str) -> None:
        with self._write() as connection:
            connection.execute("DELETE FROM reports WHERE report_id = ?", (report_id,))

    def clean(self, now: datetime) -> bool:
        """Delete what expired. Returns whether a full look at the remaining reports is due, about once an hour."""
        with self._write() as connection:
            connection.execute("DELETE FROM reports WHERE expires <= ?", (now.timestamp(),))
            connection.execute("DELETE FROM jobs WHERE finished <= ?", ((now - timedelta(days=KEEP_HISTORY_DAYS)).timestamp(),))
            row = connection.execute("SELECT at FROM progress WHERE name = 'cleaned'").fetchone()
            if row is not None and 0 <= now.timestamp() - row["at"] < 3600:
                return False
            connection.execute(
                "INSERT INTO progress VALUES ('cleaned', ?) ON CONFLICT (name) DO UPDATE SET at = excluded.at", (now.timestamp(),))
            return True


__all__ = ["BACKOFF_S", "LEASE_S", "MOST_ATTEMPTS", "InboxEntry", "Job", "JobStore", "ScheduleConflict", "job_key"]
