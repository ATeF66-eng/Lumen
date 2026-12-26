"""Make the reports that are due, and put them into inboxes. ``lumen report-worker`` runs it, never a page.

Nothing decided earlier is trusted: the person who ordered a report and the person who gets it are both checked again, with
their cameras of this moment, before a report is made and right before it is delivered.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from lumen.alerts import AlertError, telegram
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.auth.service import AuthService
from lumen.config import Settings
from lumen.dashboard.reports import ReportRefused, ReportRequest, check_report, make_report
from lumen.reporting.jobs import Job, JobStore
from lumen.reporting.schedule import Schedule
from lumen.reporting.words import Language
from lumen.schemas import utcnow
from lumen.storage import Repository

logger = logging.getLogger(__name__)
_MOST_JOBS = 200
#: Says only that there is something. Names, numbers, and addresses stay in Lumen.
NOTICE: dict[Language, str] = {
    "en": "A scheduled Lumen report is ready. Sign in to Lumen to read it.",
    "ar": "تقرير Lumen المجدول جاهز. سجّل الدخول إلى Lumen لقراءته.",
}


def store_of(settings: Settings) -> JobStore:
    """Where the schedules of this installation are."""
    return JobStore(settings.effective_output_dir / "report-schedules")


# ---------- Notices ----------


class NoticeError(RuntimeError):
    """A notice did not arrive, or nobody knows. ``outcome`` says what may be done next."""

    def __init__(self, outcome: str, reason: str, retry_after: float = 0.0) -> None:
        #: "retry" (surely not sent), "refused" (will never work), or "unknown" (may have arrived).
        self.outcome, self.reason, self.retry_after = outcome, reason, retry_after
        super().__init__(reason)


class Transport(Protocol):
    def __call__(self, chat_id: int, text: str) -> None:
        """Send one text, or raise :class:`NoticeError`."""


def telegram_transport(settings: Settings) -> Transport:
    """Send with the bot of the installation, to a chat that was allowed for reports by name."""

    def send(chat_id: int, text: str) -> None:
        client = telegram(settings)
        if client is None:
            raise NoticeError("refused", "no_bot")
        try:
            client.send(chat_id, text)
        except AlertError as exc:
            cause = type(exc.__context__).__name__ if exc.__context__ is not None else ""
            if exc.retry_after is None:
                raise NoticeError("refused", "chat_refused") from None
            # Without a connection nothing left. After any other break the message may have arrived.
            if cause and cause not in {"ConnectError", "ConnectTimeout"}:
                raise NoticeError("unknown", "no_answer") from None
            raise NoticeError("retry", "not_reached", exc.retry_after) from None

    return send


# ---------- One tick ----------


@dataclass
class Tick:
    """What one round of the worker did."""

    enabled: bool = True
    planned: int = 0
    results: Counter[str] = field(default_factory=Counter)
    removed: int = 0

    def lines(self) -> list[str]:
        if not self.enabled:
            return ["Report schedules are off. Set LUMEN_REPORT_SCHEDULES=true."]
        found = ", ".join(f"{count} {name}" for name, count in sorted(self.results.items())) or "nothing to do"
        return [f"{self.planned} new period(s); {found}; {self.removed} report(s) removed"]


class _Refused(Exception):
    """A job that will never work the way things are now."""


def _owner(auth: AuthService, schedule: Schedule, reader: str) -> AuthContext:
    owner = auth.account_context(schedule.owner_id)
    if owner is None or not owner.can(Permission.REPORTS_SCHEDULE):
        raise _Refused("owner_lost_right")
    if reader != owner.user_id and not owner.can(Permission.USERS_READ):
        # Only somebody who manages accounts may choose what others get.
        raise _Refused("owner_lost_right")
    return owner


def _cameras(schedule: Schedule, owner: AuthContext, reader: AuthContext) -> tuple[str, ...] | None:
    """Return the cameras all three allow: the schedule, its owner, and the reader."""
    limits = [frozenset(item) for item in (schedule.cameras, owner.camera_scope, reader.camera_scope) if item is not None]
    if not limits:
        return None
    left = frozenset.intersection(*limits)
    if not left:
        raise _Refused("no_camera_left")
    return tuple(sorted(left))


class Worker:
    """Everything one round needs, with a clock and a transport that tests can replace."""

    def __init__(
        self, repository: Repository, auth: AuthService, settings: Settings, *, store: JobStore | None = None,
        transport: Transport | None = None, clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._repository, self._auth, self._settings, self._clock = repository, auth, settings, clock
        self._store = store or store_of(settings)
        self._transport = transport or telegram_transport(settings)

    def tick(self) -> Tick:
        """Plan what became due, do every open job once, and clean up. Safe to stop and to start again at any point."""
        if not self._settings.report_schedules or self._settings.is_public_demo:
            return Tick(enabled=False)
        result = Tick(planned=self._store.plan(self._clock()))
        for _ in range(_MOST_JOBS):
            claimed = self._store.claim(self._clock())
            if claimed is None:
                break
            result.results[self._do(*claimed)] += 1
        result.removed = self._clean()
        return result

    def _do(self, job: Job, schedule: Schedule) -> str:
        try:
            return self._report(job, schedule) if job.kind == "inbox" else self._notice(job, schedule)
        except _Refused as problem:
            self._store.end(job, "failed", str(problem), self._clock())
            return "failed"
        except ReportRefused as problem:
            self._store.end(job, "failed", problem.code, self._clock())
            return "failed"
        except Exception as problem:
            # Only the kind of the problem. Its text can hold paths and names.
            logger.warning("a scheduled report was not made: %s", type(problem).__name__)
            self._store.again(job, "could_not_be_made", self._clock())
            return "to try again"

    def _report(self, job: Job, schedule: Schedule) -> str:
        reader, cameras = self._scope(job, schedule)
        # The report knows what was known when it became due, so a second attempt gives the same report.
        snapshot = make_report(
            reader, self._repository, ReportRequest(period=job.period, cameras=cameras), cutoff=job.due, settings=self._settings)
        # Making it took time. Somebody may have lost a camera meanwhile.
        reader, now_allowed = self._scope(job, schedule)
        if cameras != now_allowed:
            raise _Refused("cameras_changed")
        check_report(reader, self._repository, snapshot, settings=self._settings)
        return "delivered" if self._store.deliver(job, snapshot, self._clock()) else "cancelled"

    def _scope(self, job: Job, schedule: Schedule) -> tuple[AuthContext, tuple[str, ...] | None]:
        owner = _owner(self._auth, schedule, job.destination)
        reader = self._auth.account_context(job.destination)
        if reader is None or not all(reader.can(item) for item in (Permission.RUNS_READ, Permission.EVENTS_READ)):
            raise _Refused("recipient_lost_right")
        return reader, _cameras(schedule, owner, reader)

    def _notice(self, job: Job, schedule: Schedule) -> str:
        owner = self._auth.account_context(schedule.owner_id)
        if owner is None or not owner.can(Permission.REPORTS_SCHEDULE) or not owner.can(Permission.USERS_READ):
            raise _Refused("owner_lost_right")
        chat = self._settings.report_notice_chats.get(job.destination)
        if chat is None:
            raise _Refused("chat_not_allowed")
        if not self._store.sending(job):
            return "cancelled"
        try:
            self._transport(chat, NOTICE[schedule.language])
        except NoticeError as problem:
            if problem.outcome == "retry":
                self._store.again(job, problem.reason, self._clock(), wait_s=problem.retry_after)
                return "to try again"
            state = "unknown" if problem.outcome == "unknown" else "failed"
            self._store.end(job, state, problem.reason, self._clock())
            return state
        except Exception as problem:
            logger.warning("a notice may not have arrived: %s", type(problem).__name__)
            self._store.end(job, "unknown", "no_answer", self._clock())
            return "unknown"
        self._store.end(job, "done", "", self._clock())
        return "notified"

    def _clean(self) -> int:
        """Remove expired reports, and about once an hour those whose reader or source is gone."""
        now, removed = self._clock(), 0
        if not self._store.clean(now):
            return 0
        for entry in self._store.inbox(None, now):
            reader = self._auth.account_context(entry.user_id)
            snapshot = self._store.report(entry.report_id, entry.user_id, now)
            try:
                if reader is None or snapshot is None:
                    raise ReportRefused("no_right", "This account is gone.")
                check_report(reader, self._repository, snapshot, settings=self._settings)
            except ReportRefused:
                self._store.remove(entry.report_id)
                removed += 1
        return removed


def dry_run(repository: Repository, auth: AuthService, settings: Settings, at: datetime) -> tuple[Tick, list[str]]:
    """Do one round as if it was another time, on a copy. Nothing is sent, and nothing of it stays."""
    notices: list[str] = []
    with TemporaryDirectory(prefix="lumen-reports-") as folder:
        store = store_of(settings).copy_to(Path(folder))
        worker = Worker(
            repository, auth, settings.model_copy(update={"report_schedules": True}), store=store, clock=lambda: at,
            transport=lambda _chat, text: notices.append(text))
        result = worker.tick()
        lines = result.lines()
        for schedule in store.schedules():
            lines += [f"{schedule.name}: {job.period.start_local:%Y-%m-%d %H:%M} {job.kind} {job.state} {job.reason}".rstrip()
                      for job in store.jobs(schedule.schedule_id) if job.finished == at or job.state == "waiting"]
    return result, [*lines, *(f"Would send: {text}" for text in notices)]


__all__ = ["NOTICE", "NoticeError", "Tick", "Transport", "Worker", "dry_run", "store_of", "telegram_transport"]
