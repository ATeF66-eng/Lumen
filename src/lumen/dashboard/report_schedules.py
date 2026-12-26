"""Who may plan reports for whom, and who may open a report that waits in an inbox."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission, permissions_for_role
from lumen.auth.service import AuthService
from lumen.config import Settings
from lumen.dashboard.report_worker import store_of
from lumen.dashboard.reports import ReportRefused, check_report
from lumen.reporting.jobs import InboxEntry, Job, JobStore, ScheduleConflict
from lumen.reporting.schedule import TIMING, Occurrence, Plan, Schedule, Status, upcoming
from lumen.reporting.snapshot import ReportSnapshot
from lumen.schemas import utcnow
from lumen.storage import Repository

MOST_SCHEDULES = 50


class ScheduleError(ValueError):
    """Something about a schedule is not possible, in words for the person."""


@dataclass(frozen=True)
class Reader:
    """Somebody who may get a report."""

    user_id: str
    name: str


class ReportSchedules:
    """The schedules one account may see and change."""

    def __init__(self, context: AuthContext, auth: AuthService, settings: Settings, store: JobStore, clock: Callable[[], datetime]) -> None:
        self._context, self._auth, self._settings, self._store, self._clock = context, auth, settings, store, clock

    @property
    def _all(self) -> bool:
        """Only somebody who manages accounts may choose what others get, and sees their schedules."""
        return self._context.can(Permission.USERS_READ)

    def readers(self) -> list[Reader]:
        """Return who can be chosen. Without the right to see accounts, that is only oneself."""
        if not self._all:
            assert self._context.user_id is not None
            return [Reader(self._context.user_id, self._context.display_name)]
        found: list[Reader] = []
        while page := self._auth.list_users(limit=200, offset=len(found)):
            found += [Reader(
                user.user_id if user.is_active and {Permission.RUNS_READ, Permission.EVENTS_READ} <= permissions_for_role(user.role) else "",
                f"{user.display_name} ({user.role.value})") for user in page]
        return sorted((item for item in found if item.user_id), key=lambda item: item.name.casefold())

    def chats(self) -> list[str]:
        """Return the chats an administrator allowed for notices. Chats for alerts are never among them."""
        return sorted(self._settings.report_notice_chats) if self._all else []

    def list(self) -> list[Schedule]:
        return sorted(
            (item for item in self._store.schedules() if self._mine(item)),
            key=lambda item: (item.status == "disabled", item.name.casefold(), item.schedule_id))

    def _mine(self, schedule: Schedule) -> bool:
        return self._all or (
            schedule.owner_id == self._context.user_id and set(schedule.recipients) <= {self._context.user_id})

    def _get(self, schedule_id: str) -> Schedule:
        found = self._store.schedule(schedule_id)
        if found is None or not self._mine(found):
            raise ScheduleError("This schedule does not exist, or it is not yours.")
        return found

    def _check(self, plan: Plan) -> None:
        if not set(plan.recipients) <= {item.user_id for item in self.readers()}:
            raise ScheduleError("One of these people cannot get reports.")
        if any(not self._context.can_access_camera(camera) for camera in plan.cameras or ()):
            raise ScheduleError("You may not see one of these cameras.")
        if plan.notify is not None and plan.notify not in self.chats():
            raise ScheduleError("Notices to this chat are not allowed.")

    def preview(self, plan: Plan, count: int = 3) -> tuple[Occurrence, ...]:
        """Return the next reports exactly as the worker will make them."""
        return upcoming(plan, self._clock(), count)

    def _store_next(self, plan: Plan, **changes: object) -> Schedule:
        body = {name: getattr(plan, name) for name in Plan.model_fields}
        schedule = Schedule(**{**body, "changed_at": self._clock(), "changed_by": self._context.actor_label, **changes})
        self._store.save(schedule)
        return schedule

    def create(self, plan: Plan) -> Schedule:
        self._check(plan)
        if sum(item.status != "disabled" for item in self._store.schedules()) >= MOST_SCHEDULES:
            raise ScheduleError(f"There are already {MOST_SCHEDULES} schedules.")
        return self._store_next(plan, schedule_id=uuid4().hex, revision=1, owner_id=self._context.user_id, after=self._clock())

    def change(self, schedule_id: str, revision: int, plan: Plan) -> Schedule:
        """Save a new revision. Whoever changes a schedule answers for it from then on."""
        old = self._get(schedule_id)
        self._check(plan)
        if old.status == "disabled":
            raise ScheduleError("This schedule has ended. Make a new one.")
        # Other times mean other periods. The ones that already passed are not made up for.
        moved = any(getattr(old, name) != getattr(plan, name) for name in TIMING)
        return self._store_next(
            plan, schedule_id=schedule_id, revision=revision + 1, owner_id=self._context.user_id, status=old.status,
            after=self._clock() if moved else old.after)

    def set_status(self, schedule_id: str, revision: int, status: Status) -> Schedule:
        """Pause, resume, or end a schedule. What became due during a pause is not made afterwards."""
        old = self._get(schedule_id)
        if old.status == "disabled":
            raise ScheduleError("This schedule has ended. Make a new one.")
        resumed = old.status == "paused" and status == "active"
        return self._store_next(
            old, schedule_id=schedule_id, revision=revision + 1, owner_id=old.owner_id, status=status,
            after=self._clock() if resumed else old.after)

    def jobs(self, schedule_id: str) -> list[Job]:
        return self._store.jobs(self._get(schedule_id).schedule_id)

    def retry(self, schedule_id: str, key: str) -> None:
        """Start a failed job over. The worker checks everybody again."""
        if self._get(schedule_id).status != "active":
            raise ScheduleError("Only a running schedule can try again.")
        if key not in {job.key for job in self.jobs(schedule_id)} or not self._store.retry(key, self._clock()):
            raise ScheduleError("Only a failed report can be tried again.")


def authorized_report_schedules(
    context: AuthContext, auth: AuthService | None, settings: Settings, *, clock: Callable[[], datetime] = utcnow,
) -> ReportSchedules:
    """Return the schedules for one account, or refuse."""
    context.require(Permission.REPORTS_SCHEDULE)
    if settings.is_public_demo or auth is None or context.user_id is None:
        raise AuthorizationError(Permission.REPORTS_SCHEDULE, "Schedules need personal accounts.")
    return ReportSchedules(context, auth, settings, store_of(settings), clock)


class ReportInbox:
    """The reports that wait for one account."""

    def __init__(self, context: AuthContext, repository: Repository, settings: Settings, store: JobStore, clock: Callable[[], datetime]) -> None:
        assert context.user_id is not None
        self._user_id, self._context, self._repository = context.user_id, context, repository
        self._settings, self._store, self._clock = settings, store, clock

    def entries(self) -> list[InboxEntry]:
        return self._store.inbox(self._user_id, self._clock())

    def open(self, report_id: str) -> ReportSnapshot:
        """Return a report if its reader may still have it. If not, it is deleted."""
        snapshot = self._store.report(report_id, self._user_id, self._clock())
        if snapshot is None:
            raise ReportRefused("no_right", "This report expired or is not yours.")
        try:
            check_report(self._context, self._repository, snapshot, settings=self._settings)
        except ReportRefused:
            self._store.remove(report_id)
            raise
        return snapshot


def authorized_report_inbox(
    context: AuthContext, repository: Repository, settings: Settings, *, clock: Callable[[], datetime] = utcnow,
) -> ReportInbox:
    """Return the inbox of one account, or refuse."""
    context.require(Permission.RUNS_READ)
    context.require(Permission.EVENTS_READ)
    if settings.is_public_demo or context.user_id is None:
        raise AuthorizationError(Permission.EVENTS_READ, "An inbox needs a personal account.")
    return ReportInbox(context, repository, settings, store_of(settings), clock)


__all__ = [
    "MOST_SCHEDULES", "Reader", "ReportInbox", "ReportSchedules", "ScheduleConflict", "ScheduleError",
    "authorized_report_inbox", "authorized_report_schedules",
]
