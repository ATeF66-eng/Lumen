"""Worker register: permanent worker IDs, printed tag codes, and links to safety events.

Names live only in this register. Videos, JSONL artifacts, and events carry the worker ID. IDs and
tag codes are never issued twice, so an old recording cannot point to a different person later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from lumen.schemas import Event, WorkerIdentity, utcnow
from lumen.storage.db import Database, ReadOnlyError, StorageError
from lumen.storage.models import AuditRow, EventRow, EventWorkerRow, WorkerRow, WorkerTagRow

#: Distinct printable codes in the tag dictionary used by ``lumen.perception.worker_id``.
TAG_CAPACITY = 250
ERASED_NAME = "Erased"
_NAME_MAX_LENGTH = 128
_NUMBER_MAX_LENGTH = 64

IdentitySource = Literal["tag", "reviewer"]


class WorkerError(StorageError):
    """Raised when a worker register change is invalid."""


@dataclass(frozen=True)
class Worker:
    """One registered worker and the tag currently in use."""

    worker_id: str
    name: str
    employee_number: str | None
    is_active: bool
    is_erased: bool
    tag_code: int | None
    created_at: str


@dataclass(frozen=True)
class EventWorker:
    """The worker linked to an event and where that link came from."""

    worker_id: str
    name: str
    source: IdentitySource
    updated_by: str
    updated_at: str


def link_event(session: Session, event: Event) -> None:
    """Store the automatic link of a new event, when its worker is still registered."""
    identity: WorkerIdentity | None = event.worker
    if identity is None:
        return
    worker = session.get(WorkerRow, identity.worker_id)
    if worker is None or worker.is_erased:
        return
    session.flush()  # The event row must exist before the link refers to it.
    session.add(EventWorkerRow(
        event_id=event.event_id, worker_id=worker.worker_id, source="tag", updated_by="lumen",
        updated_at=utcnow().isoformat(),
    ))


def _clean(value: str | None, limit: int, label: str) -> str | None:
    text = " ".join((value or "").split())
    if len(text) > limit:
        raise WorkerError(f"{label} must be at most {limit} characters")
    if not text.isprintable():
        raise WorkerError(f"{label} contains unsupported characters")
    return text or None


class WorkerRegister:
    """Create, tag, deactivate, and erase workers. Every change is audited without names."""

    def __init__(self, database: Database, *, read_only: bool = False) -> None:
        self._database = database
        self._read_only = read_only

    def _write(self, operation: str):
        if self._read_only:
            raise ReadOnlyError(f"{operation} is not allowed on a read-only repository")
        return self._database.write_session()

    @staticmethod
    def _audit(session: Session, action: str, actor: str, **values: object) -> None:
        session.add(AuditRow(
            action=action, actor=actor[:64], created_at=utcnow().isoformat(),
            new_value=json.dumps(values, sort_keys=True),
        ))

    @staticmethod
    def _require(session: Session, worker_id: str) -> WorkerRow:
        row = session.get(WorkerRow, worker_id)
        if row is None or row.is_erased:
            raise WorkerError(f"worker not found: {worker_id}")
        return row

    @staticmethod
    def _issue_tag(session: Session, worker_id: str, actor: str) -> int:
        """Retire the current tag and issue the next unused code."""
        now = utcnow().isoformat()
        for tag in session.scalars(
            select(WorkerTagRow).where(
                WorkerTagRow.worker_id == worker_id, WorkerTagRow.retired_at.is_(None)
            )
        ):
            tag.retired_at = now
        highest = session.scalar(select(func.max(WorkerTagRow.tag_code)))
        code = 0 if highest is None else int(highest) + 1
        if code >= TAG_CAPACITY:
            raise WorkerError(f"all {TAG_CAPACITY} tag codes have been issued")
        session.add(WorkerTagRow(tag_code=code, worker_id=worker_id, issued_at=now, issued_by=actor[:64]))
        session.flush()
        return code

    def add(self, name: str, *, employee_number: str | None = None, actor: str) -> Worker:
        """Register a worker with the next ID and a new tag."""
        clean_name = _clean(name, _NAME_MAX_LENGTH, "name")
        number = _clean(employee_number, _NUMBER_MAX_LENGTH, "employee number")
        if clean_name is None:
            raise WorkerError("a worker name is required")
        with self._write("add_worker") as session:
            if number is not None and session.scalar(
                select(WorkerRow.worker_id).where(WorkerRow.employee_number == number)
            ):
                raise WorkerError("that employee number is already registered")
            count = session.scalar(select(func.max(WorkerRow.number))) or 0
            now = utcnow().isoformat()
            row = WorkerRow(
                worker_id=f"W-{count + 1:03d}", number=count + 1, name=clean_name,
                employee_number=number, is_active=True, is_erased=False, created_at=now, updated_at=now,
            )
            session.add(row)
            session.flush()
            code = self._issue_tag(session, row.worker_id, actor)
            self._audit(session, "worker_add", actor, worker_id=row.worker_id, tag_code=code)
            worker_id = row.worker_id
        worker = self.get(worker_id)
        assert worker is not None
        return worker

    def replace_tag(self, worker_id: str, *, actor: str) -> int:
        """Retire a lost or damaged tag for good and issue a new code."""
        with self._write("replace_tag") as session:
            if not self._require(session, worker_id).is_active:
                raise WorkerError("activate the worker before issuing a tag")
            code = self._issue_tag(session, worker_id, actor)
            self._audit(session, "worker_tag", actor, worker_id=worker_id, tag_code=code)
        return code

    def set_active(self, worker_id: str, active: bool, *, actor: str) -> None:
        """Stop or resume recognizing a worker. Past events keep their link."""
        with self._write("set_worker_active") as session:
            row = self._require(session, worker_id)
            row.is_active, row.updated_at = active, utcnow().isoformat()
            self._audit(session, "worker_active", actor, worker_id=worker_id, active=active)

    def erase(self, worker_id: str, *, actor: str) -> int:
        """Remove a worker's name, number, and event links for good. The ID is never reused."""
        with self._write("erase_worker") as session:
            row = self._require(session, worker_id)
            links = session.scalar(
                select(func.count()).select_from(EventWorkerRow).where(
                    EventWorkerRow.worker_id == worker_id
                )
            ) or 0
            session.execute(delete(EventWorkerRow).where(EventWorkerRow.worker_id == worker_id))
            now = utcnow().isoformat()
            for tag in session.scalars(
                select(WorkerTagRow).where(
                    WorkerTagRow.worker_id == worker_id, WorkerTagRow.retired_at.is_(None)
                )
            ):
                tag.retired_at = now
            row.name, row.employee_number = ERASED_NAME, None
            row.is_active, row.is_erased, row.updated_at = False, True, now
            self._audit(session, "worker_erase", actor, worker_id=worker_id, unlinked_events=int(links))
        return int(links)

    def list(self, *, include_erased: bool = False) -> list[Worker]:
        """Return workers in ID order."""
        with self._database.session() as session:
            statement = select(WorkerRow).order_by(WorkerRow.number)
            if not include_erased:
                statement = statement.where(WorkerRow.is_erased.is_(False))
            tags = {
                row.worker_id: row.tag_code
                for row in session.scalars(
                    select(WorkerTagRow).where(WorkerTagRow.retired_at.is_(None))
                )
            }
            return [self._model(row, tags.get(row.worker_id)) for row in session.scalars(statement)]

    def get(self, worker_id: str) -> Worker | None:
        """Return one worker who has not been erased."""
        return next((item for item in self.list() if item.worker_id == worker_id), None)

    def active_tags(self) -> dict[int, str]:
        """Map each tag code in use to its worker ID."""
        return {
            worker.tag_code: worker.worker_id
            for worker in self.list()
            if worker.is_active and worker.tag_code is not None
        }

    def for_event(self, event_id: str) -> EventWorker | None:
        """Return the worker linked to an event."""
        with self._database.session() as session:
            link = session.get(EventWorkerRow, event_id)
            worker = session.get(WorkerRow, link.worker_id) if link is not None else None
            if link is None or worker is None:
                return None
            return EventWorker(
                worker_id=worker.worker_id, name=worker.name, source=link.source,  # type: ignore[arg-type]
                updated_by=link.updated_by, updated_at=link.updated_at,
            )

    def correct_event(self, event_id: str, worker_id: str | None, *, note: str, actor: str) -> None:
        """Record a reviewer's identification, or ``None`` for unknown, with an audit entry."""
        reason = _clean(note, 2000, "reason")
        if reason is None:
            raise WorkerError("a reason is required")
        with self._write("correct_event_worker") as session:
            event = session.get(EventRow, event_id)
            if event is None:
                raise WorkerError(f"event not found: {event_id}")
            if worker_id is not None:
                self._require(session, worker_id)
            link = session.get(EventWorkerRow, event_id)
            previous = link.worker_id if link is not None else None
            if previous == worker_id:
                raise WorkerError("the event already has that identity")
            now = utcnow().isoformat()
            if link is not None:
                session.delete(link)
                session.flush()
            if worker_id is not None:
                session.add(EventWorkerRow(
                    event_id=event_id, worker_id=worker_id, source="reviewer",
                    updated_by=actor[:64], updated_at=now,
                ))
            session.add(AuditRow(
                event_id=event_id, run_id=event.run_id, action="worker_correct", note=reason,
                actor=actor[:64], created_at=now, previous_value=json.dumps({"worker_id": previous}),
                new_value=json.dumps({"worker_id": worker_id}),
            ))

    @staticmethod
    def _model(row: WorkerRow, tag_code: int | None) -> Worker:
        return Worker(
            worker_id=row.worker_id, name=row.name, employee_number=row.employee_number,
            is_active=row.is_active, is_erased=row.is_erased, tag_code=tag_code,
            created_at=row.created_at,
        )
