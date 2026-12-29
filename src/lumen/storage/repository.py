"""Shared repository for runs, events, clips, reviews, and purge.

The pipeline writes through this layer; the FastAPI app and the M5 dashboard read through it.
SQLite is the default. PostgreSQL is selected with ``DATABASE_URL`` / ``LUMEN_DATABASE_URL``.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from stat import S_ISREG
from typing import Any, Literal

from sqlalchemy import and_, delete, func, or_, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from lumen.config import (
    _SYSTEM_SYMLINK_STOP_PARENTS,
    _has_parent_traversal,
    _has_user_symlink_component,
    _unnormalized_absolute,
)
from lumen.schemas import (
    DISMISSAL_REASONS,
    AuditEntry,
    DismissalReason,
    Event,
    EventType,
    MachineStateRecord,
    ReviewStatus,
    RunManifest,
    RunStatus,
    WorkerAliasBinding,
    utcnow,
)
from lumen.storage.db import Database, ReadOnlyError, StorageError
from lumen.storage.models import (
    AuditRow,
    ClipRow,
    EventRow,
    EventWorkerRow,
    EvidenceDeletionOutboxRow,
    LiveEventReceiptRow,
    LiveRunRow,
    MachineStateRow,
    RunRow,
    WorkerAliasRow,
)
from lumen.storage.workers import EventWorker, WorkerRegister, link_event

logger = logging.getLogger(__name__)


class DuplicateRunError(StorageError):
    """Raised when a run id already exists and replacement was not requested."""


class EventNotFoundError(StorageError):
    """Raised when an event id does not exist."""


class InvalidReviewError(StorageError):
    """Raised when a review decision or its rationale is invalid."""


REVIEW_NOTE_MAX_LENGTH = 2000


@dataclass(frozen=True)
class SearchWord:
    """One typed word and everything it can mean. An observation fits if at least one meaning does."""

    text: str
    event_types: tuple[EventType, ...] = ()
    statuses: tuple[ReviewStatus, ...] = ()
    start: datetime | None = None
    before: datetime | None = None


@dataclass(frozen=True)
class EventFilter:
    """Filters for listing candidate events."""

    date: date | None = None
    camera_id: str | None = None
    zone_id: str | None = None
    event_type: EventType | None = None
    review_status: ReviewStatus | None = None
    run_id: str | None = None
    limit: int = 100
    offset: int = 0
    rule_id: str | None = None
    #: Half-open ranges of real time. Events without a real time never match them.
    start_from: datetime | None = None
    start_before: datetime | None = None
    reviewed_from: datetime | None = None
    reviewed_before: datetime | None = None
    #: Every word must fit.
    words: tuple[SearchWord, ...] = ()


@dataclass(frozen=True)
class EventCursor:
    """Stable sort position for a candidate queue page."""

    start_timestamp: str | None
    created_at: str
    event_id: str

    @classmethod
    def from_row(cls, row: EventRow) -> EventCursor:
        return cls(row.start_timestamp, row.created_at, row.event_id)

    def after(self) -> ColumnElement[bool]:
        """Match positions strictly after this cursor in the review sort order."""
        tie = or_(
            EventRow.created_at < self.created_at,
            and_(EventRow.created_at == self.created_at, EventRow.event_id > self.event_id),
        )
        if self.start_timestamp is None:
            return and_(EventRow.start_timestamp.is_(None), tie)
        return or_(
            EventRow.start_timestamp < self.start_timestamp,
            EventRow.start_timestamp.is_(None),
            and_(EventRow.start_timestamp == self.start_timestamp, tie),
        )


@dataclass(frozen=True)
class EventPage:
    events: list[Event]
    total: int
    next_cursor: EventCursor | None


@dataclass(frozen=True)
class StoredRun:
    """A persisted run manifest and its output root."""

    manifest: RunManifest
    output_dir: Path


@dataclass(frozen=True)
class StoredClip:
    """A persisted evidence clip and the run root used to resolve its relative path."""

    clip_id: str
    event_id: str
    run_id: str
    path: str
    output_dir: Path


@dataclass(frozen=True)
class PurgeResult:
    """Counts from a purge or purge dry run."""

    events: int
    clips: int
    keyframes: int
    missing_files: int
    unsafe_paths: int
    dry_run: bool
    cutoff: datetime


@dataclass(frozen=True)
class EvidenceDeletionOutboxEntry:
    """One transactional outbox entry tracking a pending or completed evidence deletion."""

    outbox_id: int
    event_id: str
    run_id: str
    run_output_dir: str
    relative_path: str
    status: str
    attempts: int
    last_error: str | None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None


@dataclass(frozen=True)
class EvidenceReconciliationResult:
    """Counts from processing the evidence deletion outbox."""

    processed: int
    deleted: int
    missing_files: int
    failed: int
    skipped_referenced: int
    skipped_unsafe: int


@dataclass(frozen=True)
class RunArtifactPurgeResult:
    """Run files found in preview or removed during an apply."""

    files: tuple[Path, ...]
    skipped: tuple[str, ...]
    errors: tuple[str, ...]
    cutoff: datetime


@dataclass(frozen=True)
class WorkflowTestPurgeResult:
    """The records and files targeted by an exact workflow test purge."""

    events: int
    clips: int
    files: tuple[Path, ...]
    shared_source: bool
    reconciliation: EvidenceReconciliationResult | None


_RUN_ARTIFACT_NAMES = {
    "annotated_video": "annotated.mp4",
    "detections": "detections.jsonl",
    "events": "events.jsonl",
    "features": "features.jsonl",
    "frames": "frames.jsonl",
}
_WORKFLOW_TEST_OUTPUTS = {
    **_RUN_ARTIFACT_NAMES,
    "config": "config.yaml",
    "manifest": "manifest.json",
    "clips": "clips",
    "keyframes": "keyframes",
}


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(UTC).isoformat()


def _parse_iso(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _json_dump(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _json_load(value: str | None) -> Any:
    if value is None:
        return None
    return json.loads(value)


class _UnsafeEvidencePathError(ValueError):
    """Raised when an evidence root or relative path violates confinement or symlink rules."""


def _safe_path(root: Path, relative: str) -> Path | None:
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        return None
    if "\x00" in str(root) or "\\" in relative or ":" in relative:
        return None
    candidate = Path(relative)
    if candidate.is_absolute() or relative.startswith("/") or ".." in candidate.parts:
        return None
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        return None
    return resolved


def _validate_unnormalized_root(raw_root_str: str) -> Path:
    if not isinstance(raw_root_str, str) or not raw_root_str.strip() or "\x00" in raw_root_str:
        raise _UnsafeEvidencePathError("malformed run output directory")
    raw_root = Path(raw_root_str)
    if not raw_root.is_absolute():
        raise _UnsafeEvidencePathError("run output directory must be absolute")
    if _has_parent_traversal(raw_root):
        raise _UnsafeEvidencePathError("run output directory must not contain '..' traversal")
    if raw_root.is_symlink() or _has_user_symlink_component(raw_root):
        raise _UnsafeEvidencePathError("run output directory or ancestor must not be a symlink")
    return raw_root


def _validate_relative_evidence_path(relative_path: str) -> tuple[str, ...]:
    if not isinstance(relative_path, str) or not relative_path or "\x00" in relative_path:
        raise _UnsafeEvidencePathError("malformed or null-byte evidence path")
    if relative_path.startswith(("/", "\\")) or "\\" in relative_path or ":" in relative_path:
        raise _UnsafeEvidencePathError("evidence path must be a relative POSIX path")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise _UnsafeEvidencePathError("evidence path must be relative")
    parts = candidate.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise _UnsafeEvidencePathError("evidence path contains unsafe traversal component")
    return parts


def _open_dir_nofollow_existing(directory: Path) -> int:
    """Open an existing directory without traversing any user-controlled symlinks."""
    unnormalized = _unnormalized_absolute(directory)
    if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
        raise _UnsafeEvidencePathError("directory or ancestor must not be a symlink")
    if _has_parent_traversal(directory):
        raise _UnsafeEvidencePathError("directory path must not contain '..' traversal")

    stop_dirs = {
        *_SYSTEM_SYMLINK_STOP_PARENTS,
        Path(tempfile.gettempdir()),
        Path(tempfile.gettempdir()).resolve(),
    }
    anchor = Path(unnormalized.anchor or "/")
    remaining_parts: list[str] = []
    for candidate in (unnormalized, *unnormalized.parents):
        if candidate in stop_dirs and candidate.exists():
            anchor = candidate
            remaining_parts = list(unnormalized.relative_to(anchor).parts)
            break
    else:
        remaining_parts = [part for part in unnormalized.parts if part not in {"", unnormalized.anchor}]

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    if anchor not in stop_dirs:
        dir_flags |= getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open(anchor, dir_flags)
    nofollow_dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        for part in remaining_parts:
            if part in {"", ".", ".."}:
                raise _UnsafeEvidencePathError("unsafe traversal component")
            try:
                child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                raise
            except OSError as exc:
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise _UnsafeEvidencePathError(
                        "evidence directory component must not be a symlink or non-directory"
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = child_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _safe_canonical_evidence_target(run_output_dir: str, relative_path: str) -> Path:
    """Validate root and relative path without following symlinks, returning canonical target."""
    raw_root = _validate_unnormalized_root(run_output_dir)
    parts = _validate_relative_evidence_path(relative_path)
    cur = raw_root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise _UnsafeEvidencePathError("evidence path component must not be a symlink")
    resolved_root = raw_root.resolve()
    resolved_target = (resolved_root / Path(*parts)).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise _UnsafeEvidencePathError("evidence path escaped run output directory")
    return resolved_target


def _safe_unlink_evidence(run_output_dir: str, relative_path: str) -> Literal["deleted", "missing"]:
    """Unlink a confined regular evidence file using ``dir_fd`` and ``O_NOFOLLOW``."""
    raw_root = _validate_unnormalized_root(run_output_dir)
    parts = _validate_relative_evidence_path(relative_path)
    if os.name == "nt":
        from lumen.storage.windows_paths import unlink_regular_file

        confined_path = _safe_canonical_evidence_target(run_output_dir, relative_path)
        if confined_path != raw_root / Path(*parts):
            raise _UnsafeEvidencePathError("evidence path must not contain a reparse point")
        try:
            unlink_regular_file(confined_path)
        except FileNotFoundError:
            return "missing"
        except ValueError as exc:
            raise _UnsafeEvidencePathError(str(exc)) from exc
        return "deleted"
    try:
        cur_fd = _open_dir_nofollow_existing(raw_root)
    except FileNotFoundError:
        return "missing"

    nofollow_dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        for part in parts[:-1]:
            try:
                child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                return "missing"
            except OSError as exc:
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise _UnsafeEvidencePathError(
                        "evidence parent component must not be a symlink or non-directory"
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = child_fd

        leaf = parts[-1]
        try:
            st = os.lstat(leaf, dir_fd=cur_fd)
        except FileNotFoundError:
            return "missing"
        if stat.S_ISLNK(st.st_mode):
            raise _UnsafeEvidencePathError("refusing to unlink symlinked evidence file")
        if not stat.S_ISREG(st.st_mode):
            raise _UnsafeEvidencePathError("evidence target is not a regular file")
        try:
            os.unlink(leaf, dir_fd=cur_fd)
        except FileNotFoundError:
            return "missing"
        return "deleted"
    finally:
        os.close(cur_fd)


def _review_value(event: Event) -> dict[str, Any]:
    return {
        "review_status": event.review_status.value,
        "review_note": event.review_note,
        "dismissal_reason": event.dismissal_reason,
        "reviewed_at": _iso(event.reviewed_at),
    }


def _event_row(event: Event) -> EventRow:
    return EventRow(
        event_id=event.event_id,
        run_id=event.run_id,
        camera_id=event.camera_id,
        event_type=event.event_type.value,
        event_status=event.event_status.value,
        track_id=event.track_id,
        zone_id=event.zone_id,
        workstation_id=event.workstation_id,
        start_video_time_s=event.start_video_time_s,
        end_video_time_s=event.end_video_time_s,
        start_timestamp=_iso(event.start_timestamp),
        end_timestamp=_iso(event.end_timestamp),
        timestamp_source=event.timestamp_source.value,
        confidence=event.confidence,
        confidence_basis=event.confidence_basis,
        rule_id=event.rule_id,
        rule_version=event.rule_version,
        review_status=event.review_status.value,
        review_note=event.review_note,
        reviewed_at=_iso(event.reviewed_at),
        created_at=_iso(event.created_at) or _iso(utcnow()),
        event_json=event.model_dump_json(),
    )


def _clip_row(event: Event, created_at: str) -> ClipRow:
    evidence = event.evidence
    if evidence.clip_path is None:  # pragma: no cover - guarded by caller
        raise ValueError("cannot create a clip row without a clip path")
    return ClipRow(
        clip_id=event.event_id,
        event_id=event.event_id,
        run_id=event.run_id,
        path=evidence.clip_path,
        start_frame=evidence.start_frame,
        end_frame=evidence.end_frame,
        frame_count=evidence.frame_count or 0,
        bbox_json=_json_dump(list(evidence.bbox) if evidence.bbox is not None else None),
        notes_json=_json_dump(evidence.notes) or "[]",
        created_at=created_at,
    )


def _audit_model(row: AuditRow) -> AuditEntry:
    created_at = _parse_iso(row.created_at) or utcnow()
    return AuditEntry(
        audit_id=row.audit_id,
        event_id=row.event_id,
        run_id=row.run_id,
        action=row.action,
        previous_value=_json_load(row.previous_value),
        new_value=_json_load(row.new_value),
        note=row.note,
        actor=row.actor,
        created_at=created_at,
    )


_EVENT_ORDER = (
    EventRow.start_timestamp.desc().nullslast(),
    EventRow.created_at.desc(),
    EventRow.event_id,
)


class Repository:
    """Persistence operations shared by the pipeline, API, and dashboard."""

    def __init__(
        self, database: Database, *, read_only: bool | None = None,
        camera_scope: frozenset[str] | None = None,
    ) -> None:
        """Wrap a database engine. Call :meth:`initialize` before use."""
        self._database = database
        self._camera_scope = camera_scope
        self.read_only = database.read_only if read_only is None else (database.read_only or bool(read_only))

    @classmethod
    def from_url(
        cls,
        database_url: str,
        *,
        read_only: bool = False,
        sqlite_creator: Callable[[], object] | None = None,
        sqlite_journal_mode: Literal["WAL", "DELETE"] | None = None,
    ) -> Repository:
        """Create a repository from a SQLAlchemy database URL."""
        return cls(
            Database(
                database_url,
                read_only=read_only,
                sqlite_creator=sqlite_creator,
                sqlite_journal_mode=sqlite_journal_mode,
            )
        )

    @property
    def database_url(self) -> str:
        """The configured SQLAlchemy URL."""
        return self._database.database_url

    @property
    def database(self) -> Database:
        """The underlying database handle."""
        return self._database

    def _ensure_writable(self, operation: str) -> None:
        if self.read_only:
            raise ReadOnlyError(
                f"{operation} is disabled for the read-only public demonstration repository"
            )

    def initialize(self) -> None:
        """Create missing tables. Safe to call repeatedly."""
        self._ensure_writable("initialize")
        try:
            self._database.create_all()
        except ReadOnlyError:
            raise
        except Exception as exc:
            raise StorageError(f"cannot initialize database: {exc}") from exc

    def dispose(self) -> None:
        """Dispose of database connections."""
        self._database.dispose()

    def ping(self) -> None:
        """Raise if the database cannot execute a trivial query."""
        with self._database.session() as session:
            session.execute(text("SELECT 1"))

    def save_run(
        self,
        manifest: RunManifest,
        output_dir: Path,
        *,
        events: list[Event] | tuple[Event, ...] = (),
        replace: bool = False,
        live_key_id: str | None = None,
    ) -> None:
        """Persist one run and its events. With ``replace``, old rows are removed first."""
        self._ensure_writable("save_run")
        event_list = list(events)
        if any(event.run_id != manifest.run_id for event in event_list):
            raise ValueError("every event must belong to the run being saved")
        if any(event.camera_id != manifest.camera_id for event in event_list):
            raise ValueError("every event camera must match the run camera")
        output_dir = Path(output_dir).resolve()
        try:
            with self._database.write_session() as session:
                existing = session.get(RunRow, manifest.run_id)
                if existing is not None:
                    if not replace:
                        raise DuplicateRunError(f"run already exists: {manifest.run_id}")
                    session.delete(existing)
                    session.flush()

                requested_targets: dict[Path, str] = {}
                requested_rels: set[str] = set()
                for event in event_list:
                    rel_paths: list[str] = []
                    if event.evidence.clip_path is not None:
                        rel_paths.append(event.evidence.clip_path)
                    rel_paths.extend(event.evidence.image_paths)
                    for rel in rel_paths:
                        resolved_target = _safe_path(output_dir, rel)
                        if resolved_target is not None:
                            requested_targets[resolved_target] = rel
                            requested_rels.add(rel)

                if requested_rels:
                    outbox_candidates = session.scalars(
                        select(EvidenceDeletionOutboxRow).where(
                            EvidenceDeletionOutboxRow.relative_path.in_(requested_rels),
                            EvidenceDeletionOutboxRow.status.in_(
                                ("pending", "failed", "skipped_referenced", "completed")
                            ),
                        )
                    ).all()
                    for outbox_row in outbox_candidates:
                        try:
                            outbox_target = _safe_canonical_evidence_target(
                                outbox_row.run_output_dir, outbox_row.relative_path
                            )
                        except _UnsafeEvidencePathError:
                            continue
                        if outbox_target in requested_targets and (
                            outbox_target.is_symlink() or not outbox_target.is_file()
                        ):
                            raise StorageError(
                                "cannot reference evidence file that was already deleted or is missing: "
                                f"{outbox_row.relative_path}"
                            )

                now = _iso(utcnow()) or ""
                session.add(
                    RunRow(
                        run_id=manifest.run_id,
                        camera_id=manifest.camera_id,
                        config_hash=manifest.config_hash,
                        status=manifest.status.value,
                        timestamp_source=manifest.timestamp_source.value,
                        started_at=_iso(manifest.started_at) or "",
                        finished_at=_iso(manifest.finished_at) or "",
                        processed_frames=manifest.processed_frames,
                        duration_s=manifest.duration_s,
                        output_dir=output_dir.as_posix(),
                        manifest_json=manifest.model_dump_json(),
                        created_at=now,
                    )
                )
                if live_key_id is not None:
                    session.flush()
                    session.add(LiveRunRow(run_id=manifest.run_id, key_id=live_key_id))
                for event in event_list:
                    session.add(_event_row(event))
                for event in event_list:
                    if event.evidence.clip_path is not None:
                        session.add(_clip_row(event, now))
                    link_event(session, event)
        except (DuplicateRunError, StorageError):
            raise
        except SQLAlchemyError as exc:
            raise StorageError(f"cannot persist run {manifest.run_id}: {exc}") from exc

    def live_run_key(self, run_id: str) -> str | None:
        with self._database.session() as session:
            live = session.get(LiveRunRow, run_id)
            return live.key_id if live is not None else None

    def finish_live_run(self, manifest: RunManifest, output_dir: Path, key_id: str) -> bool:
        """Finalize a live run in place, preserving its events, clips, and reviews."""
        self._ensure_writable("finish_live_run")
        with self._database.write_session() as session:
            row = session.get(RunRow, manifest.run_id)
            live = session.get(LiveRunRow, manifest.run_id)
            if (row is None or live is None or live.key_id != key_id
                    or row.output_dir != output_dir.as_posix()):
                return False
            previous = RunManifest.model_validate_json(row.manifest_json)
            if previous.status != RunStatus.RUNNING:
                return previous == manifest
            if (
                previous.camera_id != manifest.camera_id
                or previous.video_path != manifest.video_path
                or previous.models != manifest.models
                or previous.device != manifest.device
                or previous.started_at != manifest.started_at
                or previous.timestamp_anchor != manifest.timestamp_anchor
                or previous.config_hash != manifest.config_hash
            ):
                return False
            row.status = manifest.status.value
            row.finished_at = _iso(manifest.finished_at) or ""
            row.processed_frames = manifest.processed_frames
            row.duration_s = manifest.duration_s
            row.manifest_json = manifest.model_dump_json()
        return True

    def append_live_event(
        self, event: Event, output_dir: Path, key_id: str, digest: str,
        publish_evidence: Callable[[], Callable[[], None] | None],
    ) -> bool:
        """Write one finalized event while the run is active. Identical retries are safe."""
        self._ensure_writable("append_live_event")
        rollback_media = None
        try:
            with self._database.write_session() as session:
                run = session.get(RunRow, event.run_id)
                live = session.get(LiveRunRow, event.run_id)
                if (run is None or live is None or live.key_id != key_id
                        or run.camera_id != event.camera_id):
                    return False
                if run.output_dir != output_dir.as_posix():
                    return False
                manifest = RunManifest.model_validate_json(run.manifest_json)
                if event.timestamp_source != manifest.timestamp_source or event.model_info != manifest.models:
                    return False
                anchor = manifest.timestamp_anchor
                if anchor is None or (
                    event.start_timestamp != anchor + timedelta(seconds=event.start_video_time_s)
                    or event.end_timestamp != anchor + timedelta(seconds=event.end_video_time_s)
                ):
                    return False
                receipt = session.get(LiveEventReceiptRow, event.event_id)
                if receipt is not None:
                    return receipt.run_id == event.run_id and receipt.digest == digest
                if run.status != RunStatus.RUNNING.value:
                    return False
                session.add(_event_row(event))
                if event.evidence.clip_path is not None:
                    session.add(_clip_row(event, _iso(utcnow()) or ""))
                link_event(session, event)
                session.add(LiveEventReceiptRow(
                    event_id=event.event_id, run_id=event.run_id, digest=digest,
                ))
                session.flush()
                rollback_media = publish_evidence()
        except Exception:
            if rollback_media is not None:
                # A lost commit response can be ambiguous. Confirm rollback before cleanup.
                try:
                    with self._database.session() as check:
                        if check.get(LiveEventReceiptRow, event.event_id) is None:
                            rollback_media()
                except (OSError, SQLAlchemyError):
                    logger.exception("could not reconcile evidence for %s", event.event_id)
            raise
        return True

    def scoped_to(self, cameras: frozenset[str] | None) -> Repository:
        """Apply camera constraints before database pagination and lookup."""
        if cameras is None:
            return self
        if self._camera_scope is not None:
            cameras = cameras & self._camera_scope
        return Repository(self._database, read_only=self.read_only, camera_scope=cameras)

    def _camera_conditions(self, column):
        return [] if self._camera_scope is None else [column.in_(self._camera_scope)]

    def _can_access_camera(self, camera_id: str) -> bool:
        return self._camera_scope is None or camera_id in self._camera_scope

    def get_run(self, run_id: str) -> StoredRun | None:
        """Return a persisted run and its output root."""
        with self._database.session() as session:
            row = session.get(RunRow, run_id)
            if row is None or not self._can_access_camera(row.camera_id):
                return None
            return StoredRun(
                manifest=RunManifest.model_validate_json(row.manifest_json),
                output_dir=Path(row.output_dir),
            )

    def list_runs(self, *, limit: int = 50, offset: int = 0) -> list[StoredRun]:
        """Return recent runs, newest first."""
        with self._database.session() as session:
            rows = session.scalars(
                select(RunRow)
                .where(*self._camera_conditions(RunRow.camera_id))
                .order_by(RunRow.started_at.desc(), RunRow.run_id)
                .limit(limit)
                .offset(offset)
            ).all()
            return [
                StoredRun(
                    manifest=RunManifest.model_validate_json(row.manifest_json),
                    output_dir=Path(row.output_dir),
                )
                for row in rows
            ]

    def run_page(
        self, *, started_from: datetime | None = None, after: tuple[str, str] | None = None, limit: int = 200,
    ) -> tuple[list[StoredRun], tuple[str, str] | None]:
        """Read all runs newest first, page by page. New runs never shift a page that was not read yet."""
        statement = select(RunRow).where(*self._camera_conditions(RunRow.camera_id))
        if started_from is not None:
            statement = statement.where(RunRow.started_at >= _iso(started_from))
        if after is not None:
            started, run_id = after
            statement = statement.where(or_(
                RunRow.started_at < started, and_(RunRow.started_at == started, RunRow.run_id > run_id)))
        with self._database.session() as session:
            rows = session.scalars(
                statement.order_by(RunRow.started_at.desc(), RunRow.run_id).limit(limit + 1)).all()
            window = rows[:limit]
            following = (window[-1].started_at, window[-1].run_id) if len(rows) > limit else None
            return [
                StoredRun(manifest=RunManifest.model_validate_json(row.manifest_json), output_dir=Path(row.output_dir))
                for row in window
            ], following

    def _event_conditions(self, filters: EventFilter) -> list[ColumnElement[bool]]:
        conditions = self._camera_conditions(EventRow.camera_id)
        if filters.date is not None:
            start = datetime.combine(filters.date, time.min, tzinfo=UTC).isoformat()
            end = datetime.combine(filters.date + timedelta(days=1), time.min, tzinfo=UTC).isoformat()
            conditions.append(EventRow.start_timestamp >= start)
            conditions.append(EventRow.start_timestamp < end)
        if filters.camera_id is not None:
            conditions.append(EventRow.camera_id == filters.camera_id)
        if filters.zone_id is not None:
            conditions.append(EventRow.zone_id == filters.zone_id)
        if filters.event_type is not None:
            conditions.append(EventRow.event_type == filters.event_type.value)
        if filters.rule_id is not None:
            conditions.append(EventRow.rule_id == filters.rule_id)
        if filters.review_status is not None:
            conditions.append(EventRow.review_status == filters.review_status.value)
        if filters.run_id is not None:
            conditions.append(EventRow.run_id == filters.run_id)
        for column, first, last in (
            (EventRow.start_timestamp, filters.start_from, filters.start_before),
            (EventRow.reviewed_at, filters.reviewed_from, filters.reviewed_before),
        ):
            if first is not None:
                conditions.append(column >= _iso(first))
            if last is not None:
                conditions.append(column < _iso(last))
        for word in filters.words:
            fits = [
                column.icontains(word.text, autoescape=True)
                for column in (EventRow.camera_id, EventRow.zone_id, EventRow.workstation_id, EventRow.event_id, EventRow.run_id)
            ]
            if word.event_types:
                fits.append(EventRow.event_type.in_([item.value for item in word.event_types]))
            if word.statuses:
                fits.append(EventRow.review_status.in_([item.value for item in word.statuses]))
            if word.start is not None and word.before is not None:
                fits.append(and_(
                    EventRow.start_timestamp >= _iso(word.start), EventRow.start_timestamp < _iso(word.before)))
            conditions.append(or_(*fits))

        return conditions

    def camera_ids(self) -> list[str]:
        """Return every camera with a recording in this scope."""
        with self._database.session() as session:
            return list(session.scalars(
                select(RunRow.camera_id).where(*self._camera_conditions(RunRow.camera_id)).distinct().order_by(RunRow.camera_id)))

    def zone_ids(self, camera_id: str | None = None) -> list[str]:
        """Return the zones that have observations in this scope, of one camera or of all."""
        with self._database.session() as session:
            return [zone for zone in session.scalars(
                select(EventRow.zone_id).where(
                    *self._camera_conditions(EventRow.camera_id), EventRow.zone_id.is_not(None),
                    *([] if camera_id is None else [EventRow.camera_id == camera_id]),
                ).distinct().order_by(EventRow.zone_id)) if zone]

    def search_runs(self, words: Sequence[SearchWord], *, limit: int = 20) -> tuple[list[StoredRun], int]:
        """Find recordings by camera, number, or day, newest first, and count them all. File names are not searched."""
        conditions = self._camera_conditions(RunRow.camera_id)
        for word in words:
            fits = [column.icontains(word.text, autoescape=True) for column in (RunRow.camera_id, RunRow.run_id)]
            if word.start is not None and word.before is not None:
                fits.append(and_(RunRow.started_at >= _iso(word.start), RunRow.started_at < _iso(word.before)))
            conditions.append(or_(*fits))
        with self._database.session() as session:
            total = session.scalar(select(func.count()).select_from(RunRow).where(*conditions))
            rows = session.scalars(
                select(RunRow).where(*conditions).order_by(RunRow.started_at.desc(), RunRow.run_id).limit(limit)).all()
            return [StoredRun(
                manifest=RunManifest.model_validate_json(row.manifest_json), output_dir=Path(row.output_dir),
            ) for row in rows], int(total or 0)

    def list_events(self, filters: EventFilter | None = None) -> tuple[list[Event], int]:
        """Return matching events and the total count before limit/offset."""
        filters = filters or EventFilter()
        conditions = self._event_conditions(filters)

        with self._database.session() as session:
            total = session.scalar(
                select(func.count()).select_from(EventRow).where(*conditions)
            )
            rows = session.scalars(
                select(EventRow)
                .where(*conditions)
                .order_by(*_EVENT_ORDER)
                .limit(filters.limit)
                .offset(filters.offset)
            ).all()
            return [Event.model_validate_json(row.event_json) for row in rows], int(total or 0)

    def event_page(self, filters: EventFilter, after: EventCursor | None = None) -> EventPage:
        """Read a keyset page without scanning earlier matching candidates."""
        conditions = self._event_conditions(filters)
        statement = select(EventRow).where(*conditions)
        if after is not None:
            statement = statement.where(after.after())
        with self._database.session() as session:
            total = session.scalar(select(func.count()).select_from(EventRow).where(*conditions))
            rows = list(session.scalars(statement.order_by(*_EVENT_ORDER).limit(filters.limit + 1)))
            window = rows[: filters.limit]
            next_cursor = EventCursor.from_row(window[-1]) if len(rows) > filters.limit else None
            return EventPage(
                [Event.model_validate_json(row.event_json) for row in window],
                int(total or 0),
                next_cursor,
            )

    def recent_live_events(self, *, limit: int = 8) -> list[Event]:
        """Read verified live arrivals, including their current review state."""
        with self._database.session() as session:
            rows = session.scalars(
                select(EventRow)
                .join(LiveEventReceiptRow, LiveEventReceiptRow.event_id == EventRow.event_id)
                .where(*self._camera_conditions(EventRow.camera_id))
                .order_by(EventRow.start_timestamp.desc(), EventRow.event_id)
                .limit(limit)
            )
            return [Event.model_validate_json(row.event_json) for row in rows]

    def list_event_zones(self, run_id: str) -> list[str]:
        """Return all zone IDs represented in a run's candidate events."""
        with self._database.session() as session:
            zones = session.scalars(
                select(EventRow.zone_id)
                .where(
                    EventRow.run_id == run_id, EventRow.zone_id.is_not(None),
                    *self._camera_conditions(EventRow.camera_id),
                )
                .distinct()
                .order_by(EventRow.zone_id)
            )
            return [zone for zone in zones if zone is not None]

    def review_counts_by_type(
        self,
        *,
        run_id: str | None = None,
    ) -> dict[str, dict[ReviewStatus, int]]:
        """Return review-state counts grouped by event type, optionally for one run."""
        with self._database.session() as session:
            statement = (
                select(
                    EventRow.event_type,
                    EventRow.review_status,
                    func.count(),
                )
                .where(*self._camera_conditions(EventRow.camera_id))
                .group_by(EventRow.event_type, EventRow.review_status)
                .order_by(EventRow.event_type, EventRow.review_status)
            )
            if run_id is not None:
                statement = statement.where(EventRow.run_id == run_id)
            rows = session.execute(statement).all()
        counts: dict[str, dict[ReviewStatus, int]] = {}
        for event_type, review_status, total in rows:
            counts.setdefault(event_type, {})[ReviewStatus(review_status)] = int(total)
        return counts

    def get_event(self, event_id: str) -> Event | None:
        """Return one event or ``None``."""
        with self._database.session() as session:
            row = session.get(EventRow, event_id)
            if row is None or not self._can_access_camera(row.camera_id):
                return None
            return Event.model_validate_json(row.event_json)

    def get_worker_alias(self, event_id: str) -> WorkerAliasBinding | None:
        """Return the historical binding for an authorized temporary track."""
        with self._database.session() as session:
            event = session.get(EventRow, event_id)
            if (event is None or event.track_id is None or not self._can_access_camera(event.camera_id)):
                return None
            row = session.get(WorkerAliasRow, (event.run_id, event.camera_id, event.track_id))
            if row is None:
                return None
            return WorkerAliasBinding(
                camera_id=row.camera_id, run_id=row.run_id, track_id=row.track_id,
                alias=row.alias, updated_by=row.updated_by, updated_at=_parse_iso(row.updated_at),
            )

    @property
    def workers(self) -> WorkerRegister:
        """The worker register in this database."""
        return WorkerRegister(self._database, read_only=self.read_only)

    def get_event_worker(self, event_id: str) -> EventWorker | None:
        """Return the worker linked to an event the caller may access."""
        return self.workers.for_event(event_id) if self.get_event(event_id) is not None else None

    def correct_event_worker(
        self, event_id: str, worker_id: str | None, *, note: str, actor: str,
    ) -> None:
        """Correct the worker linked to an event the caller may access."""
        self._ensure_writable("correct_event_worker")
        if self.get_event(event_id) is None:
            raise EventNotFoundError(f"event not found: {event_id}")
        self.workers.correct_event(event_id, worker_id, note=note, actor=actor)

    def review_event(
        self,
        event_id: str,
        review_status: ReviewStatus,
        *,
        note: str | None = None,
        dismissal_reason: DismissalReason | None = None,
        actor: str = "local",
        session_hook: Callable[[Session], None] | None = None,
    ) -> tuple[Event, AuditEntry]:
        """Apply a human review and append an audit row.

        ``dismissal_reason`` says what was wrong. A later review replaces it.
        """
        self._ensure_writable("review_event")
        if review_status is ReviewStatus.PENDING:
            raise InvalidReviewError("review status cannot be set back to pending")
        if not isinstance(note, str) or not (note := note.strip()):
            raise InvalidReviewError("a non-empty review rationale is required")
        if len(note) > REVIEW_NOTE_MAX_LENGTH:
            raise InvalidReviewError(
                f"review rationale must be at most {REVIEW_NOTE_MAX_LENGTH} characters"
            )
        with self._database.write_session() as session:
            row = session.get(EventRow, event_id)
            if row is None or not self._can_access_camera(row.camera_id):
                raise EventNotFoundError(f"event not found: {event_id}")
            event = Event.model_validate_json(row.event_json)
            if dismissal_reason is not None and (
                review_status is not ReviewStatus.DISMISSED
                or dismissal_reason not in DISMISSAL_REASONS[event.event_type]
            ):
                raise InvalidReviewError(
                    f"{dismissal_reason} is not a reason to mark {event.event_type} {review_status}"
                )
            previous = _review_value(event)
            reviewed_at = utcnow()
            updated = Event.model_validate(
                {
                    **event.model_dump(),
                    "review_status": review_status,
                    "review_note": note,
                    "dismissal_reason": dismissal_reason,
                    "reviewed_at": reviewed_at,
                }
            )
            row.event_json = updated.model_dump_json()
            row.review_status = review_status.value
            row.review_note = note
            row.reviewed_at = _iso(reviewed_at)
            audit = AuditRow(
                event_id=event_id,
                run_id=event.run_id,
                action="review",
                previous_value=_json_dump(previous),
                new_value=_json_dump(_review_value(updated)),
                note=note,
                actor=actor,
                created_at=_iso(reviewed_at),
            )
            session.add(audit)
            if session_hook is not None:
                session_hook(session)
            session.flush()
            session.refresh(audit)
            return updated, _audit_model(audit)

    def list_audit(self, event_id: str) -> list[AuditEntry]:
        """Return audit history for one event, oldest first."""
        with self._database.session() as session:
            event = session.get(EventRow, event_id)
            if event is None or not self._can_access_camera(event.camera_id):
                raise EventNotFoundError(f"event not found: {event_id}")
            rows = session.scalars(
                select(AuditRow)
                .where(AuditRow.event_id == event_id)
                .order_by(AuditRow.audit_id)
            ).all()
            return [_audit_model(row) for row in rows]

    def retention_may_have_removed_events(self, start: datetime) -> bool:
        """Conservative provenance check for old snapshots that did not list their source IDs.

        A retention purge applies to all cameras. Only answer whether its cutoff could
        overlap the period. Never expose audit rows or counts to scoped readers.
        """
        since = _iso(start)
        with self._database.session() as session:
            purges = select(AuditRow.new_value).where(AuditRow.action == "purge", AuditRow.created_at > since)
            for value in session.scalars(purges):
                try:
                    details = json.loads(value)
                    if details["events"] and details["cutoff"] > since:
                        return True
                except (ValueError, TypeError, KeyError):
                    # Older purge records with no cutoff cannot rule out a deletion.
                    return True
        return False

    def count_existing(self, event_ids: Sequence[str]) -> int:
        """Count how many of these events are still stored and visible in this scope."""
        found = 0
        with self._database.session() as session:
            for first in range(0, len(event_ids), 500):
                found += session.scalar(select(func.count()).select_from(EventRow).where(
                    *self._camera_conditions(EventRow.camera_id),
                    EventRow.event_id.in_(event_ids[first:first + 500]))) or 0
        return found

    def decided_again(self, start: datetime, before: datetime, until: datetime) -> frozenset[str]:
        """Name events that began in a stretch of time and were reviewed more than once until a moment."""
        with self._database.session() as session:
            return frozenset(session.scalars(
                select(EventRow.event_id)
                .join(AuditRow, AuditRow.event_id == EventRow.event_id)
                .where(
                    *self._camera_conditions(EventRow.camera_id), EventRow.start_timestamp >= _iso(start),
                    EventRow.start_timestamp < _iso(before), AuditRow.action == "review",
                    AuditRow.created_at <= _iso(until))
                .group_by(EventRow.event_id).having(func.count() > 1)))

    def list_recent_audit(
        self,
        *,
        limit: int = 200,
        action: str | None = None,
    ) -> list[AuditEntry]:
        """Return recent audit entries across all events and purge actions, newest first."""
        with self._database.session() as session:
            statement = select(AuditRow).order_by(AuditRow.audit_id.desc()).limit(limit)
            if self._camera_scope is not None:
                statement = statement.join(
                    EventRow, AuditRow.event_id == EventRow.event_id
                ).where(*self._camera_conditions(EventRow.camera_id))
            if action is not None:
                statement = statement.where(AuditRow.action == action)
            rows = session.scalars(statement).all()
            return [_audit_model(row) for row in rows]

    def get_clip(self, clip_id: str) -> StoredClip | None:
        """Return one evidence clip and its run root."""
        with self._database.session() as session:
            row = session.get(ClipRow, clip_id)
            if row is None:
                return None
            run = session.get(RunRow, row.run_id)
            if run is None or not self._can_access_camera(run.camera_id):
                return None
            return StoredClip(
                clip_id=row.clip_id,
                event_id=row.event_id,
                run_id=row.run_id,
                path=row.path,
                output_dir=Path(run.output_dir),
            )

    @staticmethod
    def resolve_clip_path(clip: StoredClip) -> Path | None:
        """Resolve a clip path under its run root, rejecting traversal and absolute paths."""
        return _safe_path(clip.output_dir.resolve(), clip.path)

    def purge(
        self,
        older_than_days: int,
        *,
        dry_run: bool = False,
        actor: str = "local",
        now: datetime | None = None,
        session_hook: Callable[[Session], None] | None = None,
    ) -> PurgeResult:
        """Delete old events, record transactional outbox entries, then reconcile files."""
        self._ensure_writable("purge")
        if older_than_days < 0:
            raise ValueError("older_than_days must be non-negative")
        now = now or utcnow()
        cutoff = now - timedelta(days=older_than_days)
        cutoff_iso = _iso(cutoff) or ""
        now_iso = _iso(now) or ""

        events = 0
        clips = 0
        keyframes = 0
        missing = 0
        unsafe = 0
        outbox_rows: list[EvidenceDeletionOutboxRow] = []
        with self._database.write_session() as session:
            conditions = or_(
                and_(
                    EventRow.start_timestamp.is_not(None),
                    EventRow.start_timestamp < cutoff_iso,
                ),
                and_(
                    EventRow.start_timestamp.is_(None),
                    EventRow.created_at < cutoff_iso,
                ),
            )
            rows = session.scalars(select(EventRow).where(conditions)).all()
            for row in rows:
                event = Event.model_validate_json(row.event_json)
                run = session.get(RunRow, row.run_id)
                if run is None:
                    continue
                paths: list[str] = []
                if event.evidence.clip_path is not None:
                    paths.append(event.evidence.clip_path)
                    clips += 1
                paths.extend(event.evidence.image_paths)
                keyframes += len(event.evidence.keyframe_paths)
                for relative in paths:
                    try:
                        resolved = _safe_canonical_evidence_target(run.output_dir, relative)
                    except _UnsafeEvidencePathError:
                        unsafe += 1
                        continue
                    if not resolved.is_file():
                        missing += 1
                        continue
                    if not dry_run:
                        outbox_rows.append(
                            EvidenceDeletionOutboxRow(
                                event_id=row.event_id,
                                run_id=row.run_id,
                                run_output_dir=run.output_dir,
                                relative_path=relative,
                                status="pending",
                                attempts=0,
                                last_error=None,
                                created_at=now_iso,
                                updated_at=now_iso,
                                completed_at=None,
                            )
                        )
                if not dry_run:
                    session.delete(row)
                events += 1

            if not dry_run:
                for outbox_row in outbox_rows:
                    session.add(outbox_row)
                summary = {
                    "events": events,
                    "clips": clips,
                    "keyframes": keyframes,
                    "missing_files": missing,
                    "unsafe_paths": unsafe,
                    "older_than_days": older_than_days,
                    "cutoff": _iso(cutoff),
                }
                session.add(
                    AuditRow(
                        event_id=None,
                        run_id=None,
                        action="purge",
                        previous_value=None,
                        new_value=_json_dump(summary),
                        note=f"Purged events older than {older_than_days} day(s).",
                        actor=actor,
                        created_at=now_iso,
                    )
                )
                if session_hook is not None:
                    session_hook(session)
                session.flush()

        # Remove physical files only after the database commit has succeeded.
        if not dry_run:
            self.reconcile_evidence_deletions(now=now)

        return PurgeResult(
            events=events,
            clips=clips,
            keyframes=keyframes,
            missing_files=missing,
            unsafe_paths=unsafe,
            dry_run=dry_run,
            cutoff=cutoff,
        )

    def purge_workflow_test(
        self,
        run_id: str,
        *,
        camera_id: str,
        started_at: datetime,
        output_dir: Path,
        apply: bool = False,
    ) -> WorkflowTestPurgeResult:
        """Delete one verified fake-backend recording through the transactional outbox."""
        if not started_at.tzinfo or started_at.microsecond:
            raise ValueError("expected a timestamp with timezone and second precision")
        if apply:
            self._ensure_writable("purge workflow test")
        open_session = self._database.write_session if apply else self._database.session
        with open_session() as session:
            row = session.get(RunRow, run_id)
            if row is None:
                raise ValueError(f"run not found: {run_id}")
            manifest = RunManifest.model_validate_json(row.manifest_json)
            if (
                manifest.run_id != run_id
                or manifest.camera_id != camera_id
                or row.camera_id != camera_id
                or manifest.started_at.replace(microsecond=0) != started_at
                or _parse_iso(row.started_at) != manifest.started_at
                or manifest.status != RunStatus.COMPLETED
                or row.status != RunStatus.COMPLETED
                or not manifest.models
                or any(model.backend != "fake" for model in manifest.models)
            ):
                raise ValueError("registered run does not match the expected completed fake-backend recording")
            root = _validate_unnormalized_root(row.output_dir)
            base = _validate_unnormalized_root(str(_unnormalized_absolute(output_dir)))
            if root != base / run_id or root.parent != base or root.name != run_id:
                raise ValueError("run does not own a dedicated directory under the configured output root")
            marker = _safe_canonical_evidence_target(str(root), "manifest.json")
            if not S_ISREG(marker.lstat().st_mode):
                raise ValueError("expected a regular run manifest")
            if RunManifest.model_validate_json(marker.read_bytes()) != manifest:
                raise ValueError("on-disk manifest differs from the registered run")
            if any(_WORKFLOW_TEST_OUTPUTS.get(key) != name for key, name in manifest.outputs.items()):
                raise ValueError("unexpected run output layout")

            events = session.scalars(select(EventRow).where(EventRow.run_id == run_id)).all()
            clips = session.scalars(select(ClipRow).where(ClipRow.run_id == run_id)).all()
            targets = {"manifest.json": ""}
            for key, name in manifest.outputs.items():
                if key in {"clips", "keyframes"}:
                    continue
                targets[name] = ""
            for event in events:
                evidence = Event.model_validate_json(event.event_json).evidence
                for name in (*evidence.image_paths, evidence.clip_path):
                    if name is not None:
                        targets[name] = event.event_id
            for clip in clips:
                targets[clip.path] = clip.event_id
            outbox = session.scalars(select(EvidenceDeletionOutboxRow).where(
                EvidenceDeletionOutboxRow.run_id == run_id,
                EvidenceDeletionOutboxRow.status.in_(("pending", "failed", "skipped_referenced")),
            )).all()
            for entry in outbox:
                if entry.run_output_dir != str(root):
                    raise ValueError("existing outbox work does not belong to the run directory")
                targets.setdefault(entry.relative_path, entry.event_id)

            scheduled = {}
            for name, event_id in targets.items():
                path = _safe_canonical_evidence_target(str(root), name)
                if path.exists() and not S_ISREG(path.lstat().st_mode):
                    raise ValueError("run artifact is not a regular file")
                scheduled[path] = (str(root), name, event_id)
            for path in root.rglob("*"):
                if not stat.S_ISDIR(path.lstat().st_mode) and path not in scheduled:
                    raise ValueError("run directory contains an artifact with unverified ownership")

            others = session.scalars(select(RunRow).where(RunRow.run_id != run_id)).all()
            for other in others:
                other_root = Path(other.output_dir).resolve()
                if other_root.is_relative_to(root) or root.is_relative_to(other_root):
                    raise ValueError("run output directory overlaps another registered run")
            referenced = self._referenced_run_paths(others) | self._referenced_evidence_paths(
                session, exclude_run_id=run_id,
            )
            if referenced.intersection(scheduled):
                raise ValueError("another run references an artifact in the target run directory")

            upload = Path(manifest.video_path)
            uploads = base / "uploads"
            shared_source = upload.resolve() in referenced
            if upload.parent == uploads and not shared_source:
                source = _safe_canonical_evidence_target(str(uploads), upload.name)
                if source.exists() and not S_ISREG(source.lstat().st_mode):
                    raise ValueError("source upload is not a regular file")
                scheduled[source] = (str(uploads), upload.name, "")

            if apply:
                now = _iso(utcnow()) or ""
                already_queued = {entry.relative_path for entry in outbox}
                for output_root, name, event_id in scheduled.values():
                    if output_root == str(root) and name in already_queued:
                        continue
                    session.add(EvidenceDeletionOutboxRow(
                        event_id=event_id, run_id=run_id, run_output_dir=output_root,
                        relative_path=name, status="pending", created_at=now, updated_at=now,
                    ))
                session.delete(row)
                session.add(AuditRow(
                    action="purge", actor="local", created_at=now,
                    note="Purged a verified fake-backend workflow test.",
                    new_value=_json_dump({
                        "run_id": run_id, "events": len(events), "clips": len(clips),
                        "files": len(scheduled),
                    }),
                ))

        reconciled = self.reconcile_evidence_deletions(run_id=run_id, limit=None) if apply else None
        return WorkflowTestPurgeResult(len(events), len(clips), tuple(scheduled), shared_source, reconciled)

    @staticmethod
    def _referenced_run_paths(runs: list[RunRow]) -> set[Path]:
        paths: set[Path] = set()
        for row in runs:
            manifest = RunManifest.model_validate_json(row.manifest_json)
            if "://" not in manifest.video_path:
                paths.add(Path(manifest.video_path).resolve())
            root = Path(row.output_dir).resolve()
            for name in manifest.outputs.values():
                path = _safe_path(root, name)
                if path is not None:
                    paths.add(path)
        return paths

    def _referenced_evidence_paths(
        self, session: Session, *, exclude_run_id: str | None = None,
    ) -> set[Path]:
        """Collect all resolved evidence paths currently referenced by active events or clips."""
        referenced: set[Path] = set()
        event_rows = session.execute(
            select(EventRow.event_json, RunRow.output_dir).join(
                RunRow, EventRow.run_id == RunRow.run_id
            ).where(EventRow.run_id != exclude_run_id)
        ).all()
        for event_json, output_dir in event_rows:
            if not isinstance(output_dir, str) or "\x00" in output_dir:
                continue
            event = Event.model_validate_json(event_json)
            root = Path(output_dir).resolve()
            rel_paths: list[str] = []
            if event.evidence.clip_path is not None:
                rel_paths.append(event.evidence.clip_path)
            rel_paths.extend(event.evidence.image_paths)
            for rel in rel_paths:
                resolved = _safe_path(root, rel)
                if resolved is not None:
                    referenced.add(resolved)

        clip_rows = session.execute(
            select(ClipRow.path, RunRow.output_dir).join(
                RunRow, ClipRow.run_id == RunRow.run_id
            ).where(ClipRow.run_id != exclude_run_id)
        ).all()
        for rel_path, output_dir in clip_rows:
            if not isinstance(output_dir, str) or "\x00" in output_dir:
                continue
            resolved = _safe_path(Path(output_dir).resolve(), rel_path)
            if resolved is not None:
                referenced.add(resolved)
        return referenced

    def list_evidence_deletions(
        self,
        *,
        status: str | None = None,
        limit: int = 200,
    ) -> list[EvidenceDeletionOutboxEntry]:
        """Return outbox records for evidence file deletions, oldest first."""
        stmt = select(EvidenceDeletionOutboxRow).order_by(EvidenceDeletionOutboxRow.outbox_id).limit(limit)
        if status is not None:
            stmt = stmt.where(EvidenceDeletionOutboxRow.status == status)
        with self._database.session() as session:
            rows = session.scalars(stmt).all()
            return [
                EvidenceDeletionOutboxEntry(
                    outbox_id=row.outbox_id,
                    event_id=row.event_id,
                    run_id=row.run_id,
                    run_output_dir=row.run_output_dir,
                    relative_path=row.relative_path,
                    status=row.status,
                    attempts=row.attempts,
                    last_error=row.last_error,
                    created_at=_parse_iso(row.created_at) or utcnow(),
                    updated_at=_parse_iso(row.updated_at) or utcnow(),
                    completed_at=_parse_iso(row.completed_at),
                )
                for row in rows
            ]

    def reconcile_evidence_deletions(
        self,
        *,
        now: datetime | None = None,
        limit: int | None = 500,
        run_id: str | None = None,
    ) -> EvidenceReconciliationResult:
        """Idempotently execute pending/failed/re-evaluatable evidence deletions from the outbox.

        Acquires a serialized write transaction (``BEGIN IMMEDIATE`` on SQLite,
        transaction-level advisory lock on PostgreSQL) around each reference check,
        confined ``dir_fd``/``O_NOFOLLOW`` physical unlink, and outbox completion commit so
        concurrent ``save_run()`` writers can never observe or commit a reference to an
        evidence file that is being or has been deleted.
        """
        self._ensure_writable("reconcile_evidence_deletions")
        now_dt = now or utcnow()
        now_iso = _iso(now_dt) or ""

        eligible_statuses = ("pending", "failed", "skipped_referenced")
        statement = select(EvidenceDeletionOutboxRow.outbox_id).where(
            EvidenceDeletionOutboxRow.status.in_(eligible_statuses),
        )
        if run_id is not None:
            statement = statement.where(EvidenceDeletionOutboxRow.run_id == run_id)
        with self._database.session() as session:
            candidate_ids = list(
                session.scalars(
                    statement.order_by(EvidenceDeletionOutboxRow.outbox_id).limit(limit)
                ).all()
            )

        processed = 0
        deleted = 0
        missing_files = 0
        failed = 0
        skipped_referenced = 0
        skipped_unsafe = 0

        for outbox_id in candidate_ids:
            with self._database.write_session() as session:
                row = session.get(EvidenceDeletionOutboxRow, outbox_id)
                if row is None or row.status not in eligible_statuses:
                    continue
                processed += 1

                try:
                    canonical_target = _safe_canonical_evidence_target(
                        row.run_output_dir, row.relative_path
                    )
                except _UnsafeEvidencePathError as exc:
                    skipped_unsafe += 1
                    row.status = "skipped_unsafe"
                    row.attempts += 1
                    row.last_error = str(exc)
                    row.updated_at = now_iso
                    row.completed_at = now_iso
                    continue

                referenced = self._referenced_evidence_paths(session)
                referenced.update(self._referenced_run_paths(list(session.scalars(select(RunRow)))))
                if canonical_target in referenced:
                    skipped_referenced += 1
                    row.status = "skipped_referenced"
                    row.attempts += 1
                    row.last_error = "file is still referenced by an active run or event"
                    row.updated_at = now_iso
                    row.completed_at = None
                    continue

                try:
                    outcome = _safe_unlink_evidence(row.run_output_dir, row.relative_path)
                except _UnsafeEvidencePathError as exc:
                    skipped_unsafe += 1
                    row.status = "skipped_unsafe"
                    row.attempts += 1
                    row.last_error = str(exc)
                    row.updated_at = now_iso
                    row.completed_at = now_iso
                    continue
                except OSError as exc:
                    failed += 1
                    row.status = "failed"
                    row.attempts += 1
                    row.last_error = str(exc)
                    row.updated_at = now_iso
                    row.completed_at = None
                    continue

                if outcome == "deleted":
                    deleted += 1
                else:
                    missing_files += 1
                row.status = "completed"
                row.attempts += 1
                row.last_error = None
                row.updated_at = now_iso
                row.completed_at = now_iso

        return EvidenceReconciliationResult(
            processed=processed,
            deleted=deleted,
            missing_files=missing_files,
            failed=failed,
            skipped_referenced=skipped_referenced,
            skipped_unsafe=skipped_unsafe,
        )

    def purge_run_artifacts(
        self, older_than_days: int, *, dry_run: bool = True, now: datetime | None = None
    ) -> RunArtifactPurgeResult:
        """Expire generated video and JSONL exports from old completed runs."""
        if not dry_run:
            self._ensure_writable("purge run artifacts")
        if older_than_days < 0:
            raise ValueError("older_than_days must be non-negative")
        cutoff = (now or utcnow()) - timedelta(days=older_than_days)
        statement = (
            select(RunRow.output_dir, RunRow.manifest_json)
            .where(RunRow.status == RunStatus.COMPLETED, RunRow.finished_at < _iso(cutoff))
            .order_by(RunRow.finished_at, RunRow.run_id)
        )
        try:
            with self._database.session() as session:
                runs = session.execute(statement).all()
        except SQLAlchemyError as exc:
            raise StorageError(f"cannot list runs for artifact retention: {exc}") from exc

        files: list[Path] = []
        skipped: list[str] = []
        errors: list[str] = []
        for output_dir, manifest_json in runs:
            manifest = RunManifest.model_validate_json(manifest_json)
            root = Path(output_dir)
            marker = root / "manifest.json"
            try:
                # An explicit output directory can be reused for a different run.
                if root.resolve() != root or marker.is_symlink():
                    skipped.append(f"{root}: output directory or manifest was redirected")
                    continue
                manifest_mtime = marker.stat().st_mtime_ns
                if RunManifest.model_validate_json(marker.read_bytes()) != manifest:
                    skipped.append(f"{root}: on-disk manifest differs from the registered run")
                    continue
            except (FileNotFoundError, ValueError):
                skipped.append(f"{root}: missing or invalid run manifest")
                continue
            except OSError as exc:
                errors.append(f"{marker}: {exc}")
                continue

            for key, filename in _RUN_ARTIFACT_NAMES.items():
                if manifest.outputs.get(key) != filename:
                    continue
                path = root / filename
                try:
                    stat = path.lstat()
                    if not S_ISREG(stat.st_mode):
                        skipped.append(f"{path}: expected a regular file")
                        continue
                    if stat.st_mtime_ns > manifest_mtime:
                        skipped.append(f"{path}: newer than the run manifest")
                        continue
                    if not dry_run:
                        path.unlink()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    errors.append(f"{path}: {exc}")
                    continue
                files.append(path)
        return RunArtifactPurgeResult(tuple(files), tuple(skipped), tuple(errors), cutoff)

    def save_machine_state(self, record: MachineStateRecord) -> MachineStateRecord:
        """Persist one timestamped KAI machine-state telemetry record."""
        self._ensure_writable("save_machine_state")
        now_iso = _iso(utcnow()) or ""
        with self._database.session() as session:
            session.add(
                MachineStateRow(
                    workstation_id=record.workstation_id,
                    camera_id=record.camera_id,
                    state=record.state.value,
                    timestamp=_iso(record.timestamp) or now_iso,
                    source=record.source,
                    cycle_id=record.cycle_id,
                    record_json=record.model_dump_json(),
                    created_at=now_iso,
                )
            )
        return record

    def list_machine_states(
        self,
        *,
        workstation_id: str | None = None,
        limit: int = 100,
    ) -> list[MachineStateRecord]:
        """List stored machine-state telemetry records, newest timestamp first."""
        stmt = select(MachineStateRow)
        if workstation_id is not None:
            stmt = stmt.where(MachineStateRow.workstation_id == workstation_id)
        stmt = stmt.order_by(
            MachineStateRow.timestamp.desc(), MachineStateRow.telemetry_id.desc()
        ).limit(limit)
        with self._database.session() as session:
            rows = session.scalars(stmt).all()
            return [MachineStateRecord.model_validate_json(row.record_json) for row in rows]

    def clear_all(
        self,
        *,
        session_hook: Callable[[Session], None] | None = None,
    ) -> int:
        """Delete all persisted runs, events, clips, audit entries, and telemetry rows."""
        self._ensure_writable("clear_all")
        with self._database.write_session() as session:
            deleted_runs = int(session.scalar(select(func.count()).select_from(RunRow)) or 0)
            session.execute(delete(ClipRow))
            session.execute(delete(EventWorkerRow))
            session.execute(delete(AuditRow))
            session.execute(delete(EventRow))
            session.execute(delete(MachineStateRow))
            session.execute(delete(RunRow))
            if session_hook is not None:
                session_hook(session)
            return deleted_runs
