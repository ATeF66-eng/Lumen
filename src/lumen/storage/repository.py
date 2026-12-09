"""Shared repository for runs, events, clips, reviews, and purge.

The pipeline writes through this layer; the FastAPI app and the M5 dashboard read through it.
SQLite is the default. PostgreSQL is selected with ``DATABASE_URL`` / ``LUMEN_DATABASE_URL``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from stat import S_ISREG
from typing import Any

from sqlalchemy import and_, delete, func, or_, select, text
from sqlalchemy.exc import SQLAlchemyError

from lumen.schemas import (
    AuditEntry,
    Event,
    EventType,
    MachineStateRecord,
    ReviewStatus,
    RunManifest,
    RunStatus,
    utcnow,
)
from lumen.storage.db import Database, ReadOnlyError, StorageError
from lumen.storage.models import AuditRow, ClipRow, EventRow, MachineStateRow, RunRow


class DuplicateRunError(StorageError):
    """Raised when a run id already exists and replacement was not requested."""


class EventNotFoundError(StorageError):
    """Raised when an event id does not exist."""


class InvalidReviewError(StorageError):
    """Raised when a review transition is not allowed."""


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
class RunArtifactPurgeResult:
    """Run files found in preview or removed during an apply."""

    files: tuple[Path, ...]
    skipped: tuple[str, ...]
    errors: tuple[str, ...]
    cutoff: datetime


_RUN_ARTIFACT_NAMES = {
    "annotated_video": "annotated.mp4",
    "detections": "detections.jsonl",
    "events": "events.jsonl",
    "features": "features.jsonl",
    "frames": "frames.jsonl",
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


def _safe_path(root: Path, relative: str) -> Path | None:
    candidate = Path(relative)
    if candidate.is_absolute():
        return None
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        return None
    return resolved


def _review_value(event: Event) -> dict[str, Any]:
    return {
        "review_status": event.review_status.value,
        "review_note": event.review_note,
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


class Repository:
    """Persistence operations shared by the pipeline, API, and dashboard."""

    def __init__(self, database: Database, *, read_only: bool | None = None) -> None:
        """Wrap a database engine. Call :meth:`initialize` before use."""
        self._database = database
        self.read_only = database.read_only if read_only is None else bool(read_only)

    @classmethod
    def from_url(cls, database_url: str, *, read_only: bool = False) -> Repository:
        """Create a repository from a SQLAlchemy database URL."""
        return cls(Database(database_url, read_only=read_only))

    @property
    def database_url(self) -> str:
        """The configured SQLAlchemy URL."""
        return self._database.database_url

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
            with self._database.session() as session:
                existing = session.get(RunRow, manifest.run_id)
                if existing is not None:
                    if not replace:
                        raise DuplicateRunError(f"run already exists: {manifest.run_id}")
                    session.delete(existing)
                    session.flush()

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
                for event in event_list:
                    session.add(_event_row(event))
                for event in event_list:
                    if event.evidence.clip_path is not None:
                        session.add(_clip_row(event, now))
        except DuplicateRunError:
            raise
        except SQLAlchemyError as exc:
            raise StorageError(f"cannot persist run {manifest.run_id}: {exc}") from exc

    def get_run(self, run_id: str) -> StoredRun | None:
        """Return a persisted run and its output root."""
        with self._database.session() as session:
            row = session.get(RunRow, run_id)
            if row is None:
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

    def list_events(self, filters: EventFilter | None = None) -> tuple[list[Event], int]:
        """Return matching events and the total count before limit/offset."""
        filters = filters or EventFilter()
        conditions = []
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
        if filters.review_status is not None:
            conditions.append(EventRow.review_status == filters.review_status.value)
        if filters.run_id is not None:
            conditions.append(EventRow.run_id == filters.run_id)

        with self._database.session() as session:
            total = session.scalar(
                select(func.count()).select_from(EventRow).where(*conditions)
            )
            rows = session.scalars(
                select(EventRow)
                .where(*conditions)
                .order_by(
                    EventRow.start_timestamp.desc().nullslast(),
                    EventRow.created_at.desc(),
                    EventRow.event_id,
                )
                .limit(filters.limit)
                .offset(filters.offset)
            ).all()
            return [Event.model_validate_json(row.event_json) for row in rows], int(total or 0)

    def list_event_zones(self, run_id: str) -> list[str]:
        """Return all zone IDs represented in a run's candidate events."""
        with self._database.session() as session:
            zones = session.scalars(
                select(EventRow.zone_id)
                .where(EventRow.run_id == run_id, EventRow.zone_id.is_not(None))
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
            return None if row is None else Event.model_validate_json(row.event_json)

    def review_event(
        self,
        event_id: str,
        review_status: ReviewStatus,
        *,
        note: str | None = None,
        actor: str = "local",
    ) -> tuple[Event, AuditEntry]:
        """Apply a human review and append an audit row."""
        self._ensure_writable("review_event")
        if review_status is ReviewStatus.PENDING:
            raise InvalidReviewError("review status cannot be set back to pending")
        with self._database.session() as session:
            row = session.get(EventRow, event_id)
            if row is None:
                raise EventNotFoundError(f"event not found: {event_id}")
            event = Event.model_validate_json(row.event_json)
            previous = _review_value(event)
            reviewed_at = utcnow()
            updated = Event.model_validate(
                {
                    **event.model_dump(),
                    "review_status": review_status,
                    "review_note": note or None,
                    "reviewed_at": reviewed_at,
                }
            )
            row.event_json = updated.model_dump_json()
            row.review_status = review_status.value
            row.review_note = note or None
            row.reviewed_at = _iso(reviewed_at)
            audit = AuditRow(
                event_id=event_id,
                run_id=event.run_id,
                action="review",
                previous_value=_json_dump(previous),
                new_value=_json_dump(_review_value(updated)),
                note=note or None,
                actor=actor,
                created_at=_iso(reviewed_at),
            )
            session.add(audit)
            session.flush()
            session.refresh(audit)
            return updated, _audit_model(audit)

    def list_audit(self, event_id: str) -> list[AuditEntry]:
        """Return audit history for one event, oldest first."""
        with self._database.session() as session:
            if session.get(EventRow, event_id) is None:
                raise EventNotFoundError(f"event not found: {event_id}")
            rows = session.scalars(
                select(AuditRow)
                .where(AuditRow.event_id == event_id)
                .order_by(AuditRow.audit_id)
            ).all()
            return [_audit_model(row) for row in rows]

    def list_recent_audit(
        self,
        *,
        limit: int = 200,
        action: str | None = None,
    ) -> list[AuditEntry]:
        """Return recent audit entries across all events and purge actions, newest first."""
        with self._database.session() as session:
            statement = select(AuditRow).order_by(AuditRow.audit_id.desc()).limit(limit)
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
            if run is None:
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
    ) -> PurgeResult:
        """Delete old events and their clip/keyframe files. Returns counts."""
        self._ensure_writable("purge")
        if older_than_days < 0:
            raise ValueError("older_than_days must be non-negative")
        now = now or utcnow()
        cutoff = now - timedelta(days=older_than_days)
        cutoff_iso = _iso(cutoff) or ""

        events = 0
        clips = 0
        keyframes = 0
        missing = 0
        unsafe = 0
        with self._database.session() as session:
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
                root = Path(run.output_dir).resolve()
                paths: list[str] = []
                if event.evidence.clip_path is not None:
                    paths.append(event.evidence.clip_path)
                    clips += 1
                paths.extend(event.evidence.keyframe_paths)
                keyframes += len(event.evidence.keyframe_paths)
                for relative in paths:
                    resolved = _safe_path(root, relative)
                    if resolved is None:
                        unsafe += 1
                        continue
                    if not resolved.is_file():
                        missing += 1
                        continue
                    if not dry_run:
                        resolved.unlink()
                if not dry_run:
                    session.delete(row)
                events += 1

            if not dry_run:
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
                        created_at=_iso(now),
                    )
                )

        return PurgeResult(
            events=events,
            clips=clips,
            keyframes=keyframes,
            missing_files=missing,
            unsafe_paths=unsafe,
            dry_run=dry_run,
            cutoff=cutoff,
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

    def clear_all(self) -> int:
        """Delete all persisted runs, events, clips, audit entries, and telemetry rows."""
        self._ensure_writable("clear_all")
        with self._database.session() as session:
            deleted_runs = int(session.scalar(select(func.count()).select_from(RunRow)) or 0)
            session.execute(delete(ClipRow))
            session.execute(delete(AuditRow))
            session.execute(delete(EventRow))
            session.execute(delete(MachineStateRow))
            session.execute(delete(RunRow))
            return deleted_runs
