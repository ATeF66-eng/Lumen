"""SQLAlchemy 2.0 tables for runs, events, clips, and audit history.

The database is a queryable projection over the JSONL/JSON artifacts. Full schema records are
stored as JSON alongside indexed scalar columns so the API can filter without re-reading files.
"""

from __future__ import annotations

from sqlalchemy import Boolean, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all Lumen tables."""


class RunRow(Base):
    """One completed or failed pipeline run."""

    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    camera_id: Mapped[str] = mapped_column(String(128), index=True)
    config_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), index=True)
    timestamp_source: Mapped[str] = mapped_column(String(32))
    started_at: Mapped[str] = mapped_column(String(40), index=True)
    finished_at: Mapped[str] = mapped_column(String(40), index=True)
    processed_frames: Mapped[int] = mapped_column(Integer)
    duration_s: Mapped[float]
    output_dir: Mapped[str] = mapped_column(Text)
    manifest_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String(40), index=True)

    events: Mapped[list[EventRow]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class LiveRunRow(Base):
    """Provenance for a run registered through the authenticated live API."""

    __tablename__ = "live_runs"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id", ondelete="CASCADE"),
                                         primary_key=True)
    key_id: Mapped[str] = mapped_column(String(128))


class LiveEventReceiptRow(Base):
    """Keep idempotency receipts until the run is purged, including after evidence expiry."""

    __tablename__ = "live_event_receipts"

    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("live_runs.run_id", ondelete="CASCADE"),
                                         index=True)
    digest: Mapped[str] = mapped_column(String(64))


class EventRow(Base):
    """A reviewable candidate event plus indexed filter columns."""

    __tablename__ = "events"

    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"),
        index=True,
    )
    camera_id: Mapped[str] = mapped_column(String(128), index=True)
    event_type: Mapped[str] = mapped_column(String(32), index=True)
    event_status: Mapped[str] = mapped_column(String(32))
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    zone_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    workstation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    start_video_time_s: Mapped[float]
    end_video_time_s: Mapped[float]
    start_timestamp: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    end_timestamp: Mapped[str | None] = mapped_column(String(40), nullable=True)
    timestamp_source: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float | None] = mapped_column(nullable=True)
    confidence_basis: Mapped[str] = mapped_column(String(128))
    rule_id: Mapped[str] = mapped_column(String(64))
    rule_version: Mapped[str] = mapped_column(String(32))
    review_status: Mapped[str] = mapped_column(String(32), index=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    event_json: Mapped[str] = mapped_column(Text)

    run: Mapped[RunRow] = relationship(back_populates="events")
    clip: Mapped[ClipRow | None] = relationship(
        back_populates="event",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )
    audit_entries: Mapped[list[AuditRow]] = relationship(
        back_populates="event",
        passive_deletes=True,
    )


class ClipRow(Base):
    """One evidence clip per event. The clip id equals the event id in Phase 1."""

    __tablename__ = "clips"

    clip_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        ForeignKey("events.event_id", ondelete="CASCADE"),
        unique=True,
        index=True,
    )
    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"),
        index=True,
    )
    path: Mapped[str] = mapped_column(Text)
    start_frame: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_frame: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    bbox_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[str] = mapped_column(String(40), index=True)

    event: Mapped[EventRow] = relationship(back_populates="clip")


class AuditRow(Base):
    """Append-only review and purge audit history."""

    __tablename__ = "audit_log"

    audit_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str | None] = mapped_column(
        ForeignKey("events.event_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.run_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(32), index=True)
    previous_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    actor: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[str] = mapped_column(String(40), index=True)

    event: Mapped[EventRow | None] = relationship(back_populates="audit_entries")


class MachineStateRow(Base):
    """Timestamped machine-state telemetry ingested from KAI or PLC feeds."""

    __tablename__ = "machine_states"

    telemetry_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workstation_id: Mapped[str] = mapped_column(String(128), index=True)
    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    state: Mapped[str] = mapped_column(String(32), index=True)
    timestamp: Mapped[str] = mapped_column(String(40), index=True)
    source: Mapped[str] = mapped_column(String(64))
    cycle_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    record_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String(40), index=True)


class UserRow(Base):
    """Persistent user identity independent of sessions or API keys."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    email: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True, index=True)
    display_name: Mapped[str] = mapped_column(String(128))
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(32), index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    token_version: Mapped[int] = mapped_column(Integer, default=1)
    failed_login_attempts: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[str | None] = mapped_column(String(40), nullable=True)
    last_login_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    updated_at: Mapped[str] = mapped_column(String(40))

    sessions: Mapped[list[AuthSessionRow]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    api_keys: Mapped[list[ApiKeyRow]] = relationship(
        back_populates="user",
        foreign_keys="ApiKeyRow.user_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class CameraGrantRow(Base):
    """One camera entitlement for a restricted reviewer."""

    __tablename__ = "camera_grants"

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True,
    )
    camera_id: Mapped[str] = mapped_column(String(128), primary_key=True)


class WorkerAliasRow(Base):
    """A manual alias attached to a temporary track in a specific camera run."""

    __tablename__ = "worker_alias_bindings"

    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"), primary_key=True,
    )
    camera_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    track_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    alias: Mapped[str] = mapped_column(String(64))
    updated_by: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[str] = mapped_column(String(40))


class WorkerRow(Base):
    """A registered worker. Erased workers keep only their ID so it is never issued again."""

    __tablename__ = "workers"

    worker_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    number: Mapped[int] = mapped_column(Integer, unique=True)
    name: Mapped[str] = mapped_column(String(128))
    employee_number: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_erased: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[str] = mapped_column(String(40))
    updated_at: Mapped[str] = mapped_column(String(40))


class WorkerTagRow(Base):
    """One printed tag code. Codes are issued once and stay retired when replaced."""

    __tablename__ = "worker_tags"

    tag_code: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    worker_id: Mapped[str] = mapped_column(ForeignKey("workers.worker_id"), index=True)
    issued_at: Mapped[str] = mapped_column(String(40))
    issued_by: Mapped[str] = mapped_column(String(64))
    retired_at: Mapped[str | None] = mapped_column(String(40), nullable=True)


class EventWorkerRow(Base):
    """The worker linked to an event, set by a tag reading or corrected by a reviewer."""

    __tablename__ = "event_workers"

    event_id: Mapped[str] = mapped_column(
        ForeignKey("events.event_id", ondelete="CASCADE"), primary_key=True,
    )
    worker_id: Mapped[str] = mapped_column(ForeignKey("workers.worker_id"), index=True)
    source: Mapped[str] = mapped_column(String(16))
    updated_by: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[str] = mapped_column(String(40))


class AuthSessionRow(Base):
    """Server-side authenticated session for dashboard or API bearer tokens."""

    __tablename__ = "auth_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    auth_method: Mapped[str] = mapped_column(String(32), index=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    last_seen_at: Mapped[str] = mapped_column(String(40), index=True)
    expires_at: Mapped[str] = mapped_column(String(40), index=True)
    revoked_at: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    revoked_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)

    user: Mapped[UserRow] = relationship(back_populates="sessions")


class ApiKeyRow(Base):
    """Hashed, user-bound API credentials with expiration and revocation."""

    __tablename__ = "api_keys"

    key_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
    )
    name: Mapped[str] = mapped_column(String(128))
    key_prefix: Mapped[str] = mapped_column(String(20), index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    scopes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    revoked_at: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    last_used_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.user_id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[str] = mapped_column(String(40), index=True)

    user: Mapped[UserRow] = relationship(
        back_populates="api_keys",
        foreign_keys=[user_id],
    )


class SecurityAuditRow(Base):
    """Append-only security audit log for authentication, RBAC, and admin actions."""

    __tablename__ = "security_audit_log"

    audit_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_uuid: Mapped[str] = mapped_column(String(36), unique=True, index=True)
    actor_user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    actor_label: Mapped[str] = mapped_column(String(128), index=True)
    action: Mapped[str] = mapped_column(String(64), index=True)
    target_type: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    target_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    outcome: Mapped[str] = mapped_column(String(16), index=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    source_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), index=True)


class EvidenceDeletionOutboxRow(Base):
    """Transactional outbox for pending physical evidence deletions after purge commit."""

    __tablename__ = "evidence_deletion_outbox"

    outbox_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(128), index=True)
    run_id: Mapped[str] = mapped_column(String(128), index=True)
    run_output_dir: Mapped[str] = mapped_column(Text)
    relative_path: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    updated_at: Mapped[str] = mapped_column(String(40))
    completed_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
