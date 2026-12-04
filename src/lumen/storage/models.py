"""SQLAlchemy 2.0 tables for runs, events, clips, and audit history.

The database is a queryable projection over the JSONL/JSON artifacts. Full schema records are
stored as JSON alongside indexed scalar columns so the API can filter without re-reading files.
"""

from __future__ import annotations

from sqlalchemy import ForeignKey, Integer, String, Text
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
