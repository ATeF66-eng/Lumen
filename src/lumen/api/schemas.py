"""Request and response contracts for the Lumen API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from lumen.schemas import AuditEntry, Event, MachineStateRecord, ReviewStatus


class MachineTelemetryListResponse(BaseModel):
    """Recent machine-state telemetry records ingested from KAI or PLC bridges."""

    items: list[MachineStateRecord]


class PurgeRequest(BaseModel):
    """Trigger retention purge for events and evidence files older than ``older_than_days``."""

    model_config = ConfigDict(extra="forbid")

    older_than_days: int = Field(default=30, ge=0)
    dry_run: bool = False


class PurgeResponse(BaseModel):
    """Retention purge counts and cutoff timestamp."""

    dry_run: bool
    older_than_days: int
    cutoff: datetime
    events: int
    clips: int
    keyframes: int
    missing_files: int
    unsafe_paths: int


class ReviewRequest(BaseModel):
    """Human review of one candidate event."""

    model_config = ConfigDict(extra="forbid")

    review_status: ReviewStatus
    note: str | None = Field(default=None, max_length=2000)


class ReviewResponse(BaseModel):
    """The updated event and the audit row written for the review."""

    event: Event
    audit: AuditEntry


class EventListResponse(BaseModel):
    """Paged event list with the total count before paging."""

    items: list[Event]
    total: int
    limit: int
    offset: int


class HealthResponse(BaseModel):
    """Liveness and database readiness."""

    status: Literal["ok"]
    database: Literal["ok"]
    version: str
