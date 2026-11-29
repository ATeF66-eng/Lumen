"""Request and response contracts for the Lumen API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from lumen.schemas import AuditEntry, Event, ReviewStatus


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
