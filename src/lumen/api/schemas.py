"""Request and response contracts for the Lumen API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lumen.auth.rbac import Permission, Role
from lumen.schemas import AuditEntry, DismissalReason, Event, MachineStateRecord, ReviewStatus
from lumen.storage.repository import REVIEW_NOTE_MAX_LENGTH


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


class CameraGrantsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cameras: list[str] = Field(max_length=128)


class ReviewRequest(BaseModel):
    """Human review of one candidate event."""

    model_config = ConfigDict(extra="forbid")

    review_status: ReviewStatus
    note: str = Field(strict=True, min_length=1, max_length=REVIEW_NOTE_MAX_LENGTH)
    dismissal_reason: DismissalReason | None = None

    @field_validator("note", mode="before")
    @classmethod
    def _strip_note(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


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


class LoginRequest(BaseModel):
    """Username/email and password login payload."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=1024)


class UserResponse(BaseModel):
    """Public user identity record (never exposes password hash)."""

    user_id: str
    username: str
    email: str | None
    display_name: str
    role: Role
    is_active: bool
    last_login_at: datetime | None
    created_at: datetime
    updated_at: datetime


class AuthMeResponse(BaseModel):
    """Current authenticated principal, role, and granted permissions."""

    user_id: str | None
    username: str
    display_name: str
    role: Role
    permissions: list[Permission]
    auth_method: str
    session_id: str | None = None
    api_key_id: str | None = None


class LoginResponse(BaseModel):
    """Issued bearer session token and user profile."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: datetime
    session_id: str
    user: UserResponse


class LogoutResponse(BaseModel):
    """Logout acknowledgement."""

    revoked: bool


class ChangePasswordRequest(BaseModel):
    """Self-service password update."""

    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=12, max_length=1024)


class AdminResetPasswordRequest(BaseModel):
    """Administrator password reset."""

    model_config = ConfigDict(extra="forbid")

    new_password: str = Field(min_length=12, max_length=1024)


class CreateUserRequest(BaseModel):
    """Administrator user creation payload."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=2, max_length=63)
    password: str = Field(min_length=12, max_length=1024)
    display_name: str = Field(default="", max_length=128)
    email: str | None = Field(default=None, max_length=255)
    role: Role = Role.VIEWER
    is_active: bool = True


class UpdateRoleRequest(BaseModel):
    """Administrator role assignment change."""

    model_config = ConfigDict(extra="forbid")

    role: Role


class SessionResponse(BaseModel):
    """Server-side session metadata (never includes session secret)."""

    session_id: str
    user_id: str
    auth_method: str
    ip_address: str | None
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime
    revoked_at: datetime | None
    revoked_reason: str | None


class CreateApiKeyRequest(BaseModel):
    """Issue a new user-scoped API key."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)
    scopes: list[Permission] | None = None


class ApiKeyResponse(BaseModel):
    """API key metadata (never includes raw secret or hash)."""

    key_id: str
    user_id: str
    name: str
    key_prefix: str
    scopes: list[Permission] | None
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by_user_id: str | None
    created_at: datetime


class CreateApiKeyResponse(BaseModel):
    """Returned once on API key creation with the one-time raw key."""

    api_key: ApiKeyResponse
    raw_key: str


class SecurityAuditResponse(BaseModel):
    """Structured security audit log record."""

    audit_id: int
    event_uuid: str
    actor_user_id: str | None
    actor_label: str
    action: str
    target_type: str | None
    target_id: str | None
    outcome: Literal["success", "denied", "failure"]
    request_id: str | None
    source_ip: str | None
    metadata: dict[str, Any] | None
    created_at: datetime
