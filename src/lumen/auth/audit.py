"""Structured security audit logging with secret redaction and metadata sanitization."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from lumen.storage.db import Database
from lumen.storage.models import SecurityAuditRow

logger = logging.getLogger(__name__)

AuditOutcome = Literal["success", "denied", "failure"]

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "api_key",
    "apikey",
    "x-api-key",
    "key_hash",
    "password_hash",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "raw_key",
)

_TOKEN_VALUE_RE = re.compile(
    r"(lmn1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|lmn_k_[^\s,;\"']+|Bearer\s+[^\s,;\"']+|(?<=://)[^:/\s]+:[^@/\s]+(?=@))",
    re.IGNORECASE,
)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MAX_STRING_LENGTH = 512
_MAX_LIST_ITEMS = 50
_MAX_NESTING_DEPTH = 8


class SecurityAuditError(RuntimeError):
    """Raised when a security-critical audit record cannot be persisted."""


@dataclass(frozen=True, slots=True)
class SecurityAuditEntry:
    """Immutable view of one persisted security audit log row."""

    audit_id: int
    event_uuid: str
    actor_user_id: str | None
    actor_label: str
    action: str
    target_type: str | None
    target_id: str | None
    outcome: AuditOutcome
    request_id: str | None
    source_ip: str | None
    metadata: dict[str, Any] | None
    created_at: datetime


def sanitize_audit_text(value: str | None, *, max_length: int = _MAX_STRING_LENGTH) -> str | None:
    """Strip control characters, redact inline token patterns, and cap length."""
    if value is None:
        return None
    cleaned = _CONTROL_CHAR_RE.sub(" ", str(value)).strip()
    cleaned = _TOKEN_VALUE_RE.sub("[REDACTED]", cleaned)
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 3] + "..."
    return cleaned


def _is_sensitive_key(key: str) -> bool:
    lowered = key.strip().lower()
    return any(part in lowered for part in _SENSITIVE_KEY_SUBSTRINGS)


def sanitize_audit_value(
    value: Any,
    *,
    key_name: str | None = None,
    _depth: int = 0,
) -> Any:
    """Recursively redact sensitive keys/values and sanitize untrusted strings."""
    if key_name is not None and _is_sensitive_key(key_name):
        return "[REDACTED]"
    if _depth >= _MAX_NESTING_DEPTH:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    if isinstance(value, str):
        return sanitize_audit_text(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= _MAX_LIST_ITEMS:
                sanitized["_truncated"] = True
                break
            key_str = sanitize_audit_text(str(k), max_length=128) or "key"
            sanitized[key_str] = sanitize_audit_value(
                v, key_name=key_str, _depth=_depth + 1
            )
        return sanitized
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)[:_MAX_LIST_ITEMS]
        return [sanitize_audit_value(item, _depth=_depth + 1) for item in items]
    return sanitize_audit_text(str(value))


def sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a JSON-safe, secret-redacted copy of ``metadata``."""
    if not metadata:
        return None
    cleaned = sanitize_audit_value(metadata)
    if not isinstance(cleaned, dict) or not cleaned:
        return None
    return cleaned


def build_security_audit_row(
    *,
    actor_user_id: str | None,
    actor_label: str,
    action: str,
    outcome: AuditOutcome,
    target_type: str | None = None,
    target_id: str | None = None,
    request_id: str | None = None,
    source_ip: str | None = None,
    metadata: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> SecurityAuditRow:
    """Build an ORM :class:`SecurityAuditRow` with sanitized fields."""
    ts = (created_at or datetime.now(UTC)).astimezone(UTC)
    safe_meta = sanitize_metadata(metadata)
    return SecurityAuditRow(
        event_uuid=str(uuid.uuid4()),
        actor_user_id=sanitize_audit_text(actor_user_id, max_length=36),
        actor_label=sanitize_audit_text(actor_label, max_length=128) or "unknown",
        action=sanitize_audit_text(action, max_length=64) or "unknown",
        target_type=sanitize_audit_text(target_type, max_length=64),
        target_id=sanitize_audit_text(target_id, max_length=128),
        outcome=outcome,
        request_id=sanitize_audit_text(request_id, max_length=64),
        source_ip=sanitize_audit_text(source_ip, max_length=64),
        metadata_json=(
            json.dumps(safe_meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if safe_meta is not None
            else None
        ),
        created_at=ts.isoformat(),
    )


def _row_to_entry(row: SecurityAuditRow) -> SecurityAuditEntry:
    created = datetime.fromisoformat(row.created_at)
    if created.tzinfo is None or created.utcoffset() is None:
        created = created.replace(tzinfo=UTC)
    meta = json.loads(row.metadata_json) if row.metadata_json else None
    outcome: AuditOutcome = (
        row.outcome if row.outcome in ("success", "denied", "failure") else "failure"  # type: ignore[assignment]
    )
    return SecurityAuditEntry(
        audit_id=row.audit_id,
        event_uuid=row.event_uuid,
        actor_user_id=row.actor_user_id,
        actor_label=row.actor_label,
        action=row.action,
        target_type=row.target_type,
        target_id=row.target_id,
        outcome=outcome,
        request_id=row.request_id,
        source_ip=row.source_ip,
        metadata=meta,
        created_at=created.astimezone(UTC),
    )


def add_security_audit_in_session(
    session: Session,
    *,
    actor_user_id: str | None,
    actor_label: str,
    action: str,
    outcome: AuditOutcome,
    target_type: str | None = None,
    target_id: str | None = None,
    request_id: str | None = None,
    source_ip: str | None = None,
    metadata: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> SecurityAuditRow:
    """Append a security audit row inside an existing SQLAlchemy transaction."""
    row = build_security_audit_row(
        actor_user_id=actor_user_id,
        actor_label=actor_label,
        action=action,
        outcome=outcome,
        target_type=target_type,
        target_id=target_id,
        request_id=request_id,
        source_ip=source_ip,
        metadata=metadata,
        created_at=created_at,
    )
    session.add(row)
    return row


class SecurityAuditLogger:
    """Dedicated persistence & query interface for security audit events."""

    def __init__(self, database: Database) -> None:
        self._database = database

    def record(
        self,
        *,
        actor_user_id: str | None,
        actor_label: str,
        action: str,
        outcome: AuditOutcome,
        target_type: str | None = None,
        target_id: str | None = None,
        request_id: str | None = None,
        source_ip: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: datetime | None = None,
        fail_closed: bool = True,
    ) -> SecurityAuditEntry | None:
        """Persist a security audit row. Raises :class:`SecurityAuditError` if ``fail_closed``."""
        if self._database.read_only:
            if fail_closed:
                raise SecurityAuditError("cannot write security audit log on read-only database")
            logger.warning("security audit skipped on read-only database: action=%s", action)
            return None
        try:
            with self._database.session() as session:
                row = add_security_audit_in_session(
                    session,
                    actor_user_id=actor_user_id,
                    actor_label=actor_label,
                    action=action,
                    outcome=outcome,
                    target_type=target_type,
                    target_id=target_id,
                    request_id=request_id,
                    source_ip=source_ip,
                    metadata=metadata,
                    created_at=created_at,
                )
                session.flush()
                session.refresh(row)
                return _row_to_entry(row)
        except SQLAlchemyError as exc:
            logger.error(
                "failed to write security audit event action=%s error_type=%s",
                action, type(exc).__name__,
            )
            if fail_closed:
                raise SecurityAuditError(
                    f"failed to record security audit event {action} ({type(exc).__name__})"
                ) from None
            return None

    def list_events(
        self,
        *,
        limit: int = 200,
        offset: int = 0,
        action: str | None = None,
        actor_user_id: str | None = None,
        outcome: AuditOutcome | None = None,
    ) -> list[SecurityAuditEntry]:
        """Query recent security audit events, newest first."""
        bounded_limit = max(1, min(int(limit), 1000))
        bounded_offset = max(0, int(offset))
        stmt = select(SecurityAuditRow)
        if action is not None and action.strip():
            stmt = stmt.where(SecurityAuditRow.action == action.strip())
        if actor_user_id is not None and actor_user_id.strip():
            stmt = stmt.where(SecurityAuditRow.actor_user_id == actor_user_id.strip())
        if outcome is not None:
            stmt = stmt.where(SecurityAuditRow.outcome == outcome)
        stmt = (
            stmt.order_by(SecurityAuditRow.audit_id.desc())
            .limit(bounded_limit)
            .offset(bounded_offset)
        )
        with self._database.session() as session:
            rows = session.scalars(stmt).all()
            return [_row_to_entry(row) for row in rows]
