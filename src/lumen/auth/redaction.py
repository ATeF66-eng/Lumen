"""Field-level redaction helpers for worker identity across API and dashboard boundaries."""

from __future__ import annotations

from typing import Any

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.schemas import AuditEntry, Event

RESTRICTED_WORKER_IDENTITY_MESSAGE = "Worker identity restricted by your access permissions."

WORKER_AUDIT_ACTIONS: frozenset[str] = frozenset({
    "worker_add",
    "worker_tag",
    "worker_active",
    "worker_erase",
    "worker_correct",
})

RESTRICTED_WORKER_AUDIT_KEYS: frozenset[str] = frozenset({
    "worker_id",
    "tag_code",
    "tag_reads",
    "alias",
    "name",
    "employee_number",
    "unlinked_events",
})


def _contains_restricted_worker_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            key in RESTRICTED_WORKER_AUDIT_KEYS or _contains_restricted_worker_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_restricted_worker_key(item) for item in value)
    return False


def _sanitize_audit_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _sanitize_audit_payload(item)
            for key, item in value.items()
            if key not in RESTRICTED_WORKER_AUDIT_KEYS
        }
    if isinstance(value, list):
        return [_sanitize_audit_payload(item) for item in value]
    return value


def is_worker_audit_entry(entry: AuditEntry) -> bool:
    """Return True when an audit entry represents or carries worker identity metadata."""
    return (
        entry.action in WORKER_AUDIT_ACTIONS
        or _contains_restricted_worker_key(entry.previous_value)
        or _contains_restricted_worker_key(entry.new_value)
    )


def redact_event_for_context(event: Event, ctx: AuthContext) -> Event:
    """Return a copy of ``event`` with worker identity removed unless ``WORKERS_READ`` is held.

    Never mutates the input model or persisted database rows.
    """
    if ctx.can(Permission.WORKERS_READ) or event.worker is None:
        return event
    return event.model_copy(update={"worker": None})


def redact_audit_for_context(entry: AuditEntry, ctx: AuthContext) -> AuditEntry:
    """Return a copy of ``entry`` with worker identity removed unless ``WORKERS_READ`` is held.

    Never mutates the input model or persisted database rows.
    """
    if ctx.can(Permission.WORKERS_READ):
        return entry
    is_worker_action = entry.action in WORKER_AUDIT_ACTIONS
    has_sensitive_key = (
        _contains_restricted_worker_key(entry.previous_value)
        or _contains_restricted_worker_key(entry.new_value)
    )
    if not (is_worker_action or has_sensitive_key):
        return entry
    sanitized_prev = (
        None
        if is_worker_action
        else (
            _sanitize_audit_payload(entry.previous_value)
            if entry.previous_value is not None
            else None
        )
    )
    sanitized_new = (
        None
        if is_worker_action
        else (
            _sanitize_audit_payload(entry.new_value)
            if entry.new_value is not None
            else None
        )
    )
    return entry.model_copy(
        update={
            "previous_value": sanitized_prev,
            "new_value": sanitized_new,
            "note": None if is_worker_action and entry.note is not None else entry.note,
        }
    )
