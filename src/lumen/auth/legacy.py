"""Explicit, transactional import of Phase 1 account verifiers."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from sqlalchemy import select

from lumen.auth.audit import add_security_audit_in_session
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role
from lumen.auth.service import (
    AuthConflictError,
    _camera_grants,
    _iso,
    _normalize_username,
    _utc_now,
)
from lumen.storage.db import Database
from lumen.storage.models import CameraGrantRow, UserRow


class _LegacyAccount(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    username: str
    role: Literal["admin", "developer", "reviewer"]
    password_hash: SecretStr
    cameras: frozenset[str] | None = None


class _LegacyAccounts(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    accounts: list[_LegacyAccount] = Field(min_length=1)


def _verifier(legacy: SecretStr) -> str:
    salt, separator, digest = legacy.get_secret_value().partition(":")
    if separator != ":" or len(salt) != 32 or len(digest) != 64:
        raise ValueError("invalid legacy verifier")
    salt_bytes, digest_bytes = bytes.fromhex(salt), bytes.fromhex(digest)
    if len(salt_bytes) != 16 or len(digest_bytes) != 32:
        raise ValueError("invalid legacy verifier")
    return "$scrypt$n=32768,r=8,p=1$" + b64encode(salt_bytes).decode() + "$" + b64encode(digest_bytes).decode()


def import_accounts(database: Database, path: Path, *, actor: AuthContext) -> int:
    """Copy legacy identities without changing an existing account, verifier, or entitlement."""
    actor.require(Permission.USERS_WRITE)
    import re

    roles = {"admin": Role.ADMIN, "developer": Role.ENGINEER, "reviewer": Role.REVIEWER}
    records = {}
    try:
        with path.open("rb") as source:
            data = source.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("legacy account file is too large")
        for account in _LegacyAccounts.model_validate_json(data).accounts:
            username = _normalize_username(account.username)
            role = roles[account.role]
            cameras = account.cameras or frozenset()
            if username in records or (role is Role.REVIEWER) != bool(cameras):
                raise ValueError("invalid account names or camera scopes")
            if len(cameras) > 128 or any(
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", cam) for cam in cameras
            ):
                raise ValueError("invalid camera grants")
            records[username] = (role, _verifier(account.password_hash), cameras)
    except (OSError, ValidationError, ValueError) as exc:
        raise ValueError("legacy account file is unavailable or invalid") from exc
    created = 0
    now = _iso(_utc_now())
    with database.write_session() as session:
        for username, (role, verifier, cameras) in records.items():
            existing = session.scalar(select(UserRow).where(UserRow.username == username))
            if existing is not None:
                if (existing.role, existing.password_hash, _camera_grants(session, existing)) != (
                    role, verifier, cameras,
                ):
                    raise AuthConflictError(f"existing account conflicts with import: {username}")
                continue
            user_id = str(uuid4())
            session.add(UserRow(
                user_id=user_id, username=username, display_name=username, password_hash=verifier,
                role=role, is_active=True, created_at=now, updated_at=now,
            ))
            session.flush()
            session.add_all(CameraGrantRow(user_id=user_id, camera_id=cam) for cam in cameras)
            add_security_audit_in_session(
                session, actor_user_id=actor.user_id, actor_label=actor.actor_label,
                action="auth.user.import_legacy", outcome="success", target_type="user",
                target_id=user_id, metadata={"role": role.value, "cameras": sorted(cameras)},
            )
            created += 1
    return created
