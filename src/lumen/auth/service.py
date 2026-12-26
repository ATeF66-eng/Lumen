"""Central authentication, identity, session, and API key management service."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import delete, func, inspect, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from lumen.auth.audit import (
    AuditOutcome,
    SecurityAuditEntry,
    SecurityAuditLogger,
    add_security_audit_in_session,
)
from lumen.auth.context import AuthContext
from lumen.auth.passwords import (
    DEFAULT_SCRYPT_N,
    DEFAULT_SCRYPT_P,
    DEFAULT_SCRYPT_R,
    MAX_PASSWORD_LENGTH,
    hash_password,
    validate_password_policy,
    verify_password,
)
from lumen.auth.rbac import Permission, Role, parse_role, permissions_for_role
from lumen.auth.tokens import generate_api_key, hash_token, sign_session_token, verify_session_token
from lumen.config import Settings
from lumen.storage.db import Database
from lumen.storage.models import ApiKeyRow, AuthSessionRow, CameraGrantRow, UserRow

_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Precomputed scrypt hash used to equalize timing when a username does not exist.
_DUMMY_PASSWORD_HASH = hash_password(
    "Lumen-Timing-Equalizer-Do-Not-Use-00!",
    n=DEFAULT_SCRYPT_N,
    r=DEFAULT_SCRYPT_R,
    p=DEFAULT_SCRYPT_P,
)


class AuthError(RuntimeError):
    """Base error for authentication and identity operations."""


class AuthenticationError(AuthError):
    """Raised when credentials, tokens, or sessions are invalid, expired, or disabled."""


class AuthConfigError(AuthError):
    """Raised when authentication configuration or secrets are missing or invalid."""


class DuplicateUserError(AuthError):
    """Raised when username or email violates uniqueness."""


class UserNotFoundError(AuthError):
    """Raised when a user record does not exist."""


class SessionNotFoundError(AuthError):
    """Raised when a session record does not exist."""


class ApiKeyNotFoundError(AuthError):
    """Raised when an API key record does not exist."""


class AuthConflictError(AuthError):
    """Raised on unsafe administrative mutations or repeated bootstrap attempts."""


@dataclass(frozen=True, slots=True)
class UserRecord:
    """Safe representation of a persistent user account (never includes password hash)."""

    user_id: str
    username: str
    email: str | None
    display_name: str
    role: Role
    is_active: bool
    token_version: int
    failed_login_attempts: int
    locked_until: datetime | None
    last_login_at: datetime | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """Safe representation of an active or revoked server-side session (never includes token)."""

    session_id: str
    user_id: str
    auth_method: str
    ip_address: str | None
    user_agent: str | None
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime
    revoked_at: datetime | None
    revoked_reason: str | None


@dataclass(frozen=True, slots=True)
class ApiKeyRecord:
    """Safe representation of a hashed API key (never includes raw key or hash)."""

    key_id: str
    user_id: str
    name: str
    key_prefix: str
    scopes: tuple[Permission, ...] | None
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by_user_id: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class SessionIssueResult:
    """Result of a successful credential login."""

    context: AuthContext
    token: str
    session: SessionRecord
    user: UserRecord


def _utc_now(now: datetime | None = None) -> datetime:
    return (now or datetime.now(UTC)).astimezone(UTC)


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(UTC).isoformat()


def _parse_iso(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _normalize_username(username: str) -> str:
    if not isinstance(username, str):
        raise ValueError("username must be a string")
    cleaned = username.strip().lower()
    if not _USERNAME_RE.fullmatch(cleaned):
        raise ValueError(
            "username must be 2-63 characters using lowercase letters, digits, '.', '_', or '-'"
        )
    return cleaned


def _normalize_email(email: str | None) -> str | None:
    if email is None:
        return None
    cleaned = email.strip().lower()
    if not cleaned:
        return None
    if len(cleaned) > 255 or not _EMAIL_RE.fullmatch(cleaned):
        raise ValueError("invalid email address format")
    return cleaned


def _normalize_display_name(display_name: str, fallback: str) -> str:
    cleaned = (display_name or "").strip() or fallback
    if len(cleaned) > 128:
        raise ValueError("display_name must not exceed 128 characters")
    return cleaned


def _user_record(row: UserRow) -> UserRecord:
    return UserRecord(
        user_id=row.user_id,
        username=row.username,
        email=row.email,
        display_name=row.display_name,
        role=Role(row.role),
        is_active=bool(row.is_active),
        token_version=int(row.token_version),
        failed_login_attempts=int(row.failed_login_attempts),
        locked_until=_parse_iso(row.locked_until),
        last_login_at=_parse_iso(row.last_login_at),
        created_at=_parse_iso(row.created_at) or _utc_now(),
        updated_at=_parse_iso(row.updated_at) or _utc_now(),
    )


def _session_record(row: AuthSessionRow) -> SessionRecord:
    return SessionRecord(
        session_id=row.session_id,
        user_id=row.user_id,
        auth_method=row.auth_method,
        ip_address=row.ip_address,
        user_agent=row.user_agent,
        created_at=_parse_iso(row.created_at) or _utc_now(),
        last_seen_at=_parse_iso(row.last_seen_at) or _utc_now(),
        expires_at=_parse_iso(row.expires_at) or _utc_now(),
        revoked_at=_parse_iso(row.revoked_at),
        revoked_reason=row.revoked_reason,
    )


def _api_key_record(row: ApiKeyRow) -> ApiKeyRecord:
    scopes: tuple[Permission, ...] | None = None
    if row.scopes_json is not None:
        raw_scopes = json.loads(row.scopes_json)
        scopes = tuple(Permission(item) for item in raw_scopes)
    return ApiKeyRecord(
        key_id=row.key_id,
        user_id=row.user_id,
        name=row.name,
        key_prefix=row.key_prefix,
        scopes=scopes,
        expires_at=_parse_iso(row.expires_at),
        revoked_at=_parse_iso(row.revoked_at),
        last_used_at=_parse_iso(row.last_used_at),
        created_by_user_id=row.created_by_user_id,
        created_at=_parse_iso(row.created_at) or _utc_now(),
    )


def _camera_grants(session: Session, user: UserRow) -> frozenset[str]:
    if user.role != Role.REVIEWER:
        return frozenset()
    return frozenset(session.scalars(
        select(CameraGrantRow.camera_id).where(CameraGrantRow.user_id == user.user_id)
    ))


class AuthService:
    """Centralized identity, authentication, session, API key, and security-audit service."""

    def __init__(self, database: Database, settings: Settings) -> None:
        self._database = database
        self._settings = settings
        self.audit = SecurityAuditLogger(database)

    @property
    def read_only(self) -> bool:
        return self._database.read_only

    def _ensure_writable(self, operation: str) -> None:
        if self._database.read_only:
            raise AuthConflictError(f"{operation} is disabled on a read-only database")

    def _require_signing_secret(self) -> str:
        secret = self._settings.auth_secret
        if secret is None:
            raise AuthConfigError(
                "LUMEN_AUTH_SECRET must be configured (at least 32 characters) for token/session authentication"
            )
        raw = secret.get_secret_value().strip()
        if len(raw) < 32:
            raise AuthConfigError("LUMEN_AUTH_SECRET must be at least 32 characters")
        return raw

    def has_users(self) -> bool:
        """Return true if at least one user row exists in the identity store."""
        inspector = inspect(self._database.engine)
        if not inspector.has_table("users"):
            return False
        with self._database.session() as session:
            count = session.scalar(select(func.count()).select_from(UserRow))
            return int(count or 0) > 0

    def has_active_admin(self, *, now: datetime | None = None) -> bool:
        """Return true if at least one usable administrator exists.

        Disabled and temporarily locked accounts do not satisfy the startup
        requirement; an administrator who cannot authenticate is not an active
        administrator.
        """
        inspector = inspect(self._database.engine)
        if not inspector.has_table("users"):
            return False
        now_iso = _iso(_utc_now(now)) or ""
        with self._database.session() as session:
            count = session.scalar(
                select(func.count())
                .select_from(UserRow)
                .where(
                    UserRow.role == Role.ADMIN.value,
                    UserRow.is_active.is_(True),
                    or_(UserRow.locked_until.is_(None), UserRow.locked_until <= now_iso),
                )
            )
            return int(count or 0) > 0

    def create_user(
        self,
        *,
        username: str,
        password: str,
        role: Role | str,
        display_name: str = "",
        email: str | None = None,
        is_active: bool = True,
        actor: AuthContext | None = None,
        source_ip: str | None = None,
        request_id: str | None = None,
        now: datetime | None = None,
    ) -> UserRecord:
        """Create a new user identity with scrypt-hashed password and atomic audit log."""
        self._ensure_writable("create_user")
        if actor is not None:
            actor.require(Permission.USERS_WRITE)
        normalized_username = _normalize_username(username)
        normalized_email = _normalize_email(email)
        parsed_role = role if isinstance(role, Role) else parse_role(role)
        resolved_display = _normalize_display_name(display_name, normalized_username)
        validate_password_policy(password, username=normalized_username)
        pw_hash = hash_password(
            password,
            n=self._settings.scrypt_n,
            r=self._settings.scrypt_r,
            p=self._settings.scrypt_p,
        )
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        user_id = str(uuid.uuid4())
        actor_user_id = actor.user_id if actor is not None else None
        actor_label = actor.actor_label if actor is not None else "system:cli"

        try:
            with self._database.write_session() as session:
                if session.scalar(select(UserRow).where(UserRow.username == normalized_username)):
                    raise DuplicateUserError(f"username already exists: {normalized_username}")
                if normalized_email is not None and session.scalar(
                    select(UserRow).where(UserRow.email == normalized_email)
                ):
                    raise DuplicateUserError(f"email already exists: {normalized_email}")

                row = UserRow(
                    user_id=user_id,
                    username=normalized_username,
                    email=normalized_email,
                    display_name=resolved_display,
                    password_hash=pw_hash,
                    role=parsed_role.value,
                    is_active=bool(is_active),
                    token_version=1,
                    failed_login_attempts=0,
                    locked_until=None,
                    last_login_at=None,
                    created_at=ts_iso,
                    updated_at=ts_iso,
                )
                session.add(row)
                add_security_audit_in_session(
                    session,
                    actor_user_id=actor_user_id,
                    actor_label=actor_label,
                    action="user.created",
                    outcome="success",
                    target_type="user",
                    target_id=user_id,
                    request_id=request_id or (actor.request_id if actor else None),
                    source_ip=source_ip or (actor.source_ip if actor else None),
                    metadata={
                        "username": normalized_username,
                        "role": parsed_role.value,
                        "is_active": bool(is_active),
                    },
                    created_at=ts,
                )
                session.flush()
                return _user_record(row)
        except IntegrityError as exc:
            raise DuplicateUserError("username or email already exists") from exc

    def bootstrap_admin(
        self,
        *,
        username: str,
        password: str,
        display_name: str = "Administrator",
        email: str | None = None,
        skip_if_users_exist: bool = False,
        source_ip: str | None = None,
        now: datetime | None = None,
    ) -> UserRecord | None:
        """Provision the initial administrator without hardcoded credentials."""
        if self._settings.is_public_demo:
            raise AuthConfigError(
                "administrator provisioning is disabled in public demonstration mode"
            )
        self._ensure_writable("bootstrap_admin")
        if self.has_users():
            if skip_if_users_exist:
                return None
            raise AuthConflictError(
                "users already exist in the repository; refusing repeated admin bootstrap"
            )
        normalized_username = _normalize_username(username)
        normalized_email = _normalize_email(email)
        resolved_display = _normalize_display_name(display_name, "Administrator")
        validate_password_policy(password, username=normalized_username)
        pw_hash = hash_password(
            password,
            n=self._settings.scrypt_n,
            r=self._settings.scrypt_r,
            p=self._settings.scrypt_p,
        )
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        user_id = str(uuid.uuid4())
        try:
            with self._database.write_session() as session:
                # Double-check inside serialized write transaction to avoid races.
                existing_count = int(
                    session.scalar(select(func.count()).select_from(UserRow)) or 0
                )
                if existing_count > 0:
                    if skip_if_users_exist:
                        return None
                    raise AuthConflictError(
                        "users already exist in the repository; refusing repeated admin bootstrap"
                    )
                row = UserRow(
                    user_id=user_id,
                    username=normalized_username,
                    email=normalized_email,
                    display_name=resolved_display,
                    password_hash=pw_hash,
                    role=Role.ADMIN.value,
                    is_active=True,
                    token_version=1,
                    failed_login_attempts=0,
                    locked_until=None,
                    last_login_at=None,
                    created_at=ts_iso,
                    updated_at=ts_iso,
                )
                session.add(row)
                add_security_audit_in_session(
                    session,
                    actor_user_id=user_id,
                    actor_label="system:bootstrap",
                    action="bootstrap.admin_provisioned",
                    outcome="success",
                    target_type="user",
                    target_id=user_id,
                    source_ip=source_ip,
                    metadata={"username": normalized_username, "role": Role.ADMIN.value},
                    created_at=ts,
                )
                session.flush()
                total_after = int(
                    session.scalar(select(func.count()).select_from(UserRow)) or 0
                )
                if total_after != 1:
                    if skip_if_users_exist:
                        session.rollback()
                        return None
                    raise AuthConflictError(
                        "users already exist in the repository; refusing repeated admin bootstrap"
                    )
                return _user_record(row)
        except IntegrityError as exc:
            if skip_if_users_exist:
                return None
            raise AuthConflictError(
                "users already exist in the repository; refusing repeated admin bootstrap"
            ) from exc

    def set_camera_grants(
        self, user_id: str, camera_ids: Collection[str], *, actor: AuthContext,
    ) -> frozenset[str]:
        """Replace the camera entitlements for a reviewer and audit the change."""
        actor.require(Permission.USERS_WRITE)
        self._ensure_writable("set_camera_grants")
        cameras = frozenset(camera_ids)
        if len(cameras) > 128 or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", item) for item in cameras
        ):
            raise ValueError("invalid camera grants")
        with self._database.write_session() as session:
            user = session.get(UserRow, user_id)
            if user is None:
                raise UserNotFoundError("user not found")
            if user.role != Role.REVIEWER:
                raise AuthConflictError("camera grants require the reviewer role")
            previous = _camera_grants(session, user)
            if previous != cameras:
                session.execute(delete(CameraGrantRow).where(CameraGrantRow.user_id == user_id))
                session.add_all(CameraGrantRow(user_id=user_id, camera_id=cam) for cam in cameras)
                add_security_audit_in_session(
                    session, actor_user_id=actor.user_id, actor_label=actor.actor_label,
                    action="auth.user.camera_grants", outcome="success", target_type="user",
                    target_id=user_id, request_id=actor.request_id, source_ip=actor.source_ip,
                    metadata={"previous": sorted(previous), "cameras": sorted(cameras)},
                )
        return cameras

    def get_user(self, user_id: str) -> UserRecord | None:
        with self._database.session() as session:
            row = session.get(UserRow, user_id)
            return None if row is None else _user_record(row)

    def get_user_by_username(self, username: str) -> UserRecord | None:
        cleaned = username.strip().lower()
        if not cleaned:
            return None
        with self._database.session() as session:
            row = session.scalar(select(UserRow).where(UserRow.username == cleaned))
            return None if row is None else _user_record(row)

    def list_users(self, *, limit: int = 200, offset: int = 0) -> list[UserRecord]:
        bounded_limit = max(1, min(int(limit), 1000))
        bounded_offset = max(0, int(offset))
        with self._database.session() as session:
            rows = session.scalars(
                select(UserRow)
                .order_by(UserRow.created_at.asc(), UserRow.username.asc())
                .limit(bounded_limit)
                .offset(bounded_offset)
            ).all()
            return [_user_record(row) for row in rows]

    def account_context(self, user_id: str) -> AuthContext | None:
        """Return the rights an active account has at this moment, for work done in its name without a session."""
        with self._database.session() as session:
            row = session.get(UserRow, user_id)
            if row is None or not row.is_active:
                return None
            role = Role(row.role)
            return AuthContext(
                user_id=row.user_id, username=row.username, display_name=row.display_name, role=role,
                permissions=permissions_for_role(role), camera_grants=_camera_grants(session, row),
                auth_method="background", actor_label=f"user:{row.username}",
            )

    def set_user_active(
        self,
        user_id: str,
        *,
        is_active: bool,
        actor: AuthContext,
        now: datetime | None = None,
    ) -> UserRecord:
        """Enable or disable a user account, revoking all active sessions when disabled."""
        self._ensure_writable("set_user_active")
        actor.require(Permission.USERS_WRITE)
        if not is_active and actor.user_id == user_id:
            raise AuthConflictError("administrators cannot disable their own active account")
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        with self._database.write_session() as session:
            stmt = select(UserRow).where(UserRow.user_id == user_id)
            if self._database.engine.dialect.name != "sqlite":
                stmt = stmt.with_for_update()
            row = session.scalar(stmt)
            if row is None:
                raise UserNotFoundError(f"user not found: {user_id}")
            if not is_active and row.role == Role.ADMIN.value and row.is_active:
                active_admins = int(
                    session.scalar(
                        select(func.count())
                        .select_from(UserRow)
                        .where(
                            UserRow.role == Role.ADMIN.value,
                            UserRow.is_active.is_(True),
                            UserRow.user_id != user_id,
                        )
                    )
                    or 0
                )
                if active_admins == 0:
                    raise AuthConflictError("cannot disable the last active administrator")

            row.is_active = bool(is_active)
            row.updated_at = ts_iso
            if is_active:
                row.failed_login_attempts = 0
                row.locked_until = None
            else:
                row.token_version = int(row.token_version) + 1
                active_sessions = session.scalars(
                    select(AuthSessionRow).where(
                        AuthSessionRow.user_id == user_id,
                        AuthSessionRow.revoked_at.is_(None),
                    )
                ).all()
                for sess in active_sessions:
                    sess.revoked_at = ts_iso
                    sess.revoked_reason = "account_disabled"

            add_security_audit_in_session(
                session,
                actor_user_id=actor.user_id,
                actor_label=actor.actor_label,
                action="user.enabled" if is_active else "user.disabled",
                outcome="success",
                target_type="user",
                target_id=user_id,
                request_id=actor.request_id,
                source_ip=actor.source_ip,
                metadata={"username": row.username, "is_active": bool(is_active)},
                created_at=ts,
            )
            session.flush()
            if not is_active:
                remaining_admins = int(
                    session.scalar(
                        select(func.count())
                        .select_from(UserRow)
                        .where(UserRow.role == Role.ADMIN.value, UserRow.is_active.is_(True))
                    )
                    or 0
                )
                if remaining_admins == 0:
                    raise AuthConflictError("cannot disable the last active administrator")
            return _user_record(row)

    def change_user_role(
        self,
        user_id: str,
        *,
        new_role: Role | str,
        actor: AuthContext,
        now: datetime | None = None,
    ) -> UserRecord:
        """Assign a new role to ``user_id``, preventing self-modification and last-admin loss."""
        self._ensure_writable("change_user_role")
        actor.require(Permission.USERS_WRITE)
        parsed_role = new_role if isinstance(new_role, Role) else parse_role(new_role)
        if actor.user_id == user_id:
            raise AuthConflictError("users cannot modify their own role assignment")
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        with self._database.write_session() as session:
            stmt = select(UserRow).where(UserRow.user_id == user_id)
            if self._database.engine.dialect.name != "sqlite":
                stmt = stmt.with_for_update()
            row = session.scalar(stmt)
            if row is None:
                raise UserNotFoundError(f"user not found: {user_id}")
            previous_role = row.role
            if previous_role == Role.ADMIN.value and parsed_role is not Role.ADMIN and row.is_active:
                other_admins = int(
                    session.scalar(
                        select(func.count())
                        .select_from(UserRow)
                        .where(
                            UserRow.role == Role.ADMIN.value,
                            UserRow.is_active.is_(True),
                            UserRow.user_id != user_id,
                        )
                    )
                    or 0
                )
                if other_admins == 0:
                    raise AuthConflictError("cannot remove admin role from the last active administrator")

            session.execute(delete(CameraGrantRow).where(CameraGrantRow.user_id == user_id))
            row.role = parsed_role.value
            row.updated_at = ts_iso
            if previous_role != parsed_role.value:
                row.token_version = int(row.token_version) + 1
                active_sessions = session.scalars(
                    select(AuthSessionRow).where(
                        AuthSessionRow.user_id == user_id,
                        AuthSessionRow.revoked_at.is_(None),
                    )
                ).all()
                for sess in active_sessions:
                    sess.revoked_at = ts_iso
                    sess.revoked_reason = "role_changed"

            add_security_audit_in_session(
                session,
                actor_user_id=actor.user_id,
                actor_label=actor.actor_label,
                action="user.role_changed",
                outcome="success",
                target_type="user",
                target_id=user_id,
                request_id=actor.request_id,
                source_ip=actor.source_ip,
                metadata={
                    "username": row.username,
                    "previous_role": previous_role,
                    "new_role": parsed_role.value,
                },
                created_at=ts,
            )
            session.flush()
            if previous_role == Role.ADMIN.value and parsed_role is not Role.ADMIN:
                remaining_admins = int(
                    session.scalar(
                        select(func.count())
                        .select_from(UserRow)
                        .where(UserRow.role == Role.ADMIN.value, UserRow.is_active.is_(True))
                    )
                    or 0
                )
                if remaining_admins == 0:
                    raise AuthConflictError(
                        "cannot remove admin role from the last active administrator"
                    )
            return _user_record(row)

    def change_password(
        self,
        user_id: str,
        *,
        new_password: str,
        actor: AuthContext,
        current_password: str | None = None,
        now: datetime | None = None,
    ) -> UserRecord:
        """Update a user's password and invalidate existing sessions."""
        self._ensure_writable("change_password")
        is_self = actor.user_id is not None and actor.user_id == user_id
        if not is_self:
            actor.require(Permission.USERS_WRITE)
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        with self._database.write_session() as session:
            stmt = select(UserRow).where(UserRow.user_id == user_id)
            if self._database.engine.dialect.name != "sqlite":
                stmt = stmt.with_for_update()
            row = session.scalar(stmt)
            if row is None:
                raise UserNotFoundError(f"user not found: {user_id}")
            if is_self and not row.is_active:
                raise AuthenticationError("account is disabled")
            if is_self and (
                not current_password or not verify_password(current_password, row.password_hash)
            ):
                add_security_audit_in_session(
                    session,
                    actor_user_id=actor.user_id,
                    actor_label=actor.actor_label,
                    action="user.password_change_failed",
                    outcome="denied",
                    target_type="user",
                    target_id=user_id,
                    request_id=actor.request_id,
                    source_ip=actor.source_ip,
                    metadata={"reason": "invalid_current_password"},
                    created_at=ts,
                )
                session.commit()
                raise AuthenticationError("current password is incorrect")
            validate_password_policy(new_password, username=row.username)
            row.password_hash = hash_password(
                new_password,
                n=self._settings.scrypt_n,
                r=self._settings.scrypt_r,
                p=self._settings.scrypt_p,
            )
            row.token_version = int(row.token_version) + 1
            row.failed_login_attempts = 0
            row.locked_until = None
            row.updated_at = ts_iso

            active_sessions = session.scalars(
                select(AuthSessionRow).where(
                    AuthSessionRow.user_id == user_id,
                    AuthSessionRow.revoked_at.is_(None),
                )
            ).all()
            for sess in active_sessions:
                sess.revoked_at = ts_iso
                sess.revoked_reason = "password_changed"

            add_security_audit_in_session(
                session,
                actor_user_id=actor.user_id,
                actor_label=actor.actor_label,
                action="user.password_changed",
                outcome="success",
                target_type="user",
                target_id=user_id,
                request_id=actor.request_id,
                source_ip=actor.source_ip,
                metadata={"username": row.username, "self_service": is_self},
                created_at=ts,
            )
            session.flush()
            return _user_record(row)

    def authenticate_password(
        self,
        *,
        identifier: str,
        password: str,
        auth_method: Literal["dashboard", "api_bearer"] = "dashboard",
        source_ip: str | None = None,
        user_agent: str | None = None,
        request_id: str | None = None,
        now: datetime | None = None,
    ) -> SessionIssueResult:
        """Verify username/email + password and issue a new server-backed session."""
        self._ensure_writable("authenticate_password")
        secret = self._require_signing_secret()
        cleaned_id = (identifier or "").strip().lower()
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""

        if (
            not cleaned_id
            or not password
            or "\x00" in password
            or len(password) > MAX_PASSWORD_LENGTH
        ):
            self.audit.record(
                actor_user_id=None,
                actor_label=f"anonymous:{cleaned_id or 'empty'}",
                action="auth.login.failure",
                outcome="failure",
                target_type="user",
                target_id=cleaned_id or None,
                request_id=request_id,
                source_ip=source_ip,
                metadata={"reason": "missing_credentials", "auth_method": auth_method},
                created_at=ts,
                fail_closed=False,
            )
            raise AuthenticationError("invalid username or password")

        with self._database.write_session() as session:
            if "@" in cleaned_id:
                stmt = select(UserRow).where(UserRow.email == cleaned_id)
            else:
                stmt = select(UserRow).where(UserRow.username == cleaned_id)
            if self._database.engine.dialect.name != "sqlite":
                stmt = stmt.with_for_update()
            row = session.scalar(stmt)

            if row is None:
                verify_password(password, _DUMMY_PASSWORD_HASH)
                add_security_audit_in_session(
                    session,
                    actor_user_id=None,
                    actor_label=f"anonymous:{cleaned_id}",
                    action="auth.login.failure",
                    outcome="failure",
                    target_type="user",
                    target_id=cleaned_id,
                    request_id=request_id,
                    source_ip=source_ip,
                    metadata={"reason": "unknown_user", "auth_method": auth_method},
                    created_at=ts,
                )
                session.commit()
                raise AuthenticationError("invalid username or password")

            locked_until = _parse_iso(row.locked_until)
            if locked_until is not None and locked_until > ts:
                add_security_audit_in_session(
                    session,
                    actor_user_id=row.user_id,
                    actor_label=f"user:{row.username}",
                    action="auth.login.failure",
                    outcome="denied",
                    target_type="user",
                    target_id=row.user_id,
                    request_id=request_id,
                    source_ip=source_ip,
                    metadata={"reason": "account_locked", "auth_method": auth_method},
                    created_at=ts,
                )
                session.commit()
                raise AuthenticationError("account temporarily locked due to failed login attempts")

            if not verify_password(password, row.password_hash):
                attempts = int(row.failed_login_attempts) + 1
                row.failed_login_attempts = attempts
                if (
                    attempts >= self._settings.max_failed_login_attempts
                    and self._settings.login_lockout_seconds > 0
                ):
                    row.locked_until = _iso(
                        ts + timedelta(seconds=self._settings.login_lockout_seconds)
                    )
                row.updated_at = ts_iso
                add_security_audit_in_session(
                    session,
                    actor_user_id=row.user_id,
                    actor_label=f"user:{row.username}",
                    action="auth.login.failure",
                    outcome="failure",
                    target_type="user",
                    target_id=row.user_id,
                    request_id=request_id,
                    source_ip=source_ip,
                    metadata={
                        "reason": "invalid_password",
                        "failed_attempts": attempts,
                        "auth_method": auth_method,
                    },
                    created_at=ts,
                )
                session.commit()
                raise AuthenticationError("invalid username or password")

            if not row.is_active:
                add_security_audit_in_session(
                    session,
                    actor_user_id=row.user_id,
                    actor_label=f"user:{row.username}",
                    action="auth.login.failure",
                    outcome="denied",
                    target_type="user",
                    target_id=row.user_id,
                    request_id=request_id,
                    source_ip=source_ip,
                    metadata={"reason": "account_disabled", "auth_method": auth_method},
                    created_at=ts,
                )
                session.commit()
                raise AuthenticationError("account is disabled")

            # Successful authentication: reset lockout counters and mint a new session.
            row.failed_login_attempts = 0
            row.locked_until = None
            row.last_login_at = ts_iso
            row.updated_at = ts_iso

            max_sessions = self._settings.max_concurrent_sessions
            if max_sessions > 0:
                active_sessions = session.scalars(
                    select(AuthSessionRow)
                    .where(
                        AuthSessionRow.user_id == row.user_id,
                        AuthSessionRow.revoked_at.is_(None),
                        AuthSessionRow.expires_at > ts_iso,
                    )
                    .order_by(AuthSessionRow.created_at.asc(), AuthSessionRow.session_id.asc())
                ).all()
                excess = len(active_sessions) - max_sessions + 1
                if excess > 0:
                    for old in active_sessions[:excess]:
                        old.revoked_at = ts_iso
                        old.revoked_reason = "max_concurrent_sessions"
                        add_security_audit_in_session(
                            session,
                            actor_user_id=row.user_id,
                            actor_label=f"user:{row.username}",
                            action="auth.session.revoked",
                            outcome="success",
                            target_type="session",
                            target_id=old.session_id,
                            request_id=request_id,
                            source_ip=source_ip,
                            metadata={"reason": "max_concurrent_sessions"},
                            created_at=ts,
                        )

            session_id = uuid.uuid4().hex
            expires_at = ts + timedelta(seconds=self._settings.session_ttl_seconds)
            raw_token = sign_session_token(
                session_id=session_id,
                user_id=row.user_id,
                token_version=int(row.token_version),
                issued_at=ts,
                expires_at=expires_at,
                secret=secret,
            )
            sess_row = AuthSessionRow(
                session_id=session_id,
                user_id=row.user_id,
                token_hash=hash_token(raw_token),
                auth_method=auth_method,
                ip_address=source_ip,
                user_agent=(user_agent[:255] if user_agent else None),
                created_at=ts_iso,
                last_seen_at=ts_iso,
                expires_at=_iso(expires_at) or "",
                revoked_at=None,
                revoked_reason=None,
            )
            session.add(sess_row)
            add_security_audit_in_session(
                session,
                actor_user_id=row.user_id,
                actor_label=f"user:{row.username}",
                action="auth.login.success",
                outcome="success",
                target_type="session",
                target_id=session_id,
                request_id=request_id,
                source_ip=source_ip,
                metadata={"auth_method": auth_method, "role": row.role},
                created_at=ts,
            )
            session.flush()
            user_rec = _user_record(row)
            sess_rec = _session_record(sess_row)
            camera_grants = _camera_grants(session, row)

        role = user_rec.role
        ctx = AuthContext(
            user_id=user_rec.user_id,
            username=user_rec.username,
            display_name=user_rec.display_name,
            role=role,
            permissions=permissions_for_role(role),
            auth_method="session" if auth_method == "dashboard" else "bearer",
            actor_label=f"user:{user_rec.username}",
            session_id=session_id,
            camera_grants=camera_grants,
            source_ip=source_ip,
            request_id=request_id,
        )
        return SessionIssueResult(context=ctx, token=raw_token, session=sess_rec, user=user_rec)

    def validate_session_token(
        self,
        token: str,
        *,
        source_ip: str | None = None,
        request_id: str | None = None,
        now: datetime | None = None,
    ) -> AuthContext:
        """Verify cryptographic signature and server-side session/account validity."""
        secret = self._require_signing_secret()
        ts = _utc_now(now)
        payload = verify_session_token(token, secret=secret, now=ts)
        if payload is None:
            raise AuthenticationError("invalid or expired session token")

        import hmac

        expected_hash = hash_token(token)
        session_cm = (
            self._database.session() if self.read_only else self._database.write_session()
        )
        with session_cm as session:
            sess_row = session.get(AuthSessionRow, payload.session_id)
            if sess_row is None or not hmac.compare_digest(sess_row.token_hash, expected_hash):
                raise AuthenticationError("session not found or invalid")
            if sess_row.user_id != payload.user_id:
                raise AuthenticationError("session subject mismatch")
            if sess_row.revoked_at is not None:
                raise AuthenticationError("session has been revoked")

            expires_at = _parse_iso(sess_row.expires_at)
            if expires_at is None or expires_at <= ts:
                if not self.read_only:
                    sess_row.revoked_at = _iso(ts)
                    sess_row.revoked_reason = "expired"
                    session.commit()
                raise AuthenticationError("session has expired")

            last_seen = _parse_iso(sess_row.last_seen_at)
            idle_limit = timedelta(seconds=self._settings.session_idle_timeout_seconds)
            if last_seen is None or (last_seen + idle_limit) <= ts:
                if not self.read_only:
                    sess_row.revoked_at = _iso(ts)
                    sess_row.revoked_reason = "idle_timeout"
                    session.commit()
                raise AuthenticationError("session expired due to inactivity")

            user_row = session.get(UserRow, sess_row.user_id)
            if user_row is None or not user_row.is_active:
                if not self.read_only:
                    sess_row.revoked_at = _iso(ts)
                    sess_row.revoked_reason = "account_disabled"
                    session.commit()
                raise AuthenticationError("user account is disabled")

            if int(user_row.token_version) != payload.token_version:
                if not self.read_only:
                    sess_row.revoked_at = _iso(ts)
                    sess_row.revoked_reason = "token_version_mismatch"
                    session.commit()
                raise AuthenticationError("session invalidated by account update")

            if not self.read_only:
                updated = session.execute(
                    update(AuthSessionRow)
                    .where(
                        AuthSessionRow.session_id == payload.session_id,
                        AuthSessionRow.revoked_at.is_(None),
                    )
                    .values(last_seen_at=_iso(ts) or "")
                )
                if updated.rowcount == 0:
                    raise AuthenticationError("session has been revoked")

            role = Role(user_row.role)
            return AuthContext(
                user_id=user_row.user_id,
                username=user_row.username,
                display_name=user_row.display_name,
                role=role,
                permissions=permissions_for_role(role),
                camera_grants=_camera_grants(session, user_row),
                auth_method="session" if sess_row.auth_method == "dashboard" else "bearer",
                actor_label=f"user:{user_row.username}",
                session_id=sess_row.session_id,
                source_ip=source_ip,
                request_id=request_id,
            )

    def logout_session(
        self,
        token: str,
        *,
        source_ip: str | None = None,
        request_id: str | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Invalidate the session corresponding to ``token``."""
        self._ensure_writable("logout_session")
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        token_digest = hash_token(token)
        with self._database.write_session() as session:
            sess_row = session.scalar(
                select(AuthSessionRow).where(AuthSessionRow.token_hash == token_digest)
            )
            if sess_row is None or sess_row.revoked_at is not None:
                return False
            user_row = session.get(UserRow, sess_row.user_id)
            actor_label = f"user:{user_row.username}" if user_row else f"user:{sess_row.user_id}"
            sess_row.revoked_at = ts_iso
            sess_row.revoked_reason = "logout"
            add_security_audit_in_session(
                session,
                actor_user_id=sess_row.user_id,
                actor_label=actor_label,
                action="auth.logout",
                outcome="success",
                target_type="session",
                target_id=sess_row.session_id,
                request_id=request_id,
                source_ip=source_ip,
                metadata={"auth_method": sess_row.auth_method},
                created_at=ts,
            )
            return True

    def list_sessions(
        self,
        *,
        user_id: str | None = None,
        include_revoked: bool = False,
        limit: int = 200,
    ) -> list[SessionRecord]:
        bounded_limit = max(1, min(int(limit), 1000))
        stmt = select(AuthSessionRow)
        if user_id is not None:
            stmt = stmt.where(AuthSessionRow.user_id == user_id)
        if not include_revoked:
            stmt = stmt.where(AuthSessionRow.revoked_at.is_(None))
        stmt = stmt.order_by(AuthSessionRow.created_at.desc()).limit(bounded_limit)
        with self._database.session() as session:
            rows = session.scalars(stmt).all()
            return [_session_record(row) for row in rows]

    def revoke_session_by_id(
        self,
        session_id: str,
        *,
        actor: AuthContext,
        reason: str = "revoked_by_admin",
        now: datetime | None = None,
    ) -> SessionRecord:
        """Revoke one session. Admins may revoke any; users may revoke their own."""
        self._ensure_writable("revoke_session_by_id")
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        with self._database.write_session() as session:
            sess_row = session.get(AuthSessionRow, session_id)
            if sess_row is None:
                raise SessionNotFoundError(f"session not found: {session_id}")
            if actor.user_id != sess_row.user_id:
                actor.require(Permission.SESSIONS_MANAGE)
            if sess_row.revoked_at is None:
                sess_row.revoked_at = ts_iso
                sess_row.revoked_reason = reason
                add_security_audit_in_session(
                    session,
                    actor_user_id=actor.user_id,
                    actor_label=actor.actor_label,
                    action="auth.session.revoked",
                    outcome="success",
                    target_type="session",
                    target_id=session_id,
                    request_id=actor.request_id,
                    source_ip=actor.source_ip,
                    metadata={"target_user_id": sess_row.user_id, "reason": reason},
                    created_at=ts,
                )
            session.flush()
            return _session_record(sess_row)

    def create_api_key(
        self,
        *,
        user_id: str,
        name: str,
        actor: AuthContext,
        expires_in_days: int | None = None,
        scopes: Collection[Permission] | None = None,
        now: datetime | None = None,
    ) -> tuple[ApiKeyRecord, str]:
        """Issue a hashed, user-scoped API key. Returns ``(record, raw_key)`` once."""
        self._ensure_writable("create_api_key")
        actor.require(Permission.API_KEYS_MANAGE)
        cleaned_name = name.strip()
        if not cleaned_name or len(cleaned_name) > 128:
            raise ValueError("API key name must be 1-128 non-blank characters")
        ttl_days = self._settings.api_key_max_ttl_days if expires_in_days is None else int(expires_in_days)
        if ttl_days < 1 or ttl_days > self._settings.api_key_max_ttl_days:
            raise ValueError(
                f"expires_in_days must be between 1 and {self._settings.api_key_max_ttl_days}"
            )
        ts = _utc_now(now)
        expires_at = ts + timedelta(days=ttl_days)
        raw_key, key_prefix, key_hash = generate_api_key()
        key_id = str(uuid.uuid4())

        with self._database.write_session() as session:
            user_row = session.get(UserRow, user_id)
            if user_row is None:
                raise UserNotFoundError(f"user not found: {user_id}")
            if not user_row.is_active:
                raise AuthConflictError("cannot issue API key for a disabled user")

            role_perms = permissions_for_role(Role(user_row.role))
            scopes_json: str | None = None
            if scopes is not None:
                requested = frozenset(scopes)
                if not requested:
                    raise ValueError("explicit scopes must not be empty")
                disallowed = requested - role_perms
                if disallowed:
                    raise AuthConflictError(
                        f"requested API key scopes exceed user role {user_row.role}: "
                        f"{sorted(p.value for p in disallowed)}"
                    )
                scopes_json = json.dumps(sorted(p.value for p in requested))

            row = ApiKeyRow(
                key_id=key_id,
                user_id=user_id,
                name=cleaned_name,
                key_prefix=key_prefix,
                key_hash=key_hash,
                scopes_json=scopes_json,
                expires_at=_iso(expires_at),
                revoked_at=None,
                last_used_at=None,
                created_by_user_id=actor.user_id,
                created_at=_iso(ts) or "",
            )
            session.add(row)
            add_security_audit_in_session(
                session,
                actor_user_id=actor.user_id,
                actor_label=actor.actor_label,
                action="api_key.created",
                outcome="success",
                target_type="api_key",
                target_id=key_id,
                request_id=actor.request_id,
                source_ip=actor.source_ip,
                metadata={
                    "target_user_id": user_id,
                    "key_prefix": key_prefix,
                    "name": cleaned_name,
                    "expires_at": _iso(expires_at),
                },
                created_at=ts,
            )
            session.flush()
            return _api_key_record(row), raw_key

    def authenticate_api_key(
        self,
        raw_key: str,
        *,
        source_ip: str | None = None,
        request_id: str | None = None,
        now: datetime | None = None,
    ) -> AuthContext:
        """Validate a user-scoped API key against hashed credentials and account state."""
        import hmac

        if not raw_key or not raw_key.strip() or len(raw_key) > 512:
            raise AuthenticationError("missing or invalid API key")
        ts = _utc_now(now)
        candidate_hash = hash_token(raw_key)
        session_cm = (
            self._database.session() if self.read_only else self._database.write_session()
        )
        with session_cm as session:
            row = session.scalar(select(ApiKeyRow).where(ApiKeyRow.key_hash == candidate_hash))
            if row is None or not hmac.compare_digest(row.key_hash, candidate_hash):
                raise AuthenticationError("invalid API key")
            if row.revoked_at is not None:
                raise AuthenticationError("API key has been revoked")
            expires_at = _parse_iso(row.expires_at)
            if expires_at is not None and expires_at <= ts:
                raise AuthenticationError("API key has expired")
            user_row = session.get(UserRow, row.user_id)
            if user_row is None or not user_row.is_active:
                raise AuthenticationError("API key owner account is disabled")

            role = Role(user_row.role)
            effective_perms = permissions_for_role(role)
            if row.scopes_json is not None:
                try:
                    raw_scopes = json.loads(row.scopes_json)
                    if not isinstance(raw_scopes, list):
                        raise ValueError("scopes must be a list")
                    scoped = frozenset(Permission(item) for item in raw_scopes)
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    raise AuthenticationError("invalid API key scope metadata") from exc
                effective_perms = effective_perms & scoped

            if not self.read_only:
                updated = session.execute(
                    update(ApiKeyRow)
                    .where(
                        ApiKeyRow.key_id == row.key_id,
                        ApiKeyRow.revoked_at.is_(None),
                    )
                    .values(last_used_at=_iso(ts))
                )
                if updated.rowcount == 0:
                    raise AuthenticationError("API key has been revoked")

            return AuthContext(
                user_id=user_row.user_id,
                username=user_row.username,
                display_name=user_row.display_name,
                role=role,
                permissions=effective_perms,
                camera_grants=_camera_grants(session, user_row),
                auth_method="api_key",
                actor_label=f"user:{user_row.username}",
                api_key_id=row.key_id,
                source_ip=source_ip,
                request_id=request_id,
            )

    def list_api_keys(
        self,
        *,
        user_id: str | None = None,
        limit: int = 200,
    ) -> list[ApiKeyRecord]:
        bounded_limit = max(1, min(int(limit), 1000))
        stmt = select(ApiKeyRow)
        if user_id is not None:
            stmt = stmt.where(ApiKeyRow.user_id == user_id)
        stmt = stmt.order_by(ApiKeyRow.created_at.desc()).limit(bounded_limit)
        with self._database.session() as session:
            rows = session.scalars(stmt).all()
            return [_api_key_record(row) for row in rows]

    def revoke_api_key(
        self,
        key_id: str,
        *,
        actor: AuthContext,
        now: datetime | None = None,
    ) -> ApiKeyRecord:
        """Revoke an API key. Admins may revoke any; users may revoke their own."""
        self._ensure_writable("revoke_api_key")
        ts = _utc_now(now)
        ts_iso = _iso(ts) or ""
        with self._database.write_session() as session:
            row = session.get(ApiKeyRow, key_id)
            if row is None:
                raise ApiKeyNotFoundError(f"API key not found: {key_id}")
            if actor.user_id != row.user_id:
                actor.require(Permission.API_KEYS_MANAGE)
            else:
                if not (actor.can(Permission.API_KEYS_MANAGE) or actor.can(Permission.API_KEYS_READ_SELF)):
                    actor.require(Permission.API_KEYS_MANAGE)
            if row.revoked_at is None:
                row.revoked_at = ts_iso
                add_security_audit_in_session(
                    session,
                    actor_user_id=actor.user_id,
                    actor_label=actor.actor_label,
                    action="api_key.revoked",
                    outcome="success",
                    target_type="api_key",
                    target_id=key_id,
                    request_id=actor.request_id,
                    source_ip=actor.source_ip,
                    metadata={"target_user_id": row.user_id, "key_prefix": row.key_prefix},
                    created_at=ts,
                )
            session.flush()
            return _api_key_record(row)

    def record_audit_event(
        self,
        *,
        actor: AuthContext | None,
        action: str,
        outcome: AuditOutcome,
        target_type: str | None = None,
        target_id: str | None = None,
        metadata: dict[str, object] | None = None,
        source_ip: str | None = None,
        request_id: str | None = None,
        fail_closed: bool = True,
    ) -> SecurityAuditEntry | None:
        return self.audit.record(
            actor_user_id=actor.user_id if actor is not None else None,
            actor_label=actor.actor_label if actor is not None else "anonymous",
            action=action,
            outcome=outcome,
            target_type=target_type,
            target_id=target_id,
            request_id=request_id or (actor.request_id if actor is not None else None),
            source_ip=source_ip or (actor.source_ip if actor is not None else None),
            metadata=dict(metadata) if metadata is not None else None,
            fail_closed=fail_closed,
        )
