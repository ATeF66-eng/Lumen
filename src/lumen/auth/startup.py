"""Fail-closed authentication startup checks and optional environment bootstrap.

This module is the single startup boundary used by the FastAPI factory, the
Streamlit runtime, and the container entrypoint. It deliberately reuses
:class:`lumen.auth.service.AuthService` for provisioning and verification instead
of duplicating administrator-management logic.
"""

from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from lumen.auth.passwords import PasswordPolicyError
from lumen.auth.service import AuthConflictError, AuthService, UserRecord
from lumen.config import Settings

logger = logging.getLogger(__name__)

_MAX_SECRET_FILE_BYTES = 4096
_NO_ACTIVE_ADMIN_HELP = (
    "Authentication is enabled but no active administrator account exists, so startup is "
    "refused. Provision one out of band with "
    "`lumen auth bootstrap-admin --username <name> --password-file <path>`, or set "
    "LUMEN_BOOTSTRAP_ADMIN_USERNAME and LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE (or "
    "LUMEN_BOOTSTRAP_ADMIN_PASSWORD) for the first startup only. Existing users are never "
    "overwritten; enable or create an administrator if accounts already exist."
)


class AuthStartupError(RuntimeError):
    """Raised when authentication configuration cannot satisfy a safe startup."""


@dataclass(frozen=True, slots=True)
class BootstrapCredentials:
    """Initial administrator credentials read from the process environment."""

    username: str
    password: str
    display_name: str = "Administrator"
    email: str | None = None


def read_secret_file(path: Path) -> str:
    """Read a secret file safely, rejecting symlinks, non-files, and oversized input."""
    if path.is_symlink():
        raise AuthStartupError(f"Refusing symlinked secret file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise AuthStartupError(f"Cannot open secret file {path}: {exc}") from exc
    try:
        st_res = os.fstat(fd)
        if not stat.S_ISREG(st_res.st_mode):
            raise AuthStartupError(f"Secret file must be a regular file: {path}")
        if st_res.st_size > _MAX_SECRET_FILE_BYTES:
            raise AuthStartupError(
                f"Secret file exceeds maximum allowed size ({_MAX_SECRET_FILE_BYTES} bytes): {path}"
            )
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            raw = handle.read(_MAX_SECRET_FILE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_SECRET_FILE_BYTES:
        raise AuthStartupError(
            f"Secret file exceeds maximum allowed size ({_MAX_SECRET_FILE_BYTES} bytes): {path}"
        )
    return raw.rstrip("\r\n")


def bootstrap_credentials_from_env() -> BootstrapCredentials | None:
    """Return explicitly configured bootstrap credentials, or ``None`` when unset.

    Any partially supplied bootstrap configuration fails closed with an
    actionable error instead of being ignored.
    """
    raw_username = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_USERNAME")
    raw_password = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_PASSWORD")
    raw_password_file = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE")
    raw_email = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_EMAIL")
    raw_display_name = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_DISPLAY_NAME")

    if not any(
        value is not None
        for value in (
            raw_username,
            raw_password,
            raw_password_file,
            raw_email,
            raw_display_name,
        )
    ):
        return None

    username = (raw_username or "").strip()
    if not username:
        raise AuthStartupError(
            "Incomplete administrator bootstrap configuration: "
            "LUMEN_BOOTSTRAP_ADMIN_USERNAME is required when any bootstrap variable is set."
        )

    has_password_env = bool(raw_password and raw_password.strip())
    has_password_file = bool(raw_password_file and raw_password_file.strip())
    if has_password_env and has_password_file:
        raise AuthStartupError(
            "Invalid administrator bootstrap configuration: set either "
            "LUMEN_BOOTSTRAP_ADMIN_PASSWORD or LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE, not both."
        )
    if not has_password_env and not has_password_file:
        raise AuthStartupError(
            "Incomplete administrator bootstrap configuration: "
            "LUMEN_BOOTSTRAP_ADMIN_PASSWORD or LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE is required."
        )

    if has_password_file:
        password = read_secret_file(Path(str(raw_password_file).strip()))
    else:
        password = str(raw_password).rstrip("\r\n")
    if not password.strip():
        raise AuthStartupError(
            "Incomplete administrator bootstrap configuration: the administrator password is blank."
        )

    display_name = (raw_display_name or "").strip() or "Administrator"
    email = (raw_email or "").strip() or None
    return BootstrapCredentials(
        username=username,
        password=password,
        display_name=display_name,
        email=email,
    )


def ensure_auth_startup(
    settings: Settings,
    auth_service: AuthService,
    *,
    allow_bootstrap: bool = True,
) -> UserRecord | None:
    """Bootstrap when explicitly configured, then require an active administrator.

    Returns the newly provisioned administrator when one was created. Safe to
    call repeatedly: existing users are never overwritten or reset.
    """
    if settings.is_public_demo or not settings.auth_startup_required:
        return None

    created: UserRecord | None = None
    if allow_bootstrap:
        credentials = bootstrap_credentials_from_env()
        if credentials is not None:
            if auth_service.read_only:
                raise AuthStartupError(
                    "Administrator bootstrap is configured, but the identity database is "
                    "read-only. Bootstrap the administrator against a writable database."
                )
            try:
                created = auth_service.bootstrap_admin(
                    username=credentials.username,
                    password=credentials.password,
                    display_name=credentials.display_name,
                    email=credentials.email,
                    skip_if_users_exist=True,
                )
            except (AuthConflictError, PasswordPolicyError, ValueError) as exc:
                raise AuthStartupError(
                    f"Invalid administrator bootstrap configuration: {exc}"
                ) from exc
            if created is not None:
                logger.info(
                    "Provisioned initial administrator account %r (user_id=%s)",
                    created.username,
                    created.user_id,
                )

    if not auth_service.has_active_admin():
        raise AuthStartupError(_NO_ACTIVE_ADMIN_HELP)
    return created
