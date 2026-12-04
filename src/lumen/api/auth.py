"""API-key and role-based access control (RBAC) helpers.

When no API key is configured, the local API runs open for single-user loopback workflows and
logs a warning. When ``LUMEN_API_KEY`` or role-scoped keys (``LUMEN_VIEWER_API_KEY``,
``LUMEN_REVIEWER_API_KEY``, ``LUMEN_ADMIN_API_KEY``) are configured, every endpoint except
``/health`` validates ``X-API-Key`` and enforces minimum role rank (viewer < reviewer < admin).
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from enum import StrEnum

from fastapi import HTTPException, Request, status

from lumen.config import Settings


class ApiRole(StrEnum):
    """Graduated API authorization roles."""

    VIEWER = "viewer"
    REVIEWER = "reviewer"
    ADMIN = "admin"


_ROLE_RANK: dict[ApiRole, int] = {
    ApiRole.VIEWER: 1,
    ApiRole.REVIEWER: 2,
    ApiRole.ADMIN: 3,
}


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _resolve_key(settings: Settings, provided: str) -> tuple[ApiRole, str] | None:
    """Match ``provided`` against all configured keys in constant-time order."""
    candidates = (
        (settings.admin_api_key, ApiRole.ADMIN, "api:admin"),
        (settings.api_key, ApiRole.ADMIN, "api"),
        (settings.reviewer_api_key, ApiRole.REVIEWER, "api:reviewer"),
        (settings.viewer_api_key, ApiRole.VIEWER, "api:viewer"),
    )
    matched: tuple[ApiRole, str] | None = None
    for secret, role, actor in candidates:
        if secret is None:
            continue
        if secrets.compare_digest(provided, secret.get_secret_value()) and matched is None:
            matched = (role, actor)
    return matched


def authenticate_request(
    request: Request,
    min_role: ApiRole = ApiRole.VIEWER,
) -> tuple[ApiRole, str]:
    """Authenticate ``request`` and require at least ``min_role``."""
    settings = _settings(request)
    if not settings.has_auth_configured:
        return ApiRole.ADMIN, "local"
    provided = request.headers.get("X-API-Key")
    if provided is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    resolved = _resolve_key(settings, provided)
    if resolved is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    role, actor = resolved
    if _ROLE_RANK[role] < _ROLE_RANK[min_role]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"insufficient role: {role.value!r} requires {min_role.value!r}",
        )
    return role, actor


def require_role(min_role: ApiRole) -> Callable[[Request], str]:
    """FastAPI dependency factory enforcing ``min_role`` and returning the audit actor."""

    def _dependency(request: Request) -> str:
        _, actor = authenticate_request(request, min_role=min_role)
        return actor

    return _dependency


def require_api_key(request: Request) -> None:
    """Reject the request when a configured API key is missing or invalid."""
    authenticate_request(request, min_role=ApiRole.VIEWER)


def authenticated_actor(request: Request) -> str:
    """Return the audit actor after enforcing at least reviewer authentication."""
    _, actor = authenticate_request(request, min_role=ApiRole.REVIEWER)
    return actor
