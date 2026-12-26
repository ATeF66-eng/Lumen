"""Authenticated caller context shared across API, dashboard, and services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lumen.auth.rbac import Permission, Role


class AuthorizationError(PermissionError):
    """Raised when an authenticated caller lacks a required permission."""

    def __init__(self, permission: Permission, message: str | None = None) -> None:
        self.permission = permission
        super().__init__(message or f"permission denied: requires {permission.value}")


AuthMethod = Literal[
    "session",
    "bearer",
    "api_key",
    "legacy_api_key",
    "legacy_dashboard_password",
    "local_open",
    "public_demo",
    # A program that works for an account, such as the report worker. Nobody can sign in with it.
    "background",
]


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Server-verified identity, role, and effective permissions for the current request."""

    user_id: str | None
    username: str
    display_name: str
    role: Role
    permissions: frozenset[Permission]
    auth_method: AuthMethod
    actor_label: str
    session_id: str | None = None
    api_key_id: str | None = None
    is_authenticated: bool = True
    source_ip: str | None = None
    request_id: str | None = None
    camera_grants: frozenset[str] = frozenset()

    @property
    def camera_scope(self) -> frozenset[str] | None:
        return self.camera_grants if self.role is Role.REVIEWER else None

    def can_access_camera(self, camera_id: str | None) -> bool:
        scope = self.camera_scope
        return scope is None or camera_id in scope

    def can(self, permission: Permission) -> bool:
        """Return true when the caller holds ``permission``."""
        return permission in self.permissions

    def require(self, permission: Permission) -> None:
        """Raise :class:`AuthorizationError` if the caller lacks ``permission``."""
        if not self.can(permission):
            raise AuthorizationError(permission)
