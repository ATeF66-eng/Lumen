"""API authentication and RBAC dependencies.

Supports:
1. User-bound Bearer session tokens (``Authorization: Bearer <token>``) validated
   cryptographically and against server-side ``auth_sessions`` + ``users`` tables.
2. User-bound hashed API keys (``X-API-Key: lmn_k_...``) stored in ``api_keys``.
3. Legacy static environment API keys (``LUMEN_API_KEY``, ``LUMEN_VIEWER_API_KEY``,
   ``LUMEN_REVIEWER_API_KEY``, ``LUMEN_ADMIN_API_KEY``) for backward compatibility.

Authentication is required by default. The former implicit unauthenticated ADMIN
fallback is gone. It can only be re-enabled by the explicit, disabled-by-default
``LUMEN_ALLOW_INSECURE_LOCAL_API=1`` opt-in, which is restricted to the ``local``
deployment profile, a loopback ``LUMEN_HOST``, a loopback request peer, and no
configured authentication or users. ``/admin/*`` and ``/auth/me`` always require
real authentication.
"""

from __future__ import annotations

import ipaddress
import secrets
from collections.abc import Callable
from enum import StrEnum

from fastapi import HTTPException, Request, status

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role, permissions_for_role
from lumen.auth.service import AuthConfigError, AuthenticationError, AuthService
from lumen.config import Settings, is_loopback_host


class ApiRole(StrEnum):
    """Legacy role enum preserved for backward compatibility."""

    VIEWER = "viewer"
    REVIEWER = "reviewer"
    ADMIN = "admin"


_LEGACY_TO_ROLE: dict[ApiRole, Role] = {
    ApiRole.VIEWER: Role.VIEWER,
    ApiRole.REVIEWER: Role.OPERATOR,
    ApiRole.ADMIN: Role.ADMIN,
}

_ROLE_RANK: dict[ApiRole, int] = {
    ApiRole.VIEWER: 1,
    ApiRole.REVIEWER: 2,
    ApiRole.ADMIN: 3,
}

_MIN_ROLE_PERMISSION: dict[ApiRole, Permission] = {
    ApiRole.VIEWER: Permission.EVENTS_READ,
    ApiRole.REVIEWER: Permission.EVENTS_REVIEW,
    ApiRole.ADMIN: Permission.RETENTION_PURGE,
}

# Legacy static environment API keys must never manage DB-backed users, sessions,
# user API keys, or security audit logs.
_LEGACY_EXCLUDED_PERMISSIONS: frozenset[Permission] = frozenset(
    {
        Permission.USERS_READ,
        Permission.USERS_WRITE,
        Permission.SESSIONS_MANAGE,
        Permission.API_KEYS_READ_SELF,
        Permission.API_KEYS_MANAGE,
        Permission.AUDIT_SECURITY_READ,
    }
)
_MAX_BEARER_TOKEN_LENGTH = 4096
_MAX_API_KEY_LENGTH = 512


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _auth_service(request: Request) -> AuthService:
    return request.app.state.auth_service


def extract_client_ip(request: Request, settings: Settings) -> str | None:
    """Return client IP, trusting X-Forwarded-For only when explicitly enabled."""
    if settings.trusted_proxy_headers:
        forwarded_list = request.headers.getlist("x-forwarded-for")
        if len(forwarded_list) == 1 and forwarded_list[0]:
            first_hop = forwarded_list[0].split(",", 1)[0].strip()
            if first_hop:
                try:
                    return str(ipaddress.ip_address(first_hop))[:64]
                except ValueError:
                    pass
    if request.client is not None and request.client.host:
        return request.client.host[:64]
    return None


def extract_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _resolve_key(settings: Settings, provided: str) -> tuple[ApiRole, str] | None:
    """Match ``provided`` against static env-var API keys in constant time, failing closed on collision."""
    candidates = (
        (settings.admin_api_key, ApiRole.ADMIN, "api:admin"),
        (settings.api_key, ApiRole.ADMIN, "api"),
        (settings.reviewer_api_key, ApiRole.REVIEWER, "api:reviewer"),
        (settings.viewer_api_key, ApiRole.VIEWER, "api:viewer"),
    )
    matches: list[tuple[ApiRole, str]] = []
    for secret, role, actor in candidates:
        if secret is None:
            continue
        expected = secret.get_secret_value()
        if not expected.strip():
            continue
        if secrets.compare_digest(provided, expected):
            matches.append((role, actor))
    if len(matches) != 1:
        return None
    return matches[0]


def local_unauthenticated_api_allowed(request: Request) -> bool:
    """Return true only for the explicit, loopback-scoped local development opt-in.

    Configuration alone is not enough. The request peer must also be a loopback
    address, so an ASGI server that binds ``0.0.0.0`` despite ``LUMEN_HOST``
    pointing at loopback cannot silently expose unauthenticated ADMIN access.
    """
    settings = _settings(request)
    if not settings.local_unauthenticated_api_allowed:
        return False
    if _auth_service(request).has_users():
        return False
    client = request.client
    if client is None or not client.host:
        return False
    return is_loopback_host(client.host)


def is_api_auth_required(request: Request) -> bool:
    """Return true when the API must reject unauthenticated callers.

    Authentication is the default. Only the explicit opt-in plus a loopback
    configuration and loopback peer can disable the requirement.
    """
    return not local_unauthenticated_api_allowed(request)


def _authenticate_credentials(request: Request) -> AuthContext | None:
    settings = _settings(request)
    auth_service = _auth_service(request)
    source_ip = extract_client_ip(request, settings)
    request_id = extract_request_id(request)

    auth_headers = request.headers.getlist("authorization")
    api_key_headers = request.headers.getlist("x-api-key")

    if len(auth_headers) > 1 or len(api_key_headers) > 1 or (auth_headers and api_key_headers):
        auth_service.record_audit_event(
            actor=None,
            action="auth.credentials.ambiguous",
            outcome="failure",
            target_type="endpoint",
            target_id=f"{request.method} {request.url.path}",
            metadata={
                "reason": "multiple_or_duplicate_credential_headers",
                "auth_header_count": len(auth_headers),
                "api_key_header_count": len(api_key_headers),
            },
            source_ip=source_ip,
            request_id=request_id,
            fail_closed=False,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="ambiguous credentials: provide a single Bearer token or X-API-Key",
            headers={"WWW-Authenticate": "Bearer, ApiKey"},
        )

    auth_header = auth_headers[0] if auth_headers else None
    api_key_header = api_key_headers[0] if api_key_headers else None

    if auth_header is not None:
        scheme, _, raw_token = auth_header.partition(" ")
        token = raw_token.strip()
        if scheme.lower() != "bearer" or not token or len(token) > _MAX_BEARER_TOKEN_LENGTH:
            auth_service.record_audit_event(
                actor=None,
                action="auth.bearer.rejected",
                outcome="failure",
                target_type="endpoint",
                target_id=f"{request.method} {request.url.path}",
                metadata={"reason": "malformed_or_oversized_authorization_header"},
                source_ip=source_ip,
                request_id=request_id,
                fail_closed=False,
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid bearer authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            return auth_service.validate_session_token(
                token,
                source_ip=source_ip,
                request_id=request_id,
            )
        except (AuthenticationError, AuthConfigError) as exc:
            auth_service.record_audit_event(
                actor=None,
                action="auth.bearer.rejected",
                outcome="failure",
                target_type="endpoint",
                target_id=f"{request.method} {request.url.path}",
                metadata={"reason": str(exc)},
                source_ip=source_ip,
                request_id=request_id,
                fail_closed=False,
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid or expired bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    if api_key_header is not None:
        stripped_key = api_key_header.strip()
        if not stripped_key or len(api_key_header) > _MAX_API_KEY_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid or missing API key",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        # Try database-backed user API keys first.
        try:
            return auth_service.authenticate_api_key(
                stripped_key,
                source_ip=source_ip,
                request_id=request_id,
            )
        except AuthenticationError:
            pass

        # Reserve lmn_k_ prefix strictly for DB-backed user API keys; never fall back to static keys.
        if not stripped_key.startswith("lmn_k_"):
            resolved = _resolve_key(settings, api_key_header)
            if resolved is not None:
                legacy_role, actor = resolved
                role = _LEGACY_TO_ROLE[legacy_role]
                return AuthContext(
                    user_id=None,
                    username=actor,
                    display_name=actor,
                    role=role,
                    permissions=permissions_for_role(role) - _LEGACY_EXCLUDED_PERMISSIONS,
                    auth_method="legacy_api_key",
                    actor_label=actor,
                    source_ip=source_ip,
                    request_id=request_id,
                )

        auth_service.record_audit_event(
            actor=None,
            action="auth.api_key.rejected",
            outcome="failure",
            target_type="endpoint",
            target_id=f"{request.method} {request.url.path}",
            metadata={"reason": "invalid_api_key"},
            source_ip=source_ip,
            request_id=request_id,
            fail_closed=False,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return None


def authenticate_context(
    request: Request,
    *,
    permission: Permission | None = None,
    require_authenticated: bool = False,
    allow_live_worker: bool = False,
) -> AuthContext:
    """Authenticate caller and optionally enforce ``permission``."""
    settings = _settings(request)
    auth_service = _auth_service(request)
    source_ip = extract_client_ip(request, settings)
    request_id = extract_request_id(request)

    ctx = _authenticate_credentials(request)
    if ctx is None:
        if require_authenticated or is_api_auth_required(request):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="authentication required",
                headers={"WWW-Authenticate": "Bearer, ApiKey"},
            )
        ctx = AuthContext(
            user_id=None,
            username="local",
            display_name="Local Unauthenticated",
            role=Role.ADMIN,
            permissions=permissions_for_role(Role.ADMIN),
            auth_method="local_open",
            actor_label="local",
            is_authenticated=False,
            source_ip=source_ip,
            request_id=request_id,
        )

    if not allow_live_worker and ctx.api_key_id in (settings.live_worker_camera_keys or {}):
        auth_service.record_audit_event(
            actor=ctx, action="authz.denied", outcome="denied", target_type="endpoint",
            target_id=f"{request.method} {request.url.path}",
            metadata={"reason": "live_worker_only"}, source_ip=source_ip,
            request_id=request_id, fail_closed=False,
        )
        raise HTTPException(status_code=403, detail="camera key restricted to live ingestion")

    if permission is not None and not ctx.can(permission):
        auth_service.record_audit_event(
            actor=ctx,
            action="authz.denied",
            outcome="denied",
            target_type="endpoint",
            target_id=f"{request.method} {request.url.path}",
            metadata={
                "required_permission": permission.value,
                "actor_role": ctx.role.value,
            },
            source_ip=source_ip,
            request_id=request_id,
            fail_closed=False,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"permission denied: {ctx.role.value!r} lacks {permission.value!r}",
        )
    return ctx


def require_permission(
    permission: Permission,
    *,
    require_authenticated: bool = False,
    allow_live_worker: bool = False,
) -> Callable[[Request], AuthContext]:
    """FastAPI dependency factory enforcing ``permission`` and returning :class:`AuthContext`."""

    def _dependency(request: Request) -> AuthContext:
        return authenticate_context(
            request,
            permission=permission,
            require_authenticated=require_authenticated,
            allow_live_worker=allow_live_worker,
        )

    return _dependency


def require_authenticated_user(request: Request) -> AuthContext:
    """FastAPI dependency requiring real authenticated credentials (no local-open fallback)."""
    return authenticate_context(request, require_authenticated=True)


def authenticate_request(
    request: Request,
    min_role: ApiRole = ApiRole.VIEWER,
) -> tuple[ApiRole, str]:
    """Legacy helper authenticating ``request`` and enforcing ``min_role``."""
    ctx = authenticate_context(request, permission=_MIN_ROLE_PERMISSION[min_role])
    if ctx.role is Role.ADMIN:
        return ApiRole.ADMIN, ctx.actor_label
    if ctx.role in (Role.OPERATOR, Role.ENGINEER):
        return ApiRole.REVIEWER, ctx.actor_label
    return ApiRole.VIEWER, ctx.actor_label


def require_role(min_role: ApiRole) -> Callable[[Request], str]:
    """Legacy dependency factory enforcing ``min_role`` and returning the audit actor."""

    def _dependency(request: Request) -> str:
        _, actor = authenticate_request(request, min_role=min_role)
        return actor

    return _dependency


def require_api_key(request: Request) -> None:
    """Reject the request when configured auth credentials are missing or invalid."""
    authenticate_context(request, permission=Permission.EVENTS_READ)


def authenticated_actor(request: Request) -> str:
    """Return the audit actor after enforcing at least operator/reviewer authentication."""
    ctx = authenticate_context(request, permission=Permission.EVENTS_REVIEW)
    return ctx.actor_label
