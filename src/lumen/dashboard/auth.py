"""Dashboard authentication, server-side session validation, and RBAC enforcement.

Streamlit framework note:
    Streamlit 1.68 executes over a stateful WebSocket and does not expose a native
    server-side ``Set-Cookie`` API for custom authentication. Lumen therefore stores
    only a signed, server-validated session token inside ``st.session_state`` (never
    raw passwords or trusted role claims) and re-validates that token against the
    ``auth_sessions`` and ``users`` database tables on every rerun. A full browser
    page refresh starts a new WebSocket session and requires signing in again unless
    an external reverse proxy / OIDC gateway terminates authentication in front.
"""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import Callable
from contextvars import ContextVar

import streamlit as st

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission, Role, permissions_for_role
from lumen.auth.service import AuthConfigError, AuthenticationError, AuthService
from lumen.auth.startup import AuthStartupError, ensure_auth_startup
from lumen.config import Settings, get_settings
from lumen.dashboard.components import render_page_header
from lumen.dashboard.runtime import load_repository
from lumen.storage.db import Database

logger = logging.getLogger(__name__)

_DASHBOARD_PASSWORD_ENV = "LUMEN_DASHBOARD_PASSWORD"
_AUTH_SESSION_KEY = "_lumen_dashboard_authenticated"
_SESSION_TOKEN_KEY = "_lumen_dashboard_session_token"
_AUTH_INPUT_KEY = "lumen_dashboard_password_input"
_AUTH_SIGN_IN_USER_KEY = "lumen_auth_username_input"
_AUTH_SIGN_IN_PASS_KEY = "lumen_auth_password_input"
_AUTH_SUBMIT_KEY = "lumen_dashboard_sign_in"
_AUTH_USER_SUBMIT_KEY = "lumen_auth_sign_in_btn"

_CURRENT_AUTH_CONTEXT: ContextVar[AuthContext | None] = ContextVar(
    "lumen_dashboard_auth_context",
    default=None,
)

PUBLIC_DEMO_READ_PERMISSIONS: frozenset[Permission] = frozenset(
    {
        Permission.RUNS_READ,
        Permission.EVENTS_READ,
        Permission.ZONES_READ,
        Permission.TELEMETRY_READ,
        Permission.SETTINGS_READ,
    }
)


def dashboard_password_matches(candidate: str, expected: str) -> bool:
    """Constant-time shared-password check; unset or blank expected password disables match."""
    if not expected or not expected.strip():
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


@st.cache_resource
def _open_auth_database(database_url: str, read_only: bool = False) -> Database:
    db = Database(database_url, read_only=read_only)
    if not read_only:
        db.create_all()
    return db


def get_dashboard_auth_service(settings: Settings | None = None) -> AuthService | None:
    """Return the :class:`AuthService` backing dashboard authentication, or ``None``."""
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        if resolved.auth_database_url is None or not resolved.auth_database_url.strip():
            return None
        db = _open_auth_database(resolved.effective_auth_database_url, read_only=False)
        return AuthService(db, resolved)

    if (
        resolved.auth_database_url is not None
        and resolved.auth_database_url.strip()
        and resolved.auth_database_url.strip() != resolved.effective_database_url
    ):
        db = _open_auth_database(resolved.effective_auth_database_url, read_only=False)
        return AuthService(db, resolved)

    repository = load_repository()
    return AuthService(repository.database, resolved)


def clear_auth_context_cache() -> None:
    """Clear cached auth database handles (used after DB resets or in tests)."""
    _open_auth_database.clear()


def _cap_public_demo_context(ctx: AuthContext) -> AuthContext:
    """Ensure public demo mode never grants write/admin permissions even to Admins."""
    return AuthContext(
        user_id=ctx.user_id,
        username=ctx.username,
        display_name=ctx.display_name,
        role=ctx.role,
        permissions=ctx.permissions & PUBLIC_DEMO_READ_PERMISSIONS,
        auth_method=ctx.auth_method,
        actor_label=ctx.actor_label,
        session_id=ctx.session_id,
        api_key_id=ctx.api_key_id,
        is_authenticated=ctx.is_authenticated,
        source_ip=ctx.source_ip,
        request_id=ctx.request_id,
    )


def _is_user_auth_active(settings: Settings, auth_service: AuthService | None) -> bool:
    if auth_service is None:
        return False
    if settings.auth_enabled is True or settings.auth_secret is not None:
        return True
    return auth_service.has_users()


def _render_user_login_form(auth_service: AuthService, *, notice: str | None = None) -> None:
    render_page_header("Lumen", "Sign in with your Lumen operator account.")
    if notice:
        st.warning(notice, icon=":material/lock:")
    username = st.text_input("Username or email", key=_AUTH_SIGN_IN_USER_KEY)
    password = st.text_input("Password", type="password", key=_AUTH_SIGN_IN_PASS_KEY)
    if st.button("Sign in", type="primary", key=_AUTH_USER_SUBMIT_KEY):
        try:
            issued = auth_service.authenticate_password(
                identifier=username,
                password=password,
                auth_method="dashboard",
            )
        except AuthConfigError as exc:
            st.error(str(exc), icon=":material/error:")
        except AuthenticationError as exc:
            st.error(str(exc), icon=":material/error:")
        else:
            # Replace any prior token to protect against session fixation.
            st.session_state.pop(_AUTH_SESSION_KEY, None)
            st.session_state[_SESSION_TOKEN_KEY] = issued.token
            st.rerun()
    st.stop()


def enforce_dashboard_auth(
    settings: Settings | None = None,
    *,
    on_login_required: Callable[[], None] | None = None,
) -> AuthContext:
    """Authenticate the current dashboard session and return a verified :class:`AuthContext`."""
    resolved = settings or get_settings()
    auth_service = get_dashboard_auth_service(resolved)
    if resolved.auth_startup_required:
        if auth_service is None:
            st.error(
                "Per-user authentication is enabled, but the identity database is unavailable.",
                icon=":material/error:",
            )
            st.stop()
        try:
            ensure_auth_startup(resolved, auth_service)
        except AuthStartupError as exc:
            st.error(str(exc), icon=":material/error:")
            st.stop()
    # Read the raw value so a configured-but-blank legacy password fails closed
    # instead of being silently treated as "unset" by Settings normalization.
    raw_expected = os.environ.get(_DASHBOARD_PASSWORD_ENV, "")
    expected_stripped = raw_expected.strip()
    user_auth_active = _is_user_auth_active(resolved, auth_service)

    if not resolved.is_public_demo and raw_expected and not expected_stripped:
        st.error(
            "LUMEN_DASHBOARD_PASSWORD must not be blank or whitespace-only.",
            icon=":material/error:",
        )
        st.stop()

    if user_auth_active:
        assert auth_service is not None
        if resolved.auth_secret is None:
            st.error(
                "Dashboard user authentication is active, but LUMEN_AUTH_SECRET is missing or invalid.",
                icon=":material/error:",
            )
            st.stop()

        token = st.session_state.get(_SESSION_TOKEN_KEY)
        if isinstance(token, str) and token.strip():
            try:
                ctx = auth_service.validate_session_token(token)
                if resolved.is_public_demo:
                    ctx = _cap_public_demo_context(ctx)
                _CURRENT_AUTH_CONTEXT.set(ctx)
                return ctx
            except (AuthenticationError, AuthConfigError) as exc:
                st.session_state.pop(_SESSION_TOKEN_KEY, None)
                st.session_state.pop(_AUTH_SESSION_KEY, None)
                if on_login_required is not None:
                    on_login_required()
                _render_user_login_form(auth_service, notice=f"Session ended: {exc}")

        if not resolved.is_public_demo or resolved.auth_enabled is True:
            if on_login_required is not None:
                on_login_required()
            _render_user_login_form(auth_service)

    # Public demo mode without explicit user auth or shared password remains accessible read-only.
    if resolved.is_public_demo:
        if expected_stripped and not st.session_state.get(_AUTH_SESSION_KEY):
            if on_login_required is not None:
                on_login_required()
            render_page_header("Lumen", "Sign in to view the public demonstration.")
            password = st.text_input("Dashboard password", type="password", key=_AUTH_INPUT_KEY)
            if st.button("Sign in", type="primary", key=_AUTH_SUBMIT_KEY):
                if dashboard_password_matches(password, raw_expected):
                    st.session_state[_AUTH_SESSION_KEY] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
            st.stop()
        ctx = AuthContext(
            user_id=None,
            username="public-demo",
            display_name="Public Synthetic Demo",
            role=Role.VIEWER,
            permissions=PUBLIC_DEMO_READ_PERMISSIONS,
            auth_method="public_demo",
            actor_label="public-demo",
            is_authenticated=bool(expected_stripped and st.session_state.get(_AUTH_SESSION_KEY)),
        )
        _CURRENT_AUTH_CONTEXT.set(ctx)
        return ctx

    # Normal mode without user accounts: check legacy LUMEN_REQUIRE_DASHBOARD_AUTH / LUMEN_DASHBOARD_PASSWORD.
    if resolved.require_dashboard_auth is True and not expected_stripped:
        st.error(
            "Dashboard authentication is required (LUMEN_REQUIRE_DASHBOARD_AUTH=1), "
            "but LUMEN_DASHBOARD_PASSWORD is missing or blank.",
            icon=":material/error:",
        )
        st.stop()

    if expected_stripped:
        if not st.session_state.get(_AUTH_SESSION_KEY):
            if on_login_required is not None:
                on_login_required()
            render_page_header("Lumen", "Sign in to review candidate observations and evidence.")
            password = st.text_input("Dashboard password", type="password", key=_AUTH_INPUT_KEY)
            if st.button("Sign in", type="primary", key=_AUTH_SUBMIT_KEY):
                if dashboard_password_matches(password, raw_expected):
                    st.session_state[_AUTH_SESSION_KEY] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")
            st.stop()
        ctx = AuthContext(
            user_id=None,
            username="dashboard:shared",
            display_name="Shared Dashboard Operator",
            role=Role.ADMIN,
            permissions=permissions_for_role(Role.ADMIN),
            auth_method="legacy_dashboard_password",
            actor_label="dashboard:shared",
            is_authenticated=True,
        )
        _CURRENT_AUTH_CONTEXT.set(ctx)
        return ctx

    ctx = AuthContext(
        user_id=None,
        username="local",
        display_name="Local Unauthenticated",
        role=Role.ADMIN,
        permissions=permissions_for_role(Role.ADMIN),
        auth_method="local_open",
        actor_label="local",
        is_authenticated=False,
    )
    _CURRENT_AUTH_CONTEXT.set(ctx)
    return ctx


def current_auth_context() -> AuthContext | None:
    """Return the verified :class:`AuthContext` for the current Streamlit rerun, if set."""
    return _CURRENT_AUTH_CONTEXT.get()


def current_dashboard_session_token() -> str | None:
    """Return the session credential for server-side validation outside a rerun."""
    token = st.session_state.get(_SESSION_TOKEN_KEY)
    return token if isinstance(token, str) else None


def reset_auth_context_for_rerun() -> None:
    """Clear the per-rerun AuthContext before re-validating on the next script run."""
    _CURRENT_AUTH_CONTEXT.set(None)


def require_dashboard_access(
    permission: Permission,
    *,
    allow_public_demo: bool = True,
) -> AuthContext:
    """Enforce authentication and ``permission`` at the start of a dashboard page."""
    settings = get_settings()
    ctx = _CURRENT_AUTH_CONTEXT.get()
    if ctx is None:
        ctx = enforce_dashboard_auth(settings)

    if settings.is_public_demo and allow_public_demo:
        return ctx

    if not ctx.can(permission):
        auth_service = get_dashboard_auth_service(settings)
        if auth_service is not None and not auth_service.read_only:
            auth_service.record_audit_event(
                actor=ctx,
                action="authz.denied",
                outcome="denied",
                target_type="dashboard_page",
                target_id=permission.value,
                metadata={"role": ctx.role.value, "required_permission": permission.value},
                fail_closed=False,
            )
        st.error(
            f"Access denied: role `{ctx.role.value}` does not have permission `{permission.value}`.",
            icon=":material/block:",
        )
        st.stop()
    return ctx


def require_backend_permission(ctx: AuthContext, permission: Permission) -> None:
    """Enforce ``permission`` at a backend action boundary inside dashboard pages."""
    settings = get_settings()
    if settings.is_public_demo and permission not in PUBLIC_DEMO_READ_PERMISSIONS:
        raise AuthorizationError(
            permission,
            f"permission denied in public demonstration mode: {permission.value}",
        )
    if not ctx.can(permission):
        auth_service = get_dashboard_auth_service(settings)
        if auth_service is not None and not auth_service.read_only:
            auth_service.record_audit_event(
                actor=ctx,
                action="authz.denied",
                outcome="denied",
                target_type="dashboard_action",
                target_id=permission.value,
                metadata={"role": ctx.role.value, "required_permission": permission.value},
                fail_closed=False,
            )
        raise AuthorizationError(permission)


def logout_dashboard_session() -> None:
    """Invalidate the active dashboard session server-side and clear session state."""
    settings = get_settings()
    token = st.session_state.pop(_SESSION_TOKEN_KEY, None)
    st.session_state.pop(_AUTH_SESSION_KEY, None)
    _CURRENT_AUTH_CONTEXT.set(None)
    if isinstance(token, str) and token.strip():
        auth_service = get_dashboard_auth_service(settings)
        if auth_service is not None and not auth_service.read_only:
            auth_service.logout_session(token)
