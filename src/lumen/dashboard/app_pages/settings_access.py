"""Settings & Access page — audit trails, runtime settings, identity, RBAC, and admin controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.passwords import PasswordPolicyError
from lumen.auth.rbac import PERMISSION_REGISTRY, Permission, Role
from lumen.auth.redaction import (
    RESTRICTED_WORKER_IDENTITY_MESSAGE,
    WORKER_AUDIT_ACTIONS,
    is_worker_audit_entry,
    redact_audit_for_context,
)
from lumen.auth.service import (
    ApiKeyNotFoundError,
    AuthConflictError,
    AuthenticationError,
    AuthService,
    DuplicateUserError,
    SessionNotFoundError,
    UserNotFoundError,
)
from lumen.config import get_settings
from lumen.dashboard.auth import (
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import (
    data_table,
    empty_state,
    panel,
    render_page_header,
)
from lumen.dashboard.data import (
    load_run_config,
    recorded_ml_runs,
    redact_database_url,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL

PAGE = next(page for page in PAGES if page.slug == "settings-access")
_FLASH_KEY = "settings_access_flash"
_CREATED_KEY_ONCE = "settings_created_api_key_once"


def _render_self_account_panel(auth_ctx: AuthContext, auth_service: AuthService) -> None:
    if get_settings().is_public_demo:
        return
    with panel(
        "My account & sessions",
        eyebrow="Authenticated identity",
        description=(
            f"Signed in as `{auth_ctx.username}` with role `{auth_ctx.role.value}` "
            f"via `{auth_ctx.auth_method}`."
        ),
        key="settings_self_account_panel",
    ):
        perms = ", ".join(sorted(p.value for p in auth_ctx.permissions))
        st.caption(f"Granted permissions: `{perms}`")
        if auth_ctx.user_id is None:
            st.info(
                "Current authentication method does not map to a database user account.",
                icon=":material/info:",
            )
            return

        pw_col, sess_col = st.columns(2, gap="large")
        with pw_col:
            st.markdown("**Change password**")
            with st.form("settings_change_own_password_form", clear_on_submit=True):
                current_pw = st.text_input(
                    "Current password",
                    type="password",
                    key="settings_own_current_pw",
                )
                new_pw = st.text_input(
                    "New password (min 12 chars)",
                    type="password",
                    key="settings_own_new_pw",
                )
                if st.form_submit_button("Update password", key="settings_own_pw_submit"):
                    try:
                        auth_service.change_password(
                            auth_ctx.user_id,
                            new_password=new_pw,
                            current_password=current_pw,
                            actor=auth_ctx,
                        )
                    except (AuthenticationError, PasswordPolicyError, ValueError) as exc:
                        st.error(f"Password update failed: {exc}")
                    else:
                        st.session_state[_FLASH_KEY] = (
                            "Password updated. Existing sessions have been invalidated."
                        )
                        st.rerun()

        with sess_col:
            st.markdown("**My active sessions**")
            my_sessions = auth_service.list_sessions(user_id=auth_ctx.user_id, limit=50)
            if not my_sessions:
                st.caption("No active sessions found.")
            else:
                sess_rows = [
                    {
                        "Session ID": s.session_id[:12],
                        "Method": s.auth_method,
                        "Last seen": s.last_seen_at.strftime("%Y-%m-%d %H:%M UTC"),
                        "Expires": s.expires_at.strftime("%Y-%m-%d %H:%M UTC"),
                        "Current": "yes" if s.session_id == auth_ctx.session_id else "no",
                    }
                    for s in my_sessions
                ]
                data_table(pd.DataFrame(sess_rows), key="settings_my_sessions_table")


def _render_admin_panels(auth_ctx: AuthContext, auth_service: AuthService) -> None:
    if get_settings().is_public_demo:
        return
    if not auth_ctx.is_authenticated or not auth_ctx.can(Permission.USERS_READ):
        return
    if get_settings().auth_secret is None:
        st.info(
            "Per-user administration requires `LUMEN_AUTH_SECRET` (>= 32 characters) before "
            "user accounts can sign in.",
            icon=":material/info:",
        )
        return

    with panel(
        "User & role administration",
        eyebrow="Identity & RBAC",
        description="Manage operator accounts, roles, and active status. Passwords are never stored in plaintext.",
        key="settings_admin_users_panel",
    ):
        users = auth_service.list_users(limit=200)
        user_rows = [
            {
                "Username": u.username,
                "Display name": u.display_name,
                "Email": u.email or "n/a",
                "Role": u.role.value,
                "Active": "yes" if u.is_active else "no",
                "Last login": (
                    u.last_login_at.strftime("%Y-%m-%d %H:%M UTC")
                    if u.last_login_at is not None
                    else "never"
                ),
                "User ID": u.user_id,
            }
            for u in users
        ]
        data_table(
            pd.DataFrame(user_rows) if user_rows else None,
            key="settings_admin_users_table",
            empty_title="No user accounts",
            empty_description="Provision the initial administrator via `lumen auth bootstrap-admin`.",
        )

        if auth_ctx.can(Permission.USERS_WRITE):
            create_col, manage_col = st.columns(2, gap="large")
            with create_col:
                st.markdown("**Create user account**")
                with st.form("settings_create_user_form", clear_on_submit=True):
                    new_username = st.text_input("Username", key="admin_create_username")
                    new_display = st.text_input("Display name", key="admin_create_display")
                    new_email = st.text_input("Email (optional)", key="admin_create_email")
                    new_role = st.selectbox(
                        "Role",
                        options=[r.value for r in Role],
                        key="admin_create_role",
                    )
                    new_password = st.text_input(
                        "Initial password (min 12 chars)",
                        type="password",
                        key="admin_create_password",
                    )
                    if st.form_submit_button("Create user", key="admin_create_user_btn"):
                        try:
                            require_backend_permission(auth_ctx, Permission.USERS_WRITE)
                            created = auth_service.create_user(
                                username=new_username,
                                password=new_password,
                                display_name=new_display,
                                email=new_email or None,
                                role=Role(new_role),
                                actor=auth_ctx,
                            )
                        except (
                            DuplicateUserError,
                            PasswordPolicyError,
                            ValueError,
                            PermissionError,
                        ) as exc:
                            st.error(f"Cannot create user: {exc}")
                        else:
                            st.session_state[_FLASH_KEY] = (
                                f"Created user `{created.username}` with role `{created.role.value}`."
                            )
                            st.rerun()

            with manage_col:
                st.markdown("**Manage existing user**")
                if not users:
                    st.caption("No users available to manage.")
                else:
                    user_map = {u.user_id: u for u in users}
                    target_id = st.selectbox(
                        "Target account",
                        options=list(user_map.keys()),
                        format_func=lambda uid: (
                            f"{user_map[uid].username} ({user_map[uid].role.value}, "
                            f"{'active' if user_map[uid].is_active else 'disabled'})"
                        ),
                        key="admin_manage_user_select",
                    )
                    target_user = user_map[target_id]
                    role_choice = st.selectbox(
                        "Assign role",
                        options=[r.value for r in Role],
                        index=[r.value for r in Role].index(target_user.role.value),
                        key="admin_manage_role_select",
                    )
                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        if st.button("Update role", key="admin_update_role_btn"):
                            try:
                                require_backend_permission(auth_ctx, Permission.USERS_WRITE)
                                auth_service.change_user_role(
                                    target_id,
                                    new_role=Role(role_choice),
                                    actor=auth_ctx,
                                )
                            except (
                                UserNotFoundError,
                                AuthConflictError,
                                ValueError,
                                PermissionError,
                            ) as exc:
                                st.error(f"Role update failed: {exc}")
                            else:
                                st.session_state[_FLASH_KEY] = (
                                    f"Updated role for `{target_user.username}` to `{role_choice}`."
                                )
                                st.rerun()
                    with btn_c2:
                        toggle_label = "Disable account" if target_user.is_active else "Enable account"
                        if st.button(toggle_label, key="admin_toggle_active_btn"):
                            try:
                                require_backend_permission(auth_ctx, Permission.USERS_WRITE)
                                auth_service.set_user_active(
                                    target_id,
                                    is_active=not target_user.is_active,
                                    actor=auth_ctx,
                                )
                            except (
                                UserNotFoundError,
                                AuthConflictError,
                                PermissionError,
                            ) as exc:
                                st.error(f"Status update failed: {exc}")
                            else:
                                state_word = "disabled" if target_user.is_active else "enabled"
                                st.session_state[_FLASH_KEY] = (
                                    f"Account `{target_user.username}` {state_word}."
                                )
                                st.rerun()

    if auth_ctx.can(Permission.SESSIONS_MANAGE):
        with panel(
            "Active sessions",
            eyebrow="Session lifecycle",
            description="Inspect active dashboard and API bearer sessions and revoke access immediately.",
            key="settings_admin_sessions_panel",
        ):
            sessions = auth_service.list_sessions(limit=100)
            if not sessions:
                empty_state(
                    "No active sessions",
                    "Sessions appear when users sign in.",
                    tone="info",
                )
            else:
                sess_rows = [
                    {
                        "Session ID": s.session_id,
                        "User ID": s.user_id,
                        "Method": s.auth_method,
                        "Created": s.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                        "Last seen": s.last_seen_at.strftime("%Y-%m-%d %H:%M UTC"),
                        "Expires": s.expires_at.strftime("%Y-%m-%d %H:%M UTC"),
                    }
                    for s in sessions
                ]
                data_table(pd.DataFrame(sess_rows), key="settings_admin_sessions_table")
                revoke_id = st.selectbox(
                    "Select session to revoke",
                    options=[s.session_id for s in sessions],
                    key="admin_revoke_session_select",
                )
                if st.button("Revoke session", key="admin_revoke_session_btn"):
                    try:
                        require_backend_permission(auth_ctx, Permission.SESSIONS_MANAGE)
                        auth_service.revoke_session_by_id(revoke_id, actor=auth_ctx)
                    except (SessionNotFoundError, PermissionError, AuthConflictError) as exc:
                        st.error(f"Session revocation failed: {exc}")
                    else:
                        st.session_state[_FLASH_KEY] = f"Session `{revoke_id}` revoked."
                        st.rerun()

    if auth_ctx.can(Permission.API_KEYS_MANAGE):
        with panel(
            "API credentials",
            eyebrow="Hashed API keys",
            description="Issue user-scoped API keys (raw secret shown once on creation) and revoke keys.",
            key="settings_admin_api_keys_panel",
        ):
            once_secret = st.session_state.pop(_CREATED_KEY_ONCE, None)
            if isinstance(once_secret, str) and once_secret:
                st.warning("Copy this API key now — it will not be shown again:", icon=":material/key:")
                st.code(once_secret, language="text")

            keys = auth_service.list_api_keys(limit=100)
            key_rows = [
                {
                    "Key ID": k.key_id,
                    "Name": k.name,
                    "Prefix": k.key_prefix,
                    "User ID": k.user_id,
                    "Expires": (
                        k.expires_at.strftime("%Y-%m-%d")
                        if k.expires_at is not None
                        else "never"
                    ),
                    "Revoked": "yes" if k.revoked_at is not None else "no",
                }
                for k in keys
            ]
            data_table(
                pd.DataFrame(key_rows) if key_rows else None,
                key="settings_admin_api_keys_table",
                empty_title="No API keys issued",
                empty_description="Create a user-scoped API key below.",
            )
            users = auth_service.list_users(limit=200)
            active_users = [u for u in users if u.is_active]
            if active_users:
                with st.form("settings_create_api_key_form", clear_on_submit=True):
                    owner_id = st.selectbox(
                        "Key owner",
                        options=[u.user_id for u in active_users],
                        format_func=lambda uid: next(
                            f"{u.username} ({u.role.value})"
                            for u in active_users
                            if u.user_id == uid
                        ),
                        key="admin_key_owner_select",
                    )
                    key_name = st.text_input("Key label", key="admin_key_name_input")
                    ttl_days = st.number_input(
                        "Expires in (days)",
                        min_value=1,
                        max_value=3650,
                        value=90,
                        key="admin_key_ttl_days",
                    )
                    if st.form_submit_button("Create API key", key="admin_create_key_btn"):
                        try:
                            require_backend_permission(auth_ctx, Permission.API_KEYS_MANAGE)
                            rec, raw_key = auth_service.create_api_key(
                                user_id=owner_id,
                                name=key_name,
                                actor=auth_ctx,
                                expires_in_days=int(ttl_days),
                            )
                        except (
                            UserNotFoundError,
                            AuthConflictError,
                            ValueError,
                            PermissionError,
                        ) as exc:
                            st.error(f"Cannot create API key: {exc}")
                        else:
                            st.session_state[_CREATED_KEY_ONCE] = raw_key
                            st.session_state[_FLASH_KEY] = (
                                f"Created API key `{rec.name}` ({rec.key_prefix}...)."
                            )
                            st.rerun()

            active_keys = [k for k in keys if k.revoked_at is None]
            if active_keys:
                revoke_key_id = st.selectbox(
                    "Active API key to revoke",
                    options=[k.key_id for k in active_keys],
                    format_func=lambda kid: next(
                        f"{k.name} ({k.key_prefix}...)" for k in active_keys if k.key_id == kid
                    ),
                    key="admin_revoke_key_select",
                )
                if st.button("Revoke API key", key="admin_revoke_key_btn"):
                    try:
                        require_backend_permission(auth_ctx, Permission.API_KEYS_MANAGE)
                        auth_service.revoke_api_key(revoke_key_id, actor=auth_ctx)
                    except (ApiKeyNotFoundError, PermissionError, AuthConflictError) as exc:
                        st.error(f"API key revocation failed: {exc}")
                    else:
                        st.session_state[_FLASH_KEY] = f"API key `{revoke_key_id}` revoked."
                        st.rerun()

    if auth_ctx.can(Permission.AUDIT_SECURITY_READ):
        with panel(
            "Security audit log",
            eyebrow="Append-only security trail",
            description="Authentication, authorization denials, user lifecycle, and administrative actions.",
            key="settings_security_audit_panel",
        ):
            outcome_filter = st.segmented_control(
                "Filter security outcome",
                options=["all", "success", "denied", "failure"],
                default="all",
                key="settings_security_outcome_filter",
            )
            selected_outcome = (
                None if outcome_filter in (None, "all") else str(outcome_filter)
            )
            sec_entries = auth_service.audit.list_events(
                limit=200,
                outcome=selected_outcome,  # type: ignore[arg-type]
            )
            sec_rows = [
                {
                    "ID": e.audit_id,
                    "When": e.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Actor": e.actor_label,
                    "Action": e.action,
                    "Outcome": e.outcome,
                    "Target": (
                        f"{e.target_type}:{e.target_id}"
                        if e.target_type and e.target_id
                        else (e.target_id or e.target_type or "n/a")
                    ),
                    "Source IP": e.source_ip or "n/a",
                    "Request ID": e.request_id or "n/a",
                }
                for e in sec_entries
            ]
            data_table(
                pd.DataFrame(sec_rows) if sec_rows else None,
                key="settings_security_audit_table",
                empty_title="No security audit events recorded",
                empty_description="Sign-ins, role updates, and access denials appear here.",
            )


def render() -> None:
    """Render the Settings & Access page."""
    auth_ctx = require_dashboard_access(Permission.SETTINGS_READ)
    repository = load_repository()
    settings = get_settings()
    public_demo = settings.is_public_demo
    runs = repository.list_runs(limit=50)

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Read-only public demonstration · isolated audit history"
            if public_demo
            else "Settings and administrative audit history"
        ),
        status_tone="warning" if public_demo else "info",
        notice=(
            (
                f"{PUBLIC_DEMO_LABEL}. Database locations, filesystem paths, credentials, "
                "and secrets are hidden. This is not an industrial pilot."
            )
            if public_demo
            else (
                "Runtime settings and privacy defaults are displayed read-only. Secrets are never "
                "shown; user/role controls require authenticated Admin privileges."
            )
        ),
        show_logo=True,
        scene="gears",
    )

    flash = st.session_state.pop(_FLASH_KEY, None)
    if flash and not public_demo:
        st.success(flash, icon=":material/check_circle:")

    st.info(
        (
            "Audit records are read live from the isolated synthetic demo repository. "
            "Review, retention, and role-management controls are disabled."
            if public_demo
            else (
                "The review history records decisions and retention actions. The security history "
                "records sign-ins and administrative access changes."
            )
        ),
        icon=":material/lock:" if public_demo else ":material/settings:",
    )
    if public_demo:
        st.caption(PUBLIC_DEMO_FOOTNOTE)

    with panel(
        "Repository audit trail",
        eyebrow="Append-only event audit log",
        description="Chronological human review decisions and purge summaries across the repository.",
        key="settings_audit_panel",
    ):
        action_filter = st.segmented_control(
            "Filter audit action",
            options=["all", "review", "purge"],
            default="all",
            key="settings_audit_action_filter",
        )
        selected_action = None if action_filter in (None, "all") else str(action_filter)
        can_view_worker = auth_ctx.can(Permission.WORKERS_READ)
        entries = repository.list_recent_audit(limit=200, action=selected_action)
        audit_rows = []
        for raw_entry in entries:
            is_restricted = not can_view_worker and is_worker_audit_entry(raw_entry)
            entry = redact_audit_for_context(raw_entry, auth_ctx)
            is_worker_action = raw_entry.action in WORKER_AUDIT_ACTIONS
            audit_rows.append(
                {
                    "Audit id": entry.audit_id,
                    "When": entry.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Action": entry.action,
                    "Event id": entry.event_id or "n/a",
                    "Run id": entry.run_id or "n/a",
                    "Actor": entry.actor,
                    "Previous": (
                        RESTRICTED_WORKER_IDENTITY_MESSAGE
                        if is_restricted
                        else (entry.previous_value or {}).get("review_status", "n/a")
                    ),
                    "New": (
                        RESTRICTED_WORKER_IDENTITY_MESSAGE
                        if is_restricted
                        else (
                            (entry.new_value or {}).get("review_status")
                            or (
                                f"purged {entry.new_value.get('events')} event(s)"
                                if entry.action == "purge" and entry.new_value
                                else "n/a"
                            )
                        )
                    ),
                    "Note": (
                        RESTRICTED_WORKER_IDENTITY_MESSAGE
                        if is_restricted and is_worker_action
                        else (entry.note or "")
                    ),
                }
            )
        data_table(
            pd.DataFrame(audit_rows) if audit_rows else None,
            key="settings_audit_table",
            empty_title="No audit entries recorded",
            empty_description=(
                "Review decisions and retention activity will appear here."
            ),
            empty_tone="info",
            alt="Repository audit log entries",
        )

    settings_col, privacy_col = st.columns(2, gap="large")
    with settings_col, panel(
        "Runtime settings",
        eyebrow="Read-only configuration",
        description="Authentication policy and repository configuration.",
        key="settings_env_panel",
    ):
        if public_demo:
            env_rows = [
                {
                    "Setting": "Demo mode",
                    "Value": "Public demonstration (read-only, synthetic data)",
                },
                {
                    "Setting": "Database URL / path",
                    "Value": "Hidden (isolated read-only demo repository)",
                },
                {
                    "Setting": "Output / filesystem paths",
                    "Value": "Hidden (isolated demo storage)",
                },
                {"Setting": "API service", "Value": "Disabled in public demonstration mode"},
                {"Setting": "Credentials / secrets", "Value": "Not displayed"},
                {
                    "Setting": "Automatic demo seeding",
                    "Value": "on" if settings.demo_auto_seed else "off",
                },
            ]
        else:
            env_rows = [
                {
                    "Setting": "API / Token Auth",
                    "Value": (
                        "Configured (secrets hidden)"
                        if settings.has_auth_configured
                        else (
                            "Not set (loopback-only local mode enabled)"
                            if settings.allow_insecure_local_api
                            else "Not set (API fails closed until configured)"
                        )
                    ),
                },
                {
                    "Setting": "Privacy lock",
                    "Value": (
                        "Enabled (pilot containment)"
                        if settings.privacy_locked
                        else "Disabled"
                    ),
                },
                {
                    "Setting": "Session TTL / Idle timeout",
                    "Value": f"{settings.session_ttl_seconds}s / {settings.session_idle_timeout_seconds}s",
                },
            ]
        data_table(
            pd.DataFrame(env_rows),
            key="settings_env_table",
            alt="Read-only Lumen runtime environment settings",
        )
        if not public_demo:
            with st.expander("Technical details"):
                st.text(f"Repository: {redact_database_url(settings.database_url)}")
                st.text(f"Output directory: {settings.output_dir}")
                st.caption(f"API address: {settings.host}:{settings.port}")
                st.caption(f"Dashboard port: {settings.dashboard_port}")
                st.caption(f"Log settings: {settings.log_level} / {settings.log_format}")


    with privacy_col, panel(
        "Privacy & head-blur settings",
        eyebrow="Latest run config",
        description="Head blur and evidence policy from the latest recorded analysis.",
        key="settings_privacy_panel",
    ):
        privacy_runs = runs if public_demo else recorded_ml_runs(runs)
        latest_cfg = load_run_config(privacy_runs[0]) if privacy_runs else None
        if latest_cfg is None:
            empty_state(
                "No run configuration available",
                "The privacy policy appears after a recording is processed.",
                tone="info",
            )
        else:
            blur = latest_cfg.evidence.head_blur
            privacy_rows = [
                {"Policy": "Head blur enabled", "Value": "yes" if blur.enabled else "no"},
                {
                    "Policy": "Apply to annotated video",
                    "Value": "yes" if blur.apply_to_annotated_video else "no",
                },
                {
                    "Policy": "Apply to evidence clips",
                    "Value": "yes" if blur.apply_to_evidence else "no",
                },
                {"Policy": "Blur kernel size", "Value": str(blur.kernel)},
                {
                    "Policy": "Evidence pre-roll / post-roll",
                    "Value": f"{latest_cfg.evidence.pre_roll_s:.1f}s / {latest_cfg.evidence.post_roll_s:.1f}s",
                },
                {
                    "Policy": "Keyframes enabled",
                    "Value": "yes" if latest_cfg.evidence.keyframes else "no",
                },
            ]
            data_table(
                pd.DataFrame(privacy_rows),
                key="settings_privacy_table",
                alt="Privacy and head-blur policy from the latest run",
            )

    if public_demo:
        access_col, retention_col = st.columns(2, gap="large")
        with access_col, panel(
            "Access roles & authentication",
            eyebrow="Identity & RBAC",
            description="Operator authentication and role-based access control.",
            key="settings_access_unavailable",
        ):
            empty_state(
                "User management disabled in public demo",
                f"{PUBLIC_DEMO_LABEL}. Role-management, credential creation, and account "
                "mutations are disabled regardless of signed-in role.",
                tone="warning",
            )

        with retention_col, panel(
            "Retention policy controls",
            eyebrow="Evidence lifecycle",
            description="Automated retention schedules for events, clips, and keyframes.",
            key="settings_retention_unavailable",
        ):
            empty_state(
                "Retention controls disabled in public demo",
                "Retention cleanup and database mutations are disabled in public demonstration mode.",
                tone="warning",
            )
        return

    auth_service = get_dashboard_auth_service(settings)
    if auth_service is not None and auth_ctx.is_authenticated:
        _render_self_account_panel(auth_ctx, auth_service)
        _render_admin_panels(auth_ctx, auth_service)
    else:
        with panel(
            "Access roles & authentication",
            eyebrow="Identity & RBAC",
            description="Operator authentication and role-based access control.",
            key="settings_access_unavailable",
        ):
            empty_state(
                "Access roles not configured",
                "No user accounts or auth secrets are active. Provision the initial admin with "
                "`lumen auth bootstrap-admin` and set `LUMEN_AUTH_SECRET` to enable per-user RBAC.",
                tone="info",
            )

    with panel(
        "RBAC permission matrix",
        eyebrow="Centralized authorization policy",
        description=(
            "Effective capabilities mapped to Viewer, Operator, Reviewer (camera-scoped), "
            "Raw Custodian (camera-scoped), Engineer, and Admin roles."
        ),
        key="settings_rbac_matrix_panel",
    ):
        matrix_roles = (
            Role.VIEWER,
            Role.OPERATOR,
            Role.REVIEWER,
            Role.RAW_CUSTODIAN,
            Role.ENGINEER,
            Role.ADMIN,
        )
        matrix_rows = [
            {
                "Permission": spec.permission.value,
                "Roles": ", ".join(
                    role.value
                    for role in matrix_roles
                    if role in spec.allowed_roles
                ),
                "Description": spec.description,
            }
            for spec in PERMISSION_REGISTRY
        ]
        data_table(pd.DataFrame(matrix_rows), key="settings_rbac_matrix_table")


if __name__ == "__main__":
    render()
