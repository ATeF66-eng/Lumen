"""CLI subcommands for authentication, RBAC user/key/session management, and DB migrations."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from lumen.auth.context import AuthContext
from lumen.auth.passwords import PasswordPolicyError
from lumen.auth.rbac import Role, parse_role, permissions_for_role
from lumen.auth.service import (
    ApiKeyNotFoundError,
    AuthConfigError,
    AuthConflictError,
    AuthError,
    AuthService,
    DuplicateUserError,
    SessionNotFoundError,
    UserNotFoundError,
)
from lumen.auth.startup import (
    AuthStartupError,
    ensure_auth_startup,
    read_secret_file,
)
from lumen.config import ConfigError, Settings, get_settings
from lumen.storage.db import Database, StorageError
from lumen.storage.migrations import apply_migrations, get_migration_status

auth_app = typer.Typer(
    name="auth",
    help="User identity, administrator bootstrap, RBAC roles, sessions, API keys, and security audit.",
    no_args_is_help=True,
)

db_app = typer.Typer(
    name="db",
    help="Database schema migration status and upgrades.",
    no_args_is_help=True,
)


def _fail(message: str, *, code: int = 1) -> NoReturn:
    typer.secho(f"Error: {message}", err=True, fg=typer.colors.RED)
    raise typer.Exit(code=code)


def _load_settings() -> Settings:
    try:
        return get_settings()
    except (ValidationError, ConfigError) as exc:
        _fail(f"Invalid configuration: {exc}")


def _cli_actor() -> AuthContext:
    return AuthContext(
        user_id=None,
        username="cli",
        display_name="Lumen CLI Operator",
        role=Role.ADMIN,
        permissions=permissions_for_role(Role.ADMIN),
        auth_method="local_open",
        actor_label="system:cli",
        is_authenticated=True,
    )


def _open_auth_service(settings: Settings, *, read_only: bool = False) -> tuple[Database, AuthService]:
    try:
        db = Database(settings.effective_auth_database_url, read_only=read_only)
        if not read_only:
            db.create_all()
        return db, AuthService(db, settings)
    except StorageError as exc:
        _fail(str(exc))


def _read_password_file(path: Path) -> str:
    try:
        return read_secret_file(path)
    except AuthStartupError as exc:
        _fail(str(exc))


def _resolve_password(
    *,
    password_file: Path | None,
    password_env: str | None,
    prompt_label: str,
) -> str:
    if password_file is not None and password_env is not None:
        _fail("Specify either --password-file or --password-env, not both.")
    if password_file is not None:
        return _read_password_file(password_file)
    if password_env is not None:
        val = os.environ.get(password_env)
        if val is None or not val.strip():
            _fail(f"Environment variable {password_env!r} is missing or blank.")
        return val.rstrip("\r\n")
    return str(typer.prompt(prompt_label, hide_input=True, confirmation_prompt=True))


@auth_app.command("import-phase1-accounts")
def import_phase1_accounts_cmd(
    source: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
) -> None:
    """Copy hashed Phase 1 identities and camera entitlements into the auth database."""
    from lumen.auth.legacy import import_accounts

    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Account import requires normal mode.")
    database, _ = _open_auth_service(settings)
    try:
        count = import_accounts(database, source, actor=_cli_actor())
    except (ValueError, AuthError) as exc:
        _fail(str(exc))
    finally:
        database.dispose()
    typer.echo(f"Imported {count} accounts.")


@auth_app.command("set-camera-grants")
def set_camera_grants_cmd(
    username: Annotated[str, typer.Argument()],
    cameras: Annotated[list[str] | None, typer.Option("--camera")] = None,
) -> None:
    """Replace a reviewer's camera scope. Omit --camera to revoke all camera grants."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Camera grant management requires normal mode.")
    database, service = _open_auth_service(settings)
    try:
        user = service.get_user_by_username(username)
        if user is None:
            _fail("User not found.")
        grants = service.set_camera_grants(user.user_id, cameras or [], actor=_cli_actor())
    except (ValueError, AuthError) as exc:
        _fail(str(exc))
    finally:
        database.dispose()
    typer.echo(f"Assigned {len(grants)} cameras.")


@auth_app.command("bootstrap-admin")
def bootstrap_admin_cmd(
    username: Annotated[str | None, typer.Option("--username", help="Initial admin username.")] = None,
    display_name: Annotated[str, typer.Option("--display-name", help="Display name.")] = "Administrator",
    email: Annotated[str | None, typer.Option("--email", help="Optional unique email address.")] = None,
    password_file: Annotated[
        Path | None,
        typer.Option("--password-file", help="Read initial password from a file (newline stripped)."),
    ] = None,
    password_env: Annotated[
        str | None,
        typer.Option("--password-env", help="Read initial password from an environment variable."),
    ] = None,
    from_env: Annotated[
        bool,
        typer.Option(
            "--from-env",
            help=(
                "Read LUMEN_BOOTSTRAP_ADMIN_USERNAME and LUMEN_BOOTSTRAP_ADMIN_PASSWORD "
                "(or _FILE) and skip safely if users already exist."
            ),
        ),
    ] = False,
) -> None:
    """Provision the first administrator account securely without hardcoded defaults."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Administrator provisioning is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for operational deployments."
        )

    if from_env:
        resolved_username = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "").strip()
        if not resolved_username:
            _fail("LUMEN_BOOTSTRAP_ADMIN_USERNAME is required with --from-env.")
        pw_file_env = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE", "").strip()
        pw_raw_env = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "")
        if pw_file_env and pw_raw_env:
            _fail("Set either LUMEN_BOOTSTRAP_ADMIN_PASSWORD or LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE, not both.")
        if pw_file_env:
            resolved_password = _read_password_file(Path(pw_file_env))
        elif pw_raw_env.strip():
            resolved_password = pw_raw_env.rstrip("\r\n")
        else:
            _fail("LUMEN_BOOTSTRAP_ADMIN_PASSWORD or LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE must be set with --from-env.")
        resolved_email = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_EMAIL") or email
        resolved_display = os.environ.get("LUMEN_BOOTSTRAP_ADMIN_DISPLAY_NAME") or display_name
    else:
        if not username or not username.strip():
            _fail("--username is required unless --from-env is specified.")
        resolved_username = username.strip()
        resolved_password = _resolve_password(
            password_file=password_file,
            password_env=password_env,
            prompt_label="Initial administrator password",
        )
        resolved_email = email
        resolved_display = display_name

    db, service = _open_auth_service(settings)
    try:
        created = service.bootstrap_admin(
            username=resolved_username,
            password=resolved_password,
            display_name=resolved_display,
            email=resolved_email,
            skip_if_users_exist=from_env,
        )
    except (AuthConflictError, AuthConfigError, PasswordPolicyError, ValueError, DuplicateUserError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()

    if created is None:
        typer.echo("Users already exist; initial administrator bootstrap skipped.")
    else:
        typer.echo(
            f"Provisioned initial administrator {created.username!r} (user_id={created.user_id})."
        )


@auth_app.command("startup-check")
def startup_check_cmd() -> None:
    """Validate auth config, bootstrap if configured, and require an active admin.

    Used by the container entrypoint before the dashboard starts. Idempotent:
    existing users and administrator accounts are never overwritten.
    """
    settings = _load_settings()
    if settings.is_public_demo:
        typer.echo("Public demonstration mode: authentication startup check skipped.")
        return
    if not settings.auth_startup_required:
        typer.echo("Per-user authentication is not enabled; startup check skipped.")
        return
    db, service = _open_auth_service(settings)
    try:
        ensure_auth_startup(settings, service)
    except AuthStartupError as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo("Authentication startup check passed: an active administrator is available.")


@auth_app.command("create-user")
def create_user_cmd(
    username: Annotated[str, typer.Option("--username", help="Unique username.")],
    role: Annotated[str, typer.Option("--role", help="Role: viewer, operator, engineer, or admin.")] = "viewer",
    display_name: Annotated[str, typer.Option("--display-name", help="Display name.")] = "",
    email: Annotated[str | None, typer.Option("--email", help="Optional unique email address.")] = None,
    password_file: Annotated[
        Path | None,
        typer.Option("--password-file", help="Read password from a file."),
    ] = None,
    password_env: Annotated[
        str | None,
        typer.Option("--password-env", help="Read password from an environment variable."),
    ] = None,
) -> None:
    """Create a user account with scrypt password hashing and RBAC role."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("User creation is disabled in public demonstration mode.")
    try:
        parsed_role = parse_role(role)
    except ValueError as exc:
        _fail(str(exc))
    password = _resolve_password(
        password_file=password_file,
        password_env=password_env,
        prompt_label=f"Password for {username}",
    )
    db, service = _open_auth_service(settings)
    try:
        user = service.create_user(
            username=username,
            password=password,
            role=parsed_role,
            display_name=display_name,
            email=email,
            actor=_cli_actor(),
        )
    except (DuplicateUserError, PasswordPolicyError, ValueError, AuthError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Created user {user.username!r} ({user.role.value}, user_id={user.user_id}).")


@auth_app.command("list-users")
def list_users_cmd() -> None:
    """List user accounts without exposing password hashes."""
    settings = _load_settings()
    if settings.is_public_demo and (
        settings.auth_database_url is None or not settings.auth_database_url.strip()
    ):
        _fail("No authentication database configured in public demonstration mode.")
    db, service = _open_auth_service(settings, read_only=settings.is_public_demo)
    try:
        users = service.list_users(limit=500)
    finally:
        db.dispose()
    if not users:
        typer.echo("No users provisioned.")
        return
    for user in users:
        status_label = "active" if user.is_active else "disabled"
        typer.echo(
            f"{user.username}\trole={user.role.value}\tstatus={status_label}\tid={user.user_id}"
        )


@auth_app.command("set-role")
def set_role_cmd(
    username: Annotated[str, typer.Option("--username", help="Target username.")],
    role: Annotated[str, typer.Option("--role", help="New role: viewer, operator, engineer, or admin.")],
) -> None:
    """Assign a new role to an existing user and invalidate their old sessions."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Role changes are disabled in public demonstration mode.")
    try:
        parsed_role = parse_role(role)
    except ValueError as exc:
        _fail(str(exc))
    db, service = _open_auth_service(settings)
    try:
        user = service.get_user_by_username(username)
        if user is None:
            _fail(f"User not found: {username}")
        updated = service.change_user_role(
            user.user_id,
            new_role=parsed_role,
            actor=_cli_actor(),
        )
    except (UserNotFoundError, AuthConflictError, ValueError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Updated {updated.username!r} role to {updated.role.value}.")


@auth_app.command("disable-user")
def disable_user_cmd(
    username: Annotated[str, typer.Option("--username", help="Username to disable.")],
) -> None:
    """Disable a user account and revoke all active sessions immediately."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("User modifications are disabled in public demonstration mode.")
    db, service = _open_auth_service(settings)
    try:
        user = service.get_user_by_username(username)
        if user is None:
            _fail(f"User not found: {username}")
        updated = service.set_user_active(user.user_id, is_active=False, actor=_cli_actor())
    except (UserNotFoundError, AuthConflictError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Disabled user {updated.username!r} and revoked active sessions.")


@auth_app.command("enable-user")
def enable_user_cmd(
    username: Annotated[str, typer.Option("--username", help="Username to enable.")],
) -> None:
    """Re-enable a disabled user account."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("User modifications are disabled in public demonstration mode.")
    db, service = _open_auth_service(settings)
    try:
        user = service.get_user_by_username(username)
        if user is None:
            _fail(f"User not found: {username}")
        updated = service.set_user_active(user.user_id, is_active=True, actor=_cli_actor())
    except (UserNotFoundError, AuthConflictError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Enabled user {updated.username!r}.")


@auth_app.command("reset-password")
def reset_password_cmd(
    username: Annotated[str, typer.Option("--username", help="Target username.")],
    password_file: Annotated[
        Path | None,
        typer.Option("--password-file", help="Read new password from a file."),
    ] = None,
    password_env: Annotated[
        str | None,
        typer.Option("--password-env", help="Read new password from an environment variable."),
    ] = None,
) -> None:
    """Reset a user's password and invalidate all active sessions."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Password resets are disabled in public demonstration mode.")
    new_password = _resolve_password(
        password_file=password_file,
        password_env=password_env,
        prompt_label=f"New password for {username}",
    )
    db, service = _open_auth_service(settings)
    try:
        user = service.get_user_by_username(username)
        if user is None:
            _fail(f"User not found: {username}")
        updated = service.change_password(
            user.user_id,
            new_password=new_password,
            actor=_cli_actor(),
        )
    except (UserNotFoundError, PasswordPolicyError, ValueError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Password updated for {updated.username!r}; existing sessions invalidated.")


@auth_app.command("create-api-key")
def create_api_key_cmd(
    username: Annotated[str, typer.Option("--username", help="Owner username.")],
    name: Annotated[str, typer.Option("--name", help="Descriptive label for the API key.")],
    expires_in_days: Annotated[
        int | None,
        typer.Option("--expires-in-days", min=1, max=3650, help="Expiration in days."),
    ] = None,
) -> None:
    """Issue a user-scoped API key and print the secret once."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("API key issuance is disabled in public demonstration mode.")
    db, service = _open_auth_service(settings)
    try:
        user = service.get_user_by_username(username)
        if user is None:
            _fail(f"User not found: {username}")
        rec, raw_key = service.create_api_key(
            user_id=user.user_id,
            name=name,
            actor=_cli_actor(),
            expires_in_days=expires_in_days,
        )
    except (UserNotFoundError, AuthConflictError, ValueError) as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"API key created: id={rec.key_id} prefix={rec.key_prefix} owner={username}")
    typer.echo("Store this key securely now; it cannot be displayed again:")
    typer.echo(raw_key)


@auth_app.command("revoke-api-key")
def revoke_api_key_cmd(
    key_id: Annotated[str, typer.Option("--key-id", help="API key UUID to revoke.")],
) -> None:
    """Revoke an existing API key."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("API key revocation is disabled in public demonstration mode.")
    db, service = _open_auth_service(settings)
    try:
        rec = service.revoke_api_key(key_id, actor=_cli_actor())
    except ApiKeyNotFoundError as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Revoked API key {rec.key_id} ({rec.key_prefix}).")


@auth_app.command("list-sessions")
def list_sessions_cmd(
    username: Annotated[str | None, typer.Option("--username", help="Filter by username.")] = None,
) -> None:
    """List active authentication sessions."""
    settings = _load_settings()
    if settings.is_public_demo and (
        settings.auth_database_url is None or not settings.auth_database_url.strip()
    ):
        _fail("No authentication database configured in public demonstration mode.")
    db, service = _open_auth_service(settings, read_only=settings.is_public_demo)
    try:
        target_uid: str | None = None
        if username is not None:
            user = service.get_user_by_username(username)
            if user is None:
                _fail(f"User not found: {username}")
            target_uid = user.user_id
        sessions = service.list_sessions(user_id=target_uid)
    finally:
        db.dispose()
    if not sessions:
        typer.echo("No active sessions.")
        return
    for sess in sessions:
        typer.echo(
            f"{sess.session_id}\tuser_id={sess.user_id}\tmethod={sess.auth_method}\texpires={sess.expires_at.isoformat()}"
        )


@auth_app.command("revoke-session")
def revoke_session_cmd(
    session_id: Annotated[str, typer.Option("--session-id", help="Session ID to revoke.")],
) -> None:
    """Revoke an active authentication session."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Session revocation is disabled in public demonstration mode.")
    db, service = _open_auth_service(settings)
    try:
        revoked = service.revoke_session_by_id(session_id, actor=_cli_actor(), reason="revoked_by_cli")
    except SessionNotFoundError as exc:
        _fail(str(exc))
    finally:
        db.dispose()
    typer.echo(f"Revoked session {revoked.session_id}.")


@auth_app.command("audit-log")
def audit_log_cmd(
    limit: Annotated[int, typer.Option("--limit", min=1, max=500)] = 50,
    outcome: Annotated[str | None, typer.Option("--outcome", help="success, denied, or failure")] = None,
    action: Annotated[str | None, typer.Option("--action", help="Exact action filter")] = None,
) -> None:
    """Display recent security audit log events."""
    settings = _load_settings()
    if settings.is_public_demo and (
        settings.auth_database_url is None or not settings.auth_database_url.strip()
    ):
        _fail("No authentication database configured in public demonstration mode.")
    if outcome is not None and outcome not in {"success", "denied", "failure"}:
        _fail("outcome must be 'success', 'denied', or 'failure'")
    db, service = _open_auth_service(settings, read_only=settings.is_public_demo)
    try:
        entries = service.audit.list_events(
            limit=limit,
            action=action,
            outcome=outcome,  # type: ignore[arg-type]
        )
    finally:
        db.dispose()
    if not entries:
        typer.echo("No security audit events recorded.")
        return
    for entry in entries:
        typer.echo(
            f"{entry.created_at.isoformat()}\t{entry.outcome}\t{entry.action}\t"
            f"actor={entry.actor_label}\ttarget={entry.target_type or '-'}:{entry.target_id or '-'}"
        )


@db_app.command("migrate")
def db_migrate_cmd() -> None:
    """Apply pending non-destructive schema migrations."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Database migrations on operational storage are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal to migrate operational storage."
        )
    try:
        db = Database(settings.effective_database_url)
        try:
            applied = apply_migrations(db.engine)
        finally:
            db.dispose()
    except (SQLAlchemyError, StorageError) as exc:
        _fail(f"database migration failed ({type(exc).__name__})")
    if applied:
        typer.echo("Applied migrations: " + ", ".join(applied))
    else:
        typer.echo("Database schema is already up to date.")


@db_app.command("status")
def db_status_cmd() -> None:
    """Show applied and pending database schema migrations."""
    settings = _load_settings()
    try:
        db = Database(settings.effective_database_url, read_only=settings.is_public_demo)
        try:
            status_info = get_migration_status(db.engine)
        finally:
            db.dispose()
    except (SQLAlchemyError, StorageError) as exc:
        _fail(f"database status check failed ({type(exc).__name__})")
    typer.echo("Applied: " + (", ".join(status_info.applied) if status_info.applied else "none"))
    typer.echo("Pending: " + (", ".join(status_info.pending) if status_info.pending else "none"))
