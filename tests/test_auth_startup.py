"""Authentication-enabled startup and administrator bootstrap lifecycle (M-03).

Startup sequence under test:

1. Validate runtime configuration.
2. Initialize the identity schema.
3. Bootstrap only when explicitly configured.
4. Require a usable (active, unlocked) administrator.
5. Allow the application to start.

Public demonstration mode never bootstraps and never requires an administrator.
Existing users are never overwritten or reset across restarts.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from lumen.api import create_app
from lumen.auth import AuthService, Role
from lumen.auth.startup import AuthStartupError, ensure_auth_startup
from lumen.config import Settings, get_settings
from lumen.storage import Repository
from lumen.storage.db import Database
from lumen.storage.models import UserRow

SECRET = "startup-lifecycle-signing-secret-at-least-32-chars"


@pytest.fixture(autouse=True)
def _clear_bootstrap_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LUMEN_BOOTSTRAP_ADMIN_USERNAME",
        "LUMEN_BOOTSTRAP_ADMIN_PASSWORD",
        "LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE",
        "LUMEN_BOOTSTRAP_ADMIN_EMAIL",
        "LUMEN_BOOTSTRAP_ADMIN_DISPLAY_NAME",
    ):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _settings(tmp_path: Path, repository: Repository, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "demo_mode": "normal",
        "database_url": repository.database_url,
        "output_dir": tmp_path / "outputs",
        "auth_enabled": True,
        "auth_secret": SECRET,
    }
    data.update(overrides)
    return Settings(**data)  # type: ignore[arg-type]


def _service(settings: Settings) -> tuple[Database, AuthService]:
    db = Database(settings.effective_auth_database_url)
    db.create_all()
    return db, AuthService(db, settings)


def test_auth_enabled_without_bootstrap_or_admin_fails_startup(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(tmp_path, repository)
    with pytest.raises(AuthStartupError, match="no active administrator"):
        create_app(settings=settings, repository=repository)


def test_valid_bootstrap_provisions_admin_and_is_idempotent(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "AdminPassword!123")
    settings = _settings(tmp_path, repository)

    first = create_app(settings=settings, repository=repository)
    first_admin = first.state.auth_service.get_user_by_username("admin")
    assert first_admin is not None
    assert first_admin.role is Role.ADMIN
    assert first_admin.is_active is True
    assert first.state.auth_service.has_active_admin() is True

    second = create_app(settings=settings, repository=repository)
    second_admin = second.state.auth_service.get_user_by_username("admin")
    assert second_admin is not None
    assert second_admin.user_id == first_admin.user_id
    assert second.state.auth_service.list_users() == [second_admin]
    assert second.state.auth_service.has_active_admin() is True


def test_bootstrap_from_secure_password_file(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pw_file = tmp_path / "admin.pw"
    pw_file.write_text("AdminPassword!123\n", encoding="utf-8")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE", str(pw_file))
    settings = _settings(tmp_path, repository)

    app = create_app(settings=settings, repository=repository)
    admin = app.state.auth_service.get_user_by_username("admin")
    assert admin is not None
    assert app.state.auth_service.has_active_admin() is True


def test_existing_active_admin_allows_startup(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(tmp_path, repository)
    service = AuthService(repository.database, settings)
    service.bootstrap_admin(username="admin", password="AdminPassword!123")

    app = create_app(settings=settings, repository=repository, auth_service=service)
    assert app.state.auth_service.has_active_admin() is True


def test_disabled_admin_only_fails_startup(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(tmp_path, repository)
    service = AuthService(repository.database, settings)
    service.create_user(
        username="admin",
        password="AdminPassword!123",
        role=Role.ADMIN,
        is_active=False,
    )
    assert service.has_users() is True
    assert service.has_active_admin() is False

    with pytest.raises(AuthStartupError, match="no active administrator"):
        create_app(settings=settings, repository=repository, auth_service=service)


def test_locked_admin_only_fails_startup(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(tmp_path, repository)
    service = AuthService(repository.database, settings)
    admin = service.bootstrap_admin(username="admin", password="AdminPassword!123")
    assert admin is not None
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    with repository.database.session() as session:
        row = session.get(UserRow, admin.user_id)
        assert row is not None
        row.locked_until = future

    assert service.has_active_admin() is False
    with pytest.raises(AuthStartupError, match="no active administrator"):
        ensure_auth_startup(settings, service)


def test_invalid_bootstrap_password_fails_closed(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "short")
    settings = _settings(tmp_path, repository)

    with pytest.raises(AuthStartupError, match="Invalid administrator bootstrap"):
        create_app(settings=settings, repository=repository)

    assert AuthService(repository.database, settings).has_users() is False


@pytest.mark.parametrize(
    ("username", "password", "password_file"),
    [
        ("admin", None, None),
        (None, "AdminPassword!123", None),
        (None, None, "/tmp/nonexistent-password-file"),
        ("admin", "AdminPassword!123", "/tmp/nonexistent-password-file"),
    ],
)
def test_partial_bootstrap_configuration_fails_with_actionable_error(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    username: str | None,
    password: str | None,
    password_file: str | None,
) -> None:
    if username is not None:
        monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", username)
    if password is not None:
        monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", password)
    if password_file is not None:
        monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE", password_file)
    settings = _settings(tmp_path, repository)

    with pytest.raises(AuthStartupError):
        create_app(settings=settings, repository=repository)
    assert AuthService(repository.database, settings).has_users() is False


def test_bootstrap_never_overwrites_existing_users(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path, repository)
    service = AuthService(repository.database, settings)
    original = service.bootstrap_admin(username="admin", password="AdminPassword!123")
    assert original is not None

    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "other-admin")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "OtherAdminPassword!123")
    created = ensure_auth_startup(settings, service)

    assert created is None
    current = service.get_user_by_username("admin")
    assert current is not None
    assert current.user_id == original.user_id
    assert service.get_user_by_username("other-admin") is None
    assert len(service.list_users()) == 1


def test_public_demo_mode_never_bootstraps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "AdminPassword!123")
    settings = Settings(
        demo_mode="public",
        demo_output_dir=tmp_path / "demo_public",
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "outputs",
        auth_database_url=f"sqlite:///{(tmp_path / 'auth.db').as_posix()}",
    )
    db, service = _service(settings)

    try:
        assert ensure_auth_startup(settings, service) is None
        assert service.has_users() is False
    finally:
        db.dispose()


def test_legacy_local_mode_without_auth_does_not_require_admin(
    repository: Repository, tmp_path: Path
) -> None:
    settings = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
    )
    assert settings.auth_startup_required is False
    service = AuthService(repository.database, settings)
    assert ensure_auth_startup(settings, service) is None


def test_public_demo_auth_database_path_cannot_reuse_operational_storage(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
            output_dir=tmp_path / "outputs",
            auth_database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        )
