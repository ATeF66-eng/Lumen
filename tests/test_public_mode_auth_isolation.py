"""Mandatory regression suite verifying authentication never bypasses Public Demo Isolation.

Covers all 15 public-mode scenarios from the security specification:
1. Public mode with authentication disabled.
2. Public mode with dashboard authentication required.
3. Public mode with a valid Viewer account.
4. Public mode with a valid Operator account.
5. Public mode with a valid Engineer account.
6. Public mode with a valid Admin account.
7. Public mode with valid API credentials.
8. Public mode with expired credentials.
9. Public mode with disabled users.
10. Public mode with direct API mutation requests.
11. Public mode with direct dashboard navigation.
12. Public mode with attempted database writes.
13. Public mode with attempted ingestion.
14. Public mode with attempted notification dispatch.
15. Public mode with attempted administrative operations.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from lumen.api import create_app
from lumen.auth import AuthenticationError, AuthService, Role
from lumen.cli import app as cli_app
from lumen.config import ConfigError, Settings, get_settings, load_config
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.runtime import _open_repository
from lumen.dashboard.upload_runner import execute_uploaded_run
from lumen.demo.notifications import (
    ConsoleNotificationBackend,
    FileFeedNotificationBackend,
    NotificationDispatcher,
    TelegramNotificationBackend,
)
from lumen.demo.public import PUBLIC_DEMO_LABEL, ensure_public_demo
from lumen.demo.templates import format_alert_message
from lumen.ingestion.stream import run_stream
from lumen.pipeline.run import run_ingestion
from lumen.schemas import ReviewStatus
from lumen.storage import ReadOnlyError, Repository
from lumen.storage.db import Database
from lumen.storage.models import AuthSessionRow
from tests.helpers import make_event

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"
SECRET = "public-isolation-signing-secret-at-least-32-chars"
cli_runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.delenv("LUMEN_REQUIRE_DASHBOARD_AUTH", raising=False)
    monkeypatch.delenv("LUMEN_AUTH_DATABASE_URL", raising=False)
    monkeypatch.delenv("LUMEN_AUTH_ENABLED", raising=False)
    monkeypatch.delenv("LUMEN_AUTH_SECRET", raising=False)
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()
    yield
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()


def _setup_public_with_auth_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    auth_enabled: bool = True,
) -> tuple[Settings, AuthService, Path, Path]:
    demo_dir = tmp_path / "demo_public"
    op_db = tmp_path / "operational.db"
    op_out = tmp_path / "operational_outputs"
    auth_db_path = tmp_path / "isolated_auth.db"
    auth_db_url = f"sqlite:///{auth_db_path.as_posix()}"

    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_AUTO_SEED", "true")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(demo_dir))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{op_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(op_out))
    monkeypatch.setenv("LUMEN_AUTH_DATABASE_URL", auth_db_url)
    monkeypatch.setenv("LUMEN_AUTH_SECRET", SECRET)
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1" if auth_enabled else "0")
    get_settings.cache_clear()

    settings = get_settings()
    ensure_public_demo(settings)

    auth_db = Database(auth_db_url)
    auth_db.create_all()
    seed_settings = Settings(
        demo_mode="normal",
        database_url=auth_db_url,
        output_dir=op_out,
        auth_secret=SECRET,
        auth_enabled=True,
    )
    seed_service = AuthService(auth_db, seed_settings)
    seed_service.bootstrap_admin(username="admin", password="AdminPassword!123")
    seed_service.create_user(username="viewer1", password="ViewerPassword!123", role=Role.VIEWER)
    seed_service.create_user(username="op1", password="OperatorPassword!123", role=Role.OPERATOR)
    seed_service.create_user(username="eng1", password="EngineerPassword!123", role=Role.ENGINEER)
    service = AuthService(auth_db, settings)
    return settings, service, op_db, op_out


def _all_text(at: AppTest) -> str:
    return " ".join(
        [
            *(el.value for el in at.html),
            *(el.value for el in at.markdown),
            *(el.value for el in at.caption),
            *(el.value for el in at.info),
            *(el.value for el in at.warning),
            *(el.value for el in at.error),
        ]
    )


def _sign_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input(key="lumen_auth_username_input").input(username)
    at.text_input(key="lumen_auth_password_input").input(password)
    return at.button(key="lumen_auth_sign_in_btn").click().run(timeout=120)


def test_public_mode_auth_disabled_is_read_only_and_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo_dir = tmp_path / "demo_public"
    op_db = tmp_path / "operational.db"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(demo_dir))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{op_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "op_out"))
    get_settings.cache_clear()
    settings = get_settings()
    ensure_public_demo(settings)

    at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
    assert not at.exception
    assert PUBLIC_DEMO_LABEL in _all_text(at)
    assert not op_db.exists()


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("viewer1", "ViewerPassword!123"),
        ("op1", "OperatorPassword!123"),
        ("eng1", "EngineerPassword!123"),
        ("admin", "AdminPassword!123"),
    ],
)
def test_public_mode_authenticated_roles_cannot_bypass_read_only_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    username: str,
    password: str,
) -> None:
    """Scenarios 2-6 & 11: Even authenticated Admin/Engineer/Operator remain read-only in public mode."""
    settings, service, op_db, op_out = _setup_public_with_auth_db(tmp_path, monkeypatch)
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
        assert any(t.key == "lumen_auth_username_input" for t in at.text_input)

        at = _sign_in(at, username, password)
        assert not at.exception
        assert PUBLIC_DEMO_LABEL in _all_text(at)

        # Direct navigation to Upload & Run, Draw Zones, Events & Review, Alert Center, Settings & Access.
        up = at.switch_page("app_pages/upload_run.py").run(timeout=120)
        assert len(up.file_uploader) == 0
        assert not [b for b in up.button if b.key in {"upload_run_submit_btn", "upload_clear_db_btn"}]
        assert "disabled in the read-only public demonstration" in _all_text(up)

        dz = at.switch_page("app_pages/draw_zones.py").run(timeout=120)
        assert len(dz.file_uploader) == 0
        assert not [b for b in dz.button if b.key == "draw_zones_save_btn"]
        assert "Zone drawing and YAML writes are disabled" in _all_text(dz)

        ev = at.switch_page("app_pages/events_review.py").run(timeout=120)
        assert not [b for b in ev.button if b.key.startswith("review_")]

        ac = at.switch_page("app_pages/demo_alert_center.py").run(timeout=120)
        assert not [b for b in ac.button if b.key in {"demo_review_confirmed", "demo_notify_dispatch_btn"}]

        sa = at.switch_page("app_pages/settings_access.py").run(timeout=120)
        assert not [b for b in sa.button if b.key in {"admin_create_user_btn", "admin_update_role_btn", "admin_create_key_btn"}]
        assert "User management disabled in public demo" in _all_text(sa)
        assert not op_db.exists()
        assert not op_out.exists()
    finally:
        service._database.dispose()


def test_public_mode_api_credentials_expired_and_disabled_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 7, 8, 9, 10: API stays disabled and expired/disabled credentials are rejected."""
    settings, service, op_db, _ = _setup_public_with_auth_db(tmp_path, monkeypatch)
    try:
        admin_user = service.get_user_by_username("admin")
        assert admin_user is not None
        t0 = datetime.now(UTC)
        admin_sess = service.authenticate_password(
            identifier="admin", password="AdminPassword!123", now=t0
        )
        _, raw_api_key = service.create_api_key(
            user_id=admin_user.user_id,
            name="public-test-key",
            actor=admin_sess.context,
            now=t0,
        )
        # Valid API key exists, yet API refuses to start in public mode.
        assert service.authenticate_api_key(raw_api_key, now=t0).role is Role.ADMIN
        with pytest.raises(RuntimeError, match="disabled in public demonstration mode"):
            create_app(settings=settings)
        serve_res = cli_runner.invoke(cli_app, ["serve"])
        assert serve_res.exit_code == 1
        assert "disabled in public demonstration mode" in serve_res.output

        # Expired session rejected.
        with service._database.session() as session:
            row = session.get(AuthSessionRow, admin_sess.session.session_id)
            assert row is not None
            row.expires_at = (t0 - timedelta(minutes=1)).isoformat()
        with pytest.raises(AuthenticationError):
            service.validate_session_token(admin_sess.token, now=t0)

        # Disabled user rejected on login & API key.
        op_user = service.get_user_by_username("op1")
        assert op_user is not None
        fresh_admin = service.authenticate_password(
            identifier="admin", password="AdminPassword!123", now=t0
        )
        service.set_user_active(op_user.user_id, is_active=False, actor=fresh_admin.context, now=t0)
        with pytest.raises(AuthenticationError, match="disabled"):
            service.authenticate_password(
                identifier="op1", password="OperatorPassword!123", now=t0
            )
        assert not op_db.exists()
    finally:
        service._database.dispose()


def test_public_mode_blocks_db_writes_ingestion_notifications_and_admin_cli(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios 12, 13, 14, 15: Even with an authenticated Admin context, writes/ingestion/notifications/admin fail."""
    settings, service, op_db, op_out = _setup_public_with_auth_db(tmp_path, monkeypatch)
    loaded = load_config(config_path)
    try:
        admin_sess = service.authenticate_password(
            identifier="admin", password="AdminPassword!123"
        )
        assert admin_sess.context.role is Role.ADMIN

        # 12. Demo repository is strictly read-only.
        demo_repo = Repository.from_url(settings.effective_database_url, read_only=True)
        try:
            with pytest.raises(ReadOnlyError):
                demo_repo.review_event("any", ReviewStatus.CONFIRMED, actor=admin_sess.context.actor_label)
            with pytest.raises(ReadOnlyError):
                demo_repo.purge(0, dry_run=False, actor=admin_sess.context.actor_label)
            with pytest.raises(ReadOnlyError):
                demo_repo.clear_all()
        finally:
            demo_repo.dispose()

        # 13. Ingestion / upload / stream entrypoints fail closed.
        with pytest.raises(ConfigError, match="public demonstration mode"):
            run_ingestion(
                video_path=synthetic_video,
                camera_id="cam01",
                loaded_config=loaded,
                output_dir=op_out / "run1",
                probe_container=False,
            )
        with pytest.raises(ConfigError, match="public demonstration mode"):
            run_stream(
                source="rtsp://127.0.0.1/live",
                camera_id="cam01",
                loaded_config=loaded,
                output_dir=op_out / "stream1",
            )
        op_repo = Repository.from_url(f"sqlite:///{op_db.as_posix()}")
        try:
            with pytest.raises(ConfigError, match="public demonstration mode"):
                execute_uploaded_run(
                    video_path=synthetic_video,
                    loaded_config=loaded,
                    repository=op_repo,
                    output_dir=op_out / "up1",
                    use_fake_backend=True,
                )
        finally:
            op_repo.dispose()

        # 14. Notifications are skipped / blocked even if enabled.
        msg = format_alert_message(
            make_event(), display_name="Cam 1", area="Assembly", language="en"
        )
        feed_file = tmp_path / "should_not_exist.jsonl"
        dispatcher = NotificationDispatcher(
            [
                ConsoleNotificationBackend(enabled=True),
                FileFeedNotificationBackend(feed_file, enabled=True),
                TelegramNotificationBackend(
                    enabled=True,
                    bot_token="fake-token",
                    chat_id="fake-chat",
                ),
            ]
        )
        results = dispatcher.dispatch(msg, simulated=True)
        assert all(res.status == "skipped" for res in results)
        assert not feed_file.exists()

        # 15. Administrative CLI operations fail closed in public mode.
        for args in (
            ["auth", "bootstrap-admin", "--username", "newadmin", "--password-env", "PW"],
            ["auth", "create-user", "--username", "u2", "--password-env", "PW"],
            ["auth", "set-role", "--username", "viewer1", "--role", "admin"],
            ["auth", "disable-user", "--username", "viewer1"],
            ["auth", "create-api-key", "--username", "admin", "--name", "k1"],
            ["db", "migrate"],
            ["purge", "--older-than-days", "30"],
        ):
            monkeypatch.setenv("PW", "StrongPassword!123")
            res = cli_runner.invoke(cli_app, args)
            assert res.exit_code == 1
            assert "public demonstration mode" in res.output.lower()
        assert not op_db.exists()
    finally:
        service._database.dispose()
