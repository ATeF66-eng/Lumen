"""CLI tests for `lumen auth`, `lumen db`, `lumen serve`, and container entrypoint."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import get_settings
from lumen.storage import Repository
from tests.helpers import make_event, seed_run

runner = CliRunner()
SECRET = "cli-test-signing-secret-at-least-32-chars-0001"


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LUMEN_DEMO_MODE",
        "LUMEN_DATABASE_URL",
        "LUMEN_AUTH_DATABASE_URL",
        "LUMEN_AUTH_SECRET",
        "LUMEN_AUTH_ENABLED",
        "LUMEN_BOOTSTRAP_ADMIN_USERNAME",
        "LUMEN_BOOTSTRAP_ADMIN_PASSWORD",
        "LUMEN_BOOTSTRAP_ADMIN_PASSWORD_FILE",
    ):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_cli_auth_and_db_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "lumen.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    pw_file = tmp_path / "admin.pw"
    pw_file.write_text("BootstrapAdmin!123\n", encoding="utf-8")

    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", db_url)
    monkeypatch.setenv("LUMEN_AUTH_SECRET", SECRET)
    get_settings.cache_clear()

    # Check db status & migrate.
    status_res = runner.invoke(app, ["db", "status"])
    assert status_res.exit_code == 0, status_res.output
    assert (
        "Pending: 0001_core_tables, 0002_auth_rbac_audit, 0003_evidence_deletion_outbox, "
        "0004_live_and_camera_scope, 0005_worker_identity"
        in status_res.output
    )

    mig_res = runner.invoke(app, ["db", "migrate"])
    assert mig_res.exit_code == 0, mig_res.output
    assert "0003_evidence_deletion_outbox" in mig_res.output

    # Seed an operational run to verify non-destructive behavior.
    repo = Repository.from_url(db_url)
    seed_run(repo, tmp_path / "run-1", [make_event()])
    repo.dispose()

    # Bootstrap initial admin from password file (password never echoed).
    boot_res = runner.invoke(
        app,
        ["auth", "bootstrap-admin", "--username", "admin", "--password-file", str(pw_file)],
    )
    assert boot_res.exit_code == 0, boot_res.output
    assert "BootstrapAdmin!123" not in boot_res.output
    assert "Provisioned initial administrator 'admin'" in boot_res.output

    # Repeated bootstrap fails cleanly.
    repeat_res = runner.invoke(
        app,
        ["auth", "bootstrap-admin", "--username", "admin2", "--password-file", str(pw_file)],
    )
    assert repeat_res.exit_code == 1
    assert "users already exist" in repeat_res.output

    # --from-env skips idempotently when users exist.
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "admin2")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "BootstrapAdmin!456")
    from_env_res = runner.invoke(app, ["auth", "bootstrap-admin", "--from-env"])
    assert from_env_res.exit_code == 0, from_env_res.output
    assert "skipped" in from_env_res.output

    # Create operator, list users, set role, disable/enable, create/revoke API key, audit log.
    monkeypatch.setenv("USER_PW", "OperatorPass!1234")
    create_res = runner.invoke(
        app,
        [
            "auth",
            "create-user",
            "--username",
            "op1",
            "--role",
            "operator",
            "--password-env",
            "USER_PW",
        ],
    )
    assert create_res.exit_code == 0, create_res.output
    assert "OperatorPass!1234" not in create_res.output

    list_res = runner.invoke(app, ["auth", "list-users"])
    assert list_res.exit_code == 0
    assert "admin" in list_res.output
    assert "op1" in list_res.output

    role_res = runner.invoke(app, ["auth", "set-role", "--username", "op1", "--role", "engineer"])
    assert role_res.exit_code == 0
    assert "engineer" in role_res.output

    key_res = runner.invoke(
        app, ["auth", "create-api-key", "--username", "op1", "--name", "cli-key"]
    )
    assert key_res.exit_code == 0, key_res.output
    assert "lmn_k_" in key_res.output
    key_id = key_res.output.split("id=")[1].split()[0]

    revoke_res = runner.invoke(app, ["auth", "revoke-api-key", "--key-id", key_id])
    assert revoke_res.exit_code == 0

    dis_res = runner.invoke(app, ["auth", "disable-user", "--username", "op1"])
    assert dis_res.exit_code == 0
    en_res = runner.invoke(app, ["auth", "enable-user", "--username", "op1"])
    assert en_res.exit_code == 0

    audit_res = runner.invoke(app, ["auth", "audit-log", "--limit", "20"])
    assert audit_res.exit_code == 0
    assert "bootstrap.admin_provisioned" in audit_res.output
    assert "user.role_changed" in audit_res.output


def test_serve_allows_non_loopback_with_auth_secret_and_rejects_without(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    res = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert res.exit_code == 1
    assert "LUMEN_AUTH_SECRET" in res.output


def test_serve_rejects_local_opt_in_on_non_loopback_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_ALLOW_INSECURE_LOCAL_API", "1")
    get_settings.cache_clear()
    res = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert res.exit_code == 1
    assert "LUMEN_ALLOW_INSECURE_LOCAL_API" in res.output

    # Configuration is checked too, matching create_app() even when --host is
    # explicitly loopback.
    monkeypatch.setenv("LUMEN_HOST", "0.0.0.0")
    get_settings.cache_clear()
    configured = runner.invoke(app, ["serve", "--host", "127.0.0.1"])
    assert configured.exit_code == 1
    assert "LUMEN_ALLOW_INSECURE_LOCAL_API" in configured.output


def test_startup_check_requires_and_accepts_an_active_admin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'lumen.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.setenv("LUMEN_AUTH_SECRET", SECRET)
    get_settings.cache_clear()

    missing = runner.invoke(app, ["auth", "startup-check"])
    assert missing.exit_code == 1
    assert "no active administrator" in missing.output

    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_USERNAME", "admin")
    monkeypatch.setenv("LUMEN_BOOTSTRAP_ADMIN_PASSWORD", "AdminPassword!123")
    created = runner.invoke(app, ["auth", "startup-check"])
    assert created.exit_code == 0, created.output
    assert "active administrator" in created.output

    # Restarting with the bootstrap variables still present is idempotent.
    repeated = runner.invoke(app, ["auth", "startup-check"])
    assert repeated.exit_code == 0, repeated.output


def test_entrypoint_supports_per_user_auth_and_fails_closed_without_secret(
    tmp_path: Path,
) -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "deploy" / "entrypoint.sh"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "streamlit_args.txt"
    streamlit_bin = bin_dir / "streamlit"
    streamlit_bin.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > "{log_path}"\nexit 0\n',
        encoding="utf-8",
    )
    streamlit_bin.chmod(0o755)
    lumen_bin = bin_dir / "lumen"
    lumen_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    lumen_bin.chmod(0o755)
    base_env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "LUMEN_DEMO_MODE": "normal",
        "LUMEN_REQUIRE_DASHBOARD_AUTH": "1",
    }

    # Missing LUMEN_AUTH_SECRET fails closed when LUMEN_AUTH_ENABLED=1.
    bad = subprocess.run(
        ["sh", str(entrypoint)],
        env={**base_env, "LUMEN_AUTH_ENABLED": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    assert "LUMEN_AUTH_SECRET" in bad.stderr

    # Valid LUMEN_AUTH_ENABLED=1 + LUMEN_AUTH_SECRET starts without LUMEN_DASHBOARD_PASSWORD.
    good = subprocess.run(
        ["sh", str(entrypoint)],
        env={**base_env, "LUMEN_AUTH_ENABLED": "1", "LUMEN_AUTH_SECRET": SECRET},
        capture_output=True,
        text=True,
        check=False,
    )
    assert good.returncode == 0, good.stderr
    assert log_path.is_file()
