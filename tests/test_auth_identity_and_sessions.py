"""Tests for user identity, scrypt passwords, sessions, API keys, migrations, and audit."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from lumen.auth import (
    AuthConfigError,
    AuthConflictError,
    AuthenticationError,
    AuthorizationError,
    AuthService,
    DuplicateUserError,
    PasswordPolicyError,
    Permission,
    Role,
    SecurityAuditError,
    hash_password,
    sanitize_audit_text,
    sanitize_metadata,
    sign_session_token,
    verify_password,
    verify_session_token,
)
from lumen.config import Settings
from lumen.storage import Repository, apply_migrations, get_migration_status
from lumen.storage.db import Database
from tests.helpers import make_event, seed_run

TEST_SECRET = "test-signing-secret-at-least-32-chars-long-0001"


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "demo_mode": "normal",
        "database_url": f"sqlite:///{(tmp_path / 'auth.db').as_posix()}",
        "output_dir": tmp_path / "outputs",
        "auth_secret": TEST_SECRET,
        "auth_enabled": True,
    }
    data.update(overrides)
    return Settings(**data)  # type: ignore[arg-type]


def test_password_hashing_and_policy() -> None:
    hashed_a = hash_password("StrongPassw0rd!")
    hashed_b = hash_password("StrongPassw0rd!")
    assert hashed_a.startswith("$scrypt$n=16384,r=8,p=1$")
    assert hashed_a != hashed_b  # unique random salt
    assert verify_password("StrongPassw0rd!", hashed_a) is True
    assert verify_password("WrongPassw0rd!", hashed_a) is False
    assert verify_password("", hashed_a) is False
    assert verify_password("StrongPassw0rd!", "not-a-valid-hash") is False
    assert verify_password("StrongPassw0rd!", "$scrypt$n=8,r=1,p=1$abc$def") is False

    from lumen.auth.passwords import validate_password_policy

    with pytest.raises(PasswordPolicyError):
        validate_password_policy("short", username="alice")
    with pytest.raises(PasswordPolicyError):
        validate_password_policy("   " * 5)
    with pytest.raises(PasswordPolicyError):
        validate_password_policy("Strong\x00Password!")
    with pytest.raises(PasswordPolicyError):
        validate_password_policy("alice_operator", username="alice_operator")


def test_user_creation_bootstrap_and_uniqueness(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(settings.effective_database_url)
    db.create_all()
    try:
        service = AuthService(db, settings)
        assert service.has_users() is False
        assert service.has_active_admin() is False

        admin = service.bootstrap_admin(
            username="RootAdmin",
            password="AdminPassword!123",
            email="ADMIN@Example.COM",
        )
        assert admin is not None
        assert admin.username == "rootadmin"
        assert admin.email == "admin@example.com"
        assert admin.role is Role.ADMIN
        assert service.has_users() is True
        assert service.has_active_admin() is True

        # Repeated bootstrap fails unless skip_if_users_exist=True.
        with pytest.raises(AuthConflictError):
            service.bootstrap_admin(username="second", password="AdminPassword!456")
        assert (
            service.bootstrap_admin(
                username="second",
                password="AdminPassword!456",
                skip_if_users_exist=True,
            )
            is None
        )

        # Duplicate username or email rejected.
        with pytest.raises(DuplicateUserError):
            service.create_user(
                username="rootadmin",
                password="OperatorPassword!123",
                role=Role.OPERATOR,
            )
        with pytest.raises(DuplicateUserError):
            service.create_user(
                username="other",
                email="admin@example.com",
                password="OperatorPassword!123",
                role=Role.OPERATOR,
            )
    finally:
        db.dispose()


def test_authentication_lockout_session_lifecycle_and_revocation(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        session_ttl_seconds=600,
        session_idle_timeout_seconds=120,
        max_concurrent_sessions=2,
        max_failed_login_attempts=3,
        login_lockout_seconds=300,
    )
    db = Database(settings.effective_database_url)
    db.create_all()
    try:
        service = AuthService(db, settings)
        user = service.create_user(
            username="op1",
            email="op1@factory.local",
            password="OperatorPass!1234",
            role=Role.OPERATOR,
        )
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)

        # Wrong password triggers failure audit & lockout after 3 attempts.
        for _ in range(3):
            with pytest.raises(AuthenticationError, match="invalid username or password"):
                service.authenticate_password(
                    identifier="op1",
                    password="WrongPassword!123",
                    now=t0,
                )
        with pytest.raises(AuthenticationError, match="temporarily locked"):
            service.authenticate_password(
                identifier="op1",
                password="OperatorPass!1234",
                now=t0 + timedelta(seconds=60),
            )

        # After lockout expires, login succeeds via email or username.
        t1 = t0 + timedelta(seconds=301)
        s1 = service.authenticate_password(
            identifier="op1@factory.local",
            password="OperatorPass!1234",
            source_ip="10.0.0.5",
            now=t1,
        )
        assert s1.context.role is Role.OPERATOR
        assert s1.context.actor_label == "user:op1"

        # Validating s1 succeeds before idle timeout.
        validated = service.validate_session_token(
            s1.token,
            now=t1 + timedelta(seconds=60),
        )
        assert validated.session_id == s1.session.session_id

        # Idle timeout expires s1 after >120s of inactivity and persists revocation in DB.
        with pytest.raises(AuthenticationError, match="inactivity"):
            service.validate_session_token(
                s1.token,
                now=t1 + timedelta(seconds=185),
            )
        revoked_rows = service.list_sessions(user_id=user.user_id, include_revoked=True)
        s1_row = next(r for r in revoked_rows if r.session_id == s1.session.session_id)
        assert s1_row.revoked_at is not None
        assert s1_row.revoked_reason == "idle_timeout"

        # Session fixation & max_concurrent_sessions=2: issuing 3 sessions revokes oldest.
        t2 = t1 + timedelta(seconds=200)
        a = service.authenticate_password(identifier="op1", password="OperatorPass!1234", now=t2)
        b = service.authenticate_password(
            identifier="op1", password="OperatorPass!1234", now=t2 + timedelta(seconds=1)
        )
        c = service.authenticate_password(
            identifier="op1", password="OperatorPass!1234", now=t2 + timedelta(seconds=2)
        )
        assert len({a.session.session_id, b.session.session_id, c.session.session_id}) == 3
        with pytest.raises(AuthenticationError, match="revoked"):
            service.validate_session_token(a.token, now=t2 + timedelta(seconds=3))
        assert service.validate_session_token(b.token, now=t2 + timedelta(seconds=3))

        # Absolute TTL expires b even if active.
        with pytest.raises(AuthenticationError):
            service.validate_session_token(b.token, now=t2 + timedelta(seconds=605))

        # Logout revokes c immediately.
        assert service.logout_session(c.token, now=t2 + timedelta(seconds=10)) is True
        with pytest.raises(AuthenticationError):
            service.validate_session_token(c.token, now=t2 + timedelta(seconds=11))

        # Disabled user invalidates new logins and active sessions.
        service.create_user(
            username="admin",
            password="AdminPassword!123",
            role=Role.ADMIN,
        )
        admin_sess = service.authenticate_password(
            identifier="admin", password="AdminPassword!123", now=t2
        )
        d = service.authenticate_password(identifier="op1", password="OperatorPass!1234", now=t2)
        service.set_user_active(user.user_id, is_active=False, actor=admin_sess.context, now=t2)
        with pytest.raises(AuthenticationError):
            service.validate_session_token(d.token, now=t2 + timedelta(seconds=1))
        with pytest.raises(AuthenticationError, match="disabled"):
            service.authenticate_password(
                identifier="op1", password="OperatorPass!1234", now=t2 + timedelta(seconds=1)
            )
        # Failed self-service password change still persists security audit entry.
        e1 = service.authenticate_password(
            identifier="admin", password="AdminPassword!123", now=t2
        )
        with pytest.raises(AuthenticationError, match="current password is incorrect"):
            service.change_password(
                e1.user.user_id,
                new_password="NewAdminPass!1234",
                current_password="WrongCurrentPassword",
                actor=e1.context,
                now=t2,
            )
        failed_pw_events = service.audit.list_events(action="user.password_change_failed")
        assert len(failed_pw_events) == 1
        assert failed_pw_events[0].outcome == "denied"
    finally:
        db.dispose()


def test_token_signature_and_tampering_rejected() -> None:
    now = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    token = sign_session_token(
        session_id="sess1",
        user_id="user1",
        token_version=1,
        issued_at=now,
        expires_at=now + timedelta(minutes=10),
        secret=TEST_SECRET,
    )
    assert verify_session_token(token, secret=TEST_SECRET, now=now) is not None
    assert verify_session_token(token, secret="wrong-secret-00000000000000000000000", now=now) is None
    assert verify_session_token(token, secret=TEST_SECRET, now=now + timedelta(minutes=11)) is None

    # Tampered payload or unsigned token is rejected.
    _, payload_b64, sig_b64 = token.split(".")
    forged_payload = base64.urlsafe_b64encode(
        json.dumps({"sid": "sess1", "uid": "admin", "ver": 1, "iat": 1, "exp": 9999999999, "typ": "session"}).encode()
    ).decode().rstrip("=")
    assert verify_session_token(f"lmn1.{forged_payload}.{sig_b64}", secret=TEST_SECRET, now=now) is None
    assert verify_session_token(f"lmn1.{payload_b64}.", secret=TEST_SECRET, now=now) is None
    assert verify_session_token("none." + payload_b64, secret=TEST_SECRET, now=now) is None


def test_api_keys_hashing_scoping_expiration_and_revocation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db = Database(settings.effective_database_url)
    db.create_all()
    try:
        service = AuthService(db, settings)
        admin = service.bootstrap_admin(username="admin", password="AdminPassword!123")
        assert admin is not None
        op = service.create_user(
            username="op", password="OperatorPass!1234", role=Role.OPERATOR
        )
        t0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
        admin_ctx = service.authenticate_password(
            identifier="admin", password="AdminPassword!123", now=t0
        ).context

        # Cannot issue API key with permissions beyond owner's role.
        with pytest.raises(AuthConflictError, match="exceed user role"):
            service.create_api_key(
                user_id=op.user_id,
                name="escalated",
                actor=admin_ctx,
                scopes=[Permission.USERS_WRITE],
                now=t0,
            )

        rec, raw_key = service.create_api_key(
            user_id=op.user_id,
            name="review-bot",
            actor=admin_ctx,
            expires_in_days=10,
            scopes=[Permission.EVENTS_READ],
            now=t0,
        )
        assert raw_key.startswith("lmn_k_")
        assert rec.key_prefix == raw_key[:14]

        # DB row does not store raw key.
        with db.session() as session:
            stored_hash = session.execute(
                text("SELECT key_hash FROM api_keys WHERE key_id = :kid"),
                {"kid": rec.key_id},
            ).scalar_one()
        assert stored_hash != raw_key

        ctx = service.authenticate_api_key(raw_key, now=t0 + timedelta(days=1))
        assert ctx.user_id == op.user_id
        assert ctx.can(Permission.EVENTS_READ) is True
        assert ctx.can(Permission.EVENTS_REVIEW) is False  # narrowed by scopes

        # Expired key rejected.
        with pytest.raises(AuthenticationError, match="expired"):
            service.authenticate_api_key(raw_key, now=t0 + timedelta(days=11))

        # Revoked key rejected.
        service.revoke_api_key(rec.key_id, actor=admin_ctx, now=t0 + timedelta(days=2))
        with pytest.raises(AuthenticationError, match="revoked"):
            service.authenticate_api_key(raw_key, now=t0 + timedelta(days=3))
    finally:
        db.dispose()


def test_audit_secret_redaction_sanitization_and_fail_closed(tmp_path: Path) -> None:
    assert sanitize_audit_text("hello\n\rworld lmn1.abc.def lmn_k_12345678_xyz") == (
        "hello world [REDACTED] [REDACTED]"
    )
    meta = sanitize_metadata(
        {
            "password": "my-plaintext-password",
            "api_key": "lmn_k_secret",
            "nested": {"access_token": "lmn1.a.b", "safe": "ok\nline2"},
            "note": "Bearer supersecretjwt",
        }
    )
    assert meta == {
        "password": "[REDACTED]",
        "api_key": "[REDACTED]",
        "nested": {"access_token": "[REDACTED]", "safe": "ok line2"},
        "note": "[REDACTED]",
    }

    settings = _settings(tmp_path)
    ro_db_url = f"sqlite:///{(tmp_path / 'ro.db').as_posix()}"
    init_db = Database(ro_db_url)
    init_db.create_all()
    init_db.dispose()
    ro_db = Database(ro_db_url, read_only=True)
    try:
        ro_service = AuthService(ro_db, settings)
        with pytest.raises(SecurityAuditError):
            ro_service.record_audit_event(
                actor=None,
                action="admin.retention_purge",
                outcome="success",
                fail_closed=True,
            )
    finally:
        ro_db.dispose()


def test_non_destructive_migration_upgrades_legacy_phase1_database(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_phase1.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    # Create legacy Phase 1 schema ONLY (no auth tables, no schema_migrations).
    engine = create_engine(db_url)
    from lumen.storage.models import AuditRow, ClipRow, EventRow, MachineStateRow, RunRow

    for table in (
        RunRow.__table__,
        EventRow.__table__,
        ClipRow.__table__,
        AuditRow.__table__,
        MachineStateRow.__table__,
    ):
        table.create(bind=engine)
    engine.dispose()

    legacy_repo = Repository.from_url(db_url)
    seed_run(legacy_repo, tmp_path / "run-1", [make_event(event_id="legacy-ev")])
    legacy_repo.dispose()

    # Check status before migration.
    inspect_engine = create_engine(db_url)
    status_before = get_migration_status(inspect_engine)
    assert status_before.applied == ()
    assert "0001_core_tables" in status_before.pending
    assert "0002_auth_rbac_audit" in status_before.pending
    assert "0003_evidence_deletion_outbox" in status_before.pending

    applied = apply_migrations(inspect_engine)
    assert applied == [
        "0001_core_tables",
        "0002_auth_rbac_audit",
        "0003_evidence_deletion_outbox",
        "0004_live_and_camera_scope",
        "0005_worker_identity",
    ]
    assert apply_migrations(inspect_engine) == []
    status_after = get_migration_status(inspect_engine)
    assert status_after.pending == ()
    inspect_engine.dispose()

    # Verify legacy run and event data survived intact!
    upgraded_repo = Repository.from_url(db_url)
    try:
        assert upgraded_repo.get_run("run-1") is not None
        assert upgraded_repo.get_event("legacy-ev") is not None
    finally:
        upgraded_repo.dispose()


def test_missing_signing_secret_fails_closed(tmp_path: Path) -> None:
    settings = Settings(
        demo_mode="normal",
        database_url=f"sqlite:///{(tmp_path / 'nosecret.db').as_posix()}",
        output_dir=tmp_path / "outputs",
    )
    db = Database(settings.effective_database_url)
    db.create_all()
    try:
        service = AuthService(db, settings)
        service.create_user(
            username="alice",
            password="AlicePassword!123",
            role=Role.VIEWER,
        )
        with pytest.raises(AuthConfigError, match="LUMEN_AUTH_SECRET"):
            service.authenticate_password(
                identifier="alice",
                password="AlicePassword!123",
            )
    finally:
        db.dispose()


def test_authorization_error_raised_by_context_require() -> None:
    from lumen.auth.context import AuthContext
    from lumen.auth.rbac import permissions_for_role

    ctx = AuthContext(
        user_id="u1",
        username="viewer1",
        display_name="Viewer",
        role=Role.VIEWER,
        permissions=permissions_for_role(Role.VIEWER),
        auth_method="session",
        actor_label="user:viewer1",
    )
    ctx.require(Permission.EVENTS_READ)
    with pytest.raises(AuthorizationError):
        ctx.require(Permission.EVENTS_REVIEW)


def test_settings_auth_configuration_fails_closed(tmp_path: Path) -> None:
    from pydantic import ValidationError

    base = {
        "demo_mode": "normal",
        "database_url": f"sqlite:///{(tmp_path / 'cfg.db').as_posix()}",
        "output_dir": tmp_path / "outputs",
    }
    # Blank or short auth_secret fails closed.
    for bad_secret in ("", "   ", "too-short-secret"):
        with pytest.raises(ValidationError, match="LUMEN_AUTH_SECRET"):
            Settings(**base, auth_secret=bad_secret)  # type: ignore[arg-type]

    # auth_enabled=True without auth_secret fails closed.
    with pytest.raises(ValidationError, match="LUMEN_AUTH_SECRET"):
        Settings(**base, auth_enabled=True)  # type: ignore[arg-type]

    # require_api_auth=True without auth_secret or API key fails closed.
    with pytest.raises(ValidationError, match="LUMEN_REQUIRE_API_AUTH"):
        Settings(**base, require_api_auth=True)  # type: ignore[arg-type]

    # Conflicting auth_enabled=False and require_dashboard_auth=True fails closed.
    with pytest.raises(ValidationError, match="conflicts"):
        Settings(**base, auth_enabled=False, require_dashboard_auth=True)  # type: ignore[arg-type]

    # Idle timeout exceeding session TTL fails closed.
    with pytest.raises(ValidationError, match="LUMEN_SESSION_IDLE_TIMEOUT_SECONDS"):
        Settings(
            **base,
            session_ttl_seconds=120,
            session_idle_timeout_seconds=300,
        )  # type: ignore[arg-type]
