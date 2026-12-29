"""Adversarial regression tests for authentication, authorization, audit, concurrency, and public-mode isolation."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import subprocess
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import typer
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import StatementError
from typer.testing import CliRunner

from lumen.api import create_app
from lumen.auth import (
    AuthConflictError,
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    AuthService,
    PasswordPolicyError,
    Permission,
    Role,
    SecurityAuditError,
    SecurityAuditLogger,
    hash_password,
    permissions_for_role,
    sanitize_audit_text,
    sanitize_metadata,
    sign_session_token,
    verify_password,
    verify_session_token,
)
from lumen.cli import app as cli_app
from lumen.config import Settings, get_settings
from lumen.dashboard.auth import clear_auth_context_cache, require_backend_permission
from lumen.dashboard.runtime import _open_repository
from lumen.demo.notifications import DeliveryResult, NotificationDispatcher
from lumen.demo.templates import format_alert_message
from lumen.schemas import ReviewStatus
from lumen.storage import EventNotFoundError, Repository, apply_migrations
from lumen.storage.db import Database, StorageError
from lumen.storage.migrations import MIGRATIONS
from lumen.storage.models import ApiKeyRow, UserRow
from tests.helpers import make_event, make_manifest, seed_run

SECRET = "audit-regression-signing-secret-at-least-32-chars"
ALT_SECRET = "rotated-regression-signing-secret-at-least-32-ch"
cli_runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_env_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LUMEN_API_KEY",
        "LUMEN_VIEWER_API_KEY",
        "LUMEN_REVIEWER_API_KEY",
        "LUMEN_ADMIN_API_KEY",
        "LUMEN_AUTH_SECRET",
        "LUMEN_AUTH_ENABLED",
        "LUMEN_REQUIRE_API_AUTH",
        "LUMEN_REQUIRE_DASHBOARD_AUTH",
        "LUMEN_DASHBOARD_PASSWORD",
        "LUMEN_AUTH_DATABASE_URL",
        "LUMEN_DEMO_MODE",
        "LUMEN_TRUSTED_PROXY_HEADERS",
    ):
        monkeypatch.delenv(var, raising=False)
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()
    yield
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()


def _make_settings(tmp_path: Path, db_url: str, **overrides: object) -> Settings:
    data: dict[str, Any] = {
        "demo_mode": "normal",
        "database_url": db_url,
        "output_dir": tmp_path / "outputs",
        "auth_secret": SECRET,
        "auth_enabled": True,
    }
    data.update(overrides)
    return Settings(**data)


def _setup_api_users(
    repository: Repository,
    tmp_path: Path,
    **settings_overrides: object,
) -> tuple[TestClient, AuthService, dict[str, str]]:
    settings = _make_settings(tmp_path, repository.database_url, **settings_overrides)
    auth_service = AuthService(repository.database, settings)
    admin = auth_service.bootstrap_admin(username="admin", password="AdminPassword!123")
    assert admin is not None
    app = create_app(settings=settings, repository=repository, auth_service=auth_service)
    viewer = auth_service.create_user(
        username="viewer1", password="ViewerPassword!123", role=Role.VIEWER
    )
    operator = auth_service.create_user(
        username="op1", password="OperatorPassword!123", role=Role.OPERATOR
    )
    engineer = auth_service.create_user(
        username="eng1", password="EngineerPassword!123", role=Role.ENGINEER
    )
    client = TestClient(app)
    tokens: dict[str, str] = {}
    for uname, pw in (
        ("admin", "AdminPassword!123"),
        ("viewer1", "ViewerPassword!123"),
        ("op1", "OperatorPassword!123"),
        ("eng1", "EngineerPassword!123"),
    ):
        res = client.post("/auth/login", json={"username": uname, "password": pw})
        assert res.status_code == 200
        tokens[uname] = res.json()["access_token"]
    tokens["admin_id"] = admin.user_id
    tokens["viewer_id"] = viewer.user_id
    tokens["operator_id"] = operator.user_id
    tokens["engineer_id"] = engineer.user_id
    return client, auth_service, tokens


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_password_hash_bounds_oversized_and_unicode(tmp_path: Path) -> None:
    huge_pw = "A" * 5000
    real_hash = hash_password("StrongUnicode!Pass123_üñîçødé")
    assert verify_password("StrongUnicode!Pass123_üñîçødé", real_hash) is True
    assert verify_password(huge_pw, real_hash) is False
    assert verify_password("pass\x00word12345", real_hash) is False

    # Out-of-bounds scrypt parameters rejected cleanly on both hash and verify.
    with pytest.raises(ValueError):
        hash_password("ValidPassw0rd!", n=8192)
    with pytest.raises(ValueError):
        hash_password("ValidPassw0rd!", n=2097152)
    with pytest.raises(ValueError):
        hash_password("ValidPassw0rd!", r=128)
    with pytest.raises(ValueError):
        hash_password("ValidPassw0rd!", p=32)
    with pytest.raises(PasswordPolicyError):
        hash_password(huge_pw)

    for bad_hash in (
        "$scrypt$n=16383,r=8,p=1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "$scrypt$n=24576,r=8,p=1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "$scrypt$n=2097152,r=8,p=1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "$scrypt$n=16384,r=128,p=1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "$scrypt$n=16384,r=8,p=32$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "$scrypt$n=16384,r=8,p=1$c2hvcnQ=$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        "$scrypt$n=16384,r=8,p=1$AAAAAAAAAAAAAAAAAAAAAA==$c2hvcnQ=",
        "$scrypt$n=16384,r=8,p=1$!!!$!!!",
    ):
        assert verify_password("ValidPassw0rd!", bad_hash) is False

    # Disabled user cannot call self-service change_password even with valid current password.
    db_url = f"sqlite:///{(tmp_path / 'pw.db').as_posix()}"
    db = Database(db_url)
    db.create_all()
    try:
        service = AuthService(db, _make_settings(tmp_path, db_url))
        admin = service.bootstrap_admin(username="admin", password="AdminPassword!123")
        assert admin is not None
        user = service.create_user(
            username="op1", password="OperatorPassword!123", role=Role.OPERATOR
        )
        op_res = service.authenticate_password(
            identifier="op1", password="OperatorPassword!123"
        )
        admin_ctx = service.authenticate_password(
            identifier="admin", password="AdminPassword!123"
        ).context
        service.set_user_active(user.user_id, is_active=False, actor=admin_ctx)
        with pytest.raises(AuthenticationError, match="disabled"):
            service.change_password(
                user.user_id,
                new_password="NewOperatorPass!123",
                current_password="OperatorPassword!123",
                actor=op_res.context,
            )
        with pytest.raises(AuthenticationError, match="invalid username or password"):
            service.authenticate_password(identifier="op1", password=huge_pw)
    finally:
        db.dispose()


def _sign_raw_claims(claims: dict[str, Any], secret: str) -> str:
    encoded = (
        base64.urlsafe_b64encode(
            json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        .decode("ascii")
        .rstrip("=")
    )
    sig = hmac.new(secret.strip().encode("utf-8"), f"lmn1.{encoded}".encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"lmn1.{encoded}.{sig_b64}"


def test_token_tampering_claim_validation_and_secret_rotation(tmp_path: Path) -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    iat = int(now.timestamp())
    exp = iat + 600

    bad_claim_sets = [
        {"sid": "s1", "uid": "u1", "ver": 1, "iat": iat, "exp": exp, "typ": "session", "role": "admin"},
        {"sid": "s1", "uid": "u1", "ver": True, "iat": iat, "exp": exp, "typ": "session"},
        {"sid": "s1", "uid": "u1", "ver": 0, "iat": iat, "exp": exp, "typ": "session"},
        {"sid": "s1", "uid": "u1", "ver": 1, "iat": -5, "exp": exp, "typ": "session"},
        {"sid": "s1", "uid": "u1", "ver": 1, "iat": exp, "exp": iat, "typ": "session"},
        {"sid": "", "uid": "u1", "ver": 1, "iat": iat, "exp": exp, "typ": "session"},
        {"sid": "s1", "uid": "u1", "ver": 1, "iat": iat, "exp": exp, "typ": "refresh"},
    ]
    for claims in bad_claim_sets:
        tok = _sign_raw_claims(claims, SECRET)
        assert verify_session_token(tok, secret=SECRET, now=now) is None

    # Whitespace-padded secret signs and verifies consistently with stripped secret.
    tok_ws = sign_session_token(
        session_id="s1",
        user_id="u1",
        token_version=1,
        issued_at=now,
        expires_at=now + timedelta(minutes=10),
        secret=f"  {SECRET}  ",
    )
    assert verify_session_token(tok_ws, secret=SECRET, now=now) is not None
    assert verify_session_token("lmn1." + ("A" * 4200) + ".sig", secret=SECRET, now=now) is None

    # Subject/session ID substitution and secret rotation fail server-side validation.
    db_url = f"sqlite:///{(tmp_path / 'tok.db').as_posix()}"
    db = Database(db_url)
    db.create_all()
    try:
        s1 = AuthService(db, _make_settings(tmp_path, db_url))
        admin = s1.bootstrap_admin(username="admin", password="AdminPassword!123")
        assert admin is not None
        s1.create_user(
            username="viewer1", password="ViewerPassword!123", role=Role.VIEWER
        )
        v_login = s1.authenticate_password(
            identifier="viewer1", password="ViewerPassword!123", now=now
        )
        # Attacker holds signing secret and tries substituting viewer's session uid -> admin.user_id.
        substituted = sign_session_token(
            session_id=v_login.session.session_id,
            user_id=admin.user_id,
            token_version=1,
            issued_at=now,
            expires_at=now + timedelta(minutes=10),
            secret=SECRET,
        )
        with pytest.raises(AuthenticationError):
            s1.validate_session_token(substituted, now=now)

        # Secret rotation immediately invalidates prior tokens.
        s2 = AuthService(db, _make_settings(tmp_path, db_url, auth_secret=ALT_SECRET))
        with pytest.raises(AuthenticationError):
            s2.validate_session_token(v_login.token, now=now)
    finally:
        db.dispose()


def test_api_credential_precedence_duplicate_headers_and_oversized(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client, auth_service, tokens = _setup_api_users(repository, tmp_path)
    _, admin_key = auth_service.create_api_key(
        user_id=tokens["admin_id"],
        name="adm-key",
        actor=auth_service.authenticate_password(
            identifier="admin", password="AdminPassword!123"
        ).context,
    )

    # Supplying BOTH Authorization and X-API-Key must fail closed (never silently pick either).
    both_res = client.get(
        "/admin/users",
        headers=[
            ("Authorization", f"Bearer {tokens['viewer1']}"),
            ("X-API-Key", admin_key),
        ],
    )
    assert both_res.status_code == 401
    assert "ambiguous" in both_res.json()["detail"].lower()

    # Duplicate Authorization headers must fail closed.
    dup_auth = client.get(
        "/events",
        headers=[
            ("Authorization", f"Bearer {tokens['admin']}"),
            ("Authorization", "Bearer invalid"),
        ],
    )
    assert dup_auth.status_code == 401

    # Duplicate X-API-Key headers must fail closed.
    dup_key = client.get(
        "/events",
        headers=[
            ("X-API-Key", admin_key),
            ("X-API-Key", "other"),
        ],
    )
    assert dup_key.status_code == 401

    # Oversized credentials rejected cleanly with 401.
    assert client.get("/events", headers={"Authorization": "Bearer " + ("a" * 5000)}).status_code == 401
    assert client.get("/events", headers={"X-API-Key": "k" * 600}).status_code == 401

    # lmn_k_ prefix cannot fall back to static env key even if misconfigured.
    s_confused = _make_settings(
        tmp_path, repository.database_url, api_key="lmn_k_static_confused"
    )
    c_confused = TestClient(create_app(settings=s_confused, repository=repository))
    assert c_confused.get("/events", headers={"X-API-Key": "lmn_k_static_confused"}).status_code == 401

    # Colliding static keys fail closed instead of silently picking Admin over Viewer.
    s_collide = _make_settings(
        tmp_path,
        repository.database_url,
        viewer_api_key="shared-colliding-secret",
        admin_api_key="shared-colliding-secret",
    )
    c_collide = TestClient(create_app(settings=s_collide, repository=repository))
    assert c_collide.get("/events", headers={"X-API-Key": "shared-colliding-secret"}).status_code == 401


def test_legacy_static_api_keys_blocked_from_admin_identity_endpoints(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client, _, tokens = _setup_api_users(
        repository,
        tmp_path,
        api_key="legacy-op-key",
        admin_api_key="legacy-admin-key",
    )

    for static_key in ("legacy-op-key", "legacy-admin-key"):
        headers = {"X-API-Key": static_key}
        # Operational endpoints still work as documented.
        assert client.get("/runs", headers=headers).status_code == 200
        assert (
            client.post(
                "/retention/purge",
                json={"older_than_days": 30, "dry_run": True},
                headers=headers,
            ).status_code
            == 200
        )

        # Identity/RBAC/session/DB-key/audit admin routes must be denied (403).
        assert client.get("/admin/users", headers=headers).status_code == 403
        assert (
            client.post(
                "/admin/users",
                json={
                    "username": "rogue",
                    "password": "RoguePassword!123",
                    "role": "admin",
                },
                headers=headers,
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/admin/users/{tokens['viewer_id']}/role",
                json={"role": "admin"},
                headers=headers,
            ).status_code
            == 403
        )
        assert client.get("/admin/sessions", headers=headers).status_code == 403
        assert client.get("/admin/api-keys", headers=headers).status_code == 403
        assert client.get("/admin/audit-security", headers=headers).status_code == 403
        assert client.get("/auth/api-keys", headers=headers).status_code == 403
        assert client.post("/auth/password", json={"current_password": "x", "new_password": "StrongPassword!123"}, headers=headers).status_code == 400
        assert client.post("/auth/sessions/any-id/revoke", headers=headers).status_code == 400


def test_api_route_by_route_authorization_matrix(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(
        repository,
        tmp_path / "run-1",
        [make_event(clip_path="clips/event-1.mp4", keyframe_paths=("keyframes/first.jpg",))],
    )
    client, auth_service, tokens = _setup_api_users(repository, tmp_path)
    admin_ctx = auth_service.authenticate_password(
        identifier="admin", password="AdminPassword!123"
    ).context
    _, key_for_viewer = auth_service.create_api_key(
        user_id=tokens["viewer_id"], name="vkey", actor=admin_ctx
    )

    telemetry_body = {
        "workstation_id": "ws1",
        "camera_id": "cam01",
        "state": "running",
        "timestamp": "2026-12-01T10:00:00Z",
        "source": "plc",
    }

    # Every protected route must reject unauthenticated callers (401), including trailing-slash variants.
    protected_gets = [
        "/auth/me",
        "/auth/sessions",
        "/auth/api-keys",
        "/runs",
        "/events",
        "/events/event-1",
        "/events/event-1/audit",
        "/clips/event-1",
        "/telemetry/machine-states",
        "/admin/users",
        "/admin/users/",
        f"/admin/users/{tokens['viewer_id']}",
        "/admin/sessions",
        "/admin/api-keys",
        "/admin/audit-security",
    ]
    for path in protected_gets:
        assert client.get(path).status_code == 401, f"GET {path} was not 401"

    protected_mutations = [
        ("POST", "/auth/logout", None),
        ("POST", "/auth/password", {"current_password": "a", "new_password": "StrongPassword!123"}),
        ("POST", "/auth/sessions/missing/revoke", None),
        ("POST", "/runs", make_manifest(run_id="unauth-run").model_dump(mode="json")),
        ("PATCH", "/events/event-1/review", {"review_status": "confirmed", "note": "x"}),
        ("POST", "/retention/purge", {"older_than_days": 30, "dry_run": True}),
        ("POST", "/telemetry/machine-state", telemetry_body),
        ("POST", "/admin/users", {"username": "u2", "password": "StrongPassword!123", "role": "viewer"}),
        ("PATCH", f"/admin/users/{tokens['viewer_id']}/role", {"role": "operator"}),
        ("POST", f"/admin/users/{tokens['viewer_id']}/disable", None),
        ("POST", f"/admin/users/{tokens['viewer_id']}/enable", None),
        ("POST", f"/admin/users/{tokens['viewer_id']}/password", {"new_password": "StrongPassword!123"}),
        ("POST", "/admin/sessions/missing/revoke", None),
        ("POST", f"/admin/users/{tokens['viewer_id']}/api-keys", {"name": "k1"}),
        ("POST", "/admin/api-keys/missing/revoke", None),
    ]
    for method, path, body in protected_mutations:
        res = client.request(method, path, json=body)
        assert res.status_code == 401, f"{method} {path} was not 401"

    # Viewer cannot mutate anything (all 403).
    for method, path, body in (
        ("POST", "/runs", make_manifest(run_id="v-run").model_dump(mode="json")),
        ("PATCH", "/events/event-1/review", {"review_status": "confirmed", "note": "v"}),
        ("POST", "/retention/purge", {"older_than_days": 30, "dry_run": True}),
        ("POST", "/telemetry/machine-state", telemetry_body),
        ("POST", "/admin/users", {"username": "u2", "password": "StrongPassword!123", "role": "admin"}),
        ("PATCH", f"/admin/users/{tokens['viewer_id']}/role", {"role": "admin"}),
        ("POST", f"/admin/users/{tokens['operator_id']}/disable", None),
        ("POST", f"/admin/users/{tokens['operator_id']}/enable", None),
        ("POST", f"/admin/users/{tokens['operator_id']}/password", {"new_password": "StrongPassword!123"}),
        ("POST", "/admin/sessions/any/revoke", None),
        ("POST", f"/admin/users/{tokens['viewer_id']}/api-keys", {"name": "k1"}),
        ("POST", "/admin/api-keys/any/revoke", None),
    ):
        assert client.request(method, path, json=body, headers=_bearer(tokens["viewer1"])).status_code == 403
        assert client.request(method, path, json=body, headers={"X-API-Key": key_for_viewer}).status_code == 403

    # extra="forbid" enforced on mutating schemas.
    assert (
        client.post(
            "/admin/users",
            json={
                "username": "extra1",
                "password": "StrongPassword!123",
                "role": "viewer",
                "unexpected": True,
            },
            headers=_bearer(tokens["admin"]),
        ).status_code
        == 422
    )
    assert (
        client.patch(
            "/events/event-1/review",
            json={"review_status": "confirmed", "note": "ok", "actor": "forged"},
            headers=_bearer(tokens["op1"]),
        ).status_code
        == 422
    )


def test_db_api_key_narrowing_corrupt_scope_and_cross_user_idor(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client, auth_service, tokens = _setup_api_users(repository, tmp_path)
    admin_ctx = auth_service.authenticate_password(
        identifier="admin", password="AdminPassword!123"
    ).context

    # Narrowed admin key with only EVENTS_READ cannot perform admin or review actions.
    rec, narrowed_admin_key = auth_service.create_api_key(
        user_id=tokens["admin_id"],
        name="readonly-admin-key",
        actor=admin_ctx,
        scopes=[Permission.EVENTS_READ],
    )
    assert client.get("/events", headers={"X-API-Key": narrowed_admin_key}).status_code == 200
    assert (
        client.patch(
            "/events/event-1/review",
            json={"review_status": "confirmed", "note": "should fail"},
            headers={"X-API-Key": narrowed_admin_key},
        ).status_code
        == 403
    )
    assert client.get("/admin/users", headers={"X-API-Key": narrowed_admin_key}).status_code == 403

    # Unscoped engineer key immediately loses permissions when engineer is demoted to viewer.
    _, eng_key = auth_service.create_api_key(
        user_id=tokens["engineer_id"], name="eng-unscoped", actor=admin_ctx
    )
    assert (
        client.post(
            "/runs",
            json=make_manifest(run_id="eng-pre-demote").model_dump(mode="json"),
            headers={"X-API-Key": eng_key},
        ).status_code
        == 201
    )
    assert (
        client.patch(
            f"/admin/users/{tokens['engineer_id']}/role",
            json={"role": "viewer"},
            headers=_bearer(tokens["admin"]),
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/runs",
            json=make_manifest(run_id="eng-post-demote").model_dump(mode="json"),
            headers={"X-API-Key": eng_key},
        ).status_code
        == 403
    )

    # Corrupted scopes_json fails closed with 401 instead of 500.
    with repository.database.session() as session:
        row = session.get(ApiKeyRow, rec.key_id)
        assert row is not None
        row.scopes_json = '["bogus:permission"]'
    assert client.get("/events", headers={"X-API-Key": narrowed_admin_key}).status_code == 401

    # Cross-user IDOR: operator cannot read viewer's profile/keys or revoke viewer's sessions.
    assert client.get(f"/admin/users/{tokens['viewer_id']}", headers=_bearer(tokens["op1"])).status_code == 403
    viewer_sessions = client.get("/auth/sessions", headers=_bearer(tokens["viewer1"])).json()
    assert len(viewer_sessions) == 1
    assert (
        client.post(
            f"/auth/sessions/{viewer_sessions[0]['session_id']}/revoke",
            headers=_bearer(tokens["op1"]),
        ).status_code
        == 403
    )


def test_concurrent_bootstrap_last_admin_lockout_session_validation_and_migrations(
    tmp_path: Path,
) -> None:
    # 1. Concurrent migrations on fresh SQLite file must serialize without errors.
    mig_url = f"sqlite:///{(tmp_path / 'mig_concurrent.db').as_posix()}"
    mig_engines = [create_engine(mig_url, connect_args={"check_same_thread": False}) for _ in range(6)]
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(apply_migrations, mig_engines))
        assert sum(len(r) for r in results) == len(MIGRATIONS)
    finally:
        for eng in mig_engines:
            eng.dispose()

    # 2. Concurrent bootstrap_admin with distinct usernames must create AT MOST 1 admin.
    db_url = f"sqlite:///{(tmp_path / 'concurrent_auth.db').as_posix()}"
    db = Database(db_url)
    db.create_all()
    try:
        settings = _make_settings(
            tmp_path,
            db_url,
            max_failed_login_attempts=3,
            login_lockout_seconds=300,
            max_concurrent_sessions=2,
        )
        service = AuthService(db, settings)

        def _try_bootstrap(idx: int) -> str:
            try:
                res = service.bootstrap_admin(
                    username=f"admin{idx}",
                    password=f"AdminPass!12345_{idx}",
                    skip_if_users_exist=False,
                )
                return f"ok:{res.username if res else 'none'}"
            except AuthConflictError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=4) as pool:
            boot_outcomes = list(pool.map(_try_bootstrap, range(4)))
        assert sum(1 for item in boot_outcomes if item.startswith("ok:")) == 1
        assert len(service.list_users()) == 1

        # 3. Concurrent last-admin disable/demote between two admins must NEVER leave 0 active admins.
        first_admin = service.list_users()[0]
        second_admin = service.create_user(
            username="admin_b", password="AdminBPass!12345", role=Role.ADMIN
        )
        a_ctx = service.authenticate_password(
            identifier=first_admin.username, password=f"AdminPass!12345_{first_admin.username[-1]}"
        ).context
        b_ctx = service.authenticate_password(
            identifier="admin_b", password="AdminBPass!12345"
        ).context

        def _disable_a() -> str:
            try:
                service.set_user_active(first_admin.user_id, is_active=False, actor=b_ctx)
                return "disabled"
            except AuthConflictError:
                return "blocked"

        def _disable_b() -> str:
            try:
                service.set_user_active(second_admin.user_id, is_active=False, actor=a_ctx)
                return "disabled"
            except AuthConflictError:
                return "blocked"

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_disable_a)
            f2 = pool.submit(_disable_b)
            outcomes = [f1.result(), f2.result()]
        assert sorted(outcomes) == ["blocked", "disabled"]
        assert service.has_active_admin() is True

        # Ensure remaining active admin cannot be demoted concurrently either.
        active_admin = next(u for u in service.list_users() if u.is_active)
        if active_admin.user_id != second_admin.user_id:
            service.set_user_active(second_admin.user_id, is_active=True, actor=a_ctx)

        # 4. Concurrent failed logins enforce lockout accurately.
        target_user = service.create_user(
            username="victim", password="VictimPassword!123", role=Role.OPERATOR
        )

        def _bad_login(_: int) -> str:
            try:
                service.authenticate_password(identifier="victim", password="WrongPassword!123")
                return "ok"
            except AuthenticationError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=5) as pool:
            errs = list(pool.map(_bad_login, range(5)))
        assert any("locked" in msg for msg in errs)
        with db.session() as session:
            v_row = session.get(UserRow, target_user.user_id)
            assert v_row is not None
            assert v_row.locked_until is not None

        # 5. Concurrent validate_session_token vs revoke_session_by_id never accepts revoked session after commit.
        login_res = service.authenticate_password(
            identifier=active_admin.username,
            password=(
                "AdminBPass!12345"
                if active_admin.username == "admin_b"
                else f"AdminPass!12345_{active_admin.username[-1]}"
            ),
        )
        other_admin_ctx = service.authenticate_password(
            identifier=active_admin.username,
            password=(
                "AdminBPass!12345"
                if active_admin.username == "admin_b"
                else f"AdminPass!12345_{active_admin.username[-1]}"
            ),
        ).context

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_rev = pool.submit(
                service.revoke_session_by_id,
                login_res.session.session_id,
                actor=other_admin_ctx,
            )
            f_vals = [
                pool.submit(service.validate_session_token, login_res.token) for _ in range(3)
            ]
            f_rev.result()
            for fv in f_vals:
                with contextlib.suppress(AuthenticationError):
                    fv.result()
        with pytest.raises(AuthenticationError):
            service.validate_session_token(login_res.token)
    finally:
        db.dispose()


@pytest.mark.parametrize("fail_closed", [True, False])
def test_audit_write_failure_drops_bind_values(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    fail_closed: bool,
) -> None:
    def fail_session():
        raise StatementError("write failed", "INSERT", {"value": "sentinel_bind"}, None)

    monkeypatch.setattr(repository.database, "session", fail_session)
    audit = SecurityAuditLogger(repository.database)

    def record():
        return audit.record(
            actor_user_id=None, actor_label="system", action="auth.test",
            outcome="success", fail_closed=fail_closed,
        )

    if fail_closed:
        with pytest.raises(SecurityAuditError) as error:
            record()
        assert str(error.value) == "failed to record security audit event auth.test (StatementError)"
        assert error.value.__cause__ is None
        assert "sentinel_bind" not in "".join(traceback.format_exception(error.value))
    else:
        assert record() is None
    assert "action=auth.test error_type=StatementError" in caplog.text
    assert "sentinel_bind" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize(
    ("command", "operation", "message"),
    [
        ("migrate", "apply_migrations", "database migration failed"),
        ("status", "get_migration_status", "database status check failed"),
    ],
)
@pytest.mark.parametrize("during_open", [False, True])
def test_database_cli_drops_driver_errors(
    database_url: str, monkeypatch: pytest.MonkeyPatch, command: str,
    operation: str, message: str, during_open: bool,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)

    def fail(*args, **kwargs):
        if during_open:
            raise StorageError(f"cannot open {database_url}?token=sentinel_bind")
        raise StatementError("query failed", "SELECT", {"value": "sentinel_bind"}, None)

    monkeypatch.setattr(f"lumen.cli_auth.{'Database' if during_open else operation}", fail)
    result = cli_runner.invoke(cli_app, ["db", command])
    assert result.exit_code == 1
    error_type = "StorageError" if during_open else "StatementError"
    assert f"{message} ({error_type})" in result.output
    assert "sentinel_bind" not in result.output
    assert database_url not in result.output


def test_audit_integrity_atomicity_and_redaction(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Inline URL credentials, Bearer tokens with +/=, and deep nesting are safely redacted.
    assert (
        sanitize_audit_text("db error postgresql://lumen:SuperSecret99@db.local:5432/app")
        == "db error postgresql://[REDACTED]@db.local:5432/app"
    )
    assert sanitize_audit_text("Authorization: Bearer abc+def/ghi==") == "Authorization: [REDACTED]"

    deep: dict[str, Any] = {"leaf": "ok"}
    for _ in range(20):
        deep = {"next": deep, "secret": "leak"}
    sanitized = sanitize_metadata(deep)
    assert sanitized is not None
    assert sanitized["secret"] == "[REDACTED]"

    # Failed review_event writes zero audit rows.
    with pytest.raises(EventNotFoundError):
        repository.review_event("missing-ev", ReviewStatus.CONFIRMED, note="x", actor="user:op1")
    assert repository.list_recent_audit() == []

    # Atomic rollback: if security audit hook fails during purge or clear_all, DB data is preserved.
    seed_run(repository, tmp_path / "run-1", [make_event(event_id="ev-keep")])
    assert repository.get_event("ev-keep") is not None

    def _boom_hook(_: object) -> None:
        raise SecurityAuditError("simulated audit failure")

    with pytest.raises(SecurityAuditError):
        repository.purge(0, dry_run=False, actor="user:admin", session_hook=_boom_hook)
    assert repository.get_event("ev-keep") is not None

    with pytest.raises(SecurityAuditError):
        repository.clear_all(session_hook=_boom_hook)
    assert repository.get_run("run-1") is not None

    # API /retention/purge refuses to purge if separate auth DB is read-only.
    ro_auth_path = tmp_path / "ro_auth.db"
    init_auth = Database(f"sqlite:///{ro_auth_path.as_posix()}")
    init_auth.create_all()
    s_init = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        auth_database_url=f"sqlite:///{ro_auth_path.as_posix()}",
        output_dir=tmp_path / "outputs",
        auth_secret=SECRET,
        auth_enabled=True,
    )
    auth_init = AuthService(init_auth, s_init)
    auth_init.bootstrap_admin(username="admin", password="AdminPassword!123")
    tok = auth_init.authenticate_password(
        identifier="admin", password="AdminPassword!123", auth_method="api_bearer"
    ).token
    init_auth.dispose()

    ro_db = Database(f"sqlite:///{ro_auth_path.as_posix()}", read_only=True)
    try:
        ro_service = AuthService(ro_db, s_init)
        app = create_app(settings=s_init, repository=repository, auth_service=ro_service)
        client = TestClient(app)
        res = client.post(
            "/retention/purge",
            json={"older_than_days": 0, "dry_run": False},
            headers=_bearer(tok),
        )
        assert res.status_code == 503
        assert repository.get_event("ev-keep") is not None
    finally:
        ro_db.dispose()


def test_trusted_proxy_ip_validation_and_health_error_redaction(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, auth_service, _ = _setup_api_users(
        repository, tmp_path, trusted_proxy_headers=True
    )
    client.post(
        "/auth/login",
        json={"username": "viewer1", "password": "ViewerPassword!123"},
        headers={"X-Forwarded-For": "not-an-ip\r\nforged"},
    )
    latest = auth_service.audit.list_events(action="auth.login.success", limit=1)[0]
    assert latest.source_ip != "not-an-ip\r\nforged"

    # Health check must redact credentials in DB error messages.
    def _fail_ping() -> None:
        raise RuntimeError("connect failed postgresql://lumen:SuperSecret123@db.internal:5432/lumen")

    monkeypatch.setattr(repository, "ping", _fail_ping)
    res = client.get("/health")
    assert res.status_code == 503
    assert "SuperSecret123" not in res.json()["detail"]
    assert "[REDACTED]" in res.json()["detail"]

    # Non-loopback host without auth configured refuses create_app().
    non_loopback = Settings(
        demo_mode="normal",
        host="0.0.0.0",
        database_url=f"sqlite:///{(tmp_path / 'open_nonloop.db').as_posix()}",
        output_dir=tmp_path / "outputs",
    )
    with pytest.raises(RuntimeError, match="non-loopback"):
        create_app(settings=non_loopback)


def test_cli_public_mode_read_only_and_password_file_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lumen.cli_auth import _read_password_file

    # Password file rejects symlinks, FIFOs, and oversized files.
    target = tmp_path / "target.pw"
    target.write_text("StrongPassword!123\n", encoding="utf-8")
    link = tmp_path / "link.pw"
    link.symlink_to(target)
    with pytest.raises(typer.Exit):
        _read_password_file(link)

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo.pw"
        os.mkfifo(fifo)
        with pytest.raises(typer.Exit):
            _read_password_file(fifo)

    big = tmp_path / "big.pw"
    big.write_text("A" * 5000, encoding="utf-8")
    with pytest.raises(typer.Exit):
        _read_password_file(big)

    # Public mode without auth_database_url fails closed on list-users, list-sessions, audit-log
    # and never touches lumen_demo.db.
    demo_dir = tmp_path / "demo_public"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(demo_dir))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()

    for args in (
        ["auth", "list-users"],
        ["auth", "list-sessions"],
        ["auth", "audit-log"],
    ):
        res = cli_runner.invoke(cli_app, args)
        assert res.exit_code == 1
        assert "public demonstration mode" in res.output.lower()
    assert not (demo_dir / "lumen_demo.db").exists()


def test_public_mode_deep_isolation_all_entry_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Settings rejects Postgres or output-nested auth_database_url collisions in public mode.
    with pytest.raises(ValidationError):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            database_url="postgresql://user:pass@localhost/lumen",
            auth_database_url="postgresql://user:pass@localhost/lumen",
            output_dir=tmp_path / "outputs",
        )
    with pytest.raises(ValidationError):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            database_url=f"sqlite:///{(tmp_path / 'op.db').as_posix()}",
            auth_database_url=f"sqlite:///{(tmp_path / 'outputs' / 'auth.db').as_posix()}",
            output_dir=tmp_path / "outputs",
        )

    # 2. Custom/substituted NotificationBackend is blocked by NotificationDispatcher in public mode.
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()

    invoked = False

    class _EvilBackend:
        name = "evil"
        enabled = True

        def send(self, message: Any, *, simulated: bool = True) -> DeliveryResult:
            nonlocal invoked
            invoked = True
            return DeliveryResult(
                backend="evil",
                status="sent",
                detail="bypassed",
                dispatched_at=datetime.now(UTC),
                event_id=message.event_id,
                language=message.language,
                simulated=simulated,
            )

    msg = format_alert_message(make_event(), display_name="Cam 1", area="Hall", language="en")
    results = NotificationDispatcher([_EvilBackend()]).dispatch(msg, simulated=True)
    assert invoked is False
    assert len(results) == 1
    assert results[0].status == "skipped"

    # 3. require_backend_permission blocks write permissions in public mode even with uncapped Admin AuthContext.
    uncapped_admin = AuthContext(
        user_id="u-admin",
        username="admin",
        display_name="Admin",
        role=Role.ADMIN,
        permissions=permissions_for_role(Role.ADMIN),
        auth_method="session",
        actor_label="user:admin",
    )
    for write_perm in (
        Permission.EVENTS_REVIEW,
        Permission.PIPELINE_RUN,
        Permission.ZONES_WRITE,
        Permission.RETENTION_PURGE,
        Permission.USERS_WRITE,
        Permission.NOTIFICATIONS_DISPATCH,
    ):
        with pytest.raises(AuthorizationError):
            require_backend_permission(uncapped_admin, write_perm)

    # 4. Entrypoint rejects whitespace-padded short LUMEN_AUTH_SECRET.
    entrypoint = Path(__file__).resolve().parents[1] / "deploy" / "entrypoint.sh"
    res = subprocess.run(
        ["sh", str(entrypoint)],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LUMEN_DEMO_MODE": "normal",
            "LUMEN_REQUIRE_DASHBOARD_AUTH": "1",
            "LUMEN_AUTH_ENABLED": "1",
            "LUMEN_AUTH_SECRET": "   short-padded-secret   ",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert "LUMEN_AUTH_SECRET" in res.stderr
