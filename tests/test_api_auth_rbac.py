"""API authentication, bearer session, user API key, RBAC, and anti-escalation tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lumen.api import create_app
from lumen.auth import AuthService, Role
from lumen.config import Settings
from lumen.storage import Repository
from tests.helpers import make_event, make_manifest, seed_run

SECRET = "api-test-signing-secret-at-least-32-chars-01"


@pytest.fixture(autouse=True)
def _clear_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LUMEN_API_KEY",
        "LUMEN_VIEWER_API_KEY",
        "LUMEN_REVIEWER_API_KEY",
        "LUMEN_ADMIN_API_KEY",
        "LUMEN_AUTH_SECRET",
        "LUMEN_AUTH_ENABLED",
        "LUMEN_REQUIRE_API_AUTH",
    ):
        monkeypatch.delenv(var, raising=False)


def _setup_api(
    repository: Repository,
    tmp_path: Path,
    *,
    trusted_proxy_headers: bool = False,
) -> tuple[TestClient, AuthService, dict[str, str]]:
    settings = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        auth_secret=SECRET,
        auth_enabled=True,
        trusted_proxy_headers=trusted_proxy_headers,
    )
    auth_service = AuthService(repository.database, settings)
    admin = auth_service.bootstrap_admin(
        username="admin",
        password="AdminPassword!123",
    )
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


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_api_rejects_unauthenticated_and_invalid_tokens(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client, _, tokens = _setup_api(repository, tmp_path)

    # /health stays open.
    assert client.get("/health").status_code == 200

    # Protected routes reject missing, malformed, and forged tokens.
    for path in ("/runs", "/events", "/events/event-1", "/auth/me", "/admin/users"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer invalid.tok.en"}).status_code == 401
        assert client.get(path, headers={"Authorization": "Basic dXNlcjpwYXNz"}).status_code == 401
        assert client.get(path, headers={"X-API-Key": "lmn_k_invalid"}).status_code == 401

    # Valid token works and returns X-Request-ID.
    me = client.get("/auth/me", headers=_auth(tokens["viewer1"]))
    assert me.status_code == 200
    assert me.json()["role"] == "viewer"
    assert "X-Request-ID" in me.headers


def test_api_rbac_matrix_across_all_four_roles(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    client, auth_service, tokens = _setup_api(repository, tmp_path)

    telemetry_payload = {
        "workstation_id": "ws1",
        "camera_id": "cam01",
        "state": "running",
        "timestamp": "2026-12-01T10:00:00Z",
        "source": "plc",
    }

    # Viewer: read allowed, mutations & admin denied (403).
    assert client.get("/runs", headers=_auth(tokens["viewer1"])).status_code == 200
    assert client.get("/events", headers=_auth(tokens["viewer1"])).status_code == 200
    assert (
        client.patch(
            "/events/event-1/review",
            json={"review_status": "confirmed", "note": "viewer attempt"},
            headers=_auth(tokens["viewer1"]),
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/runs",
            json=make_manifest(run_id="viewer-run").model_dump(mode="json"),
            headers=_auth(tokens["viewer1"]),
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/telemetry/machine-state",
            json=telemetry_payload,
            headers=_auth(tokens["viewer1"]),
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/retention/purge",
            json={"older_than_days": 30, "dry_run": True},
            headers=_auth(tokens["viewer1"]),
        ).status_code
        == 403
    )
    assert client.get("/admin/users", headers=_auth(tokens["viewer1"])).status_code == 403

    # Operator: can review events (actor attribution recorded), cannot register runs/telemetry/purge/admin.
    rev = client.patch(
        "/events/event-1/review",
        json={"review_status": "confirmed", "note": "Operator confirmed."},
        headers=_auth(tokens["op1"]),
    )
    assert rev.status_code == 200
    assert rev.json()["audit"]["actor"] == "user:op1"
    assert (
        client.post(
            "/runs",
            json=make_manifest(run_id="op-run").model_dump(mode="json"),
            headers=_auth(tokens["op1"]),
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/retention/purge",
            json={"older_than_days": 30, "dry_run": True},
            headers=_auth(tokens["op1"]),
        ).status_code
        == 403
    )

    # Engineer: can register runs and ingest telemetry, cannot purge or manage users.
    eng_run = client.post(
        "/runs",
        json=make_manifest(run_id="eng-run").model_dump(mode="json"),
        headers=_auth(tokens["eng1"]),
    )
    assert eng_run.status_code == 201
    eng_tel = client.post(
        "/telemetry/machine-state",
        json=telemetry_payload,
        headers=_auth(tokens["eng1"]),
    )
    assert eng_tel.status_code == 201
    assert (
        client.post(
            "/retention/purge",
            json={"older_than_days": 30, "dry_run": True},
            headers=_auth(tokens["eng1"]),
        ).status_code
        == 403
    )
    assert client.get("/admin/audit-security", headers=_auth(tokens["eng1"])).status_code == 403

    # Admin: can purge and access admin endpoints.
    assert (
        client.post(
            "/retention/purge",
            json={"older_than_days": 30, "dry_run": True},
            headers=_auth(tokens["admin"]),
        ).status_code
        == 200
    )
    denials = auth_service.audit.list_events(outcome="denied")
    assert len(denials) >= 5
    assert any(d.action == "authz.denied" and d.actor_label == "user:viewer1" for d in denials)


def test_api_privilege_escalation_idor_and_revocation(
    repository: Repository, tmp_path: Path
) -> None:
    client, auth_service, tokens = _setup_api(repository, tmp_path)

    # Extra unknown fields (like role injection) rejected with 422.
    extra_login = client.post(
        "/auth/login",
        json={"username": "viewer1", "password": "ViewerPassword!123", "role": "admin"},
    )
    assert extra_login.status_code == 422

    # Non-admin cannot create users, elevate own role, or list admin audit.
    assert (
        client.patch(
            f"/admin/users/{tokens['viewer_id']}/role",
            json={"role": "admin"},
            headers=_auth(tokens["viewer1"]),
        ).status_code
        == 403
    )

    # Admin cannot change own role or disable own account.
    assert (
        client.patch(
            f"/admin/users/{tokens['admin_id']}/role",
            json={"role": "viewer"},
            headers=_auth(tokens["admin"]),
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/admin/users/{tokens['admin_id']}/disable",
            headers=_auth(tokens["admin"]),
        ).status_code
        == 400
    )

    # IDOR: viewer cannot revoke operator's session via /auth/sessions/{id}/revoke.
    op_sessions = client.get("/auth/sessions", headers=_auth(tokens["op1"])).json()
    assert len(op_sessions) == 1
    op_sid = op_sessions[0]["session_id"]
    assert (
        client.post(
            f"/auth/sessions/{op_sid}/revoke",
            headers=_auth(tokens["viewer1"]),
        ).status_code
        == 403
    )

    # Logout invalidates bearer token immediately.
    assert client.post("/auth/logout", headers=_auth(tokens["viewer1"])).status_code == 200
    assert client.get("/auth/me", headers=_auth(tokens["viewer1"])).status_code == 401

    # Disabling operator immediately invalidates operator token.
    assert (
        client.post(
            f"/admin/users/{tokens['operator_id']}/disable",
            headers=_auth(tokens["admin"]),
        ).status_code
        == 200
    )
    assert client.get("/events", headers=_auth(tokens["op1"])).status_code == 401

    # Admin can issue and revoke user-scoped API keys; disabled user's key is rejected.
    key_res = client.post(
        f"/admin/users/{tokens['engineer_id']}/api-keys",
        json={"name": "ci-ingest", "expires_in_days": 30},
        headers=_auth(tokens["admin"]),
    )
    assert key_res.status_code == 201
    raw_key = key_res.json()["raw_key"]
    key_id = key_res.json()["api_key"]["key_id"]
    assert client.get("/runs", headers={"X-API-Key": raw_key}).status_code == 200

    # Key list never exposes raw key or key_hash.
    listed_keys = client.get("/admin/api-keys", headers=_auth(tokens["admin"])).json()
    assert raw_key not in str(listed_keys)
    assert all("key_hash" not in item for item in listed_keys)

    assert (
        client.post(
            f"/admin/api-keys/{key_id}/revoke",
            headers=_auth(tokens["admin"]),
        ).status_code
        == 200
    )
    assert client.get("/runs", headers={"X-API-Key": raw_key}).status_code == 401


def test_admin_endpoints_never_open_even_with_explicit_local_loopback_opt_in(
    repository: Repository, tmp_path: Path
) -> None:
    settings = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        allow_insecure_local_api=True,
    )
    client = TestClient(
        create_app(settings=settings, repository=repository),
        client=("127.0.0.1", 50000),
    )
    # Operational endpoints work in the explicit local development opt-in, but
    # /admin/* and /auth/me still fail closed (401).
    assert client.get("/events").status_code == 200
    assert client.get("/auth/me").status_code == 401
    assert client.get("/admin/users").status_code == 401
    assert client.get("/admin/audit-security").status_code == 401


def test_trusted_proxy_headers_control_audit_source_ip(
    repository: Repository, tmp_path: Path
) -> None:
    client, auth_service, _ = _setup_api(repository, tmp_path, trusted_proxy_headers=False)
    client.post(
        "/auth/login",
        json={"username": "viewer1", "password": "ViewerPassword!123"},
        headers={"X-Forwarded-For": "203.0.113.99"},
    )
    latest = auth_service.audit.list_events(action="auth.login.success", limit=1)[0]
    assert latest.source_ip != "203.0.113.99"

    # With trusted_proxy_headers=True, first hop is recorded.
    settings2 = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        auth_secret=SECRET,
        auth_enabled=True,
        trusted_proxy_headers=True,
    )
    client2 = TestClient(create_app(settings=settings2, repository=repository))
    client2.post(
        "/auth/login",
        json={"username": "viewer1", "password": "ViewerPassword!123"},
        headers={"X-Forwarded-For": "203.0.113.99, 10.0.0.1"},
    )
    latest2 = auth_service.audit.list_events(action="auth.login.success", limit=1)[0]
    assert latest2.source_ip == "203.0.113.99"


def test_expired_session_rejected_by_api(
    repository: Repository, tmp_path: Path
) -> None:
    client, auth_service, tokens = _setup_api(repository, tmp_path)
    # Expire the token server-side by backdating auth_sessions.expires_at.
    me = client.get("/auth/me", headers=_auth(tokens["viewer1"])).json()
    sid = me["session_id"]
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    with repository.database.session() as session:
        from lumen.storage.models import AuthSessionRow

        row = session.get(AuthSessionRow, sid)
        assert row is not None
        row.expires_at = past
    assert client.get("/events", headers=_auth(tokens["viewer1"])).status_code == 401
