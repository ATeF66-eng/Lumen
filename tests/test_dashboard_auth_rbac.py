"""Dashboard per-user authentication, session tampering, expiration, logout, and RBAC tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth import AuthorizationError, AuthService, Permission, Role
from lumen.config import get_settings
from lumen.dashboard.auth import (
    _AUTH_SESSION_KEY,
    _SESSION_TOKEN_KEY,
    clear_auth_context_cache,
    require_backend_permission,
)
from lumen.dashboard.runtime import _open_repository
from lumen.storage import Repository
from lumen.storage.models import AuthSessionRow
from tests.helpers import make_event, seed_run

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"
SECRET = "dashboard-test-signing-secret-at-least-32-chars-0001"


@pytest.fixture(autouse=True)
def _clean_dashboard_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.delenv("LUMEN_REQUIRE_DASHBOARD_AUTH", raising=False)
    monkeypatch.delenv("LUMEN_AUTH_DATABASE_URL", raising=False)
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()
    yield
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()


def _seed_auth_env(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AuthService:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.setenv("LUMEN_AUTH_SECRET", SECRET)
    get_settings.cache_clear()
    settings = get_settings()
    service = AuthService(repository.database, settings)
    service.bootstrap_admin(username="admin", password="AdminPassword!123")
    service.create_user(username="viewer1", password="ViewerPassword!123", role=Role.VIEWER)
    service.create_user(username="op1", password="OperatorPassword!123", role=Role.OPERATOR)
    service.create_user(username="eng1", password="EngineerPassword!123", role=Role.ENGINEER)
    return service


def _sign_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input(key="lumen_auth_username_input").input(username)
    at.text_input(key="lumen_auth_password_input").input(password)
    return at.button(key="lumen_auth_sign_in_btn").click().run(timeout=60)


def _all_text(at: AppTest) -> str:
    return " ".join(
        [
            *(el.value for el in at.html),
            *(el.value for el in at.subheader),
            *(el.value for el in at.markdown),
            *(el.value for el in at.caption),
            *(el.value for el in at.info),
            *(el.value for el in at.warning),
            *(el.value for el in at.error),
            *(el.value for el in at.success),
        ]
    )


@pytest.mark.parametrize(
    ("username", "password", "can_review"),
    [
        ("viewer1", "ViewerPassword!123", False),
        ("op1", "OperatorPassword!123", True),
        ("admin", "AdminPassword!123", True),
    ],
    ids=["viewer", "operator", "admin"],
)
def test_dashboard_audit_empty_state_by_permission(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    username: str,
    password: str,
    can_review: bool,
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()], recorded_ml=True)
    _seed_auth_env(repository, tmp_path, monkeypatch)

    at = _sign_in(AppTest.from_file(str(APP_PATH)).run(timeout=60), username, password)
    assert not at.exception
    assert "Overview" in _all_text(at)
    action = "Review" if can_review else "Inspect"
    assert at.button(key="overview_review_cta").label == f"{action} pending events (1)"

    at = at.switch_page("app_pages/events_review.py").run(timeout=60)
    assert not at.exception
    text = _all_text(at)
    assert "No review actions yet" in text
    assert ("This history is visible to read-only users." in text) is not can_review
    assert ("with a rationale to create the first audit entry." in text) is can_review
    assert any(button.key == "review_confirmed" for button in at.button) is can_review


@pytest.mark.parametrize(
    ("role", "username", "password"),
    [
        (Role.ENGINEER, "eng1", "EngineerPassword!123"),
        (Role.ADMIN, "admin", "AdminPassword!123"),
        (Role.OPERATOR, "op1", "OperatorPassword!123"),
        (Role.VIEWER, "viewer1", "ViewerPassword!123"),
    ],
    ids=[role.value for role in (Role.ENGINEER, Role.ADMIN, Role.OPERATOR, Role.VIEWER)],
)
def test_dashboard_technical_pipeline_details_are_engineer_only(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: Role,
    username: str,
    password: str,
) -> None:
    event = make_event()
    seed_run(repository, tmp_path / "run-1", [event], recorded_ml=True)
    _seed_auth_env(repository, tmp_path, monkeypatch)

    at = _sign_in(AppTest.from_file(str(APP_PATH)).run(timeout=60), username, password)
    at = at.switch_page("app_pages/events_review.py").run(timeout=60)
    assert not at.exception
    assert at.selectbox(key="event_selector").value == event.event_id
    technical = [
        expander for expander in at.expander if expander.label == "Technical & pipeline details"
    ]
    if role is Role.ENGINEER:
        (details,) = technical
        assert not details.proto.expanded
        (payload,) = details.json
        assert json.loads(payload.value)["Rule parameters"] == event.params
        assert list(at.main).index(details) > list(at.main).index(
            next(heading for heading in at.subheader if heading.value == "Audit history")
        )
    else:
        assert not technical
        assert not at.json


def test_dashboard_user_login_logout_and_tampering_rejected(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()], recorded_ml=True)
    service = _seed_auth_env(repository, tmp_path, monkeypatch)

    at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    assert not at.exception
    assert any(t.key == "lumen_auth_username_input" for t in at.text_input)

    # Tampering with legacy _AUTH_SESSION_KEY or forged role does NOT bypass login.
    at.session_state[_AUTH_SESSION_KEY] = True
    at.session_state["role"] = "admin"
    at = at.run(timeout=60)
    assert any(t.key == "lumen_auth_username_input" for t in at.text_input)

    # Tampering with forged token does NOT bypass login.
    at.session_state[_SESSION_TOKEN_KEY] = "lmn1.forged.token"
    at = at.run(timeout=60)
    assert any(t.key == "lumen_auth_username_input" for t in at.text_input)

    # Invalid login shows error.
    at = _sign_in(at, "op1", "WrongPassword!123")
    assert any("invalid username or password" in err.value for err in at.error)

    # Valid login creates server-side session and opens dashboard.
    at = _sign_in(at, "op1", "OperatorPassword!123")
    assert not at.exception
    assert _SESSION_TOKEN_KEY in at.session_state
    assert len(service.list_sessions()) == 1
    assert "Overview" in _all_text(at)

    # Logout revokes session server-side and returns to sign-in screen.
    at = at.sidebar.button(key="lumen_dashboard_sign_out").click().run(timeout=60)
    assert not at.exception
    assert service.list_sessions() == []
    assert any(t.key == "lumen_auth_username_input" for t in at.text_input)


def test_dashboard_expired_session_and_disabled_user_lose_access(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()], recorded_ml=True)
    service = _seed_auth_env(repository, tmp_path, monkeypatch)

    at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    at = _sign_in(at, "op1", "OperatorPassword!123")
    assert "Overview" in _all_text(at)

    # Expire the server-side session row.
    active = service.list_sessions()
    assert len(active) == 1
    past = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    with repository.database.session() as session:
        row = session.get(AuthSessionRow, active[0].session_id)
        assert row is not None
        row.expires_at = past

    # Next rerun immediately rejects expired session and forces login.
    at = at.run(timeout=60)
    assert any(t.key == "lumen_auth_username_input" for t in at.text_input)
    assert "Session ended" in _all_text(at)

    # Sign back in, then disable the user via admin service.
    at = _sign_in(at, "op1", "OperatorPassword!123")
    assert "Overview" in _all_text(at)
    op_user = service.get_user_by_username("op1")
    admin_ctx = service.authenticate_password(
        identifier="admin", password="AdminPassword!123"
    ).context
    assert op_user is not None
    service.set_user_active(op_user.user_id, is_active=False, actor=admin_ctx)

    # Next rerun forces disabled user out.
    at = at.run(timeout=60)
    assert any(t.key == "lumen_auth_username_input" for t in at.text_input)


def test_dashboard_rbac_page_access_and_actions_by_role(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event(event_id="ev-rbac")], recorded_ml=True)
    service = _seed_auth_env(repository, tmp_path, monkeypatch)
    monkeypatch.setenv("LUMEN_DEVELOPMENT_RAW_UPLOAD", "1")
    get_settings.cache_clear()

    # 1. Viewer: denied Upload & Run / Draw Zones even on direct URL navigation; Events & Review is read-only.
    at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    at = _sign_in(at, "viewer1", "ViewerPassword!123")
    at_upload = at.switch_page("app_pages/upload_run.py").run(timeout=60)
    assert "Access denied" in " ".join(e.value for e in at_upload.error)
    at_zones = at.switch_page("app_pages/draw_zones.py").run(timeout=60)
    assert "Access denied" in " ".join(e.value for e in at_zones.error)
    at_ev = at.switch_page("app_pages/events_review.py").run(timeout=60)
    assert not [b for b in at_ev.button if b.key == "review_confirmed"]
    assert "Read-only access" in _all_text(at_ev)

    # 2. Operator: can review events (attributed to user:op1), still denied Upload & Run.
    at2 = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    at2 = _sign_in(at2, "op1", "OperatorPassword!123")
    at2_upload = at2.switch_page("app_pages/upload_run.py").run(timeout=60)
    assert "Access denied" in " ".join(e.value for e in at2_upload.error)
    at2_ev = at2.switch_page("app_pages/events_review.py").run(timeout=60)
    note_area = next(ta for ta in at2_ev.text_area if ta.key.startswith("review_note_ev-rbac_"))
    note_area.input("Operator verified event.")
    at2_ev = next(b for b in at2_ev.button if b.key == "review_confirmed").click().run(timeout=60)
    assert not at2_ev.exception
    audit = repository.list_audit("ev-rbac")
    assert len(audit) == 1
    assert audit[0].actor == "user:op1"

    # 3. Engineer: can access Upload & Run & Draw Zones, CANNOT see Clear Database or Admin User panels.
    at3 = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    at3 = _sign_in(at3, "eng1", "EngineerPassword!123")
    at3_upload = at3.switch_page("app_pages/upload_run.py").run(timeout=60)
    assert not at3_upload.exception
    assert not [e for e in at3_upload.error if "Access denied" in e.value]
    assert not [b for b in at3_upload.button if b.key == "upload_clear_db_btn"]
    at3_settings = at3.switch_page("app_pages/settings_access.py").run(timeout=60)
    assert not [b for b in at3_settings.button if b.key == "admin_update_role_btn"]

    # 4. Admin: sees Clear Database and Admin User & Security Audit panels.
    at4 = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    at4 = _sign_in(at4, "admin", "AdminPassword!123")
    at4_upload = at4.switch_page("app_pages/upload_run.py").run(timeout=60)
    assert any(b.key == "upload_clear_db_btn" for b in at4_upload.button)
    at4_settings = at4.switch_page("app_pages/settings_access.py").run(timeout=60)
    assert any(b.key == "admin_update_role_btn" for b in at4_settings.button)
    assert "Security audit log" in _all_text(at4_settings)

    # Backend permission helper blocks unauthorized programmatic calls and logs audit denial.
    viewer_ctx = service.authenticate_password(
        identifier="viewer1", password="ViewerPassword!123"
    ).context
    with pytest.raises(AuthorizationError):
        require_backend_permission(viewer_ctx, Permission.EVENTS_REVIEW)
    denials = service.audit.list_events(action="authz.denied", outcome="denied")
    assert len(denials) >= 3
