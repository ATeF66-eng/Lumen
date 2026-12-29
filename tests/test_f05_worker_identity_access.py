"""Regression tests for F-05: field-level worker identity authorization across API and dashboard."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from lumen.api import create_app
from lumen.auth import AuthContext, AuthService, Permission, Role
from lumen.auth.rbac import PERMISSION_BY_ID
from lumen.auth.redaction import (
    RESTRICTED_WORKER_IDENTITY_MESSAGE,
    redact_audit_for_context,
    redact_event_for_context,
)
from lumen.config import Settings, get_settings
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.data import OVERVIEW_REVIEW_TARGET_KEY
from lumen.dashboard.runtime import _open_repository
from lumen.schemas import AuditEntry, ReviewStatus, WorkerIdentity
from lumen.storage import Repository
from lumen.storage.models import WorkerAliasRow
from tests.helpers import make_event, seed_run

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"
SECRET = "f05-test-signing-secret-at-least-32-characters-0001"

WORKER_1_NAME = "Sara Ali"
WORKER_2_NAME = "Omar Haddad"
CORRECTION_NOTE = "Omar Haddad wore wrong tag W-002"
REVIEW_NOTE = "Verified clip timing."
ALIAS_TEXT = "Station-Alias-77"
TAG_CODE_1 = 0
TAG_READS_1 = 17
TAG_CODE_2 = 1
TAG_READS_2 = 9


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
        "LUMEN_DASHBOARD_PASSWORD",
        "LUMEN_REQUIRE_DASHBOARD_AUTH",
        "LUMEN_AUTH_DATABASE_URL",
        "LUMEN_ALLOW_HEAD_BLUR_DISABLE",
    ):
        monkeypatch.delenv(var, raising=False)
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()
    yield
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()


def _seed_historical_worker_data(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    privacy_locked: bool,
) -> tuple[str, str]:
    """Seed tagged events, alias binding, worker correction, and review before applying lock mode."""
    # Allow seeding historical worker correction in unlocked state first.
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "1")
    get_settings.cache_clear()

    repository.workers.add(WORKER_1_NAME, employee_number="EMP-101", actor="admin")
    repository.workers.add(WORKER_2_NAME, employee_number="EMP-202", actor="admin")
    event_cam01 = make_event(
        event_id="event-tagged",
        camera_id="cam01",
        zone_id="zone-a",
        track_id=5,
        duration_s=4.0,
    ).model_copy(
        update={
            "worker": WorkerIdentity(
                worker_id="W-001",
                tag_code=TAG_CODE_1,
                tag_reads=TAG_READS_1,
            )
        }
    )
    event_cam02 = make_event(
        event_id="event-cam02",
        run_id="run-2",
        camera_id="cam02",
        zone_id="zone-b",
        track_id=8,
        duration_s=4.0,
    ).model_copy(
        update={
            "worker": WorkerIdentity(
                worker_id="W-002",
                tag_code=TAG_CODE_2,
                tag_reads=TAG_READS_2,
            )
        }
    )
    seed_run(
        repository,
        tmp_path / "run-1",
        [event_cam01],
        run_id="run-1",
        camera_id="cam01",
        recorded_ml=True,
    )
    seed_run(
        repository,
        tmp_path / "run-2",
        [event_cam02],
        run_id="run-2",
        camera_id="cam02",
        recorded_ml=True,
    )
    with repository.database.session() as session:
        session.add(
            WorkerAliasRow(
                run_id="run-1",
                camera_id="cam01",
                track_id=5,
                alias=ALIAS_TEXT,
                updated_by="admin",
                updated_at=datetime.now(UTC).isoformat(),
            )
        )
        session.commit()

    repository.correct_event_worker(
        "event-tagged",
        "W-002",
        note=CORRECTION_NOTE,
        actor="admin",
    )
    repository.review_event(
        "event-tagged",
        ReviewStatus.CONFIRMED,
        note=REVIEW_NOTE,
        actor="op1",
    )

    # Apply requested privacy_locked state after historical data is persisted.
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0" if privacy_locked else "1")
    get_settings.cache_clear()
    assert get_settings().privacy_locked is privacy_locked
    return "event-tagged", "event-cam02"


def _setup_api_env(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    privacy_locked: bool,
) -> tuple[TestClient, AuthService, dict[str, str]]:
    _seed_historical_worker_data(repository, tmp_path, monkeypatch, privacy_locked=privacy_locked)
    monkeypatch.setenv("LUMEN_VIEWER_API_KEY", "legacy-viewer-key-0001")
    monkeypatch.setenv("LUMEN_REVIEWER_API_KEY", "legacy-reviewer-key-0002")
    monkeypatch.setenv("LUMEN_ADMIN_API_KEY", "legacy-admin-key-0003")

    settings = Settings(
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        auth_secret=SECRET,
        auth_enabled=True,
        allow_head_blur_disable="0" if privacy_locked else "1",
        viewer_api_key="legacy-viewer-key-0001",
        reviewer_api_key="legacy-reviewer-key-0002",
        admin_api_key="legacy-admin-key-0003",
    )
    assert settings.privacy_locked is privacy_locked
    auth_service = AuthService(repository.database, settings)
    admin = auth_service.bootstrap_admin(username="admin", password="AdminPassword!123")
    assert admin is not None
    auth_service.create_user(username="viewer1", password="ViewerPassword!123", role=Role.VIEWER)
    auth_service.create_user(username="op1", password="OperatorPassword!123", role=Role.OPERATOR)
    reviewer = auth_service.create_user(
        username="reviewer1", password="ReviewerPassword!123", role=Role.REVIEWER
    )
    admin_ctx = AuthContext(
        is_authenticated=True,
        auth_method="session",
        user_id=admin.user_id,
        username="admin",
        display_name="Admin",
        actor_label="admin",
        role=Role.ADMIN,
        permissions=frozenset(Permission),
    )
    auth_service.set_camera_grants(reviewer.user_id, ["cam01"], actor=admin_ctx)
    app = create_app(settings=settings, repository=repository, auth_service=auth_service)
    client = TestClient(app)

    tokens: dict[str, str] = {}
    for uname, pw in (
        ("admin", "AdminPassword!123"),
        ("viewer1", "ViewerPassword!123"),
        ("op1", "OperatorPassword!123"),
        ("reviewer1", "ReviewerPassword!123"),
    ):
        res = client.post("/auth/login", json={"username": uname, "password": pw})
        assert res.status_code == 200
        tokens[uname] = res.json()["access_token"]

    _, events_only_key = auth_service.create_api_key(
        user_id=admin.user_id,
        name="events-only",
        scopes=[Permission.EVENTS_READ],
        actor=admin_ctx,
    )
    _, review_only_key = auth_service.create_api_key(
        user_id=admin.user_id,
        name="review-only",
        scopes=[Permission.EVENTS_REVIEW],
        actor=admin_ctx,
    )
    _, events_and_workers_key = auth_service.create_api_key(
        user_id=admin.user_id,
        name="events-and-workers",
        scopes=[Permission.EVENTS_READ, Permission.WORKERS_READ],
        actor=admin_ctx,
    )
    tokens["key_events_only"] = events_only_key
    tokens["key_review_only"] = review_only_key
    tokens["key_events_and_workers"] = events_and_workers_key
    return client, auth_service, tokens


def _assert_no_worker_identity_leak(serialized: str) -> None:
    for forbidden in (
        "W-001",
        "W-002",
        "tag_code",
        "tag_reads",
        "worker_id",
        WORKER_1_NAME,
        WORKER_2_NAME,
        "EMP-101",
        "EMP-202",
        ALIAS_TEXT,
        CORRECTION_NOTE,
    ):
        assert forbidden not in serialized, f"leaked {forbidden!r} in {serialized}"


def _setup_dashboard_env(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    privacy_locked: bool,
) -> AuthService:
    _seed_historical_worker_data(repository, tmp_path, monkeypatch, privacy_locked=privacy_locked)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.setenv("LUMEN_AUTH_SECRET", SECRET)
    monkeypatch.setenv("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "0" if privacy_locked else "1")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.privacy_locked is privacy_locked
    service = AuthService(repository.database, settings)
    service.bootstrap_admin(username="admin", password="AdminPassword!123")
    service.create_user(username="viewer1", password="ViewerPassword!123", role=Role.VIEWER)
    service.create_user(username="op1", password="OperatorPassword!123", role=Role.OPERATOR)
    return service


def _sign_in(at: AppTest, username: str, password: str) -> AppTest:
    at.text_input(key="lumen_auth_username_input").input(username)
    at.text_input(key="lumen_auth_password_input").input(password)
    return at.button(key="lumen_auth_sign_in_btn").click().run(timeout=60)


def _all_rendered_text(at: AppTest) -> str:
    parts = [
        *(str(el.value) for el in at.html),
        *(str(el.value) for el in at.subheader),
        *(str(el.value) for el in at.markdown),
        *(str(el.value) for el in at.caption),
        *(str(el.value) for el in at.info),
        *(str(el.value) for el in at.warning),
        *(str(el.value) for el in at.error),
        *(str(el.value) for el in at.success),
        *(str(el.value) for el in at.text),
    ]
    for df in at.dataframe:
        parts.append(df.value.to_string())
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# API regression tests (both privacy_locked modes, session + API keys)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("privacy_locked", [False, True], ids=["unlocked", "locked"])
def test_api_redacts_worker_identity_without_workers_read(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    privacy_locked: bool,
) -> None:
    client, _, tokens = _setup_api_env(
        repository, tmp_path, monkeypatch, privacy_locked=privacy_locked
    )

    unauthorized_headers = [
        ("session-viewer", {"Authorization": f"Bearer {tokens['viewer1']}"}),
        ("legacy-viewer-key", {"X-API-Key": "legacy-viewer-key-0001"}),
        ("db-key-events-only", {"X-API-Key": tokens["key_events_only"]}),
    ]
    for label, headers in unauthorized_headers:
        res_list = client.get("/events", headers=headers)
        assert res_list.status_code == 200, label
        list_body = res_list.json()
        assert list_body["total"] == 2
        for item in list_body["items"]:
            assert item["worker"] is None, label
            assert item["camera_id"] in {"cam01", "cam02"}
            assert item["event_type"] is not None
        _assert_no_worker_identity_leak(json.dumps(list_body))

        res_one = client.get("/events/event-tagged", headers=headers)
        assert res_one.status_code == 200, label
        one_body = res_one.json()
        assert one_body["worker"] is None, label
        assert one_body["event_id"] == "event-tagged"
        assert one_body["review_status"] == "confirmed"
        _assert_no_worker_identity_leak(json.dumps(one_body))

        res_audit = client.get("/events/event-tagged/audit", headers=headers)
        assert res_audit.status_code == 200, label
        audit_body = res_audit.json()
        _assert_no_worker_identity_leak(json.dumps(audit_body))
        corrections = [entry for entry in audit_body if entry["action"] == "worker_correct"]
        reviews = [entry for entry in audit_body if entry["action"] == "review"]
        assert len(corrections) == 1, label
        assert corrections[0]["previous_value"] is None
        assert corrections[0]["new_value"] is None
        assert corrections[0]["note"] is None
        assert len(reviews) == 1, label
        assert reviews[0]["new_value"]["review_status"] == "confirmed"
        assert reviews[0]["note"] == REVIEW_NOTE

    # Review-only DB API key: PATCH /events/{id}/review must also redact event.worker.
    res_patch = client.patch(
        "/events/event-tagged/review",
        json={"review_status": "uncertain", "note": "Need closer review."},
        headers={"X-API-Key": tokens["key_review_only"]},
    )
    assert res_patch.status_code == 200
    patch_body = res_patch.json()
    assert patch_body["event"]["worker"] is None
    assert patch_body["event"]["review_status"] == "uncertain"
    _assert_no_worker_identity_leak(json.dumps(patch_body))

    # Persisted database rows must remain completely intact (no mutation on read/redaction).
    stored_event = repository.get_event("event-tagged")
    assert stored_event is not None and stored_event.worker is not None
    assert stored_event.worker.worker_id == "W-001"
    assert stored_event.worker.tag_code == TAG_CODE_1
    assert stored_event.worker.tag_reads == TAG_READS_1
    linked = repository.get_event_worker("event-tagged")
    assert linked is not None and linked.worker_id == "W-002"
    stored_correction = next(
        entry for entry in repository.list_audit("event-tagged") if entry.action == "worker_correct"
    )
    assert stored_correction.previous_value == {"worker_id": "W-001"}
    assert stored_correction.new_value == {"worker_id": "W-002"}
    assert stored_correction.note == CORRECTION_NOTE


@pytest.mark.parametrize("privacy_locked", [False, True], ids=["unlocked", "locked"])
def test_api_preserves_worker_identity_for_authorized_and_camera_scoped_callers(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    privacy_locked: bool,
) -> None:
    client, _, tokens = _setup_api_env(
        repository, tmp_path, monkeypatch, privacy_locked=privacy_locked
    )

    authorized_headers = [
        ("session-operator", {"Authorization": f"Bearer {tokens['op1']}"}),
        ("session-admin", {"Authorization": f"Bearer {tokens['admin']}"}),
        ("legacy-reviewer-key", {"X-API-Key": "legacy-reviewer-key-0002"}),
        ("legacy-admin-key", {"X-API-Key": "legacy-admin-key-0003"}),
        ("db-key-events-and-workers", {"X-API-Key": tokens["key_events_and_workers"]}),
    ]
    for label, headers in authorized_headers:
        res_list = client.get("/events", headers=headers)
        assert res_list.status_code == 200, label
        by_id = {item["event_id"]: item for item in res_list.json()["items"]}
        assert by_id["event-tagged"]["worker"]["worker_id"] == "W-001", label
        assert by_id["event-tagged"]["worker"]["tag_code"] == TAG_CODE_1, label
        assert by_id["event-tagged"]["worker"]["tag_reads"] == TAG_READS_1, label

        res_one = client.get("/events/event-tagged", headers=headers)
        assert res_one.status_code == 200, label
        assert res_one.json()["worker"]["worker_id"] == "W-001", label
        assert res_one.json()["worker"]["tag_code"] == TAG_CODE_1, label
        assert res_one.json()["worker"]["tag_reads"] == TAG_READS_1, label

        res_audit = client.get("/events/event-tagged/audit", headers=headers)
        assert res_audit.status_code == 200, label
        correction = next(
            entry for entry in res_audit.json() if entry["action"] == "worker_correct"
        )
        assert correction["previous_value"] == {"worker_id": "W-001"}, label
        assert correction["new_value"] == {"worker_id": "W-002"}, label
        assert correction["note"] == CORRECTION_NOTE, label

    # Camera-scoped REVIEWER (has WORKERS_READ, granted cam01 only):
    reviewer_headers = {"Authorization": f"Bearer {tokens['reviewer1']}"}
    res_scoped_list = client.get("/events", headers=reviewer_headers)
    assert res_scoped_list.status_code == 200
    scoped_ids = [item["event_id"] for item in res_scoped_list.json()["items"]]
    assert scoped_ids == ["event-tagged"]
    assert res_scoped_list.json()["items"][0]["worker"]["worker_id"] == "W-001"
    assert client.get("/events/event-cam02", headers=reviewer_headers).status_code == 404
    assert client.get("/events/event-cam02/audit", headers=reviewer_headers).status_code == 404


def test_redaction_helpers_sanitize_all_worker_actions_without_mutation() -> None:
    viewer_ctx = AuthContext(
        is_authenticated=True,
        auth_method="bearer",
        user_id="u-viewer",
        username="viewer1",
        display_name="Viewer",
        actor_label="viewer1",
        role=Role.VIEWER,
        permissions=frozenset({Permission.EVENTS_READ}),
    )
    now = datetime.now(UTC)

    # Event helper returns copy without mutating original.
    event = make_event().model_copy(
        update={"worker": WorkerIdentity(worker_id="W-001", tag_code=3, tag_reads=11)}
    )
    redacted_event = redact_event_for_context(event, viewer_ctx)
    assert redacted_event.worker is None
    assert event.worker is not None and event.worker.worker_id == "W-001"

    # Every worker lifecycle/correction action is stripped.
    for action, payload in (
        ("worker_add", {"worker_id": "W-001", "tag_code": 0}),
        ("worker_tag", {"worker_id": "W-001", "tag_code": 2}),
        ("worker_active", {"worker_id": "W-001", "active": False}),
        ("worker_erase", {"worker_id": "W-001", "unlinked_events": 4}),
        ("worker_correct", {"worker_id": "W-002"}),
    ):
        entry = AuditEntry(
            audit_id=1,
            action=action,
            previous_value={"worker_id": "W-001"},
            new_value=payload,
            note="Changed W-001 to W-002",
            actor="admin",
            created_at=now,
        )
        redacted = redact_audit_for_context(entry, viewer_ctx)
        assert redacted.previous_value is None
        assert redacted.new_value is None
        assert redacted.note is None
        assert entry.previous_value == {"worker_id": "W-001"}
        assert entry.new_value == payload

    # Unexpected nested restricted keys inside a non-worker action are removed cleanly.
    mixed_entry = AuditEntry(
        audit_id=2,
        action="review",
        previous_value={"review_status": "pending", "nested": {"worker_id": "W-001", "tag_code": 9}},
        new_value={
            "review_status": "confirmed",
            "items": [{"alias": ALIAS_TEXT, "tag_reads": 5, "ok": True}],
            "name": WORKER_1_NAME,
            "employee_number": "EMP-101",
        },
        note=REVIEW_NOTE,
        actor="op1",
        created_at=now,
    )
    redacted_mixed = redact_audit_for_context(mixed_entry, viewer_ctx)
    assert redacted_mixed.previous_value == {"review_status": "pending", "nested": {}}
    assert redacted_mixed.new_value == {"review_status": "confirmed", "items": [{"ok": True}]}
    assert redacted_mixed.note == REVIEW_NOTE
    assert mixed_entry.new_value["name"] == WORKER_1_NAME

    # Purge audit payload stays untouched.
    purge_entry = AuditEntry(
        audit_id=3,
        action="purge",
        previous_value=None,
        new_value={"events": 5, "older_than_days": 30},
        note="Retention sweep",
        actor="admin",
        created_at=now,
    )
    assert redact_audit_for_context(purge_entry, viewer_ctx) == purge_entry


# ---------------------------------------------------------------------------
# Dashboard regression tests (both privacy_locked modes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("privacy_locked", [False, True], ids=["unlocked", "locked"])
def test_dashboard_viewer_cannot_see_worker_identity_or_trigger_fetches(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    privacy_locked: bool,
) -> None:
    _setup_dashboard_env(repository, tmp_path, monkeypatch, privacy_locked=privacy_locked)

    with (
        patch.object(repository.workers, "list", wraps=repository.workers.list) as spy_workers_list,
        patch.object(repository, "get_event_worker", wraps=repository.get_event_worker) as spy_link,
        patch.object(repository, "get_worker_alias", wraps=repository.get_worker_alias) as spy_alias,
        patch(
            "lumen.dashboard.runtime._open_repository",
            return_value=repository,
        ),
    ):
        at = _sign_in(AppTest.from_file(str(APP_PATH)).run(timeout=60), "viewer1", "ViewerPassword!123")
        assert not at.exception
        at.session_state[OVERVIEW_REVIEW_TARGET_KEY] = ("run-1", "event-tagged")
        at = at.switch_page("app_pages/events_review.py").run(timeout=60)
        assert not at.exception
        assert spy_workers_list.call_count == 0
        assert spy_link.call_count == 0
        assert spy_alias.call_count == 0

        rendered = _all_rendered_text(at)
        assert RESTRICTED_WORKER_IDENTITY_MESSAGE in rendered
        assert REVIEW_NOTE in rendered
        assert "confirmed" in rendered
        for forbidden in (
            "W-001",
            "W-002",
            WORKER_1_NAME,
            WORKER_2_NAME,
            f"{TAG_READS_1} readings",
            "Set by reviewer",
            "No tag was read",
            ALIAS_TEXT,
            CORRECTION_NOTE,
            "Unknown",
        ):
            assert forbidden not in rendered, f"leaked {forbidden!r} on events_review.py"
        assert not any(exp.label == "Correct the worker" for exp in at.expander)

        # Settings & Access global audit trail must also redact worker_* rows and notes.
        at = at.switch_page("app_pages/settings_access.py").run(timeout=60)
        assert not at.exception
        settings_text = _all_rendered_text(at)
        assert RESTRICTED_WORKER_IDENTITY_MESSAGE in settings_text
        assert REVIEW_NOTE in settings_text
        assert "Other roles see only the ID." not in settings_text
        for forbidden in (
            "W-001",
            "W-002",
            WORKER_1_NAME,
            WORKER_2_NAME,
            CORRECTION_NOTE,
        ):
            assert forbidden not in settings_text, f"leaked {forbidden!r} on settings_access.py"

    assert "Other roles see only the ID." not in PERMISSION_BY_ID[Permission.WORKERS_READ].description


@pytest.mark.parametrize("privacy_locked", [False, True], ids=["unlocked", "locked"])
def test_dashboard_authorized_operator_retains_worker_identity_view(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    privacy_locked: bool,
) -> None:
    _setup_dashboard_env(repository, tmp_path, monkeypatch, privacy_locked=privacy_locked)

    at = _sign_in(AppTest.from_file(str(APP_PATH)).run(timeout=60), "op1", "OperatorPassword!123")
    assert not at.exception
    at.session_state[OVERVIEW_REVIEW_TARGET_KEY] = ("run-1", "event-tagged")
    at = at.switch_page("app_pages/events_review.py").run(timeout=60)
    assert not at.exception

    rendered = _all_rendered_text(at)
    assert "W-002" in rendered
    assert WORKER_2_NAME in rendered
    assert "W-001" in rendered
    assert ALIAS_TEXT in rendered
    assert CORRECTION_NOTE in rendered
    assert REVIEW_NOTE in rendered


@pytest.mark.parametrize("privacy_locked", [False, True], ids=["unlocked", "locked"])
def test_dashboard_review_works_with_events_review_without_workers_read(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    privacy_locked: bool,
) -> None:
    _setup_dashboard_env(repository, tmp_path, monkeypatch, privacy_locked=privacy_locked)

    review_only_ctx = AuthContext(
        is_authenticated=True,
        auth_method="session",
        user_id="u-review-only",
        username="reviewer_no_workers",
        display_name="Reviewer No Workers",
        actor_label="reviewer_no_workers",
        role=Role.OPERATOR,
        permissions=frozenset({Permission.EVENTS_READ, Permission.EVENTS_REVIEW}),
    )
    pages_dir = ROOT / "src" / "lumen" / "dashboard" / "app_pages"

    with (
        patch("lumen.dashboard.auth.require_dashboard_access", return_value=review_only_ctx),
        patch("lumen.dashboard.auth.current_auth_context", return_value=review_only_ctx),
        patch("lumen.dashboard.runtime._open_repository", return_value=repository),
        patch.object(repository.workers, "list", wraps=repository.workers.list) as spy_workers_list,
        patch.object(repository, "get_event_worker", wraps=repository.get_event_worker) as spy_link,
        patch.object(repository, "get_worker_alias", wraps=repository.get_worker_alias) as spy_alias,
    ):
        at = AppTest.from_file(str(pages_dir / "events_review.py"), default_timeout=30)
        at.session_state[OVERVIEW_REVIEW_TARGET_KEY] = ("run-1", "event-tagged")
        at = at.run(timeout=60)
        assert not at.exception
        assert spy_workers_list.call_count == 0
        assert spy_link.call_count == 0
        assert spy_alias.call_count == 0

        rendered = _all_rendered_text(at)
        assert RESTRICTED_WORKER_IDENTITY_MESSAGE in rendered
        for forbidden in ("W-001", "W-002", WORKER_1_NAME, WORKER_2_NAME, ALIAS_TEXT, CORRECTION_NOTE):
            assert forbidden not in rendered

        note_box = next(
            el for el in at.text_area if el.key.startswith("review_note_event-tagged_")
        )
        note_box.input("Review without worker access.")
        at = at.button(key="review_uncertain").click().run(timeout=60)
        assert not at.exception

    updated = repository.get_event("event-tagged")
    assert updated is not None and updated.review_status is ReviewStatus.UNCERTAIN
