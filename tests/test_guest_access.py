"""Guests get the product trial and nothing about the site, whichever way they ask."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.testclient import TestClient as MediaClient
from streamlit.testing.v1 import AppTest

from lumen.api.app import create_app
from lumen.auth.rbac import PERMISSION_REGISTRY, Permission, Role, has_permission, parse_role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import (
    app as dashboard_app,
)
from lumen.dashboard import (
    camera_wall_media,
    evidence_media,
    guest_admin,
    guest_camera,
    live_media,
    usb_media,
)
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.registry import (
    DEMO_PAGES,
    PAGES,
    TOOL_PAGES,
    permission_for_page,
)
from lumen.dashboard.runtime import _open_repository
from lumen.dashboard.usb_session import CameraSession
from tests.helpers import make_event, seed_run

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
PASSWORD = "A long password for tests only"
GUEST_ONLY = {Permission.LIVE_OWN_CAMERA}


@pytest.fixture
def site(repository, tmp_path, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(tmp_path / "outputs"), "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_AUTH_SECRET": "guest-access-signing-value-0001-abcdefgh",
        "LUMEN_DASHBOARD_USB_CAMERA": "true",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.delenv("LUMEN_AUTH_DATABASE_URL", raising=False)
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()
    monkeypatch.setattr(guest_camera, "_enabled", True)
    monkeypatch.setattr(guest_camera, "_grants", {})
    monkeypatch.setattr(guest_camera, "_service", None)
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)
    for role in (Role.GUEST, Role.VIEWER, Role.OPERATOR, Role.ENGINEER):
        service.create_user(username=role.value, password=PASSWORD, role=role)
    reviewer = service.create_user(username="reviewer", password=PASSWORD, role=Role.REVIEWER)
    service.set_camera_grants(reviewer.user_id, ["cam01"], actor=_cli_actor())
    seed_run(repository, tmp_path / "outputs" / "run-1", [make_event()], recorded_ml=True)

    def token(username: str) -> str:
        return service.authenticate_password(identifier=username, password=PASSWORD).token

    yield SimpleNamespace(service=service, token=token, repository=repository, path=tmp_path)
    clear_auth_context_cache()
    _open_repository.clear()
    get_settings.cache_clear()


def sign_in(username: str) -> AppTest:
    at = AppTest.from_file(str(APP)).run(timeout=60)
    at.text_input(key="lumen_auth_username_input").input(username)
    at.text_input(key="lumen_auth_password_input").input(PASSWORD)
    return at.button(key="lumen_auth_sign_in_btn").click().run(timeout=60)


def text(at: AppTest) -> str:
    groups = (at.html, at.subheader, at.markdown, at.caption, at.info, at.warning, at.error, at.title)
    values = [item.value for group in groups for item in group]
    return " ".join(value for value in values if "<style>" not in value and "<script>" not in value)


# ---------- The permission table ----------


def test_guests_have_exactly_one_permission() -> None:
    assert {item for item in Permission if has_permission(Role.GUEST, item)} == GUEST_ONLY
    assert parse_role(" Guest ") is Role.GUEST


def test_the_agreed_table() -> None:
    rows = {
        #                             guest  viewer operator engineer admin
        Permission.LIVE_OWN_CAMERA: (True, True, True, True, True),
        Permission.LIVE_WATCH: (False, False, True, True, True),
        Permission.RUNS_READ: (False, True, True, True, True),
        Permission.EVENTS_READ: (False, True, True, True, True),
        Permission.MODELS_MANAGE: (False, False, False, True, True),
        Permission.USERS_WRITE: (False, False, False, False, True),
        Permission.GUESTS_MANAGE: (False, False, False, False, True),
        Permission.ALERTS_MANAGE: (False, False, False, False, True),
        Permission.SETTINGS_READ: (False, True, True, True, True),
    }
    roles = (Role.GUEST, Role.VIEWER, Role.OPERATOR, Role.ENGINEER, Role.ADMIN)
    for permission, expected in rows.items():
        assert tuple(has_permission(role, permission) for role in roles) == expected, permission


def test_reviewers_did_not_gain_anything() -> None:
    assert {item for item in Permission if has_permission(Role.REVIEWER, item)} == {
        Permission.RUNS_READ, Permission.EVENTS_READ, Permission.EVENTS_REVIEW, Permission.LIVE_WATCH,
        Permission.ASSISTANT_USE, Permission.WORKERS_READ,
    }


def test_the_registry_names_each_media_route_once_per_permission() -> None:
    routes = {
        "live/{": Permission.LIVE_WATCH, "usb-camera/{": Permission.LIVE_WATCH,
        "guest-camera/{": Permission.LIVE_OWN_CAMERA, "camera-wall/{": Permission.RUNS_READ,
    }
    for route, permission in routes.items():
        assert [spec.permission for spec in PERMISSION_REGISTRY
                if any(f"/_lumen/{route}" in item for item in spec.api_operations)] == [permission]


# ---------- Pages ----------


def test_a_guest_sees_only_the_trial(site, monkeypatch) -> None:
    at = sign_in("guest")
    assert not at.exception
    page = text(at)
    assert "Live AI Detection" in page
    assert "does not save your images" in page
    assert any('id="lumen-guest-camera"' in item.value for item in at.html)
    for word in ("Repository status", "Persisted runs", "Overview", "run-1", "cam01", "Database"):
        assert word not in page
    assert not at.sidebar.children


def test_a_guest_page_never_opens_the_repository(site, monkeypatch) -> None:
    from lumen.dashboard import runtime

    monkeypatch.setattr(runtime, "load_repository", lambda: pytest.fail("opened the repository"))
    monkeypatch.setattr(type(site.repository), "list_runs", lambda *_, **__: pytest.fail("read runs"))
    at = sign_in("guest")
    assert not at.exception
    assert "Live AI Detection" in text(at)


def test_the_guest_navigation_has_one_page(site, monkeypatch) -> None:
    monkeypatch.setattr(dashboard_app, "_to_st_page", lambda page, **_: page.slug)
    context = site.service.validate_session_token(site.token("guest"))
    groups = dashboard_app.build_navigation(public_demo=False, auth_context=context)
    assert groups == {"Product trial": ["try-lumen"]}
    viewer = site.service.validate_session_token(site.token("viewer"))
    groups = dashboard_app.build_navigation(public_demo=False, auth_context=viewer)
    assert groups["Product trial"] == ["try-lumen"]
    assert "overview" in groups["Core Operations"]
    reviewer = site.service.validate_session_token(site.token("reviewer"))
    groups = dashboard_app.build_navigation(public_demo=False, auth_context=reviewer)
    assert groups == {"Camera & review": ["live-monitoring", "events-review"]}


@pytest.mark.parametrize(
    "page", [*PAGES, *TOOL_PAGES, *DEMO_PAGES], ids=lambda page: page.slug,
)
def test_a_site_page_refuses_a_guest_even_when_it_runs(site, page) -> None:
    """The navigation leaves these pages out. This runs each one anyway."""
    assert not has_permission(Role.GUEST, permission_for_page(page.slug))
    at = AppTest.from_file(str(APP.parent / "app_pages" / f"{page.module_name}.py"))
    at.session_state["_lumen_dashboard_session_token"] = site.token("guest")
    at.run(timeout=60)
    assert not at.exception
    assert "Access denied" in " ".join(item.value for item in at.error)
    body = text(at)
    assert "run-1" not in body
    assert not any("lumen-live-camera" in item.value and "data-proof" in item.value for item in at.html)


def test_the_repository_itself_refuses_a_guest(site) -> None:
    at = AppTest.from_string(
        "from lumen.dashboard.auth import enforce_dashboard_auth\n"
        "from lumen.dashboard.runtime import load_repository\n"
        "import streamlit as st\n"
        "enforce_dashboard_auth()\n"
        "st.write(f'{len(load_repository().list_runs())} runs')\n"
    )
    at.session_state["_lumen_dashboard_session_token"] = site.token("guest")
    at.run(timeout=60)
    assert "cannot open site data" in at.error[0].value
    assert not at.markdown
    at.session_state["_lumen_dashboard_session_token"] = site.token("viewer")
    at.run(timeout=60)
    assert at.markdown[0].value == "1 runs"


@pytest.mark.parametrize("name", ["viewer", "operator", "engineer", "admin"])
def test_other_accounts_keep_the_site_and_can_open_the_trial(site, name) -> None:
    at = sign_in(name)
    assert not at.exception
    assert "Overview" in text(at)
    at.switch_page("app_pages/try_lumen.py").run(timeout=60)
    assert any('id="lumen-guest-camera"' in item.value for item in at.html)
    assert not at.error


def test_a_reviewer_has_no_trial(site) -> None:
    at = AppTest.from_file(str(APP.parent / "app_pages" / "try_lumen.py"))
    at.session_state["_lumen_dashboard_session_token"] = site.token("reviewer")
    at.run(timeout=60)
    assert "Access denied" in at.error[0].value


def test_administrators_can_create_a_guest(site) -> None:
    at = sign_in("admin").switch_page("app_pages/settings_access.py").run(timeout=60)
    role = at.selectbox(key="admin_create_role")
    assert role.value == "viewer"  # The new role is never chosen by accident.
    at.text_input(key="admin_create_username").input("friend")
    at.text_input(key="admin_create_password").input(PASSWORD)
    role.select("guest")
    at.button(key="admin_create_user_btn").click().run(timeout=60)
    assert not at.exception
    assert site.service.get_user_by_username("friend").role is Role.GUEST


# ---------- The API ----------


def test_every_api_operation_refuses_a_guest(site) -> None:
    application = create_app(
        settings=get_settings(), repository=site.repository, auth_service=site.service
    )
    client = TestClient(application, raise_server_exceptions=False)
    headers = {"Authorization": f"Bearer {site.token('guest')}"}
    own_account = {
        "/health", "/auth/login", "/auth/logout", "/auth/me", "/auth/password", "/auth/sessions",
        "/auth/sessions/{session_id}/revoke", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc",
    }
    tested = 0
    for route in application.routes:
        if not isinstance(route, APIRoute) or route.path in own_account:
            continue
        for method in route.methods:
            path = route.path.replace("{", "").replace("}", "")
            answer = client.request(method, path, headers=headers, json={})
            assert answer.status_code == 403, (method, route.path, answer.status_code)
            tested += 1
    assert tested > 15
    assert client.get("/auth/me", headers=headers).json()["role"] == "guest"


# ---------- Media ----------


@pytest.mark.parametrize(("name", "camera", "expected"), [
    ("guest", "cam01", 403), ("viewer", "cam01", 403), ("operator", "cam01", 204),
    ("engineer", "cam02", 204), ("admin", "cam01", 204), ("reviewer", "cam01", 204),
    ("reviewer", "cam02", 403),
])
def test_both_live_streams_ask_for_the_same_permission(site, name, camera, expected) -> None:
    token = site.token(name)
    later = live_media.monotonic() + 60
    assert live_media._authorization(live_media.Grant(token, later, camera)) == expected
    session = CameraSession()
    session.preview = SimpleNamespace(camera_id=camera)
    assert usb_media._authorization(usb_media._Grant(token, later, session)) == expected


@pytest.mark.parametrize("method", ["GET", "POST", "HEAD"])
def test_a_grant_from_better_times_is_worth_nothing(site, monkeypatch, method) -> None:
    """The address and proof still exist, but the account became a Guest."""
    monkeypatch.setattr(live_media, "live_media_configuration_issue", lambda: None)
    monkeypatch.setattr(live_media, "_enabled", True)
    monkeypatch.setenv("LUMEN_LIVE_STREAM_UPSTREAM_TOKEN", "upstream-value-for-tests")
    get_settings.cache_clear()
    monkeypatch.setattr(usb_media, "_enabled", True)
    token = site.token("guest")
    routes = [
        (live_media.enable_live_media_route(), live_media.issue_live_media(token), live_media._COOKIE),
        (usb_media.enable_usb_media_route(), usb_media.issue_usb_media(token, CameraSession()),
         usb_media._COOKIE),
    ]
    for route, (url, proof), cookie in routes:
        client = MediaClient(Starlette(routes=[route]))
        headers = (
            {"Authorization": f"Bearer {proof}"} if method == "POST" else {"Cookie": f"{cookie}={proof}"}
        )
        answer = client.request(method, url, headers=headers)
        assert (answer.status_code, answer.content) == (403, b"")
        assert answer.headers["cache-control"] == "no-store"


def test_recordings_and_evidence_refuse_a_guest(site) -> None:
    token = site.token("guest")
    assert camera_wall_media.media_session_status(token) == 403
    assert camera_wall_media.media_session_status(token, Permission.EVENTS_READ) == 403
    clip = site.path / "outputs" / "run-1" / "clip.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"private bytes")
    client = MediaClient(Starlette(routes=evidence_media.evidence_media_routes()), base_url="https://site")
    exchange, url, proof = evidence_media._issue_asset(
        evidence_media._Asset(clip, "video/mp4", Permission.EVENTS_READ, "cam01"), token
    )
    assert client.post(exchange, headers={"Authorization": f"Bearer {proof}"}).status_code == 403
    for method in ("GET", "HEAD"):
        answer = client.request(method, url, headers={"Cookie": f"{evidence_media._COOKIE}={proof}"})
        assert (answer.status_code, answer.content) == (403, b"")


def test_a_long_download_stops_after_access_ends(tmp_path, monkeypatch) -> None:
    path = tmp_path / "long.mp4"
    path.write_bytes(bytes(600_000))
    monkeypatch.setattr(camera_wall_media, "RECHECK_SECONDS", 0.0)
    answers = iter([204, 204, 401])

    async def serve(scope, receive, send):
        await camera_wall_media.PrivateMediaResponse(path, "video/mp4", lambda: next(answers))(
            scope, receive, send
        )

    received = bytearray()

    async def collect() -> None:
        async def send(message):
            received.extend(message.get("body", b""))

        async def receive():
            import anyio

            await anyio.sleep(30)

        await serve(
            {"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b"",
             "asgi": {"spec_version": "2.4"}}, receive, send,
        )

    import anyio

    anyio.run(collect)
    assert 0 < len(received) < 600_000


# ---------- Administration ----------


def test_the_admin_section(site, monkeypatch) -> None:
    at = sign_in("admin").switch_page("app_pages/settings_access.py").run(timeout=60)
    assert not at.exception
    assert "You never see their pictures" in text(at)
    at.button(key="guest_pause").click().run(timeout=60)
    assert guest_camera.guest_service().desk.paused
    at.number_input(key="guest_minutes").set_value(5)
    at.toggle(key="guest_during_live").set_value(True)
    at.button(key="guest_save").click().run(timeout=60)
    assert not at.exception
    choices = guest_camera.guest_service().choices()
    assert (choices.session_seconds, choices.during_live) == (300, True)
    assert choices.inference_mode == "isolated"
    saved = (site.path / "outputs" / "guests" / "settings.json").read_text(encoding="utf-8")
    assert "queue_max_size" not in saved  # Only what differs from the environment.
    actions = {item.action for item in site.service.audit.list_events(limit=50)}
    assert {"guests.paused", "guests.settings_changed"} <= actions

    for name in ("viewer", "engineer"):
        other = sign_in(name).switch_page("app_pages/settings_access.py").run(timeout=60)
        assert "Visitor detection" not in text(other)


def test_the_admin_report_holds_no_personal_data(site) -> None:
    context = site.service.validate_session_token(site.token("guest"))
    guest_camera.issue_guest_camera(context, "token")
    service = guest_camera.guest_service()
    service.desk.request(context.user_id)
    report = repr(guest_camera.guest_report())
    for secret in (context.user_id, context.username, "jpeg", "events"):
        assert secret not in report
    source = Path(guest_admin.__file__).read_text(encoding="utf-8")
    assert "render_guest_camera" not in source
    assert "st.image" not in source


def test_live_monitoring_points_to_the_trial_and_guards_the_site_camera(site, monkeypatch) -> None:
    from lumen.dashboard.app_pages import live_monitoring

    monkeypatch.setattr(live_monitoring.sys, "platform", "win32")
    for name, watches in (("viewer", False), ("operator", True)):
        at = sign_in(name).switch_page("app_pages/live_monitoring.py").run(timeout=60)
        assert not at.exception
        links = [item.proto.label for item in at.get("page_link")]
        assert "Open Try Lumen" in links
        assert ("Ready for Admin to connect a camera." in text(at)) is watches
