"""Regression tests for the API authentication trust boundary (H-02).

Expected behavior documented here:

* Authentication is required by default; ``create_app`` no longer grants an
  implicit unauthenticated ADMIN context.
* ``LUMEN_ALLOW_INSECURE_LOCAL_API=1`` is an explicit, disabled-by-default
  local-development opt-in. It is scoped to the ``local`` deployment profile, a
  loopback ``LUMEN_HOST``, and a loopback request peer.
* A loopback ``Settings.host`` is never proof that an external ASGI server bound
  to loopback. Requests arriving from a non-loopback peer are rejected even when
  the opt-in is active.
* Production/container profiles reject the opt-in outright.
* Public demonstration mode still refuses to start the API.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lumen.api import create_app
from lumen.config import Settings
from lumen.storage import Repository
from tests.helpers import make_event, seed_run

SECRET = "trust-boundary-signing-secret-at-least-32-chars"


def _settings(tmp_path: Path, repository: Repository, **overrides: object) -> Settings:
    data: dict[str, object] = {
        "demo_mode": "normal",
        "database_url": repository.database_url,
        "output_dir": tmp_path / "outputs",
    }
    data.update(overrides)
    return Settings(**data)  # type: ignore[arg-type]


def test_default_create_app_without_users_requires_authentication(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(tmp_path, repository)
    client = TestClient(create_app(settings=settings, repository=repository))

    assert client.get("/health").status_code == 200
    for path in ("/runs", "/events", "/auth/me", "/admin/users", "/admin/audit-security"):
        assert client.get(path).status_code == 401, path


def test_loopback_settings_with_external_bind_peer_is_rejected(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    settings = _settings(tmp_path, repository, allow_insecure_local_api=True)
    assert settings.host == "127.0.0.1"

    # Simulate an ASGI server that bound 0.0.0.0 despite loopback settings.
    external = TestClient(
        create_app(settings=settings, repository=repository),
        client=("203.0.113.7", 4242),
    )
    assert external.get("/events").status_code == 401

    # The same app accepts a genuine loopback peer under the explicit opt-in.
    loopback = TestClient(external.app, client=("127.0.0.1", 4242))
    assert loopback.get("/events").status_code == 200


def test_explicit_local_development_override_is_loopback_only(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    settings = _settings(tmp_path, repository, allow_insecure_local_api=True)

    client = TestClient(
        create_app(settings=settings, repository=repository),
        client=("::1", 4242),
    )
    response = client.patch(
        "/events/event-1/review",
        json={"review_status": "confirmed", "note": "local development"},
    )
    assert response.status_code == 200
    assert response.json()["audit"]["actor"] == "local"


def test_local_override_refuses_non_loopback_settings_host(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(
        tmp_path,
        repository,
        host="0.0.0.0",
        allow_insecure_local_api=True,
    )
    with pytest.raises(RuntimeError, match="LUMEN_ALLOW_INSECURE_LOCAL_API"):
        create_app(settings=settings, repository=repository)


def test_local_override_refuses_trusted_proxy_headers(
    repository: Repository, tmp_path: Path
) -> None:
    settings = _settings(
        tmp_path,
        repository,
        allow_insecure_local_api=True,
        trusted_proxy_headers=True,
    )
    with pytest.raises(RuntimeError, match="LUMEN_ALLOW_INSECURE_LOCAL_API"):
        create_app(settings=settings, repository=repository)


def test_production_and_container_profiles_reject_local_override(tmp_path: Path) -> None:
    for profile in ("production", "container"):
        with pytest.raises(ValidationError, match="LUMEN_ALLOW_INSECURE_LOCAL_API"):
            Settings(
                demo_mode="normal",
                deployment_profile=profile,
                allow_insecure_local_api=True,
                auth_enabled=True,
                auth_secret=SECRET,
                database_url=f"sqlite:///{(tmp_path / 'op.db').as_posix()}",
                output_dir=tmp_path / "outputs",
            )


def test_authenticated_api_access_still_works(repository: Repository, tmp_path: Path) -> None:
    from lumen.auth import AuthService

    seed_run(repository, tmp_path / "run-1", [make_event()])
    settings = _settings(tmp_path, repository, auth_enabled=True, auth_secret=SECRET)
    service = AuthService(repository.database, settings)
    service.bootstrap_admin(username="admin", password="AdminPassword!123")
    app = create_app(settings=settings, repository=repository, auth_service=service)
    client = TestClient(app)

    assert client.get("/events").status_code == 401
    login = client.post(
        "/auth/login",
        json={"username": "admin", "password": "AdminPassword!123"},
    )
    token = login.json()["access_token"]
    assert client.get("/events", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_trailing_slash_and_route_behavior(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    settings = _settings(tmp_path, repository, allow_insecure_local_api=True)
    client = TestClient(
        create_app(settings=settings, repository=repository),
        client=("127.0.0.1", 4242),
    )

    assert client.get("/events").status_code == 200
    redirect = client.get("/events/", follow_redirects=False)
    assert redirect.status_code in {307, 308}
    assert redirect.headers["location"].endswith("/events")


def test_public_demo_mode_still_refuses_api_startup(tmp_path: Path) -> None:
    settings = Settings(
        demo_mode="public",
        demo_output_dir=tmp_path / "demo_public",
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "outputs",
        # Even the explicit local opt-in cannot open the API in public demo mode.
        allow_insecure_local_api=True,
    )
    assert settings.local_unauthenticated_api_allowed is False
    with pytest.raises(RuntimeError, match="disabled in public demonstration mode"):
        create_app(settings=settings)
