"""Camera Wall's authenticated same-origin video delivery."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

from lumen.auth import AuthService, Role
from lumen.config import get_settings
from lumen.dashboard import camera_wall_media
from lumen.dashboard.runtime import _open_repository
from lumen.storage import Repository
from tests.helpers import make_manifest

APP_PATH = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
VIDEO = b"0123456789"
PASSWORD = "CameraWallTestPassword!123"


@pytest.fixture
def wall(tmp_path, repository, monkeypatch):
    output = tmp_path / "outputs"
    for key, value in {
        "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(output),
        "LUMEN_DEMO_MODE": "normal",
        "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_AUTH_SECRET": "camera-wall-test-signing-secret-000001",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("LUMEN_AUTH_DATABASE_URL", raising=False)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.setattr(camera_wall_media, "_route_enabled", False)
    monkeypatch.setattr(camera_wall_media, "_grants", {})
    get_settings.cache_clear()
    _open_repository.clear()
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)
    service.create_user(username="viewer", password=PASSWORD, role=Role.VIEWER)
    client = TestClient(
        Starlette(routes=[camera_wall_media.enable_wall_media_route()]),
        base_url="https://dashboard.example.test",
    )
    yield client, service, output
    get_settings.cache_clear()
    _open_repository.clear()


def _save_run(repository: Repository, root: Path, run_id: str = "run-1"):
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "annotated.mp4").write_bytes(VIDEO)
    manifest = make_manifest(run_id=run_id, recorded_ml=True)
    manifest.outputs["annotated_video"] = "annotated.mp4"
    repository.save_run(manifest, run_dir)
    run = repository.get_run(run_id)
    assert run is not None
    return run


@pytest.mark.parametrize("username", ["admin", "viewer"])
def test_render_and_deliver_authorized_camera_wall(wall, repository, username):
    client, _, output = wall
    run = _save_run(repository, output)
    at = AppTest.from_file(str(APP_PATH)).run()
    at.text_input(key="lumen_auth_username_input").input(username)
    at.text_input(key="lumen_auth_password_input").input(PASSWORD)
    at.button(key="lumen_auth_sign_in_btn").click().run()
    at.switch_page("app_pages/demo_camera_wall.py").run()
    assert not at.exception
    (iframe,) = at.get("iframe")
    markup = iframe.proto.srcdoc
    payload = json.loads(re.search(r"const SPEC = (.*?);\n", markup).group(1))
    (tile,) = payload["tiles"]
    url, proof = tile["media_url"], tile["media_proof"]
    assert tile["run_id"] == run.manifest.run_id
    assert re.fullmatch(r"/_lumen/camera-wall/[a-f0-9]{64}", url)
    assert "127.0.0.1" not in markup and "lmn1." not in markup
    assert proof not in url and f'src="{url}"' not in markup
    assert "video.src = tile.media_url" in markup

    assert client.get(url).status_code == 401
    assert client.get(url, params={"token": proof}).status_code == 401
    assert client.post(url, headers={"Authorization": "Bearer invalid"}).status_code == 401
    exchange = client.post(url, headers={"Authorization": f"Bearer {proof}"})
    assert exchange.status_code == 204
    cookie = exchange.headers["set-cookie"]
    assert all(flag in cookie for flag in ("HttpOnly", "SameSite=strict", "Secure", f"Path={url}"))
    full = client.get(url)
    assert full.status_code == 200
    assert full.headers["content-type"] == "video/mp4"
    assert full.headers["cache-control"] == "no-store"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.content == VIDEO
    assert client.head(url).headers["content-length"] == str(len(VIDEO))
    partial = client.get(url, headers={"Range": "bytes=3-5"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == "bytes 3-5/10"
    assert partial.content == b"345"
    assert client.get(url, headers={"Range": "bytes=99-"}).status_code == 416

    at.button(key="lumen_dashboard_sign_out").click().run()
    assert client.get(url, headers={"Range": "bytes=0-1"}).status_code == 401


def test_grant_is_run_bound_and_file_is_opened_without_following_links(wall, repository, tmp_path):
    client, service, output = wall
    first = _save_run(repository, output)
    other = _save_run(repository, output, "run-2")
    session_token = service.authenticate_password(
        identifier="viewer", password=PASSWORD, auth_method="dashboard"
    ).token
    url, proof = camera_wall_media.issue_wall_media(first, session_token)
    assert camera_wall_media.issue_wall_media(first, session_token) == (url, proof)
    other_url, _ = camera_wall_media.issue_wall_media(other, session_token)
    headers = {"Authorization": f"Bearer {proof}"}
    assert client.post(other_url, headers=headers).status_code == 401
    assert client.get(f"{url}/%2e%2e/{other_url.rsplit('/', 1)[-1]}").status_code == 404
    assert client.post(url, headers={"Authorization": f"Bearer {session_token}"}).status_code == 401
    assert client.post(url, headers=headers).status_code == 204
    assert client.get(other_url).status_code == 401

    video = first.output_dir / "annotated.mp4"
    video.unlink()
    assert client.get(url).status_code == 404
    video.touch()
    assert client.get(url).status_code == 404
    video.unlink()
    secret = tmp_path / "private.mp4"
    secret.write_bytes(b"private")
    video.symlink_to(secret)
    assert client.get(url).status_code == 404
    video.unlink()
    video.symlink_to(other.output_dir / video.name)
    assert client.get(url).status_code == 404


@pytest.mark.parametrize(
    "path", ["../run-2/annotated.mp4", "/etc/test.mp4", "clip.txt", "a\\b.mp4"]
)
def test_invalid_manifest_paths_are_never_registered(wall, repository, path):
    _, service, output = wall
    run = _save_run(repository, output)
    token = service.authenticate_password(
        identifier="admin", password=PASSWORD, auth_method="dashboard"
    ).token
    run.manifest.outputs["annotated_video"] = path
    assert camera_wall_media.issue_wall_media(run, token) is None
    run.manifest.outputs["annotated_video"] = "annotated.mp4"
    outside = replace(run, output_dir=output.parent / "another-root")
    assert camera_wall_media.issue_wall_media(outside, token) is None


def test_operational_grants_are_unavailable_in_public_mode(wall, repository, monkeypatch):
    client, service, output = wall
    run = _save_run(repository, output)
    token = service.authenticate_password(
        identifier="admin", password=PASSWORD, auth_method="dashboard"
    ).token
    url, proof = camera_wall_media.issue_wall_media(run, token)
    settings = get_settings().model_copy(update={"demo_mode": "public"})
    assert settings.is_public_demo
    monkeypatch.setattr(camera_wall_media, "get_settings", lambda: settings)
    assert camera_wall_media.issue_wall_media(run, token) is None
    assert client.post(url, headers={"Authorization": f"Bearer {proof}"}).status_code == 404
