"""Isolated coverage for Dashboard evidence authorization and browser seeking."""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import time
from base64 import b64decode
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

from lumen.auth import AuthService, Role
from lumen.auth import service as auth_service
from lumen.auth.rbac import Permission, permissions_for_role
from lumen.config import get_settings
from lumen.dashboard import evidence_media
from lumen.dashboard.runtime import _open_repository
from tests.helpers import make_event, seed_run

APP_DIR = Path(__file__).resolve().parents[1] / "src/lumen/dashboard"
PASSWORD = "EvidenceMediaTestPassword!123"
CLIP_BYTES = b"synthetic evidence fixture bytes"
BYTE_RANGE = {"Range": "bytes=10-17"}
KEYFRAME = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j6ioAAAAASUVORK5CYII="
)


@pytest.fixture
def evidence(tmp_path, repository, monkeypatch):
    output_dir = tmp_path / "outputs"
    for key, value in {
        "LUMEN_DEPLOYMENT_PROFILE": "local",
        "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(output_dir),
        "LUMEN_DEMO_MODE": "normal",
        "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_AUTH_SECRET": "synthetic-evidence-test-only-0001",
        "LUMEN_DASHBOARD_CAMERA_PREVIEW_ENABLED": "false",
        "LUMEN_DASHBOARD_LIVE_STREAM_ENABLED": "false",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("LUMEN_AUTH_DATABASE_URL", raising=False)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.setattr(evidence_media, "_enabled", False)
    monkeypatch.setattr(evidence_media, "_grants", {})
    get_settings.cache_clear()
    _open_repository.clear()
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)
    service.create_user(username="viewer", password=PASSWORD, role=Role.VIEWER)
    relative = "clips/synthetic.mp4"
    keyframe = "keyframes/synthetic.png"
    run_path = output_dir / "run-1"
    seed_run(repository, run_path, [make_event(clip_path=relative, keyframe_paths=(keyframe,))])
    clip = run_path / relative
    clip.write_bytes(CLIP_BYTES)
    (run_path / keyframe).write_bytes(KEYFRAME)
    try:
        yield service, clip
    finally:
        get_settings.cache_clear()
        _open_repository.clear()


def _assert_denied(response, status):
    assert response.status_code == status
    assert response.content == b""
    assert "content-range" not in response.headers
    assert "accept-ranges" not in response.headers
    assert "content-type" not in response.headers


def test_evidence_page_and_http_authorization(evidence, monkeypatch):
    _, clip = evidence
    app = Starlette(
        routes=evidence_media.evidence_media_routes(),
        middleware=[Middleware(evidence_media.RetiredEvidenceVideoMiddleware)],
    )
    origin = "https://dashboard.example.test"
    dashboard = AppTest.from_file(str(APP_DIR / "app.py")).run()
    dashboard.text_input(key="lumen_auth_username_input").input("viewer")
    dashboard.text_input(key="lumen_auth_password_input").input(PASSWORD)
    dashboard.button(key="lumen_auth_sign_in_btn").click().run()
    dashboard.switch_page("app_pages/events_review.py").run()
    dashboard.selectbox(key="run_selector").select("run-1").run()
    assert not dashboard.exception
    assert not dashboard.get("video")
    markup, keyframe_markup = [
        item.value for item in dashboard.html if "data-evidence=" in item.value
    ]
    (url,) = set(re.findall(r'data-evidence="([^"]+)"', markup))
    (keyframe_url,) = set(re.findall(r'data-evidence="([^"]+)"', keyframe_markup))
    proof = re.search(r'Authorization: "Bearer ([a-f0-9]+)"', markup).group(1)
    exchange, _, _ = url.rpartition("/")
    assert proof not in url
    assert "lmn1." not in markup and str(clip) not in markup

    with TestClient(app, base_url=origin) as anonymous:
        for method, headers in (
            ("GET", {}),
            ("GET", BYTE_RANGE),
            ("GET", {"Range": "invalid"}),
            ("HEAD", {}),
            ("HEAD", BYTE_RANGE),
        ):
            response = anonymous.request(method, url, headers=headers)
            assert "cookie" not in response.request.headers
            assert "authorization" not in response.request.headers
            _assert_denied(response, 401)
        _assert_denied(anonymous.get(f"/media/{'a' * 56}.mp4", headers=BYTE_RANGE), 401)
        _assert_denied(anonymous.get(keyframe_url), 401)

    with TestClient(app, base_url=origin) as client:
        response = client.post(exchange, headers={"Authorization": f"Bearer {proof}"})
        assert response.status_code == 204
        assert all(
            flag in response.headers["set-cookie"]
            for flag in ("HttpOnly", "Secure", "SameSite=strict", f"Path={exchange}")
        )
        response = client.get(url)
        assert (response.status_code, response.content) == (200, CLIP_BYTES)
        assert response.headers["accept-ranges"] == "bytes"
        assert response.headers["cache-control"] == "no-store"
        response = client.get(url, headers=BYTE_RANGE)
        assert (response.status_code, response.content) == (206, CLIP_BYTES[10:18])
        assert response.headers["content-range"] == f"bytes 10-17/{len(CLIP_BYTES)}"
        response = client.get(keyframe_url)
        assert (response.status_code, response.content) == (200, KEYFRAME)
        assert response.headers["content-type"] == "image/png"
        response = client.head(url)
        assert (response.status_code, response.content) == (200, b"")
        assert response.headers["content-length"] == str(len(CLIP_BYTES))

        # Every shipped role currently has EVENTS_READ. Remove it for this Viewer
        # in the test only, and revalidate its existing signed session.
        with monkeypatch.context() as restricted:
            restricted.setattr(
                auth_service,
                "permissions_for_role",
                lambda role: permissions_for_role(role) - {Permission.EVENTS_READ},
            )
            for method in ("GET", "HEAD"):
                _assert_denied(client.request(method, url, headers=BYTE_RANGE), 403)

        _assert_denied(client.get(f"{exchange}/unknown", headers=BYTE_RANGE), 404)
        clip.unlink()
        _assert_denied(client.get(url, headers=BYTE_RANGE), 404)
        dashboard.button(key="lumen_dashboard_sign_out").click().run()
        _assert_denied(client.get(url, headers=BYTE_RANGE), 401)


def test_public_evidence_uses_only_the_public_media_root(evidence, monkeypatch):
    _, private_clip = evidence
    settings = get_settings().model_copy(
        update={"demo_mode": "public", "demo_output_dir": private_clip.parents[3] / "demo_public"}
    )
    monkeypatch.setattr(evidence_media, "get_settings", lambda: settings)
    public_clip = settings.public_demo_paths.output_dir / "approved.mp4"
    published = []
    monkeypatch.setattr(evidence_media.st, "video", lambda path, **kwargs: published.append(path))
    assert evidence_media.evidence_media_routes() == []
    evidence_media.render_evidence_media(public_clip, alt="Approved demo")
    evidence_media.render_evidence_media(private_clip, alt="Private fixture")
    assert published == [str(public_clip)]


def test_chromium_private_evidence_plays_and_seeks(evidence, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is required to generate the synthetic Chromium clip")
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True, timeout=5)
    encoder = next((name for name in ("libx264", "libopenh264") if name in encoders), None)
    if encoder is None:
        pytest.skip("FFmpeg has no supported software H.264 encoder")
    _, clip = evidence
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=14:size=640x360:rate=24",
            "-c:v",
            encoder,
            "-threads",
            "2",
            "-g",
            "24",
            "-b:v",
            "3M",
            "-movflags",
            "+faststart",
            str(clip),
        ],
        check=True,
        timeout=30,
    )

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://localhost:{port}"
    with (
        (tmp_path / "streamlit.log").open("w+") as log,
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(APP_DIR / "compose_app.py"),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(port),
                "--server.headless",
                "true",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        ) as server,
    ):
        try:
            _wait_for_dashboard(port, server, log)
            with playwright.sync_playwright() as runner, runner.chromium.launch() as browser:
                page = browser.new_page()
                ranges = []

                def record_range(response):
                    if "/_lumen/evidence/" in response.url and response.status == 206:
                        ranges.append(response.headers["content-range"])

                page.on("response", record_range)
                page.goto(f"{origin}/events-review")
                page.get_by_label("Username or email").fill("viewer")
                page.get_by_label("Password", exact=True).fill(PASSWORD)
                cdp = page.context.new_cdp_session(page)
                cdp.send(
                    "Network.emulateNetworkConditions",
                    {
                        "offline": False,
                        "latency": 5,
                        "downloadThroughput": 256 * 1024,
                        "uploadThroughput": 256 * 1024,
                    },
                )
                page.get_by_role("button", name="Sign in", exact=True).click()
                page.get_by_role("combobox", name="Analysis to review").click()
                page.get_by_role("option", name="Illustrative workflow scenario", exact=False).click()
                video = page.locator(".st-key-evidence-card video").first
                video.wait_for()
                page.wait_for_function(
                    "() => document.querySelector('.st-key-evidence-card video').readyState >= 2"
                )
                page.wait_for_function(
                    "() => document.querySelector('.st-key-evidence-card [data-evidence] img')"
                    "?.naturalWidth > 0"
                )
                assert video.evaluate("video => video.seekable.end(0)") == pytest.approx(
                    14, abs=0.2
                )
                video.evaluate("video => { video.muted = true; return video.play(); }")
                page.wait_for_function(
                    "() => document.querySelector('.st-key-evidence-card video').currentTime > 0.25"
                )
                assert (
                    video.evaluate("""video => {
                    video.pause();
                    const bufferedEnd = video.buffered.length ? video.buffered.end(0) : 0;
                    video.currentTime = 11;
                    return bufferedEnd;
                }""")
                    < 11
                )
                page.wait_for_function("""() => {
                    const video = document.querySelector('.st-key-evidence-card video');
                    return !video.seeking && video.readyState >= 2 && Math.abs(video.currentTime - 11) < 0.15;
                }""")
                assert any(
                    int(content_range.split()[1].split("-")[0]) > 0 for content_range in ranges
                ), ranges

                path = urlsplit(video.evaluate("video => video.currentSrc")).path
                assert path.startswith("/_lumen/evidence/")
                anonymous = HTTPConnection("localhost", port, timeout=5)
                try:
                    for media_path in (path, f"/media/{'a' * 56}.mp4"):
                        anonymous.request("GET", media_path, headers=BYTE_RANGE)
                        response = anonymous.getresponse()
                        assert (response.status, response.read()) == (401, b"")
                        assert response.getheader("Content-Range") is None
                finally:
                    anonymous.close()
        finally:
            server.terminate()
            server.wait(timeout=10)


def _wait_for_dashboard(port, server, log):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and server.poll() is None:
        probe = HTTPConnection("localhost", port, timeout=1)
        try:
            probe.request("GET", "/_stcore/health")
            if probe.getresponse().status == 200:
                return
        except OSError:
            time.sleep(0.1)
        finally:
            probe.close()
    log.seek(0)
    pytest.fail(log.read())
