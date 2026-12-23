"""Exercise the production command and the single-host deployment wiring."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from lumen.api.app import create_app
from lumen.config import Settings
from lumen.storage.repository import Repository

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text())
CLI = [sys.executable, "-c", "from lumen.cli import app; app()"]


@pytest.fixture
def runtime(tmp_path: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("LUMEN_")}
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        LUMEN_DEMO_MODE="normal",
        LUMEN_DEPLOYMENT_PROFILE="production",
        LUMEN_DATABASE_URL=f"sqlite:///{tmp_path / 'lumen.db'}",
        LUMEN_AUTH_ENABLED="1",
        LUMEN_REQUIRE_API_AUTH="1",
        LUMEN_AUTH_SECRET=secrets.token_hex(32),
        FORWARDED_ALLOW_IPS="",
        WEB_CONCURRENCY="1",
    )
    return env


@pytest.mark.parametrize(
    ("overrides", "diagnostic"),
    [
        ({"LUMEN_DEMO_MODE": "public"}, "disabled in public demonstration mode"),
        ({"LUMEN_AUTH_SECRET": ""}, "LUMEN_AUTH_SECRET"),
        ({"LUMEN_AUTH_SECRET": "invalid-signing-secret"}, "at least 32 characters"),
        ({"LUMEN_ALLOW_INSECURE_LOCAL_API": "1"}, "only valid"),
        ({"LUMEN_AUTH_ENABLED": "0"}, "conflicts"),
        ({}, "no active administrator"),
    ],
)
def test_api_command_refuses_unsafe_startup(
    tmp_path: Path, runtime: dict[str, str], overrides: dict[str, str], diagnostic: str
) -> None:
    result = subprocess.run(
        [*CLI, *COMPOSE["services"]["api"]["command"][1:]],
        env=runtime | overrides,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert "invalid-signing-secret" not in result.stderr
    assert runtime["LUMEN_AUTH_SECRET"] not in result.stderr


def test_one_off_bootstrap_serves_authenticated_api(
    tmp_path: Path, runtime: dict[str, str]
) -> None:
    password = secrets.token_urlsafe(24) + "aA1!"
    username = "phase1b-admin"
    bootstrap = {
        "LUMEN_BOOTSTRAP_ADMIN_USERNAME": username,
        "LUMEN_BOOTSTRAP_ADMIN_PASSWORD": password,
    }
    for requested_password in (password, "DifferentPass!_onlyForRetry123"):
        result = subprocess.run(
            [*CLI, "auth", "startup-check"],
            env=runtime | bootstrap | {"LUMEN_BOOTSTRAP_ADMIN_PASSWORD": requested_password},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        assert requested_password not in result.stdout + result.stderr

    with sqlite3.connect(tmp_path / "lumen.db") as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("SELECT username FROM users").fetchall() == [(username,)]

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [*CLI, *COMPOSE["services"]["api"]["command"][1:-1], str(port)]
    with (
        (tmp_path / "server.log").open("w+") as log,
        subprocess.Popen(command, env=runtime, cwd=tmp_path, stdout=log, stderr=log) as process,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=2) as client,
    ):
        try:
            deadline = time.monotonic() + 60
            while True:
                try:
                    response = client.get("/health")
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    if process.poll() is not None or time.monotonic() > deadline:
                        log.seek(0)
                        pytest.fail(f"API did not start: {log.read()}")
                    time.sleep(0.1)
            assert response.status_code == 200
            assert response.json()["database"] == "ok"
            assert client.get("/runs").status_code == 401
            login = client.post("/auth/login", json={"username": username, "password": password})
            assert login.status_code == 200
        finally:
            process.terminate()
            process.wait(timeout=10)
        log.seek(0)
        output = log.read()
        assert runtime["LUMEN_AUTH_SECRET"] not in output
        assert password not in output


def test_compose_limits_ingress_and_shares_runtime_configuration() -> None:
    services = COMPOSE["services"]
    assert set(services) == {"dashboard", "api", "proxy"}
    assert COMPOSE["networks"]["backend"]["internal"] is True
    for name in ("dashboard", "api"):
        service = services[name]
        assert "ports" not in service
        assert service["volumes"] == ["lumen-data:/data"]
        assert "backend" in service["networks"]
        assert service["cap_drop"] == ["ALL"]
        assert not any(key.startswith("LUMEN_BOOTSTRAP_") for key in service["environment"])
        assert services["proxy"]["depends_on"][name]["condition"] == "service_healthy"
    shared = {
        key: value
        for key, value in services["dashboard"]["environment"].items()
        if key.startswith("LUMEN_") and not key.startswith(("LUMEN_DASHBOARD_", "LUMEN_LIVE_"))
    }
    assert all(services["api"]["environment"][key] == value for key, value in shared.items())
    assert shared["LUMEN_DATABASE_URL"] == "sqlite:////data/lumen.db"
    assert "lumen-data:/data" not in services["proxy"]["volumes"]
    assert all("127.0.0.1" in port for port in services["proxy"]["ports"])


def test_api_health_hides_database_failure_details(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    database_url = f"sqlite:///{tmp_path / 'lumen.db'}"
    repository = Repository.from_url(database_url)
    client = TestClient(
        create_app(
            settings=Settings(_env_file=None, demo_mode="normal", database_url=database_url),
            repository=repository,
        )
    )
    private_detail = "/private/volume/secret-database.sqlite"

    def fail_ping() -> None:
        raise RuntimeError(private_detail)

    monkeypatch.setattr(repository, "ping", fail_ping)
    with client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "database unavailable: [REDACTED]"}
    assert private_detail not in caplog.text
    repository.dispose()


def test_caddy_validates_distinct_hosts_and_streaming_routes() -> None:
    caddy = shutil.which("caddy")
    if caddy is None:
        pytest.skip("Caddy executable is unavailable")
    env = os.environ | {"DASHBOARD_SITE": "dashboard.example.com", "API_SITE": "api.example.com"}
    result = subprocess.run(
        [caddy, "adapt", "--config", str(ROOT / "deploy/Caddyfile"), "--validate"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    servers = json.loads(result.stdout)["apps"]["http"]["servers"]
    server, = servers.values()
    assert server["listen"] == [":443"]
    routes = {route["match"][0]["host"][0]: route for route in server["routes"]}
    for host, upstream, probe, limit in (
        ("dashboard.example.com", "dashboard:8501", "/_stcore/health", 201 * 1024**2),
        ("api.example.com", "api:8000", "/health", 1024**2),
    ):
        subroutes = routes[host]["handle"][0]["routes"]
        by_type = {
            item["handler"]: item for route in subroutes for item in route["handle"]
            if item["handler"] != "request_body"
        }
        limits = {
            item["max_size"] for route in subroutes for item in route["handle"]
            if item["handler"] == "request_body"
        }
        assert limits == ({limit, 32 * 1024**2} if host.startswith("api.") else {limit})
        if host.startswith("api."):
            upload = next(
                route for route in subroutes
                if route["handle"][0].get("max_size") == 32 * 1024**2
            )
            assert upload["match"] == [{"path": ["/live/runs/*/events", "/live/runs/*/finish"]}]
        proxy = by_type["reverse_proxy"]
        assert proxy["upstreams"] == [{"dial": upstream}]
        assert proxy["health_checks"]["active"]["uri"] == probe
        assert "stream_timeout" not in proxy
        assert "trusted_proxies" not in proxy
