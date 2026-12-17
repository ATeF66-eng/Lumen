"""Regression tests for Finding 01: safe standalone deployment instructions."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_DOC = ROOT / "docs" / "DEPLOYMENT.md"
ENTRYPOINT = ROOT / "deploy" / "entrypoint.sh"


def _extract_docker_run_commands(markdown: str) -> list[str]:
    commands: list[str] = []
    for block in re.findall(r"```bash\n(.*?)```", markdown, flags=re.DOTALL):
        lines = block.splitlines()
        i = 0
        while i < len(lines):
            if lines[i].lstrip().startswith("docker run"):
                parts = [lines[i]]
                while parts[-1].rstrip().endswith("\\") and i + 1 < len(lines):
                    i += 1
                    parts.append(lines[i])
                commands.append("\n".join(parts))
            i += 1
    return commands


def test_documented_docker_run_commands_enforce_safe_defaults() -> None:
    content = DEPLOYMENT_DOC.read_text(encoding="utf-8")
    commands = _extract_docker_run_commands(content)
    assert len(commands) >= 2

    for cmd in commands:
        # Must bind only to loopback 127.0.0.1, never all interfaces.
        assert "-p 127.0.0.1:8501:8501" in cmd
        assert not re.search(r"(?:^|\s)-p\s+8501:8501(?:\s|$)", cmd)
        assert "0.0.0.0:8501" not in cmd

        # Must use an isolated local scratch volume, never the shared operational volume.
        assert "lumen-local-scratch:/data" in cmd
        assert "lumen-data:/data" not in cmd

        # Must never disable head-blur protection or authentication in normal examples.
        assert "LUMEN_ALLOW_HEAD_BLUR_DISABLE=1" not in cmd
        assert "LUMEN_AUTH_ENABLED=0" not in cmd
        assert "LUMEN_REQUIRE_DASHBOARD_AUTH=0" not in cmd
        assert "LUMEN_DEPLOYMENT_PROFILE=local" not in cmd

        # Must run in authenticated container mode with a secret env var.
        assert "LUMEN_DEMO_MODE=normal" in cmd
        assert "LUMEN_DEPLOYMENT_PROFILE=container" in cmd
        assert "LUMEN_AUTH_ENABLED=1" in cmd
        assert "LUMEN_AUTH_SECRET" in cmd

    # First-start command provisions an explicit bootstrap admin; subsequent command omits it.
    assert "LUMEN_BOOTSTRAP_ADMIN_USERNAME=admin" in commands[0]
    assert "LUMEN_BOOTSTRAP_ADMIN_PASSWORD" in commands[0]
    assert "LUMEN_BOOTSTRAP_ADMIN_USERNAME" not in commands[1]
    assert "LUMEN_BOOTSTRAP_ADMIN_PASSWORD" not in commands[1]


def test_deployment_doc_distinguishes_local_dev_and_network_deployments() -> None:
    content = DEPLOYMENT_DOC.read_text(encoding="utf-8")
    assert "Local development vs network-accessible deployment" in content
    assert "127.0.0.1" in content
    assert "LUMEN_ALLOW_HEAD_BLUR_DISABLE=0" in content
    assert "LUMEN_AUTH_ENABLED=1" in content


def test_entrypoint_fails_closed_without_auth_secret_in_container_profile(
    tmp_path: Path,
) -> None:
    if shutil.which("sh") is None:
        pytest.skip("POSIX sh unavailable")

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LUMEN_")
    }
    env.update(
        {
            "LUMEN_DEMO_MODE": "normal",
            "LUMEN_DEPLOYMENT_PROFILE": "container",
            "LUMEN_AUTH_ENABLED": "1",
            "LUMEN_OUTPUT_DIR": str(tmp_path / "outputs"),
            "YOLO_CONFIG_DIR": str(tmp_path / "yolo"),
        }
    )
    result = subprocess.run(
        ["sh", str(ENTRYPOINT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "LUMEN_AUTH_SECRET" in result.stderr
