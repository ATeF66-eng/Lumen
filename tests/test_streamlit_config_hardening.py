"""Container-facing Streamlit configuration hardening (M-01)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = (
    ROOT / ".streamlit" / "config.toml",
    ROOT / "src" / "lumen" / "dashboard" / ".streamlit" / "config.toml",
)


@pytest.mark.parametrize("config_path", CONFIGS, ids=["root", "container"])
def test_streamlit_config_hides_error_details_and_disables_file_watcher(
    config_path: Path,
) -> None:
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)

    assert config["client"]["showErrorDetails"] == "none"
    assert config["server"]["fileWatcherType"] == "none"
    # Settings required for dashboard operation and uploads must be preserved.
    assert config["server"]["maxUploadSize"] == 1024
    assert config["browser"]["gatherUsageStats"] is False
    assert config["theme"]["base"] == "light"
    assert config["theme"]["primaryColor"] == "#5E9CFF"
    assert "Nunito" in config["theme"]["font"]


def test_container_image_copies_the_hardened_streamlit_config() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY src/lumen/dashboard/.streamlit /app/.streamlit" in dockerfile


def test_container_image_uses_container_profile_not_legacy_password_default() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "LUMEN_DEPLOYMENT_PROFILE=container" in dockerfile
    assert "LUMEN_AUTH_ENABLED=1" in dockerfile
    assert "LUMEN_REQUIRE_DASHBOARD_AUTH" not in dockerfile
    assert "LUMEN_DASHBOARD_PASSWORD" not in dockerfile
