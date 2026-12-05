"""Tests for the optional dashboard shared-password gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.app import dashboard_password_matches

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


def test_dashboard_password_matches_handles_unicode_and_empty_expected() -> None:
    assert dashboard_password_matches("s3cret", "s3cret")
    assert not dashboard_password_matches("wrong", "s3cret")
    assert not dashboard_password_matches("", "")
    assert not dashboard_password_matches("s3cret", "")
    assert dashboard_password_matches("pässwörd", "pässwörd")


def test_dashboard_requires_configured_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'auth.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LUMEN_DASHBOARD_PASSWORD", "s3cret")
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not at.exception
        assert any(t.key == "lumen_dashboard_password_input" for t in at.text_input)
        assert any(b.key == "lumen_dashboard_sign_in" for b in at.button)

        at.text_input(key="lumen_dashboard_password_input").input("wrong")
        at.button(key="lumen_dashboard_sign_in").click().run(timeout=60)
        assert not at.exception
        assert any("Incorrect password" in error.value for error in at.error)

        at.text_input(key="lumen_dashboard_password_input").input("s3cret")
        at.button(key="lumen_dashboard_sign_in").click().run(timeout=60)
        assert not at.exception
        assert at.session_state["_lumen_dashboard_authenticated"] is True
    finally:
        get_settings.cache_clear()
