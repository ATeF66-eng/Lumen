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
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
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


@pytest.mark.parametrize("password_value", [None, "", "   "])
def test_dashboard_fails_closed_in_normal_mode_when_auth_required_and_password_missing_or_blank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    password_value: str | None,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_REQUIRE_DASHBOARD_AUTH", "1")
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'auth.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    if password_value is None:
        monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DASHBOARD_PASSWORD", password_value)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not at.exception
        errors = " ".join(err.value for err in at.error)
        assert "LUMEN_DASHBOARD_PASSWORD" in errors
        assert len(at.dataframe) == 0
    finally:
        get_settings.cache_clear()


def test_dashboard_public_mode_allows_inherited_require_auth_without_password(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lumen.demo.public import PUBLIC_DEMO_LABEL, ensure_public_demo

    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_REQUIRE_DASHBOARD_AUTH", "1")
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    ensure_public_demo(get_settings())
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
        assert not at.exception
        assert not at.error
        assert PUBLIC_DEMO_LABEL in " ".join(w.value for w in at.warning)
    finally:
        get_settings.cache_clear()


def test_dashboard_rejects_whitespace_only_password_even_when_require_auth_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.delenv("LUMEN_REQUIRE_DASHBOARD_AUTH", raising=False)
    monkeypatch.setenv("LUMEN_DASHBOARD_PASSWORD", "   ")
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'auth.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        assert not at.exception
        errors = " ".join(err.value for err in at.error)
        assert "LUMEN_DASHBOARD_PASSWORD" in errors
    finally:
        get_settings.cache_clear()
