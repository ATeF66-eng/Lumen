"""Streamlit AppTests for the read-only public demonstration experience."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import Settings, get_settings
from lumen.dashboard.app import build_navigation
from lumen.dashboard.registry import DEMO_PAGES, PAGES
from lumen.demo.public import PUBLIC_DEMO_LABEL, ensure_public_demo

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


@pytest.fixture
def public_demo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Settings, str, str]]:
    demo_dir = tmp_path / "demo_public"
    operational_db = tmp_path / "operational.db"
    operational_outputs = tmp_path / "outputs"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_AUTO_SEED", "true")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(demo_dir))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{operational_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(operational_outputs))
    get_settings.cache_clear()
    settings = get_settings()
    ensure_public_demo(settings)
    try:
        yield settings, str(operational_db), str(operational_outputs)
    finally:
        get_settings.cache_clear()


def _open(page_path: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
    if page_path is not None:
        at = at.switch_page(page_path).run(timeout=120)
    return at


def _text(at: AppTest) -> str:
    return " ".join(
        [
            *(element.value for element in at.html),
            *(element.value for element in at.markdown),
            *(element.value for element in at.caption),
            *(element.value for element in at.info),
            *(element.value for element in at.warning),
            *(element.value for element in at.error),
        ]
    )


def _dataframes_text(at: AppTest) -> str:
    chunks: list[str] = []
    for frame in at.dataframe:
        value: Any = frame.value
        chunks.extend(str(item) for item in value.astype(str).to_numpy().ravel())
    return " ".join(chunks)


def test_public_navigation_hides_upload_group_but_keeps_safe_route() -> None:
    public_groups = build_navigation(public_demo=True)
    normal_groups = build_navigation(public_demo=False)

    assert set(public_groups) == {"Core Operations", "Demo Mode (Replay)"}
    assert "Upload & Process" in normal_groups
    assert len(normal_groups["Upload & Process"]) >= 1


def test_public_live_monitoring_works_without_the_upstream_http_client(tmp_path: Path) -> None:
    script = """
import sys
from streamlit.testing.v1 import AppTest

sys.modules["httpx2"] = None
dashboard = AppTest.from_file("src/lumen/dashboard/app.py", default_timeout=60).run()
dashboard.switch_page("app_pages/live_monitoring.py").run()
assert not dashboard.exception, [item.message for item in dashboard.exception]
assert not dashboard.error, [item.value for item in dashboard.error]
assert any("Live feed unavailable" in item.value for item in dashboard.info)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "LUMEN_DEMO_MODE": "public",
            "LUMEN_DEMO_AUTO_SEED": "true",
            "LUMEN_DEMO_OUTPUT_DIR": str(tmp_path / "public"),
            "LUMEN_OUTPUT_DIR": str(tmp_path / "operations"),
            "LUMEN_DATABASE_URL": f"sqlite:///{(tmp_path / 'operations.db').as_posix()}",
        },
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "operations.db").exists()


@pytest.mark.parametrize(
    "page_path",
    [
        *(f"app_pages/{page.module_name}.py" for page in PAGES),
        *(f"app_pages/{page.module_name}.py" for page in DEMO_PAGES),
    ],
)
def test_every_allowed_public_page_renders(
    public_demo: tuple[Settings, str, str], page_path: str
) -> None:
    at = _open(page_path)

    assert not at.exception
    assert PUBLIC_DEMO_LABEL in _text(at)


def test_public_dashboard_shows_persistent_label_and_read_only_repository(
    public_demo: tuple[Settings, str, str],
) -> None:
    settings, operational_db, _ = public_demo
    at = _open()

    assert not at.exception
    assert PUBLIC_DEMO_LABEL in _text(at)
    rendered_html = " ".join(element.value for element in at.html)
    assert "Public synthetic demo" in rendered_html
    assert "Local review" not in rendered_html
    sidebar_text = " ".join(
        [*(element.value for element in at.sidebar.caption)]
        + [*(element.value for element in at.sidebar.markdown)]
    )
    assert PUBLIC_DEMO_LABEL in sidebar_text
    assert "isolated read-only synthetic demo repository" in sidebar_text
    assert "Persisted runs: 4" in sidebar_text
    assert not Path(operational_db).exists()
    assert settings.public_demo_session_path.is_file()


def test_public_upload_page_is_explanatory_and_has_no_write_controls(
    public_demo: tuple[Settings, str, str],
) -> None:
    at = _open("app_pages/upload_run.py")

    assert not at.exception
    assert len(at.file_uploader) == 0
    assert [button.label for button in at.button] == []
    text = _text(at)
    assert "Uploading, running the pipeline" in text
    assert "disabled in the read-only public demonstration" in text
    assert "does not accept uploads" in text
    assert PUBLIC_DEMO_LABEL in text


def test_public_draw_zones_page_is_explanatory_and_has_no_write_controls(
    public_demo: tuple[Settings, str, str],
) -> None:
    at = _open("app_pages/draw_zones.py")

    assert not at.exception
    assert len(at.file_uploader) == 0
    assert [button.label for button in at.button] == []
    text = _text(at)
    assert "Zone drawing and YAML writes are disabled" in text
    assert PUBLIC_DEMO_LABEL in text


def test_public_events_review_is_view_only(
    public_demo: tuple[Settings, str, str],
) -> None:
    at = _open("app_pages/events_review.py")

    assert not at.exception
    assert not [button for button in at.button if button.key.startswith("review_")]
    assert not [area for area in at.text_area if area.key.startswith("review_note_")]
    text = _text(at)
    assert "Review decisions are not accepted by this instance" in text
    assert PUBLIC_DEMO_LABEL in text


def test_public_alert_center_disables_review_and_dispatch(
    public_demo: tuple[Settings, str, str],
) -> None:
    at = _open("app_pages/demo_alert_center.py")

    assert not at.exception
    assert at.slider[0].value == pytest.approx(0.0)
    assert len(at.toast) == 0
    assert not [area for area in at.text_area if area.key.startswith("demo_alert_note_")]
    assert not [
        button
        for button in at.button
        if button.key.startswith("demo_review_") or button.key == "demo_notify_dispatch_btn"
    ]
    assert not [box for box in at.checkbox if box.key == "demo_notify_file_feed"]
    assert not [box for box in at.checkbox if box.key == "demo_notify_telegram"]
    initial_text = _text(at)
    assert "No review, notification, or network dispatch is accepted" in initial_text
    assert PUBLIC_DEMO_LABEL in initial_text

    end_btn = next(b for b in at.button if b.key == "demo_alert_end_btn")
    at = end_btn.click().run(timeout=120)
    assert not at.exception
    assert not [area for area in at.text_area if area.key.startswith("demo_alert_note_")]
    assert not [
        button
        for button in at.button
        if button.key.startswith("demo_review_") or button.key == "demo_notify_dispatch_btn"
    ]
    assert not [box for box in at.checkbox if box.key == "demo_notify_file_feed"]
    assert not [box for box in at.checkbox if box.key == "demo_notify_telegram"]
    text = _text(at)
    assert "No review, notification, or network dispatch is accepted" in text
    assert "Candidate review controls are disabled" in text
    assert "Dispatch disabled" in text
    assert "Restricted zone entry candidate" in text
    assert PUBLIC_DEMO_LABEL in text

    sev_box = next(s for s in at.selectbox if s.key == "demo_alert_severity_filter")
    at = sev_box.set_value("high").run(timeout=120)
    assert not at.exception
    assert any("Restricted zone entry" in el.value for el in at.subheader)
    assert any("Candidate feed (1)" in el.value for el in at.subheader)


def test_public_camera_wall_uses_same_origin_media_urls(
    public_demo: tuple[Settings, str, str],
) -> None:
    at = _open("app_pages/demo_camera_wall.py")

    assert not at.exception
    rendered_html = " ".join(
        [
            *(element.value for element in at.html),
            *(
                getattr(getattr(element, "proto", None), "srcdoc", "") or ""
                for element in at.get("iframe")
            ),
        ]
    )
    text = _text(at)
    assert 'src="/media/' not in rendered_html
    assert "127.0.0.1" not in rendered_html
    assert "localhost" not in rendered_html
    assert "http://" not in rendered_html
    assert "https://" not in rendered_html
    assert all(camera in rendered_html for camera in ("cam01", "cam02", "cam03", "cam04"))
    assert "SIMULATED / DEMO REPLAY · READ-ONLY" in text
    assert len(at.dataframe) >= 1


@pytest.mark.parametrize(
    "page_path",
    ["app_pages/settings_access.py", "app_pages/system_health.py"],
)
def test_public_settings_and_health_redact_storage_details(
    public_demo: tuple[Settings, str, str], page_path: str
) -> None:
    settings, operational_db, operational_outputs = public_demo
    at = _open(page_path)

    assert not at.exception
    text = _text(at) + " " + _dataframes_text(at)
    for secret in (
        str(settings.public_demo_paths.output_dir),
        str(settings.public_demo_paths.database_path),
        operational_db,
        operational_outputs,
        "sqlite:",
        "lumen_demo.db",
    ):
        assert secret not in text
    assert "PUBLIC DEMONSTRATION" in text
    assert "not an industrial pilot" in text


def test_public_dashboard_without_auto_seed_fails_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operational_db = tmp_path / "operational.db"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_AUTO_SEED", "false")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{operational_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
    finally:
        get_settings.cache_clear()

    assert not at.exception
    errors = " ".join(error.value for error in at.error)
    assert "Public demonstration data is unavailable" in errors
    assert "automatic demo seeding is disabled" in errors
    assert not operational_db.exists()


def test_dashboard_defaults_to_public_read_only_mode_when_demo_mode_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operational_db = tmp_path / "operational.db"
    demo_dir = tmp_path / "demo_public"
    monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    monkeypatch.setenv("LUMEN_DEMO_AUTO_SEED", "true")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(demo_dir))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{operational_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
        assert not at.exception
        assert PUBLIC_DEMO_LABEL in _text(at)
        assert "Public synthetic demo" in " ".join(element.value for element in at.html)
        assert "Local review" not in " ".join(element.value for element in at.html)

        upload_at = at.switch_page("app_pages/upload_run.py").run(timeout=120)
        assert not upload_at.exception
        assert len(upload_at.file_uploader) == 0
        assert [button.label for button in upload_at.button] == []
        assert "disabled in the read-only public demonstration" in _text(upload_at)

        zones_at = at.switch_page("app_pages/draw_zones.py").run(timeout=120)
        assert not zones_at.exception
        assert [button.label for button in zones_at.button] == []
        assert "Zone drawing and YAML writes are disabled" in _text(zones_at)
    finally:
        get_settings.cache_clear()

    assert not operational_db.exists()


@pytest.mark.parametrize("invalid_mode", ["", "invalid", "local"])
def test_dashboard_fails_closed_on_invalid_demo_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_mode: str
) -> None:
    operational_db = tmp_path / "operational.db"
    monkeypatch.setenv("LUMEN_DEMO_MODE", invalid_mode)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{operational_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    finally:
        get_settings.cache_clear()

    assert not at.exception
    errors = " ".join(error.value for error in at.error)
    assert "configuration is invalid" in errors.lower()
    assert "LUMEN_DEMO_MODE" in errors
    assert not operational_db.exists()
