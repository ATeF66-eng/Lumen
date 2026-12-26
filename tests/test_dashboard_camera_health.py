"""The Camera health panel: who sees what, live against old, and no side effects."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthorizationError
from lumen.auth.rbac import Role
from lumen.auth.service import AuthService
from lumen.camera.health import CameraHealthMonitor, FrameTiming, HealthLimits
from lumen.camera.history import HealthHistory, HealthRecorder, history_path
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import camera_health
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.camera_health import authorized_health_reader, coalesce
from lumen.dashboard.runtime import _open_repository
from lumen.schemas import CameraMotionStats, utcnow
from tests.helpers import make_event, seed_run
from tests.test_camera_health import view

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
PAGE = APP.parent / "app_pages" / "system_health.py"
PASSWORD = "A long password for tests only"


class Site:
    """Accounts and health files of a small site. Health ends at the present moment."""

    def __init__(self, repository, path: Path) -> None:
        self.repository, self.path = repository, path
        self.service = AuthService(repository.database, get_settings())
        self.service.bootstrap_admin(username="admin", password=PASSWORD)
        self.history = HealthHistory(history_path(get_settings()))

    def account(self, name: str, role: Role, cameras: list[str] | None = None) -> str:
        user = self.service.create_user(username=name, password=PASSWORD, role=role)
        if cameras is not None:
            self.service.set_camera_grants(user.user_id, cameras, actor=_cli_actor())
        return self.token(name)

    def token(self, name: str) -> str:
        return self.service.authenticate_password(identifier=name, password=PASSWORD).token

    def context(self, token: str):
        return self.service.validate_session_token(token)

    def watch(self, camera_id: str, pictures, *, label: str = "", ago_s: float = 0, end=None) -> None:
        """Write the health of a camera that sent ``pictures`` in the last seconds."""
        begin, step = utcnow() - timedelta(seconds=len(pictures) + ago_s), [0.0]
        monitor = CameraHealthMonitor(
            camera_id, "usb", clock=lambda: step[0], wall_clock=lambda: begin + timedelta(seconds=step[0]),
            limits=HealthLimits(warmup_s=5, moved_after_s=5),
        )
        recorder = HealthRecorder(
            self.history, camera_id, "usb", label=label or camera_id, kind="usb",
            retention=timedelta(days=30), clock=lambda: begin + timedelta(seconds=step[0]),
        )
        for number, picture in enumerate(pictures, start=1):
            step[0] += 1
            if picture is not None:
                monitor.observe(picture, FrameTiming(sequence=number))
            last = end if number == len(pictures) else None
            recorder.record(monitor.snapshot(), "producing", None, end_reason=last)


GOOD = [view(noise=n) for n in range(1, 13)]
DARK = [np.full((720, 1280, 3), 8, np.uint8)] * 10
MOVED = GOOD + [view(60, 25, noise=n) for n in range(1, 16)]


@pytest.fixture
def site(repository, tmp_path, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(tmp_path / "outputs"), "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_AUTH_SECRET": "camera-health-signing-value-0001-abcdefgh",
        "LUMEN_CAMERA_HEALTH_MONITORING": "true",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        clear_auth_context_cache()
        _open_repository.clear()
        get_settings.cache_clear()

    fresh()
    yield Site(repository, tmp_path)
    fresh()


def show(token: str) -> AppTest:
    at = AppTest.from_file(str(PAGE))
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run(timeout=60)
    assert not at.exception
    return at


def text(at: AppTest) -> str:
    """Everything a person or a screen reader gets, without style sheets."""
    parts = [
        item.value for group in (at.html, at.markdown, at.caption, at.info, at.error, at.subheader)
        for item in group
    ]
    parts += [item.value.to_string() for group in (at.table, at.dataframe) for item in group]
    parts += [str(option) for item in at.selectbox for option in item.options]
    parts += [item.proto.label for item in at.get("page_link")]
    return " ".join(part for part in parts if "<style>" not in part).replace("\\", "")


def test_cameras_that_need_something_come_first(site) -> None:
    site.watch("cam-ok", GOOD)
    site.watch("cam-old", GOOD, ago_s=4000)
    site.watch("cam-off", GOOD, ago_s=4000, end="stopped")
    site.watch("cam-dark", DARK)
    site.watch("cam-gone", [*GOOD, *[None] * 7])
    page = text(show(site.token("admin")))
    names = ("cam-gone", "cam-dark", "cam-ok", "cam-old", "cam-off")
    assert sorted(names, key=page.index) == list(names)
    assert "Watched now: 3" in page
    assert "With a finding: 2" in page
    assert "Not watched any more: 1" in page
    assert "No pictures arrive" in page
    assert "Check the lighting" in page
    assert page.index("cam-ok") < page.index("Not live · last known values") < page.index("cam-old")
    assert "Stopped by a person" in page
    assert "zones of" not in page  # Silence and darkness say nothing about the viewpoint.
    assert "uptime" not in page.lower()
    assert "%" not in page.split("Details")[0].split("Camera health")[1]


def test_a_limited_account_sees_only_its_camera_everywhere(site) -> None:
    site.watch("cam-a", GOOD, label="Line A")
    site.watch("cam-b", DARK, label="Line B")
    site.watch("cam-c", MOVED, label="Line C")
    for number, camera in enumerate(("cam-a", "cam-b")):
        run = f"run-{number}"
        seed_run(
            site.repository, site.path / "outputs" / run,
            [make_event(event_id=f"e{number}", run_id=run, camera_id=camera)], run_id=run, camera_id=camera,
            recorded_ml=True,
        )
    token = site.account("reviewer", Role.REVIEWER, ["cam-a"])
    page = text(show(token))
    assert "Line A" in page
    assert "Watched now: 1" in page
    assert "With a finding: 0" in page
    for hidden in ("cam-b", "cam-c", "Line B", "Line C", "The picture is dark", "points somewhere else"):
        assert hidden not in page
    # An address with another camera in it does not help either.
    reader = authorized_health_reader(site.context(token))
    now = utcnow()
    assert reader.transitions(now - timedelta(days=1), now, camera_id="cam-b") == []


def test_a_change_of_access_counts_at_the_next_refresh(site) -> None:
    site.watch("cam-a", GOOD)
    site.watch("cam-b", GOOD)
    token = site.account("reviewer", Role.REVIEWER, ["cam-a", "cam-b"])
    at = show(token)
    at.selectbox(key="camera_health_camera").select("cam-b/usb").run(timeout=60)
    assert at.selectbox(key="camera_health_camera").value == "cam-b/usb"
    user = site.service.get_user_by_username("reviewer")
    site.service.set_camera_grants(user.user_id, ["cam-a"], actor=_cli_actor())
    at.run(timeout=60)
    assert not at.exception
    assert at.selectbox(key="camera_health_camera").value == "cam-a/usb"
    assert "cam-b" not in text(at)
    site.service.set_camera_grants(user.user_id, [], actor=_cli_actor())
    at.run(timeout=60)
    assert "cam-a" not in text(at)
    assert "Live camera connection telemetry unavailable" in text(at)


def test_guests_and_the_public_demo_get_no_reader(site, monkeypatch) -> None:
    site.watch("cam-a", GOOD)
    guest = site.context(site.account("guest", Role.GUEST))
    with pytest.raises(AuthorizationError):
        authorized_health_reader(guest)
    at = AppTest.from_file(str(PAGE))
    at.session_state["_lumen_dashboard_session_token"] = site.token("guest")
    at.run(timeout=60)
    assert "Access denied" in at.error[0].value
    assert "cam-a" not in text(at)
    admin = site.context(site.token("admin"))
    assert authorized_health_reader(admin).current()
    demo = get_settings().model_copy(update={"demo_mode": "public"})
    with pytest.raises(AuthorizationError):
        authorized_health_reader(admin, demo)


@pytest.mark.parametrize(("role", "link"), [
    (Role.ENGINEER, "Check the zones of cam-a"), (Role.VIEWER, "See the zones of cam-a"), (Role.REVIEWER, None),
])
def test_after_a_move_the_zones_are_offered_to_those_who_may(site, role, link) -> None:
    site.watch("cam-a", MOVED)
    token = site.account("person", role, ["cam-a"] if role is Role.REVIEWER else None)
    at = AppTest.from_file(str(APP))
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run(timeout=60)
    if role is Role.REVIEWER:  # The page is not in this role's menu, so open it directly.
        at = show(token)
    else:
        at.switch_page("app_pages/system_health.py").run(timeout=60)
    assert not at.exception
    page = text(at)
    assert "The camera points somewhere else" in page
    assert "The view last matched its start at" in page
    assert (link in page) if link else ("Ask an engineer to check the zones" in page)


def test_repeated_refreshes_write_nothing_and_start_nothing(site, monkeypatch) -> None:
    site.watch("cam-a", GOOD)
    path = history_path(get_settings())
    before = path.read_bytes()
    monkeypatch.setattr(HealthHistory, "write", lambda self: pytest.fail("the page wrote health"))
    monkeypatch.setattr("lumen.camera.observer.CameraHealthObserver.__init__", lambda *_, **__: pytest.fail("started"))
    at = show(site.token("admin"))
    for _ in range(4):
        at.run(timeout=60)
        assert not at.exception
    assert path.read_bytes() == before


def test_the_panel_can_be_hidden_while_watching_goes_on(site, monkeypatch) -> None:
    from lumen.camera.observer import CameraHealthObserver, watch_camera

    site.watch("cam-a", DARK)
    monkeypatch.setenv("LUMEN_CAMERA_HEALTH_PANEL", "false")
    get_settings.cache_clear()
    page = text(show(site.token("admin")))
    assert "cam-a" not in page
    assert "Live camera connection telemetry unavailable" in page
    with watch_camera("cam-b", "usb") as health:
        assert isinstance(health, CameraHealthObserver)
    reader = authorized_health_reader(site.context(site.token("admin")))
    assert {item.camera_id for item in reader.current()} == {"cam-a", "cam-b"}


def test_watching_off_is_said(site, monkeypatch) -> None:
    site.watch("cam-a", GOOD, ago_s=500)
    monkeypatch.setenv("LUMEN_CAMERA_HEALTH_MONITORING", "false")
    get_settings.cache_clear()
    assert "Watching is turned off" in text(show(site.token("admin")))


def test_finished_recordings_are_history(site) -> None:
    seed_run(site.repository, site.path / "outputs" / "run-1", [make_event()], recorded_ml=True)
    page = text(show(site.token("admin")))
    assert "It says nothing about the camera now" in page
    assert "Watched now" not in page
    assert "Not measured" in page


def test_recorded_movement_uses_the_newest_run_of_each_camera(monkeypatch) -> None:
    def run(camera, exceeded):
        motion = CameraMotionStats(
            expected_static=True, threshold_px=3, frames_analyzed=5, frames_with_motion=5 * exceeded,
            median_motion_px=1, p95_motion_px=1, max_motion_px=1, exceeded=exceeded,
        )
        return SimpleNamespace(manifest=SimpleNamespace(
            camera_id=camera, finished_at=utcnow(), camera_motion=motion,
        ))

    tables = []
    monkeypatch.setattr(camera_health, "data_table", lambda data, **_: tables.append(data))
    camera_health.render_recorded_camera_state([run("a", True), run("a", False), run("b", False)])
    assert tables[0]["Movement in that recording"].tolist() == ["Moved", "Stayed still"]


def test_the_panel_joins_repeats_but_the_history_keeps_them(site) -> None:
    pictures = GOOD + (DARK + GOOD) * 3
    site.watch("cam-a", pictures)
    reader = authorized_health_reader(site.context(site.token("admin")))
    now = utcnow()
    changes = reader.transitions(now - timedelta(days=1), now + timedelta(seconds=1))
    dark = [item for item in changes if item.subject == "dark"]
    assert len(dark) == 6
    joined = coalesce([item for item in dark if item.state == "active"])
    assert [count for _, count in joined] == [3]
    assert joined[0][0].at == max(item.at for item in dark if item.state == "active")


def test_names_from_outside_are_shown_as_text(site) -> None:
    site.watch("cam-a", GOOD, label="[click](https://example.test) **bold**")
    at = show(site.token("admin"))
    shown = next(item.value for item in at.markdown if "click" in item.value)
    assert r"\[click\]\(https\:" in shown


def test_the_worker_answer_is_limited_too(site, monkeypatch) -> None:
    site.watch("cam-a", GOOD)
    remote = HealthHistory.from_export(site.history.export(utcnow() - timedelta(days=1), utcnow()))
    monkeypatch.setattr(camera_health, "_worker_history", lambda settings: remote)
    history_path(get_settings()).unlink()
    assert authorized_health_reader(site.context(site.token("admin"))).current()
    other = site.context(site.account("reviewer", Role.REVIEWER, ["cam-z"]))
    assert authorized_health_reader(other).current() == []
