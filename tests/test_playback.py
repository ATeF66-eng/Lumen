"""Playback ties every picture to its real moment, says where there is none, and shows an original only to who may see it."""

from __future__ import annotations

import base64
import json
import re
import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import PERMISSION_BY_ID, Permission, Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import Settings, get_settings
from lumen.dashboard import live_replay, usb_media
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.live_replay import MOST_SECONDS, ReplayBuffer
from lumen.dashboard.playback import (
    Timing,
    align,
    clock,
    markers_of,
    original_of,
    player_html,
    timing_of,
)
from lumen.dashboard.runtime import _open_repository
from lumen.dashboard.usb_session import CameraSession, Preview
from lumen.ingestion.usb_camera import CameraDevice
from lumen.live_stream import BOUNDARY
from lumen.storage import EventFilter
from tests.test_reports import DAY, R, account, add

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
SCRIPT = APP.parent / "assets/playback.js"
PASSWORD = "A long password for tests only"


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_DATA_ROOT": str(tmp_path / "data"), "LUMEN_AUTH_SECRET": "playback-signing-value-0001-abcdefghi",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        get_settings.cache_clear()
        _open_repository.clear()
        clear_auth_context_cache()

    fresh()
    yield
    fresh()


def film(path: Path, fps: float, frames: int, size=(64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for index in range(frames):
        writer.write(np.full((size[1], size[0], 3), index * 7 % 255, np.uint8))
    writer.release()
    return path


# ---------- Time ----------


def test_every_third_picture_of_a_faster_source() -> None:
    timing = align(tuple(index / 10 for index in range(300)), 10, 300, constant=False)
    assert timing == Timing(((0.0, 0.0),), (), 30.0) and timing.source(12.3) == pytest.approx(12.3)


def test_a_source_whose_rate_does_not_divide() -> None:
    """29.97 pictures a second, ten of them analyzed: single times are a little off, but never by half a picture."""
    chosen = [round(index * 2.997) / 29.97 for index in range(3000)]
    timing = align(tuple(chosen), 10, 3000, constant=False)
    assert timing.reason is None
    for index in range(0, 3000, 37):
        assert timing.source(index / 10) == pytest.approx(chosen[index], abs=0.06)


def test_an_analysis_that_began_later_and_left_a_part_out() -> None:
    times = tuple(20 + index / 10 for index in range(50)) + tuple(40 + index / 10 for index in range(50))
    timing = align(times, 10, 100, constant=False)
    assert timing.start == 20 and timing.end == 45 and timing.gaps == ((25.0, 40.0),)
    assert (timing.source(0), timing.source(4.9), timing.source(5.0)) == (20, pytest.approx(24.9), 40)
    # A moment inside the gap goes to the first picture after it.
    assert (timing.video(22), timing.video(30), timing.video(41)) == (2, 5, 6)
    for second in (20, 23.4, 40, 44.9):
        assert timing.source(timing.video(second)) == pytest.approx(second, abs=1e-6)


def test_a_live_recording_repeats_its_last_picture() -> None:
    times = tuple(index / 5 for index in range(50)) + tuple(20 + index / 5 for index in range(50))
    timing = align(times, 5, 150, constant=True)
    assert timing.points == ((0.0, 0.0),) and timing.gaps == ((10.0, 20.0),)
    assert align(times, 5, 100, constant=True).reason == "times_differ"


@pytest.mark.parametrize(("times", "fps", "frames", "reason"), [
    ((), 10, 0, "no_times"), ((1.0,), 10, 1, "no_times"), ((0, 2, 1), 10, 3, "no_times"), ((0, .1, .2), 0, 3, "no_times"),
    (tuple(index / 10 for index in range(100)), 10, 80, "times_differ"),
    # The file runs at another speed than its pictures.
    (tuple(index / 10 for index in range(1000)), 25, 1000, "times_differ"),
])
def test_files_that_do_not_fit_have_no_time_line(times, fps, frames, reason) -> None:
    assert align(times, fps, frames, constant=False).reason == reason


def test_times_are_read_from_the_run(repository, tmp_path) -> None:
    run = recorded(repository, tmp_path)
    video = run.output_dir / "annotated.mp4"
    assert timing_of(run, video).start == 5
    (run.output_dir / "frames.jsonl").write_text("{broken", encoding="utf-8")
    assert timing_of(run, video).reason == "no_times"
    (run.output_dir / "frames.jsonl").unlink()
    assert timing_of(run, video).reason == "no_times"


def test_how_a_time_is_written() -> None:
    assert [clock(value) for value in (0, 59.96, 75.25, 3725)] == ["00:00.0", "01:00.0", "01:15.2", "1:02:05.0"]


# ---------- A recording ----------


def recorded(repository, root: Path, run_id="run", *, original=True, camera="cam01", **changes):
    """Store ten seconds of a source at 30 pictures a second, analyzed from second 5 at 10 a second."""
    source = film(root / "out/uploads" / f"{run_id}.mp4", 30, 450)
    folder = root / run_id
    film(folder / "annotated.mp4", 10, 100)
    (folder / "frames.jsonl").write_text(
        "\n".join(json.dumps({"video_time_s": 5 + index / 10}) for index in range(100)), encoding="utf-8")
    add(repository, root, run_id, DAY + timedelta(hours=8), camera=camera, reviews=(R.PENDING, R.CONFIRMED), offsets=[7, 12],
        video_path=str(source), source_fps=30.0, source_width=64, source_height=48,
        outputs={"annotated_video": "annotated.mp4", "frames": "frames.jsonl"}, **changes)
    if not original:
        source.unlink()
    return repository.get_run(run_id)


def test_the_original_is_checked_by_itself(repository, tmp_path) -> None:
    run, settings = recorded(repository, tmp_path), get_settings()
    path, problem = original_of(run, account(Role.ENGINEER), settings)
    assert problem is None and path.name == "run.mp4"
    assert original_of(run, account(Role.OPERATOR), settings) == (None, "no_right")
    assert original_of(run, account(Role.REVIEWER, "other", extra=[Permission.RUNS_ORIGINAL]), settings) == (None, "no_right")
    assert PERMISSION_BY_ID[Permission.RUNS_ORIGINAL].allowed_roles == {Role.ENGINEER, Role.ADMIN}

    def but(**changes):
        manifest = run.manifest.model_copy(update=changes)
        return original_of(SimpleNamespace(manifest=manifest, output_dir=run.output_dir), account(Role.ADMIN), settings)[1]

    assert but(video_path="live://cam01") == "live" and but(source_fps=25.0) == "changed" and but(source_width=640) == "changed"
    # A manifest can name any file of the computer. Only the folders of Lumen are served.
    private = film(tmp_path / "private/holiday.mp4", 30, 5)
    assert but(video_path=str(private)) == "outside"
    assert but(video_path=str(tmp_path / "out/uploads/../../private/holiday.mp4")) == "outside"
    other = tmp_path / "data/raw/film.avi"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"x")
    assert but(video_path=str(other)) == "format"
    (tmp_path / "out/uploads/run.mp4").unlink()
    assert but() == "missing"


def test_markers_and_gaps_are_on_the_time_line(repository, tmp_path) -> None:
    run = recorded(repository, tmp_path)
    timing = timing_of(run, run.output_dir / "annotated.mp4")
    events = repository.event_page(EventFilter(run_id="run")).events
    events[0] = events[0].model_copy(update={"start_video_time_s": 7.0, "end_video_time_s": 9.0})
    events[1] = events[1].model_copy(update={"start_video_time_s": 99.0, "end_video_time_s": 99.5})
    markers = markers_of(events, timing)
    assert [item.at for item in markers] == [7.0]
    html = player_html(("/x", "/y", "ab"), None, timing, markers, label='<b>"x"</b>', starts_at=None, timezone="UTC", focus=None)
    assert "left:20.000%" in html and "<b>&quot;" not in html and "&lt;b&gt;&quot;x&quot;" in html
    assert "data-original" not in html and "Compare" not in html


@pytest.fixture
def staff(repository):
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="boss", password=PASSWORD)

    def token(role: Role, *cameras: str) -> str:
        user = service.create_user(username=role.value, password=PASSWORD, role=role)
        if cameras:
            service.set_camera_grants(user.user_id, list(cameras), actor=_cli_actor())
        return service.authenticate_password(identifier=role.value, password=PASSWORD).token

    token.service = service
    return token


def page(token: str, name: str, monkeypatch) -> AppTest:
    """Open a page. Outside a real server no addresses are issued, so a test makes them."""
    monkeypatch.setattr("lumen.dashboard.evidence_media._enabled", True)
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    at.switch_page(f"app_pages/{name}.py").run()
    assert not at.exception, at.exception
    return at


def players(at: AppTest) -> list[str]:
    return [item.proto.body for item in at.get("html") if "data-lumen-playback" in item.proto.body]


def text(at: AppTest) -> str:
    return " ".join(item.value for group in (at.markdown, at.caption, at.info) for item in group)


@pytest.mark.parametrize("name", ["events_review", "detection_tracking", "live_monitoring"])
def test_the_player_is_on_every_page_that_shows_recordings(repository, tmp_path, staff, monkeypatch, name) -> None:
    recorded(repository, tmp_path)
    at = page(staff(Role.ENGINEER), name, monkeypatch)
    (html,) = players(at)
    assert "Compare with original" in html and "The original has no boxes" in text(at)
    assert str(tmp_path) not in html and "run.mp4" not in html
    before = html.split("<script>")[0]
    at.run()
    # The same text again, so the browser keeps the player it has.
    assert players(at)[0].split("<script>")[0] == before


def test_an_operator_has_the_time_line_and_no_original(repository, tmp_path, staff, monkeypatch) -> None:
    recorded(repository, tmp_path)
    at = page(staff(Role.OPERATOR), "detection_tracking", monkeypatch)
    assert "Compare with original" not in players(at)[0] and "Your role may not watch original videos" in text(at)


def test_a_missing_original_leaves_the_rest(repository, tmp_path, staff, monkeypatch) -> None:
    recorded(repository, tmp_path, original=False)
    at = page(staff(Role.ADMIN), "detection_tracking", monkeypatch)
    assert "Compare" not in players(at)[0] and "not on this computer any more" in text(at)


def test_unclear_times_leave_only_the_video(repository, tmp_path, staff, monkeypatch) -> None:
    run = recorded(repository, tmp_path)
    (run.output_dir / "frames.jsonl").unlink()
    at = page(staff(Role.ADMIN), "detection_tracking", monkeypatch)
    assert not players(at) and "No timeline: The times of the analyzed pictures are missing" in text(at)


def test_from_the_time_line_to_the_review(repository, tmp_path, staff, monkeypatch) -> None:
    recorded(repository, tmp_path)
    at = page(staff(Role.OPERATOR), "detection_tracking", monkeypatch)
    box = at.selectbox(key="playback_detections_event")
    if len(box.options) < 1:
        pytest.fail("no observation on the time line")
    chosen = box.value
    at.button(key="playback_detections_open").click().run()
    assert not at.exception and at.selectbox(key="event_selector").value == chosen


def test_an_original_stops_when_the_right_is_gone(repository, tmp_path, staff) -> None:
    from lumen.dashboard import evidence_media

    run = recorded(repository, tmp_path)
    token = staff(Role.ENGINEER)
    evidence_media.evidence_media_routes()
    issue = evidence_media._issue_asset
    path = Path(run.manifest.video_path)
    original = issue(evidence_media._Asset(path, "video/mp4", Permission.RUNS_ORIGINAL, "cam01"), token)
    annotated = issue(evidence_media._Asset(run.output_dir / "annotated.mp4", "video/mp4", Permission.RUNS_READ, "cam01"), token)
    with TestClient(Starlette(routes=evidence_media.evidence_media_routes()), base_url="https://lumen.test") as client:
        for exchange, _, proof in (original, annotated):
            assert client.post(exchange, headers={"Authorization": f"Bearer {proof}"}).status_code == 204
        assert client.get(original[1]).status_code == client.head(annotated[1]).status_code == 200
        user = staff.service.get_user_by_username("engineer")
        staff.service.change_user_role(user.user_id, new_role=Role.VIEWER, actor=_cli_actor())
        assert client.head(original[1]).status_code in {401, 403}


def test_the_script_sets_up_each_player_once_and_lets_go() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    assert ":not([data-loaded])" in script
    # Every listener ends with the player.
    ends = re.findall(r"addEventListener\((?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*\)", script)
    assert len(ends) == script.count("addEventListener(") and all("listen)" in item for item in ends)
    for part in ("leave.abort()", "observer.disconnect()", 'removeAttribute("src")', "clearInterval(timer)"):
        assert part in script
    assert "localStorage" not in script and "caches" not in script


# ---------- Looking back ----------


def test_the_buffer_keeps_only_the_last_seconds() -> None:
    buffer = ReplayBuffer("cam01", 10)
    for second in range(30):
        buffer.add(f"p{second}", now=second)
    kept = buffer.pictures(now=29)
    # A picture of exactly ten seconds ago is too old.
    assert [item[1] for item in kept] == [f"p{second}" for second in range(20, 30)]
    assert buffer.pictures(now=100) == []
    assert ReplayBuffer("x", 999).seconds == MOST_SECONDS
    buffer.close()


def test_the_buffer_has_a_limit_in_bytes(monkeypatch) -> None:
    monkeypatch.setattr(live_replay, "MOST_BYTES", 100)
    buffer = ReplayBuffer("cam01", 30)
    for second in range(20):
        buffer.add("x" * 30, now=second)
    assert len(buffer.pictures(now=19)) == 3
    buffer.close()


def test_the_buffer_empties_itself_when_pictures_stop() -> None:
    buffer = ReplayBuffer("cam01", 0.2)
    buffer.add("private")
    done = threading.Event()
    done.wait(0.7)
    assert not buffer._pictures and buffer._timer is None


def test_a_closed_buffer_takes_nothing() -> None:
    buffer = ReplayBuffer("cam01", 5)
    buffer.add("private")
    buffer.close()
    buffer.add("late")
    assert buffer.pictures() == [] and buffer._timer is None
    assert ReplayBuffer("cam01", 0).closed


ONE, TWO = CameraDevice("Cam", "first"), CameraDevice("Cam", "second")


class Worker:
    """Stands in for the camera program."""

    def __init__(self) -> None:
        self.stdin = SimpleNamespace(write=lambda _text: None, flush=lambda: None, close=lambda: None)

    def poll(self):
        return None


def session(monkeypatch, seconds: int) -> CameraSession:
    monkeypatch.setenv("LUMEN_LIVE_REPLAY_SECONDS", str(seconds))
    get_settings.cache_clear()
    run = CameraSession()
    monkeypatch.setattr(run, "_launch", Worker)
    run._worker = Worker()
    return run


def boss():
    return account(Role.ADMIN)


def test_looking_back_is_off_by_default(monkeypatch) -> None:
    assert Settings.model_fields["live_replay_seconds"].default == 0
    run = session(monkeypatch, 0)
    run.start(boss(), ONE)
    assert run.replay is None


def test_another_camera_and_stop_forget_everything(monkeypatch) -> None:
    run = session(monkeypatch, 10)
    run.start(boss(), ONE)
    first = run.replay
    first.add("private")
    run.running = False
    run.start(boss(), TWO)
    assert first.closed and first.pictures() == [] and run.replay.camera_id == TWO.camera_id and run.replay.pictures() == []
    second = run.replay
    second.add("private")
    run.stop(boss())
    assert second.closed and second.pictures() == [] and run.replay is None


JPEG = base64.b64encode(cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()).decode()


@pytest.fixture
def stream(monkeypatch, staff):
    """A running camera with two pictures to look back at, and a browser that asks for them."""
    run = session(monkeypatch, 10)
    monkeypatch.setenv("LUMEN_DASHBOARD_USB_CAMERA", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(usb_media, "_enabled", True)
    run.start(boss(), ONE)
    run.preview = Preview(camera_id=ONE.camera_id)
    for _ in range(2):
        run.replay.add(JPEG)

    def ask(token: str):
        path, proof = usb_media.issue_usb_media(token, run)
        client = TestClient(Starlette(routes=[usb_media.enable_usb_media_route()]), base_url="https://lumen.test")
        assert client.post(path, headers={"Authorization": f"Bearer {proof}"}).status_code in {204, 403}
        return client.get(f"{path}?replay=1")

    ask.run = run
    return ask


def test_looking_back_needs_both_rights_and_the_camera(stream, staff) -> None:
    answer = stream(staff(Role.OPERATOR))
    assert answer.status_code == 200 and answer.content.count(f"--{BOUNDARY}".encode()) == 2
    assert "no-store" in answer.headers["cache-control"]
    assert stream(staff(Role.VIEWER)).status_code in {401, 403}
    assert stream(staff(Role.REVIEWER, "cam02")).status_code in {401, 403}


def test_nothing_is_left_after_the_camera_stopped(stream, staff) -> None:
    token = staff(Role.OPERATOR)
    stream.run.stop(boss())
    assert stream(token).status_code == 404


def test_the_button_appears_only_when_it_is_on(monkeypatch) -> None:
    shown = []
    monkeypatch.setattr(usb_media.st, "html", lambda text, **_: shown.append(text))
    usb_media.render_live_player(("/x", "ab"))
    usb_media.render_live_player(("/x", "ab"), look_back=10)
    assert "<button" not in shown[0] and "Last 10 seconds</button>" in shown[1]


def test_looking_back_ends_when_the_setting_is_off(stream, staff, monkeypatch) -> None:
    token = staff(Role.OPERATOR)
    monkeypatch.setenv("LUMEN_LIVE_REPLAY_SECONDS", "0")
    get_settings.cache_clear()
    assert stream(token).status_code == 401
