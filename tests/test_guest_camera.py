"""The web address of the visitor camera: proof, limits, turns, and what each answer means."""

from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from lumen.auth.rbac import Permission
from lumen.config import Settings
from lumen.dashboard import guest_camera, model_training, usb_session
from lumen.dashboard import inference_resources as resources
from lumen.dashboard.guest_runtime import GuestCamera, GuestProcess, Result
from lumen.dashboard.guest_settings import (
    GuestChoices,
    load_choices,
    save_choices,
    starting_choices,
)


def jpeg(width: int = 320, height: int = 240) -> bytes:
    return cv2.imencode(".jpg", np.full((height, width, 3), 90, np.uint8))[1].tobytes()


class Process:
    """A stand-in for the detection process that answers every picture at once."""

    shared, running, gone = False, True, False
    model_status, load_seconds = "TEST", 1.0

    def __init__(self) -> None:
        self.camera, self.silent, self.pictures = None, False, []

    def add(self, camera) -> None:
        self.camera = camera
        camera.receive("state", {"status": "detecting", "events": [{"id": "1", "text": "Possible phone use"}]}, b"")

    def remove(self, camera) -> None:
        self.running, self.gone = False, True

    def send(self, meta, payload=b"", *, wait=True) -> bool:
        self.pictures.append((meta["frame"], meta["quality"]))
        if not self.silent:
            self.camera.receive("result", {
                "frame": meta["frame"], "objects": 2, "fps": 9.5, "ms": 40, "classes": {"Person": 2},
            }, b"drawn")
        return True


@pytest.fixture
def visit(monkeypatch, tmp_path):
    settings = Settings(
        _env_file=None, demo_mode="normal", dashboard_usb_camera=True, output_dir=tmp_path,
    )
    state = SimpleNamespace(
        settings=settings, status={}, asked=[], training=None, live=False, processes=[], memory=None,
    )

    def session_status(token, permission, **_):
        state.asked.append(permission)
        return state.status.get(token, 204)

    def start(self, wanted):
        state.processes.append(Process())
        return GuestCamera(state.processes[-1], "1")

    for name, value in {
        "get_settings": lambda: settings, "_grants": {}, "_service": None, "_enabled": True,
        "_AUTH_INTERVAL_SECONDS": 0, "running_job": lambda: state.training,
        "media_session_status": session_status, "_RESULT_WAIT_SECONDS": 0.05,
    }.items():
        monkeypatch.setattr(guest_camera, name, value)
    monkeypatch.setattr(guest_camera.GuestRuntime, "start", start)
    monkeypatch.setattr(resources, "live_running", lambda: state.live)
    monkeypatch.setattr(resources, "missing_memory", lambda *_: state.memory)
    client = TestClient(Starlette(routes=[guest_camera.enable_guest_camera_route()]))
    turns: dict[str, str] = {}

    def call(user: str, action: str, *, proof=None, tab="", body=None, **headers):
        account = SimpleNamespace(user_id=user, can=lambda _: True)
        url, real = guest_camera.issue_guest_camera(account, user + tab)
        answer = client.post(f"{url}?do={action}", content=body, headers={
            "Authorization": f"Bearer {proof or real}", "X-Lumen-Turn": turns.get(user + tab, ""), **headers,
        })
        if answer.headers.get("content-type") == "application/json" and answer.json().get("turn"):
            turns[user + tab] = answer.json()["turn"]
        return answer

    def start_turn(user: str, tab: str = ""):
        assert call(user, "request", tab=tab).json()["phase"] == "reserved"
        answer = call(user, "begin", tab=tab)
        assert (answer.status_code, answer.json()["phase"]) == (200, "active")

    def picture(user: str, frame: int = 1, body=None, tab="", quality="medium", **headers):
        return call(user, "picture", tab=tab, body=jpeg() if body is None else body, **{
            "Content-Type": "image/jpeg", "X-Lumen-Frame": str(frame), "X-Lumen-Quality": quality, **headers,
        })

    state.client, state.call, state.start, state.picture, state.turns = client, call, start_turn, picture, turns
    yield state
    if guest_camera._service is not None:
        guest_camera._service._closed.set()


def test_a_visitor_gets_only_their_own_pictures(visit) -> None:
    assert visit.picture("ann").status_code == 410
    visit.start("ann")
    answer = visit.picture("ann", 7)
    assert (answer.status_code, answer.content) == (200, b"drawn")
    assert answer.headers["cache-control"] == "no-store"
    state = json.loads(answer.headers["x-lumen-state"])
    assert (state["frame"], state["objects"], state["classes"]) == (7, 2, {"Person": 2})
    assert state["events"][0]["text"] == "Possible phone use"
    assert 0 < state["seconds"] <= 600
    assert visit.picture("bob").status_code == 410
    # Bob cannot use Ann's turn, even if he knew its name.
    assert visit.picture("bob", **{"X-Lumen-Turn": visit.turns["ann"]}).status_code == 410
    assert set(visit.asked) == {Permission.LIVE_OWN_CAMERA}


def test_the_line_over_the_web(visit) -> None:
    visit.start("ann")
    waiting = visit.call("bob", "request").json()
    assert (waiting["phase"], waiting["position"]) == ("waiting", 1)
    assert 590 < waiting["estimate"] <= 600
    assert "ann" not in json.dumps(waiting)
    answer = visit.call("bob", "begin")
    assert answer.status_code == 409  # Not his turn.
    assert len(visit.processes) == 1
    assert visit.call("ann", "stop").status_code == 204
    assert visit.call("bob", "status").json()["phase"] == "reserved"
    assert visit.call("bob", "leave").status_code == 204
    assert visit.call("bob", "status").json()["phase"] == "none"


def test_a_second_tab_takes_over_without_new_time_or_models(visit) -> None:
    visit.start("ann")
    visit.picture("ann", 30)
    other = visit.call("ann", "request", tab="2")
    assert (other.status_code, other.json()["phase"], other.json()["turn"]) == (409, "elsewhere", "")
    moved = visit.call("ann", "takeover", tab="2").json()
    assert (moved["phase"], moved["frame"]) == ("active", 30)
    assert visit.picture("ann", 31).json() == {"reason": "moved"}
    assert visit.picture("ann", 31, tab="2").status_code == 200
    # The old tab closing now does not end the turn.
    visit.call("ann", "stop")
    assert visit.picture("ann", 32, tab="2").status_code == 200
    assert len(visit.processes) == 1


def test_a_pause_continues_the_same_turn(visit) -> None:
    visit.start("ann")
    visit.picture("ann", 12)
    view = visit.call("ann", "request").json()
    assert (view["phase"], view["frame"]) == ("active", 12)
    assert visit.picture("ann", view["frame"] + 1).status_code == 200


def test_late_and_repeated_pictures(visit) -> None:
    visit.start("ann")
    assert visit.picture("ann", 5).status_code == 200
    assert visit.picture("ann", 4).status_code == 204  # Too late: neither used nor answered.
    assert [frame for frame, _ in visit.processes[0].pictures] == [5]
    visit.processes[0].silent = True
    assert visit.picture("ann", 6).status_code == 204  # An old result is never sent twice.


@pytest.mark.parametrize(("body", "headers", "status"), [
    (b"", {}, 400),
    (b"\x89PNG not a jpeg", {}, 415),
    (jpeg(), {"Content-Type": "image/png"}, 415),
    (jpeg(), {"Content-Type": "application/octet-stream"}, 415),
    (jpeg()[:15], {}, 400),
    (b"\xff\xd8" + bytes(450_000), {}, 413),
    (jpeg(2000, 40), {}, 413),
    (jpeg(1900, 1400), {}, 413),
    (jpeg(16, 16), {}, 400),
    (jpeg(), {"X-Lumen-Frame": "-1"}, 400),
    (jpeg(), {"X-Lumen-Frame": "9" * 40}, 400),
    (jpeg(), {"X-Lumen-Quality": "best"}, 400),
])
def test_bad_pictures_are_refused_and_the_turn_goes_on(visit, body, headers, status) -> None:
    visit.start("ann")
    assert visit.picture("ann", 1, body, **headers).status_code == status
    assert visit.processes[0].pictures == []
    assert visit.picture("ann", 2).status_code == 200


@pytest.mark.parametrize("size", [(1280, 720), (720, 1280), (1920, 1080)])
def test_every_quality_fits_the_limits(visit, size) -> None:
    visit.start("ann")
    assert visit.picture("ann", 1, jpeg(*size), quality="high").status_code == 200
    assert visit.processes[0].pictures == [(1, 78)]


def test_a_large_body_is_not_read_to_the_end(visit) -> None:
    visit.start("ann")
    sent = []

    def endless():
        for _ in range(1000):
            sent.append(1)
            yield bytes(100_000)

    assert visit.picture("ann", 1, endless()).status_code == 413


def test_the_picture_rate_is_limited(visit) -> None:
    visit.start("ann")
    codes = [visit.picture("ann", frame).status_code for frame in range(1, 60)]
    assert codes[0] == 200
    assert 429 in codes
    limited = visit.picture("ann", 99)
    assert limited.status_code == 200 or limited.headers["retry-after"] == "1"


def test_only_a_few_requests_at_once(visit) -> None:
    visit.start("ann")
    service = guest_camera.guest_service()
    service.in_flight["ann"] = 3
    assert visit.picture("ann").status_code == 429
    service.in_flight["ann"] = 2
    assert visit.picture("ann").status_code == 200
    assert service.in_flight["ann"] == 2


def test_starting_again_and_again_is_limited(visit) -> None:
    codes = []
    for _ in range(8):
        answer = visit.call("ann", "request")
        if answer.status_code == 429:
            codes.append(429)
            continue
        codes.append(visit.call("ann", "begin").status_code)
        visit.call("ann", "stop")
    assert codes[:5] == [200] * 5
    assert codes[5] == 429
    assert int(visit.call("ann", "begin").headers["retry-after"]) >= 1
    assert visit.call("bob", "request").status_code == 200  # Others are not affected.


def test_requests_need_the_proof_and_a_valid_session(visit) -> None:
    assert visit.call("ann", "request", proof="0" * 64).status_code == 401
    assert visit.call("ann", "request", **{"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert visit.call("ann", "other").status_code == 400
    assert visit.client.get("/_lumen/guest-camera/" + "a" * 64).status_code == 405
    visit.start("ann")
    visit.status["ann"] = 401  # Signed out, disabled, or changed role.
    assert visit.picture("ann").status_code == 401
    assert visit.processes[0].gone
    assert guest_camera.guest_service().desk.counts()["active"] == 0


def test_one_signed_out_tab_does_not_end_the_other(visit) -> None:
    visit.start("ann")
    visit.call("ann", "request", tab="2")
    visit.status["ann2"] = 401
    assert visit.call("ann", "status", tab="2").status_code == 401
    assert visit.picture("ann").status_code == 200


def test_turned_off_means_not_found(visit) -> None:
    url, proof = guest_camera.issue_guest_camera(SimpleNamespace(user_id="ann", can=lambda _: True), "ann")
    visit.settings.guest_cameras = 0
    assert visit.client.post(f"{url}?do=request", headers={"Authorization": f"Bearer {proof}"}).status_code == 404
    visit.settings.guest_cameras = 1
    assert guest_camera.issue_guest_camera(SimpleNamespace(user_id="x", can=lambda _: False), "x") is None


@pytest.mark.parametrize(("why", "field"), [("training", "training"), ("live", "live")])
def test_training_and_the_site_camera_come_first(visit, why, field) -> None:
    visit.start("ann")
    setattr(visit, field, True)
    answer = visit.picture("ann")
    guest_camera.guest_service().desk.tick()
    answer = visit.picture("ann", 2)
    assert (answer.status_code, answer.json()) == (410, {"reason": why})
    assert visit.processes[0].gone
    view = visit.call("bob", "request").json()
    assert (view["phase"], view["blocked"]) == ("waiting", why)
    setattr(visit, field, None if field == "training" else False)
    assert visit.call("bob", "status").json()["phase"] == "reserved"


def test_the_site_camera_may_be_shared_on_purpose(visit) -> None:
    visit.live = True
    guest_camera.guest_service().change(GuestChoices(during_live=True))
    visit.start("ann")


def test_too_little_memory(visit) -> None:
    visit.memory = "Free memory is 900 MB; a visitor needs 4500 MB."
    view = visit.call("ann", "request").json()
    assert (view["phase"], view["blocked"]) == ("waiting", "memory")
    assert "900" not in json.dumps(view)  # Numbers about the computer are for administrators.
    assert "900" in guest_camera.guest_report()["memory_problem"]


def test_a_process_that_does_not_start(visit, monkeypatch) -> None:
    def broken(self, wanted):
        raise OSError("C:/secret/python.exe is missing")

    monkeypatch.setattr(guest_camera.GuestRuntime, "start", broken)
    assert visit.call("ann", "request").json()["phase"] == "reserved"
    answer = visit.call("ann", "begin")
    assert (answer.status_code, answer.json()) == (503, {"reason": "unavailable"})
    assert visit.call("ann", "status").json()["phase"] == "reserved"


def test_nothing_secret_reaches_the_log(visit, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    visit.start("ann")
    visit.picture("ann")
    visit.picture("ann", 2, b"\xff\xd8broken")
    proof = guest_camera.issue_guest_camera(SimpleNamespace(user_id="ann", can=lambda _: True), "ann")[1]
    own = "\n".join(record.getMessage() for record in caplog.records if record.name.startswith("lumen"))
    assert proof not in caplog.text
    assert visit.turns["ann"] not in caplog.text
    assert "drawn" not in own


def test_grants_are_bounded(visit) -> None:
    for number in range(300):
        guest_camera.issue_guest_camera(SimpleNamespace(user_id="a", can=lambda _: True), f"s{number}")
    assert len(guest_camera._grants) == 256


def test_results_are_handed_out_once_and_forgotten_at_the_end() -> None:
    process = Process()
    process.silent = True
    camera = GuestCamera(process, "1")
    camera._result = Result(b"a", 1, 0, 1.0, 1.0, {})
    assert camera.take(0).frame == 1
    assert camera.take(0) is None
    camera._result = Result(b"b", 2, 0, 1.0, 1.0, {})
    camera.close()
    assert camera.take(0) is None
    camera.receive("result", {"frame": 3, "objects": 0, "fps": 1, "ms": 1, "classes": {}}, b"late")
    assert camera.take(0) is None


def test_unreadable_results_end_the_process(monkeypatch) -> None:
    process = GuestProcess.__new__(GuestProcess)
    with pytest.raises((KeyError, TypeError)):
        process._handle({}, b"")


# ---------- Settings ----------


def test_saved_choices_survive_and_a_damaged_file_closes_the_door(tmp_path) -> None:
    settings = Settings(_env_file=None, demo_mode="normal", output_dir=tmp_path, guest_session_seconds=300)
    assert load_choices(settings) == starting_choices(settings)
    save_choices(settings, starting_choices(settings).model_copy(update={"cooldown_seconds": 5}))
    assert load_choices(settings).cooldown_seconds == 5
    # The environment still decides everything that was not changed here.
    changed = settings.model_copy(update={"guest_session_seconds": 900})
    assert load_choices(changed).session_seconds == 900
    (tmp_path / "guests" / "settings.json").write_text("{broken", encoding="utf-8")
    assert not load_choices(settings).enabled


def test_settings_are_checked_and_safe_by_default() -> None:
    settings = Settings(_env_file=None, demo_mode="normal")
    assert (settings.guest_cameras, settings.guest_inference_mode) == (1, "isolated")
    assert not settings.guest_during_live
    with pytest.raises(ValueError, match="QUEUE_TIMEOUT"):
        Settings(_env_file=None, demo_mode="normal", guest_queue_heartbeat_seconds=60)
    with pytest.raises(ValueError):
        Settings(_env_file=None, demo_mode="normal", guest_inference_mode="fast")


# ---------- Priorities between programs ----------


@pytest.fixture
def locks(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, demo_mode="normal", output_dir=tmp_path)
    monkeypatch.setattr(resources, "get_settings", lambda: settings)
    monkeypatch.setattr(resources, "_live_sessions", type(resources._live_sessions)())
    return settings


def test_visitor_places_are_counted_across_programs(locks) -> None:
    first, second = resources.hold_guest_slots(2), resources.hold_guest_slots(2)
    assert first and second
    assert resources.hold_guest_slots(2) is None
    assert resources.hold_guest_slots(2, every=True) is None
    for handle in (*first, *second):
        handle.close()
    everything = resources.hold_guest_slots(2, every=True)
    assert len(everything) == 2
    for handle in everything:
        handle.close()


def test_live_monitoring_blocks_training_from_any_program(locks) -> None:
    held = resources.hold_live_slot()
    assert resources.live_running()
    with pytest.raises(resources.ResourceBusy, match="Live detection"), resources.training_slot():
        pass
    held.close()
    assert not resources.live_running()


def test_training_and_the_site_camera_cannot_start_together(locks, monkeypatch) -> None:
    session = usb_session.CameraSession()
    session.running = True
    monkeypatch.setattr(model_training, "running_job", lambda: None)
    with pytest.raises(ValueError, match="Live detection is running"):
        model_training.start_training("phone")
    monkeypatch.setattr(usb_session, "running_job", lambda: object())
    session.running = False
    admin = SimpleNamespace(is_authenticated=True, role=usb_session.Role.ADMIN)
    with pytest.raises(ValueError, match="training"):
        session.start(admin, None)
    session.prepare(admin)
    assert session._worker is None  # Nothing is loaded beside a training.


def test_the_memory_check_names_the_problem(monkeypatch) -> None:
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 1000.0)
    monkeypatch.setattr(resources, "gpu_status", lambda: {"free_mb": 200.0})
    assert "Free memory" in resources.missing_memory(4000, 500)
    assert "graphics" in resources.missing_memory(500, 500)
    assert resources.missing_memory(0, 0) is None
    monkeypatch.setattr(resources, "gpu_status", lambda: None)
    assert resources.missing_memory(500, 500) is None
    assert resources.free_memory_mb() > 0


def test_the_watcher_notices_the_end_without_requests(visit) -> None:
    visit.start("ann")
    visit.processes[0].running = False
    service = guest_camera.guest_service()
    end = time.monotonic() + 4
    while service.desk.counts()["active"] and time.monotonic() < end:
        time.sleep(0.05)
    assert service.desk.counts()["active"] == 0
