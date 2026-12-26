"""Delivery of live observations: in order, once, over outages and restarts, and no loss without a number and a reason."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import pytest
from starlette.testclient import TestClient

from lumen.api.app import create_app
from lumen.auth.rbac import Permission, Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import Settings
from lumen.dashboard import live_media
from lumen.live_delivery import EventDelivery
from lumen.schemas import ModelInfo, RunStatus, TimestampSource
from tests.helpers import make_event, make_manifest
from tests.test_reports import DAY

MODEL = ModelInfo(name="yolo11n.pt", backend="ultralytics", device="cuda:0", version="test")
GIB = 1024**3


class Server:
    """A receiving side on this computer that keeps the rules of the real one: order, and every observation once."""

    def __init__(self) -> None:
        self.base_url = "https://lumen.test"
        self.calls: list[tuple[str, str]] = []
        self.runs: dict[str, list[str]] = {}
        self.finished: dict[str, dict] = {}
        #: Answers for the next requests: a status, an exception, or "lost" for a yes that never arrives.
        self.next: list[object] = []
        self.refuse: dict[str, int] = {}

    def put(self, path: str, *, content=None, json=None):
        _, _, _, run, action = path.split("/")
        plan = self.next.pop(0) if self.next else None
        if isinstance(plan, Exception):
            raise plan
        if isinstance(plan, int):
            return SimpleNamespace(status_code=plan)
        name = json["event"]["event_id"] if json else ""
        self.calls.append((action, name or run))
        status = self.refuse.get(name or f"{action} {run}") or self._take(run, action, name, content)
        if plan == "lost":
            raise httpx.ReadTimeout("no answer")
        return SimpleNamespace(status_code=status)

    def _take(self, run: str, action: str, name: str, content) -> int:
        if action == "start":
            self.runs.setdefault(run, [])
        elif run not in self.runs:
            return 409
        elif action == "events":
            if run in self.finished and name not in self.runs[run]:
                return 409
            if name not in self.runs[run]:
                self.runs[run].append(name)
        else:
            self.finished[run] = json.loads(content)
        return 204


class Clock:
    def __init__(self) -> None:
        self.at = DAY

    def __call__(self):
        return self.at


@pytest.fixture
def queue(tmp_path):
    """A queue whose rounds a test starts by hand, so nothing depends on waiting."""
    server, clock, made = Server(), Clock(), []

    def make(**options) -> EventDelivery:
        delivery = EventDelivery(server, tmp_path / "spool", clock=clock, jitter=lambda low, high: 0.0, **{
            "free_bytes": lambda _path: 50 * GIB, **options})
        # Without a thread. A test calls the rounds itself.
        delivery._executor = SimpleNamespace(submit=lambda _work: None, shutdown=lambda wait: None)
        delivery.__enter__()
        made.append(delivery)
        return delivery

    make.server, make.clock, make.spool = server, clock, tmp_path / "spool"
    return make


def segment(delivery: EventDelivery, number: int = 1, *, at=DAY, events: int = 2, seal: bool = True, size: int = 0) -> Path:
    """Record one segment the way the worker does."""
    run_id = f"live_{number:032x}"
    # The folder names are random, so a later one can sort first.
    directory = delivery.spool / f"run-{9 - number}"
    directory.mkdir(parents=True)
    manifest = make_manifest(run_id=run_id, status=RunStatus.RUNNING, started_at=at).model_copy(update={
        "video_path": "live://camera/cam01", "device": "cuda:0", "models": [MODEL], "processed_frames": 0,
        "timestamp_source": TimestampSource.CLI, "timestamp_anchor": at, "finished_at": at})
    delivery.register(directory, manifest)
    for index in range(events):
        add(delivery, directory, run_id, index, at=at, size=size)
    (directory / "manifest.json").write_text(manifest.model_copy(update={
        "status": RunStatus.COMPLETED, "processed_frames": 10, "duration_s": 5.0, "finished_at": at + timedelta(seconds=9),
    }).model_dump_json(), encoding="utf-8")
    if seal:
        delivery.seal(directory)
    return directory


def add(delivery: EventDelivery, directory: Path, run_id: str, index: int, *, at=DAY, size: int = 0) -> bool:
    event = make_event(
        event_id=f"evt_{run_id}_{index:04d}", run_id=run_id, start_timestamp=at, duration_s=1.0,
        clip_path=f"clips/{index}.mp4" if size else None)
    # Without a clip there are no pictures to point at.
    evidence = event.evidence if size else event.evidence.model_copy(update={"start_frame": None, "end_frame": None})
    event = event.model_copy(update={"model_info": [MODEL], "timestamp_source": TimestampSource.CLI, "evidence": evidence})
    if size:
        (directory / "clips").mkdir(exist_ok=True)
        (directory / f"clips/{index}.mp4").write_bytes(b"x" * size)
    return delivery.enqueue(directory, event)


def names(number: int, count: int = 2) -> list[str]:
    return [f"evt_live_{number:032x}_{index:04d}" for index in range(count)]


def rounds(delivery: EventDelivery, count: int = 1) -> None:
    for _ in range(count):
        delivery._round()


# ---------- What was there before, and stays ----------


def test_start_observations_and_end_in_order_then_nothing_is_left(queue) -> None:
    delivery = queue()
    directory = segment(delivery, events=3)
    rounds(delivery)
    assert [action for action, _ in queue.server.calls] == ["start", "events", "events", "events", "finish"]
    assert queue.server.runs["live_" + "0" * 31 + "1"] == names(1, 3) and not directory.exists()
    assert delivery.health() == {
        "delivery": "ready", "pending": 0, "reason": "", "set_aside": 0, "bytes": 0, "expired": 0, "not_queued": 0}


def test_observations_leave_while_the_recording_still_runs(queue) -> None:
    delivery = queue()
    directory = segment(delivery, seal=False)
    rounds(delivery)
    assert [action for action, _ in queue.server.calls] == ["start", "events", "events"] and directory.exists()


def test_a_break_in_the_middle_and_a_restart(queue) -> None:
    delivery = queue()
    segment(delivery, events=4)
    queue.server.next = [None, None, None, *[httpx.ConnectError("off")] * 3]
    rounds(delivery)
    assert delivery.health()["pending"] == 2 and delivery.health()["reason"] == "not_reachable"
    # The computer stops here. Another program goes on with what is on the disk.
    again = queue()
    rounds(again)
    assert queue.server.runs["live_" + "0" * 31 + "1"] == names(1, 4)
    assert [action for action, _ in queue.server.calls].count("start") == 1 and len(queue.server.finished) == 1


@pytest.mark.parametrize("place", [0, 1, 2, 3])
def test_a_yes_that_got_lost_stores_nothing_twice(queue, place) -> None:
    delivery = queue()
    segment(delivery)
    # The server took it, but the answer never came. It is asked again until a yes arrives.
    queue.server.next = [None] * place + ["lost"] * 4
    rounds(delivery, 3)
    assert queue.server.runs["live_" + "0" * 31 + "1"] == names(1) and len(queue.server.finished) == 1
    assert delivery.health()["pending"] == 0 and delivery.health()["delivery"] == "ready"


def test_a_recording_that_was_cut_off_ends_as_failed(queue) -> None:
    delivery = queue()
    directory = segment(delivery, seal=False)
    (directory / "manifest.json").unlink()
    rounds(queue())
    (finished,) = queue.server.finished.values()
    assert finished["status"] == "failed" and finished["error"]


# ---------- What was missing ----------


def test_segments_leave_in_the_order_of_their_time(queue) -> None:
    delivery = queue()
    for number in (1, 2, 3):
        segment(delivery, number, at=DAY + timedelta(minutes=number), events=1)
    rounds(delivery)
    assert list(queue.server.runs) == [f"live_{number:032x}" for number in (1, 2, 3)]


def test_more_than_9999_observations_keep_their_order(queue) -> None:
    delivery = queue()
    directory = segment(delivery, events=0, seal=False)
    for index in (10_000, 9_999, 2):
        add(delivery, directory, f"live_{1:032x}", index)
    rounds(delivery)
    assert [name.rsplit("_", 1)[-1] for name in queue.server.runs[f"live_{1:032x}"]] == ["0002", "9999", "10000"]


def test_one_refused_observation_does_not_hold_up_the_rest(queue) -> None:
    delivery = queue()
    directory = segment(delivery, events=3)
    segment(delivery, 2, at=DAY + timedelta(minutes=1))
    queue.server.refuse[names(1)[1]] = 422
    rounds(delivery)
    assert queue.server.runs[f"live_{1:032x}"] == [names(1, 3)[0], names(1, 3)[2]] and queue.server.runs[f"live_{2:032x}"] == names(2)
    # The server is told that something is missing, and what was refused stays here to look at.
    first = queue.server.finished[f"live_{1:032x}"]
    assert first["status"] == "failed" and "could not be delivered" in first["error"]
    assert delivery.health()["set_aside"] == 1 and delivery.health()["pending"] == 0 and directory.exists()
    before = len(queue.server.calls)
    rounds(delivery, 3)
    assert len(queue.server.calls) == before


def test_a_refused_recording_is_set_aside_with_its_observations(queue) -> None:
    delivery = queue()
    segment(delivery)
    segment(delivery, 2, at=DAY + timedelta(minutes=1))
    queue.server.refuse[f"start live_{1:032x}"] = 409
    rounds(delivery)
    assert delivery.health()["set_aside"] == 2 and delivery.health()["pending"] == 0
    assert list(queue.server.runs) == [f"live_{2:032x}"]


@pytest.mark.parametrize(("answer", "reason"), [
    (401, "credential_refused"), (403, "credential_refused"), (404, "ingestion_off"), (302, "ingestion_off"),
    (httpx.ConnectError("x"), "not_reachable")])
def test_a_stop_for_everything_asks_once_and_keeps_everything(queue, answer, reason) -> None:
    delivery = queue()
    delivery._jitter = lambda low, high: 1000.0
    for number in range(1, 6):
        segment(delivery, number, at=DAY + timedelta(minutes=number))
    queue.server.next = [answer] * 100
    rounds(delivery, 5)
    asked = 100 - len(queue.server.next)
    assert asked <= 3 and delivery.health()["reason"] == reason and delivery.health()["pending"] == 10
    # After somebody repaired it, everything goes out in order.
    queue.server.next = []
    delivery._pause = (0.0, 1.0)
    rounds(delivery)
    assert len(queue.server.finished) == 5 and delivery.health()["reason"] == ""


def test_a_busy_server_holds_up_only_its_segment(queue) -> None:
    delivery = queue()
    delivery._jitter = lambda low, high: 1000.0
    segment(delivery)
    segment(delivery, 2, at=DAY + timedelta(minutes=1))
    queue.server.next = [503, 503, 503]
    rounds(delivery)
    assert list(queue.server.runs) == [f"live_{2:032x}"]
    assert delivery.health()["reason"] == "server_busy" and delivery.health()["delivery"] == "retrying"


def test_waits_grow_have_a_limit_and_differ(queue) -> None:
    delivery = queue()
    delivery._jitter = lambda low, high: (low + high) / 2
    delay, waits = 1.0, []
    for _ in range(10):
        waits.append(delay)
        _, delay = delivery._wait(delay)
    assert waits == [1, 2, 4, 8, 16, 32, 60, 60, 60, 60]
    seen: list[tuple[float, float]] = []
    delivery._jitter = lambda low, high: seen.append((low, high)) or low
    delivery._wait(1)
    assert seen == [(0.75, 1.25)]


def test_another_server_gets_nothing_that_was_recorded_for_the_first(queue) -> None:
    delivery = queue()
    segment(delivery)
    queue.server.base_url = "https://elsewhere.test"
    moved = queue()
    segment(moved, 2, at=DAY + timedelta(minutes=1))
    rounds(moved)
    assert list(queue.server.runs) == [f"live_{2:032x}"]
    assert moved.health()["reason"] == "destination_changed" and moved.health()["pending"] == 2
    # Back at the first address they go out.
    queue.server.base_url = "https://lumen.test/"
    rounds(queue())
    assert queue.server.runs[f"live_{1:032x}"] == names(1)
    secrets = b"".join(path.read_bytes() for path in queue.spool.rglob("*") if path.is_file())
    assert b"lumen.test" not in secrets and b"elsewhere" not in secrets


def test_a_full_queue_counts_what_it_does_not_take(queue) -> None:
    delivery = queue(limit_bytes=20_000)
    directory = segment(delivery, events=2, size=4_000, seal=False)
    delivery._measure()
    assert not add(delivery, directory, f"live_{1:032x}", 7, size=15_000)
    assert not (directory / "clips/7.mp4").exists()
    health = delivery.health()
    assert (health["reason"], health["not_queued"], health["pending"]) == ("queue_full", 1, 2)
    delivery.seal(directory)
    rounds(delivery)
    # What was queued arrived, and the run says that something is missing.
    assert queue.server.runs[f"live_{1:032x}"] == names(1)
    assert queue.server.finished[f"live_{1:032x}"]["status"] == "failed"
    delivery._measure()
    assert delivery.health()["reason"] == "" and delivery.health()["not_queued"] == 1
    # The number is still known after a restart.
    assert queue().health()["not_queued"] == 1


def test_a_full_disk_does_not_stop_the_camera(queue, monkeypatch) -> None:
    delivery = queue(free_bytes=lambda _path: 1000)
    directory = segment(delivery, events=1, seal=False)
    assert delivery.health()["reason"] == "disk_full" and delivery.health()["not_queued"] == 1 and directory.exists()

    def no_space(*_args):
        raise OSError(28, "No space left on device")

    roomy = queue()
    monkeypatch.setattr("lumen.live_delivery._put_file", no_space)
    second = segment(roomy, 2, events=2)
    assert roomy.health()["not_queued"] == 3 and second.exists()


def test_old_segments_expire_with_a_number(queue) -> None:
    delivery = queue(keep=timedelta(days=7))
    old = segment(delivery)
    running = segment(delivery, 2, seal=False)
    queue.server.next = [401] * 50
    queue.clock.at = DAY + timedelta(days=7)
    rounds(delivery)
    assert old.exists()
    queue.clock.at += timedelta(seconds=1)
    rounds(delivery)
    # Only finished recordings expire. Nobody was told that they were delivered.
    assert not old.exists() and running.exists()
    assert delivery.health()["expired"] == 2 and queue.server.runs == {}


def test_missing_and_damaged_files_are_set_aside(queue) -> None:
    delivery = queue()
    directory = segment(delivery, events=3, size=10)
    (directory / "clips/0.mp4").unlink()
    (directory / f".delivery/event-{names(1, 3)[1]}.json").write_text("{", encoding="utf-8")
    rounds(delivery)
    assert queue.server.runs[f"live_{1:032x}"] == [names(1, 3)[2]] and delivery.health()["set_aside"] == 2


def test_the_delivery_thread_survives_a_surprise(tmp_path, monkeypatch) -> None:
    server = Server()
    calls = []
    real = EventDelivery._round

    def once(self):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("surprise")
        real(self)

    monkeypatch.setattr(EventDelivery, "_round", once)
    with EventDelivery(server, tmp_path / "spool", clock=Clock()) as delivery:
        segment(delivery)
        for _ in range(100):
            if server.finished:
                break
            delivery._stop.wait(0.05)
    assert server.finished


# ---------- Against the real receiving side ----------


def test_the_real_server_takes_every_observation_once(queue, repository, tmp_path) -> None:
    settings = Settings(
        demo_mode="normal", live_ingestion_enabled=True, auth_enabled=True, database_url=repository.database_url,
        auth_secret="test-signing-secret-with-enough-characters", output_dir=tmp_path / "media")
    auth = AuthService(repository.database, settings)
    auth.bootstrap_admin(username="admin", password="AdminPassword!123")
    engineer = auth.create_user(username="engineer", password="EngineerPassword!123", role=Role.ENGINEER)
    record, key = auth.create_api_key(
        user_id=engineer.user_id, name="camera", actor=_cli_actor(), scopes=[Permission.RUNS_WRITE])
    settings = settings.model_copy(update={"live_worker_camera_keys": {record.key_id: "cam01"}})
    api = TestClient(create_app(settings=settings, repository=repository, auth_service=auth), headers={"X-API-Key": key})

    class Lossy:
        """The real server behind a line that loses every second answer."""

        base_url, count = "https://lumen.test", 0

        def put(self, path, **content):
            self.count += 1
            answer = api.put(path, **content)
            if self.count % 2:
                raise httpx.ReadTimeout("no answer")
            return answer

    delivery = queue()
    delivery.client = Lossy()
    segment(delivery, events=3)
    segment(delivery, 2, at=DAY + timedelta(minutes=1), events=2)
    rounds(delivery, 3)
    stored = repository.list_events()[0]
    assert sorted(event.event_id for event in stored) == sorted([*names(1, 3), *names(2, 2)])
    assert {run.manifest.status for run in repository.list_runs()} == {RunStatus.COMPLETED}
    # A key that was taken away stops everything and loses nothing.
    segment(delivery, 3, at=DAY + timedelta(minutes=2))
    auth.revoke_api_key(record.key_id, actor=_cli_actor())
    delivery.client = SimpleNamespace(base_url="https://lumen.test", put=api.put)
    rounds(delivery)
    assert delivery.health()["reason"] == "credential_refused" and delivery.health()["pending"] == 2


# ---------- On the page ----------


def test_the_page_says_what_to_do(monkeypatch) -> None:
    answer = {}
    settings = Settings(demo_mode="normal").model_copy(update={
        "dashboard_live_stream_enabled": True, "live_stream_upstream_url": "http://worker/video",
        "live_stream_upstream_token": Settings(live_stream_upstream_token="t" * 32).live_stream_upstream_token})
    monkeypatch.setattr(live_media, "get_settings", lambda: settings)
    monkeypatch.setattr(live_media, "live_media_configuration_issue", lambda: None)
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **options: real(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=answer)), **options))
    answer.update({"delivery": "ready", "pending": 0})
    assert live_media.live_delivery_health() == "Alert delivery ready · 0 queued"
    answer.update({"delivery": "retrying", "pending": 4, "reason": "credential_refused", "set_aside": 1, "expired": 2, "not_queued": 0})
    text = live_media.live_delivery_health()
    assert "4 queued" in text and "refuses the worker's API key" in text and "1 set aside" in text and "2 expired" in text
    assert "not queued" not in text
    answer["reason"] = "<script>"
    assert "script" not in live_media.live_delivery_health()
