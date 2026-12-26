"""Scheduled reports: one report for each period and person, only for people who may have it now, and nothing sent by surprise."""

from __future__ import annotations

import socket
import sqlite3
import threading
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from lumen.alerts import AlertError
from lumen.auth.context import AuthorizationError
from lumen.auth.rbac import Permission, Role
from lumen.auth.service import AuthService
from lumen.cli import app as cli
from lumen.cli_auth import _cli_actor
from lumen.config import Settings, get_settings
from lumen.dashboard import report_worker
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.report_schedules import (
    ScheduleConflict,
    ScheduleError,
    authorized_report_inbox,
    authorized_report_schedules,
)
from lumen.dashboard.report_worker import (
    NOTICE,
    NoticeError,
    Worker,
    dry_run,
    store_of,
    telegram_transport,
)
from lumen.dashboard.reports import ReportRefused, ReportRequest, make_report
from lumen.dashboard.runtime import _open_repository
from lumen.reporting import jobs as jobs_module
from lumen.reporting.jobs import BACKOFF_S, LEASE_S, MOST_ATTEMPTS, JobStore
from lumen.reporting.period import daily, monthly
from lumen.reporting.schedule import MOST_MISSED, Plan, due, upcoming
from tests.test_reports import DAY, SIX_TWO_ONE_ONE, add

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
PASSWORD = "A long password for tests only"
GRACE = timedelta(hours=2)
CHAT = -100777


class Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at


class LocalChat:
    """Stands in for Telegram and does what a test tells it."""

    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []
        self.problems: list[Exception] = []

    def __call__(self, chat_id: int, text: str) -> None:
        if self.problems:
            raise self.problems.pop(0)
        self.sent.append((chat_id, text))


class Site:
    """Accounts, recordings, a clock, and a worker, without any network."""

    def __init__(self, repository) -> None:
        self.repository, self.settings = repository, get_settings()
        self.auth = AuthService(repository.database, self.settings)
        self.auth.bootstrap_admin(username="boss", password=PASSWORD)
        self.ids = {"boss": self.auth.get_user_by_username("boss").user_id}
        for name, role, cameras in (
                ("erin", Role.ENGINEER, None), ("vic", Role.VIEWER, None), ("rae", Role.REVIEWER, ["cam01"]), ("gus", Role.GUEST, None)):
            self.ids[name] = self.auth.create_user(username=name, password=PASSWORD, role=role).user_id
            if cameras:
                self.auth.set_camera_grants(self.ids[name], cameras, actor=_cli_actor())
        # After the report about the day before, so the first one is about this day.
        self.clock, self.chat = Clock(DAY + timedelta(hours=3)), LocalChat()
        self.store = store_of(self.settings)

    def who(self, name: str):
        return self.auth.account_context(self.ids[name])

    def schedules(self, name: str = "boss"):
        return authorized_report_schedules(self.who(name), self.auth, self.settings, clock=self.clock)

    def plan(self, *people: str, **changes) -> Plan:
        return Plan(**{
            "name": "Daily", "kind": "daily", "timezone": "UTC", "recipients": tuple(self.ids[name] for name in people or ("boss",)),
            **changes})

    def worker(self, store: JobStore | None = None) -> Worker:
        return Worker(self.repository, self.auth, self.settings, store=store, transport=self.chat, clock=self.clock)

    def tick(self, at: datetime | None = None) -> dict[str, int]:
        if at is not None:
            self.clock.at = at
        return dict(self.worker().tick().results)

    def inbox(self, name: str):
        return authorized_report_inbox(self.who(name), self.repository, self.settings, clock=self.clock)


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_SECRET": "schedule-signing-value-0001-abcdefghi", "LUMEN_REPORT_SCHEDULES": "true",
        "LUMEN_REPORT_NOTICE_CHATS": f'{{"Safety team": {CHAT}}}', "LUMEN_TELEGRAM_BOT_TOKEN": "",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    # No test of this file may reach the network, whatever the code does.
    NETWORK.clear()
    monkeypatch.setattr(socket.socket, "connect", _only_here)

    def fresh() -> None:
        get_settings.cache_clear()
        _open_repository.clear()
        clear_auth_context_cache()

    fresh()
    yield
    assert not NETWORK
    fresh()


NETWORK: list[object] = []
_connect = socket.socket.connect


def _only_here(self, address):
    # Python's own event loop on Windows talks to itself over the loopback address.
    if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
        return _connect(self, address)
    NETWORK.append(address)
    raise OSError("no network in tests")


@pytest.fixture
def site(repository) -> Site:
    return Site(repository)


DUE = DAY + timedelta(days=1) + GRACE


# ---------- When ----------


def plan(kind: str = "daily", **changes) -> Plan:
    return Plan(**{"name": "x", "kind": kind, "timezone": "UTC", "recipients": ("a",), "grace_minutes": 0, **changes})


@pytest.mark.parametrize(("made", "now", "expected"), [
    (plan(), "2028-02-28T12:00", ["2028-02-29T00:00", "2028-03-01T00:00", "2028-03-02T00:00"]),
    (plan("monthly"), "2028-01-31T23:59", ["2028-02-01T00:00", "2028-03-01T00:00", "2028-04-01T00:00"]),
    (plan("monthly"), "2026-12-31T00:00", ["2027-01-01T00:00", "2027-02-01T00:00", "2027-03-01T00:00"]),
    (plan("weekly", week_starts="saturday"), "2026-11-04T00:00", ["2026-11-07T00:00", "2026-11-14T00:00", "2026-11-21T00:00"]),
    # The night of the change ends an hour earlier in real time, and later in autumn.
    (plan("shift", shift_hours="22:00-06:00", timezone="Europe/Berlin"), "2026-03-28T12:00",
     ["2026-03-29T04:00", "2026-03-30T04:00", "2026-03-31T04:00"]),
    (plan("shift", shift_hours="22:00-06:00", timezone="Europe/Berlin", grace_minutes=60), "2026-10-24T12:00",
     ["2026-10-25T06:00", "2026-10-26T06:00", "2026-10-27T06:00"]),
    (plan(timezone="Africa/Cairo"), "2026-10-29T12:00", ["2026-10-29T22:00", "2026-10-30T22:00", "2026-10-31T22:00"]),
    (plan(grace_minutes=4320), "2026-11-05T12:00", ["2026-11-06T00:00", "2026-11-07T00:00", "2026-11-08T00:00"]),
])
def test_the_next_reports(made, now, expected) -> None:
    moment = datetime.fromisoformat(now).replace(tzinfo=UTC)
    items = upcoming(made, moment)
    assert [f"{item.due:%Y-%m-%dT%H:%M}" for item in items] == expected
    for first, second in zip(items, items[1:], strict=False):
        if made.kind != "shift":
            assert first.period.end == second.period.start


@pytest.mark.parametrize("made", [
    plan(timezone="Africa/Cairo", grace_minutes=90), plan("weekly", timezone="Europe/Berlin"), plan("monthly", grace_minutes=60),
    plan("shift", shift_hours="22:00-06:00", timezone="America/New_York")])
def test_looking_ahead_and_looking_back_agree(made) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    ahead = upcoming(made, start, 30)
    back = due(made, start, ahead[-1].due)
    assert tuple(reversed(back)) == ahead
    # A period becomes due once, at its moment and not before.
    assert due(made, ahead[0].due, ahead[1].due - timedelta(seconds=1)) == ()
    assert due(made, ahead[0].due, ahead[1].due) == (ahead[1],)
    assert len(due(made, datetime(2000, 1, 1, tzinfo=UTC), start)) == MOST_MISSED


def test_a_plan_must_make_sense() -> None:
    for changes in ({"kind": "shift"}, {"shift_hours": "06:00-14:00"}, {"recipients": ()}, {"recipients": ("a", "a")},
                    {"timezone": "Nowhere"}, {"cameras": ()}, {"catch_up": 0}, {"grace_minutes": -1}, {"name": ""}):
        with pytest.raises((ValidationError, KeyError, ValueError)):
            plan(**{"kind": "daily", **changes})


# ---------- Making ----------


def test_a_scheduled_report_equals_the_one_made_by_hand(site, tmp_path) -> None:
    add(site.repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    site.schedules().create(site.plan("vic", "rae"))
    assert site.tick(DUE - timedelta(seconds=1)) == {}
    assert site.tick(DUE) == {"delivered": 2}
    # Later decisions do not change it, also not when the worker comes back days later.
    for name in ("vic", "rae"):
        (entry,) = site.inbox(name).entries()
        snapshot = site.inbox(name).open(entry.report_id)
        by_hand = make_report(site.who(name), site.repository, ReportRequest(period=daily(DAY.date(), "UTC")), cutoff=DUE)
        if name == "vic":
            assert snapshot == by_hand and entry.digest == snapshot.digest == by_hand.digest
        assert (snapshot.totals.counts.total, snapshot.totals.counts.precision) == (10, 0.75)
    scoped = make_report(site.who("rae"), site.repository, ReportRequest(
        period=daily(DAY.date(), "UTC"), cameras=("cam01",)), cutoff=DUE)
    assert site.inbox("rae").open(site.inbox("rae").entries()[0].report_id).digest == scoped.digest


def test_running_again_makes_nothing_twice(site) -> None:
    site.schedules().create(site.plan("boss", "vic", notify="Safety team"))
    assert site.tick(DUE) == {"delivered": 2, "notified": 1}
    for minutes in (0, 1, 600):
        assert site.tick(DUE + timedelta(minutes=minutes)) == {}
    assert len(site.inbox("vic").entries()) == 1 and site.chat.sent == [(CHAT, NOTICE["en"])]
    assert site.tick(DUE + timedelta(days=1)) == {"delivered": 2, "notified": 1}


def test_two_workers_at_the_same_moment(site) -> None:
    site.schedules().create(site.plan("boss", "vic", "erin", notify="Safety team"))
    site.clock.at = DUE
    results: list[Counter] = []
    barrier = threading.Barrier(4)

    def work() -> None:
        barrier.wait()
        results.append(site.worker(store_of(site.settings)).tick().results)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert sum(results, Counter()) == {"delivered": 3, "notified": 1} and len(site.chat.sent) == 1
    schedule = site.store.schedules()[0]
    assert all(job.attempts == 1 and job.state == "done" for job in site.store.jobs(schedule.schedule_id))


def test_only_one_worker_gets_a_job(site) -> None:
    site.schedules().create(site.plan())
    site.store.plan(DUE)
    barrier, claims = threading.Barrier(8), []

    def claim() -> None:
        store = store_of(site.settings)
        barrier.wait()
        claims.append(store.claim(DUE))

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(claims) == 8 and sum(item is not None for item in claims) == 1


def test_a_worker_that_was_off(site) -> None:
    schedule = site.schedules().create(site.plan(catch_up=2))
    assert site.tick(DUE + timedelta(days=5)) == {"delivered": 2}
    jobs = site.store.jobs(schedule.schedule_id)
    assert [job.state for job in jobs] == ["done", "done", "missed", "missed", "missed", "missed"]
    assert {job.reason for job in jobs if job.state == "missed"} == {"worker_was_off"}
    # A very long break is limited too, and is not looked at again. Jobs of more than 90 days ago are gone by then.
    assert site.tick(DUE + timedelta(days=400)) == {"delivered": 2}
    assert len(site.store.jobs(schedule.schedule_id, 1000)) == MOST_MISSED
    assert site.tick(DUE + timedelta(days=400, hours=1)) == {}


def test_a_missed_shift_over_a_changed_clock(site) -> None:
    clock = datetime(2026, 10, 23, 12, tzinfo=UTC)
    site.clock.at = clock
    schedule = site.schedules().create(site.plan(
        kind="shift", shift_hours="22:00-06:00", shift_name="Night", timezone="Europe/Berlin", grace_minutes=0, catch_up=7))
    site.tick(datetime(2026, 10, 26, 12, tzinfo=UTC))
    assert [job.period.hours for job in site.store.jobs(schedule.schedule_id)] == [8, 9, 8]


def test_the_end_of_a_short_month(site) -> None:
    site.clock.at = datetime(2028, 1, 31, 12, tzinfo=UTC)
    schedule = site.schedules().create(site.plan(kind="monthly", grace_minutes=0, catch_up=3))
    site.tick(datetime(2028, 3, 1, tzinfo=UTC))
    assert [job.period for job in site.store.jobs(schedule.schedule_id)] == [
        monthly(date(2028, 2, 1), "UTC"), monthly(date(2028, 1, 1), "UTC")]
    assert site.store.jobs(schedule.schedule_id)[0].period.hours == 29 * 24


# ---------- Problems ----------


def test_retries_wait_longer_and_end(site, monkeypatch) -> None:
    schedule = site.schedules().create(site.plan("boss", "vic"))
    calls = []

    def broken(context, *_, **__):
        calls.append(context.username)
        raise RuntimeError("C:/secret/path")

    monkeypatch.setattr(report_worker, "make_report", broken)
    at = DUE
    assert site.tick(at) == {"to try again": 2}
    for wait in BACKOFF_S:
        assert site.tick(at + timedelta(seconds=wait - 1)) == {}
        at += timedelta(seconds=wait)
        site.tick(at)
    jobs = site.store.jobs(schedule.schedule_id)
    assert len(calls) == 2 * MOST_ATTEMPTS and {(job.state, job.attempts) for job in jobs} == {("failed", MOST_ATTEMPTS)}
    assert "secret" not in str(jobs) and site.tick(at + timedelta(days=0, hours=9)) == {}
    monkeypatch.undo()
    assert store_of(site.settings).inbox(None, at) == []


def test_a_failed_job_can_be_started_over_by_somebody_who_may(site, monkeypatch) -> None:
    schedule = site.schedules().create(site.plan("vic"))
    site.auth.set_user_active(site.ids["vic"], is_active=False, actor=_cli_actor())
    assert site.tick(DUE) == {"failed": 1}
    (job,) = site.schedules().jobs(schedule.schedule_id)
    assert job.reason == "recipient_lost_right"
    with pytest.raises(ScheduleError):
        site.schedules("erin").retry(schedule.schedule_id, job.key)
    site.auth.set_user_active(site.ids["vic"], is_active=True, actor=_cli_actor())
    site.schedules().retry(schedule.schedule_id, job.key)
    with pytest.raises(ScheduleError):
        site.schedules().retry(schedule.schedule_id, job.key)
    assert site.tick() == {"delivered": 1}
    with pytest.raises(ScheduleError):
        site.schedules().retry(schedule.schedule_id, job.key)


def test_a_worker_that_stops_in_the_middle(site) -> None:
    schedule = site.schedules().create(site.plan())
    site.store.plan(DUE)
    job, _ = site.store.claim(DUE)
    # Nobody may take it while the first one could still be working.
    assert site.tick(DUE + timedelta(seconds=LEASE_S - 1)) == {}
    assert site.tick(DUE + timedelta(seconds=LEASE_S)) == {"delivered": 1}
    # The first one wakes up. Its result does not count any more.
    snapshot = site.inbox("boss").open(site.inbox("boss").entries()[0].report_id)
    assert not site.store.deliver(job, snapshot, site.clock())
    site.store.again(job, "x", site.clock())
    site.store.end(job, "failed", "x", site.clock())
    (kept,) = site.store.jobs(schedule.schedule_id)
    assert (kept.state, kept.attempts) == ("done", 2) and len(site.inbox("boss").entries()) == 1


@pytest.mark.parametrize(("problem", "state", "again"), [
    (NoticeError("unknown", "no_answer"), "unknown", False), (TimeoutError(), "unknown", False),
    (NoticeError("refused", "chat_refused"), "failed", False), (NoticeError("retry", "not_reached", 5), "waiting", True)])
def test_a_notice_without_an_answer_is_not_sent_again(site, problem, state, again) -> None:
    schedule = site.schedules().create(site.plan(notify="Safety team"))
    site.chat.problems = [problem]
    site.tick(DUE)
    notice = next(job for job in site.store.jobs(schedule.schedule_id) if job.kind == "notice")
    assert notice.state == state
    site.tick(DUE + timedelta(hours=1))
    assert len(site.chat.sent) == again
    # The report itself was delivered once in any case.
    assert len(site.inbox("boss").entries()) == 1


def test_a_worker_that_stops_while_sending(site) -> None:
    schedule = site.schedules().create(site.plan(notify="Safety team"))
    site.store.plan(DUE)
    job, plan_ = site.store.claim(DUE)
    site.clock.at = DUE
    assert site.worker()._report(job, plan_) == "delivered"
    notice, _ = site.store.claim(DUE)
    assert notice.kind == "notice" and site.store.sending(notice)
    assert site.tick(DUE + timedelta(seconds=LEASE_S)) == {} and site.chat.sent == []
    found = next(item for item in site.store.jobs(schedule.schedule_id) if item.kind == "notice")
    assert (found.state, found.reason) == ("unknown", "stopped_while_sending")
    with pytest.raises(ScheduleError):
        site.schedules().retry(schedule.schedule_id, found.key)


def test_what_telegram_says_is_told_apart(monkeypatch) -> None:
    def client(cause: Exception | None, retry_after):
        class Bot:
            def send(self, *_):
                try:
                    if cause is not None:
                        raise cause
                except Exception:
                    raise AlertError("x", retry_after=retry_after) from None
                raise AlertError("x", retry_after=retry_after)
        return lambda _settings: Bot()

    connect = type("ConnectError", (Exception,), {})()
    for cause, retry_after, outcome in ((connect, 5.0, "retry"), (TimeoutError(), 5.0, "unknown"), (None, 30.0, "retry"),
                                        (None, None, "refused")):
        monkeypatch.setattr(report_worker, "telegram", client(cause, retry_after))
        with pytest.raises(NoticeError) as problem:
            telegram_transport(get_settings())(1, "x")
        assert problem.value.outcome == outcome
    monkeypatch.undo()
    with pytest.raises(NoticeError) as problem:
        telegram_transport(Settings(telegram_bot_token=None))(1, "x")
    assert problem.value.reason == "no_bot"


# ---------- Who ----------


def test_everybody_gets_an_own_report(site, tmp_path) -> None:
    for camera in ("cam01", "cam02"):
        add(site.repository, tmp_path, f"run-{camera}", DAY + timedelta(hours=8), camera=camera, reviews=SIX_TWO_ONE_ONE)
    site.schedules().create(site.plan("boss", "rae"))
    site.tick(DUE)
    reports = {name: site.inbox(name).open(site.inbox(name).entries()[0].report_id) for name in ("boss", "rae")}
    assert reports["boss"].cameras == ("cam01", "cam02") and reports["rae"].cameras == ("cam01",)
    assert "cam02" not in reports["rae"].model_dump_json()
    # Nobody opens the report of somebody else, also not an administrator.
    with pytest.raises(ReportRefused):
        site.inbox("boss").open(site.inbox("rae").entries()[0].report_id)


def test_a_camera_taken_away_before_and_after(site, tmp_path) -> None:
    add(site.repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    schedule = site.schedules().create(site.plan("rae", cameras=("cam01",)))
    site.tick(DUE)
    (entry,) = site.inbox("rae").entries()
    site.auth.set_camera_grants(site.ids["rae"], ["cam02"], actor=_cli_actor())
    with pytest.raises(ReportRefused) as problem:
        site.inbox("rae").open(entry.report_id)
    assert problem.value.code == "camera_not_allowed" and site.inbox("rae").entries() == []
    assert site.tick(DUE + timedelta(days=1)) == {"failed": 1}
    assert site.store.jobs(schedule.schedule_id)[0].reason == "no_camera_left"


def test_a_camera_taken_away_while_the_report_is_made(site, tmp_path, monkeypatch) -> None:
    add(site.repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    site.auth.set_camera_grants(site.ids["rae"], ["cam01", "cam02"], actor=_cli_actor())
    schedule = site.schedules().create(site.plan("rae"))

    def slow(*args, **kwargs):
        snapshot = make_report(*args, **kwargs)
        site.auth.set_camera_grants(site.ids["rae"], ["cam02"], actor=_cli_actor())
        return snapshot

    monkeypatch.setattr(report_worker, "make_report", slow)
    assert site.tick(DUE) == {"failed": 1} and site.inbox("rae").entries() == []
    assert site.store.jobs(schedule.schedule_id)[0].reason == "cameras_changed"


def test_the_person_who_planned_it_must_still_be_allowed(site) -> None:
    schedule = site.schedules("erin").create(site.plan("erin"))
    assert site.tick(DUE) == {"delivered": 1}
    site.auth.change_user_role(site.ids["erin"], new_role=Role.VIEWER, actor=_cli_actor())
    assert site.tick(DUE + timedelta(days=1)) == {"failed": 1}
    assert site.store.jobs(schedule.schedule_id)[0].reason == "owner_lost_right"


def test_who_may_plan_what(site) -> None:
    for name in ("vic", "rae", "gus"):
        with pytest.raises(AuthorizationError):
            site.schedules(name)
    with pytest.raises(AuthorizationError):
        site.inbox("gus")
    with pytest.raises(AuthorizationError):
        authorized_report_schedules(_cli_actor(), site.auth, site.settings)
    # Without the right to see accounts, only for oneself.
    erin = site.schedules("erin")
    assert [reader.user_id for reader in erin.readers()] == [site.ids["erin"]] and erin.chats() == []
    for people, changes in ((("vic",), {}), (("erin",), {"notify": "Safety team"})):
        with pytest.raises(ScheduleError):
            erin.create(site.plan(*people, **changes))
    boss = site.schedules()
    assert {reader.user_id for reader in boss.readers()} == {site.ids[name] for name in ("boss", "erin", "vic", "rae")}
    for people, changes in ((("gus",), {}), (("vic",), {"notify": "Alerts"})):
        with pytest.raises(ScheduleError):
            boss.create(site.plan(*people, **changes))
    made = boss.create(site.plan("vic"))
    assert erin.list() == [] and boss.list() == [made]
    with pytest.raises(ScheduleError):
        erin.set_status(made.schedule_id, 1, "paused")


# ---------- Changes ----------


def test_pause_resume_and_end(site) -> None:
    boss = site.schedules()
    first = boss.create(site.plan())
    second = boss.set_status(first.schedule_id, 1, "paused")
    assert site.tick(DUE + timedelta(days=2)) == {}
    boss.set_status(first.schedule_id, second.revision, "active")
    # What fell into the pause is not made up for.
    assert site.tick(DUE + timedelta(days=2, hours=1)) == {} and site.tick(DUE + timedelta(days=3)) == {"delivered": 1}
    boss.set_status(first.schedule_id, 3, "disabled")
    assert site.tick(DUE + timedelta(days=9)) == {} and len(site.inbox("boss").entries()) == 1
    with pytest.raises(ScheduleError):
        boss.set_status(first.schedule_id, 4, "active")


def test_paused_while_a_report_is_made(site, monkeypatch) -> None:
    schedule = site.schedules().create(site.plan(notify="Safety team"))

    def slow(*args, **kwargs):
        site.schedules().set_status(schedule.schedule_id, 1, "paused")
        return make_report(*args, **kwargs)

    monkeypatch.setattr(report_worker, "make_report", slow)
    assert site.tick(DUE) == {"cancelled": 1}
    assert site.inbox("boss").entries() == [] and site.chat.sent == []


def test_somebody_else_in_the_list(site, monkeypatch) -> None:
    schedule = site.schedules().create(site.plan("vic"))
    monkeypatch.setattr(report_worker, "make_report", lambda *_, **__: 1 / 0)
    assert site.tick(DUE) == {"to try again": 1}
    monkeypatch.undo()
    site.schedules().change(schedule.schedule_id, 1, site.plan("erin"))
    assert site.tick(DUE + timedelta(minutes=5)) == {}
    assert site.store.jobs(schedule.schedule_id)[0].reason == "recipient_removed" and site.inbox("vic").entries() == []
    # The new reader begins with the next day, so nothing that was made is made again.
    assert site.tick(DUE + timedelta(days=1)) == {"delivered": 1} and len(site.inbox("erin").entries()) == 1


def test_other_times_do_not_reach_back(site) -> None:
    schedule = site.schedules().create(site.plan())
    site.tick(DUE)
    site.clock.at = DUE + timedelta(days=3)
    changed = site.schedules().change(schedule.schedule_id, 1, site.plan(kind="weekly"))
    assert site.tick() == {} and changed.revision == 2
    assert site.store.jobs(schedule.schedule_id, 100)[0].revision == 1


def test_two_people_change_the_same_schedule(site) -> None:
    schedule = site.schedules().create(site.plan())
    site.schedules().change(schedule.schedule_id, 1, site.plan(name="First"))
    with pytest.raises(ScheduleConflict):
        site.schedules().change(schedule.schedule_id, 1, site.plan(name="Second"))
    assert [item.name for item in site.schedules().list()] == ["First"]


# ---------- Keeping ----------


def test_reports_disappear_when_they_should(site, tmp_path) -> None:
    add(site.repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    site.schedules().create(site.plan("boss", "vic", "erin", keep_days=3))
    site.tick(DUE)
    site.auth.set_user_active(site.ids["erin"], is_active=False, actor=_cli_actor())
    assert len(site.store.inbox(None, DUE)) == 3
    site.clock.at = DUE + timedelta(hours=2)
    assert site.worker().tick().removed == 1
    # A purge of the observations also removes the reports made from them.
    site.repository.purge(0)
    with pytest.raises(ReportRefused) as problem:
        site.inbox("vic").open(site.inbox("vic").entries()[0].report_id)
    assert problem.value.code == "source_deleted"
    site.clock.at = DUE + timedelta(hours=4)
    assert site.worker().tick().removed == 1 and site.store.inbox(None, site.clock()) == []


def test_an_expired_report_is_gone(site) -> None:
    schedule = site.schedules().create(site.plan(keep_days=1))
    site.tick(DUE)
    site.schedules().set_status(schedule.schedule_id, 1, "disabled")
    (entry,) = site.inbox("boss").entries()
    site.clock.at = entry.expires
    assert site.inbox("boss").entries() == []
    with pytest.raises(ReportRefused):
        site.inbox("boss").open(entry.report_id)
    site.tick()
    with sqlite3.connect(site.store.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 0
    # Old jobs go too, and the periods they stood for do not come back.
    site.tick(DUE + timedelta(days=200))
    assert site.store.jobs(schedule.schedule_id) == []


def test_the_history_holds_nothing_private(site, tmp_path) -> None:
    add(site.repository, tmp_path, "run", DAY + timedelta(hours=8), camera="cam01", zone="secret-zone", reviews=SIX_TWO_ONE_ONE)
    site.schedules().create(site.plan("rae"))
    site.tick(DUE)
    with sqlite3.connect(site.store.path) as connection:
        jobs = str(connection.execute("SELECT * FROM jobs").fetchall())
    assert not any(word in jobs for word in ("secret-zone", "cam01", "run-0", "rae", str(tmp_path)))
    assert list(site.store.path.parent.iterdir()) == [site.store.path]


def test_off_by_default(site, monkeypatch) -> None:
    assert Settings.model_fields["report_schedules"].default is False and Settings.model_fields["report_notice_chats"].default_factory() == {}
    site.schedules().create(site.plan())
    site.settings = site.settings.model_copy(update={"report_schedules": False})
    site.clock.at = DUE
    assert not site.worker().tick().enabled and site.store.jobs(site.store.schedules()[0].schedule_id) == []


def test_a_file_of_a_newer_lumen_is_left_alone(site) -> None:
    site.schedules().create(site.plan())
    with sqlite3.connect(site.store.path) as connection:
        connection.execute("PRAGMA user_version = 99")
    with pytest.raises(sqlite3.DatabaseError):
        site.store.plan(DUE)
    assert jobs_module._VERSION == 1


# ---------- Command line ----------


def test_a_trial_changes_and_sends_nothing(site) -> None:
    schedule = site.schedules().create(site.plan(notify="Safety team"))
    before = site.store.path.read_bytes()
    result, lines = dry_run(site.repository, site.auth, site.settings, DUE)
    assert result.results == {"delivered": 1, "notified": 1} and f"Would send: {NOTICE['en']}" in lines
    assert site.store.path.read_bytes() == before and site.store.jobs(schedule.schedule_id) == []
    assert site.inbox("boss").entries() == []


def test_the_command(site, monkeypatch) -> None:
    site.schedules().create(site.plan())
    trial = CliRunner().invoke(cli, ["report-worker", "--dry-run", "--at", "2026-11-03T02:00"])
    assert trial.exit_code == 0 and "1 delivered" in trial.output, trial.output
    assert CliRunner().invoke(cli, ["report-worker", "--at", "2026-11-03T02:00"]).exit_code != 0
    once = CliRunner().invoke(cli, ["report-worker", "--once"])
    assert once.exit_code == 0 and "delivered" in once.output, once.output
    monkeypatch.setenv("LUMEN_REPORT_SCHEDULES", "false")
    get_settings.cache_clear()
    off = CliRunner().invoke(cli, ["report-worker", "--once"])
    assert "off" in off.output and off.exit_code != 0


# ---------- The page ----------


def show(site: Site, name: str) -> AppTest:
    token = site.auth.authenticate_password(identifier=name, password=PASSWORD).token
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    at.switch_page("app_pages/scheduled_reports.py").run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success, at.text) for item in group]
    return " ".join([*parts, *(item.value.to_string() for group in (at.table, at.dataframe) for item in group)])


def test_planning_on_the_page(site) -> None:
    at = show(site, "boss")
    assert at.button(key="report_plan_save").disabled
    at.text_input(key="report_plan_new_name").set_value("Night").run()
    at.multiselect(key="report_plan_new_people").set_value([site.ids["vic"]]).run()
    assert "The next reports" in text(at)
    at.selectbox(key="report_plan_new_kind").set_value("shift").run()
    at.button(key="report_plan_save").click().run()
    assert not at.exception, at.exception
    (schedule,) = site.store.schedules()
    assert (schedule.name, schedule.kind, schedule.shift_hours, schedule.recipients) == ("Night", "shift", "06:00-14:00", (site.ids["vic"],))
    assert "Schedule created" in text(at)
    # Drawing the page again creates nothing.
    at.run()
    assert len(site.store.schedules()) == 1
    at.button(key="report_plan_pause").click().run()
    assert site.store.schedules()[0].status == "paused" and "Paused" in text(at)
    at.button(key="report_plan_resume").click().run()
    at.button(key="report_plan_end").click().run()
    assert site.store.schedules()[0].status == "disabled" and "has ended" in text(at)
    actions = [item.action for item in site.auth.audit.list_entries(limit=50)] if hasattr(site.auth.audit, "list_entries") else []
    assert not actions or "report_schedule.created" in actions


def test_reading_on_the_page(site, tmp_path) -> None:
    add(site.repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    # The page uses the real time, so the report must not have expired by then.
    site.schedules().create(site.plan("rae", "vic", keep_days=90))
    site.tick(DUE)
    with sqlite3.connect(site.store.path) as connection:
        connection.execute("UPDATE reports SET expires = ?", (datetime.now(UTC).timestamp() + 9999,))
    at = show(site, "rae")
    # Reviewers read their reports here, and plan nothing.
    assert not any((item.key or "").startswith("report_plan_") for item in at.button)
    box = at.selectbox(key="report_plan_open")
    box.set_value(box.options and site.store.inbox(site.ids["rae"], DUE)[0].report_id).run()
    assert not at.exception, at.exception
    assert "75.0%" in text(at) and len(at.get("download_button")) == 2
    site.auth.set_camera_grants(site.ids["rae"], ["cam02"], actor=_cli_actor())
    clear_auth_context_cache()
    at.run()
    assert "The report was removed" in text(at) and "75.0%" not in text(at)


def test_the_page_says_when_it_is_off(site, monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_REPORT_SCHEDULES", "false")
    get_settings.cache_clear()
    assert "LUMEN_REPORT_SCHEDULES=true" in text(show(site, "boss"))


def test_the_menu_of_reviewers_changes_only_while_schedules_are_on(site, monkeypatch) -> None:
    from lumen.dashboard import app

    monkeypatch.setattr(app, "_to_st_page", lambda page, **_: page.slug)

    def menu() -> list[str]:
        return app.build_navigation(public_demo=False, auth_context=site.who("rae"))["Camera & review"]

    assert menu() == ["live-monitoring", "events-review", "scheduled-reports"]
    monkeypatch.setenv("LUMEN_REPORT_SCHEDULES", "false")
    get_settings.cache_clear()
    assert menu() == ["live-monitoring", "events-review"]


def test_the_permission_matrix() -> None:
    from lumen.auth.rbac import permissions_for_role

    assert {role for role in Role if Permission.REPORTS_SCHEDULE in permissions_for_role(role)} == {Role.ENGINEER, Role.ADMIN}
