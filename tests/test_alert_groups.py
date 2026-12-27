"""Repeats of alerts: told once, with their time, also when it stays quiet, and only to the chat that is right now."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from lumen import alerts
from lumen.alerts import (
    Alert,
    AlertRules,
    AlertSender,
    Held,
    format_summary,
    load_rules,
    recent_alerts,
    save_rules,
)
from lumen.schemas import EventType
from tests.test_alerts import Service, settings  # noqa: F401

START = datetime(2026, 1, 2, 8, tzinfo=UTC)


class Line:
    """One camera with its own time, and a sender whose thread a test replaces by a call."""

    def __init__(self, settings, service, **rules) -> None:  # noqa: F811
        self.settings, self.service, self.now = settings, service, 0.0
        save_rules(settings, load_rules(settings).model_copy(update={"summaries": True, **rules}))
        self.sender = AlertSender(settings, client=service.client(), clock=lambda: self.now, wait=lambda _s: None)
        self.sender._thread = object()

    def __call__(self, second: float, camera="cam1", kind=EventType.POSSIBLE_PHONE_USE, zone=None, items=(), video=False) -> None:
        self.now = second
        self.sender(Alert(
            kind, camera, camera.upper(), START + timedelta(seconds=second), zone_id=zone, missing_items=items,
            video_time_s=second if video else None))

    def tick(self, second: float | None = None) -> list[str]:
        """Do what the thread does: release what is over, then send everything. Returns the new messages."""
        if second is not None:
            self.now = second
        before = len(self.service.sent)
        self.sender.release()
        while not self.sender._queue.empty():
            message = self.sender._queue.get_nowait()
            if message is not None:
                self.sender._sending = message
                self.sender._deliver_one(message)
                self.sender._sending = None
            self.sender._queue.task_done()
        return [item["text"] for item in self.service.sent[before:]]


@pytest.fixture
def line(settings):  # noqa: F811
    return Line(settings, Service())


def test_a_burst_then_quiet_gets_one_summary(line) -> None:
    for second in (0, 10, 20, 95):
        line(second)
    first, = line.tick()
    assert "Possible phone use" in first and "Summary" not in first
    assert line.tick(599.9) == []
    summary, = line.tick(600)
    local = [(START + timedelta(seconds=second)).astimezone().strftime("%Y-%m-%d %H:%M:%S") for second in (10, 95)]
    assert "held back: 3" in summary and f"Between: {local[0]} – {local[1]}" in summary and "within 10 minutes" in summary
    assert line.tick(5000) == []
    assert recent_alerts(line.settings)[0]["detail"] == "Summary of 3 held back"


def test_the_exact_end_of_the_time(line) -> None:
    line(0)
    line(599.999)
    line(600)
    texts = line.tick()
    # The one at the end is a new alert and tells the one before. No summary comes on top.
    assert len(texts) == 2 and "since the last alert: 1" in texts[1]
    assert line.tick(9999) == []


def test_every_event_is_told_once(line) -> None:
    import random

    chance, told, events = random.Random(7), 0, 0
    second = 0.0
    for _ in range(400):
        second += chance.choice([1, 5, 60, 700])
        line(second, camera=chance.choice(["cam1", "cam2"]))
        events += 1
        for text in line.tick():
            told += _told(text)
    told += sum(map(_told, line.tick(second + 600)))
    assert told == events


def _told(text: str) -> int:
    if "Summary" in text:
        return int(text.split("held back: ")[1].split("\n")[0])
    return 1 + (int(text.split("last alert: ")[1].split("\n")[0]) if "last alert: " in text else 0)


def test_cameras_kinds_zones_and_items_are_never_mixed(line) -> None:
    ppe = EventType.POSSIBLE_MISSING_PPE
    groups = [
        {"camera": "cam1"}, {"camera": "cam2"}, {"kind": EventType.RESTRICTED_ZONE_ENTRY, "zone": "a"},
        {"kind": EventType.RESTRICTED_ZONE_ENTRY, "zone": "b"}, {"kind": ppe, "items": ("helmet",)}, {"kind": ppe, "items": ("vest",)}]
    for second in (0, 10):
        for group in groups:
            line(second, **group)
    assert len(line.tick()) == 6
    summaries = line.tick(600)
    assert len(summaries) == 6 and all("held back: 1" in text for text in summaries)
    assert sum("Missing: helmet" in text for text in summaries) == sum("Missing: vest" in text for text in summaries) == 1


def test_without_summaries_everything_is_as_before(settings) -> None:  # noqa: F811
    line = Line(settings, Service(), summaries=False)
    assert AlertRules().summaries is False
    for items in (("helmet",), ("vest",), ("helmet",)):
        line(0, kind=EventType.POSSIBLE_MISSING_PPE, items=items)
    assert len(line.tick()) == 1 and line.tick(5000) == []
    line.sender.finish()
    line(5000, kind=EventType.POSSIBLE_MISSING_PPE)
    assert "since the last alert: 2" in line.tick()[-1]


def test_a_video_uses_its_own_time(line) -> None:
    for second in (5, 30, 40):
        line(second, video=True)
    assert len(line.tick(99_999)) == 1
    # Something else, later in the same video, shows that the time of the first group is over.
    line(606, kind=EventType.POSSIBLE_MISSING_PPE, video=True)
    texts = line.tick()
    assert "held back: 2" in texts[0] and "Between: 0:30 – 0:40" in texts[0] and "Possible missing PPE" in texts[1]


def test_the_end_of_a_video_tells_what_is_left(line) -> None:
    line(5, video=True)
    line(30, video=True)
    line.sender.finish()
    texts = line.tick()
    assert len(texts) == 2 and "Between: 0:30 – 0:30" in texts[1]


def test_the_chat_of_the_moment_of_sending_counts(line) -> None:
    line(0)
    save_rules(line.settings, load_rules(line.settings).model_copy(update={"chat_id": 99, "language": "ar"}))
    line.tick()
    assert line.service.sent[0]["chat_id"] == 99 and "احتمال" in line.service.sent[0]["text"]


@pytest.mark.parametrize("change", [{"enabled": False}, {"chat_id": None}, {"event_types": []}])
def test_nothing_goes_out_after_it_was_switched_off(line, change) -> None:
    line(0)
    line(10)
    save_rules(line.settings, load_rules(line.settings).model_copy(update=change))
    assert line.tick() == [] and line.tick(600) == []
    assert "turned off" in recent_alerts(line.settings)[0]["detail"]


def test_a_failed_message_gives_its_number_back(settings) -> None:  # noqa: F811
    refuse = (403, {"ok": False})
    line = Line(settings, Service((200, {"ok": True}), refuse, refuse))
    for second in (0, 10, 20):
        line(second)
    line.tick()
    # The alert that should tell the two fails.
    line(600)
    line.tick()
    # The next one may go at once. It fails too, and then the third tells everything that was held.
    line(610)
    line.tick()
    line(620)
    text, = line.tick()[-1:]
    assert "since the last alert: 2" in text


def test_a_failed_summary_is_told_later_and_once(settings) -> None:  # noqa: F811
    line = Line(settings, Service((200, {"ok": True}), (403, {"ok": False})))
    line(0)
    line(10)
    line.tick()
    line.tick(600)
    line(700)
    line(705)
    assert "since the last alert: 1" in line.tick()[0]
    summary, = line.tick(1300)
    assert "held back: 1" in summary


REFUSED, FINE, GONE = (403, {"ok": False}), (200, {"ok": True}), (0, None)


def test_a_refused_summary_waits_for_the_next_alert_and_says_so(settings) -> None:  # noqa: F811
    line = Line(settings, Service(FINE, REFUSED, *[REFUSED] * 50))
    for second in (0, 10, 20):
        line(second)
    line.tick()
    assert len(line.tick(600)) == 1
    for second in range(601, 90_000, 1800):
        assert line.tick(second) == []
    newest = recent_alerts(settings)[0]
    assert newest["status"] == "failed" and "Unblock it" in newest["detail"] and "The 2 held back are told with the next alert" in newest["detail"]
    # Stopping detection does not send it either, and nothing hangs.
    line.sender.finish()
    assert line.tick() == []
    # The administrator unblocked the bot. The next alert tells all of them, and only once.
    line.service.answers.clear()
    line(90_000)
    text, = line.tick()
    assert "since the last alert: 2" in text and line.tick(99_999) == []


def test_another_chat_gets_what_the_first_one_refused(settings) -> None:  # noqa: F811
    line = Line(settings, Service(FINE, REFUSED))
    line(0)
    line(10)
    line.tick()
    line.tick(600)
    assert line.tick(700) == []
    save_rules(settings, load_rules(settings).model_copy(update={"chat_id": 99}))
    summary, = line.tick(701)
    assert "held back: 1" in summary and line.service.sent[-1]["chat_id"] == 99 and line.tick(5000) == []


def test_a_chat_that_works_again_gets_the_summary_but_not_without_end(settings) -> None:  # noqa: F811
    line = Line(settings, Service(FINE, REFUSED))
    line(0)
    line(10)
    line.tick()
    line.tick(600)
    # Another camera shows that the bot may write again.
    line(700, camera="cam2")
    alert, summary = [*line.tick(), *line.tick()]
    assert "CAM2" in alert and "held back: 1" in summary
    # A message that is refused for itself is not offered for ever, whatever else goes through.
    line(2000, camera="cam3")
    line(2001, camera="cam3")
    line.tick()
    line.service.answers = [REFUSED]
    line.tick(2600)
    tries = 1
    for number in range(20):
        line.service.answers = [FINE, REFUSED]
        line(3000 + 700 * number, camera="cam4")
        line.tick()
        before = len(line.service.sent)
        line.tick()
        tries += len(line.service.sent) - before
    assert tries == alerts._MOST_ROUNDS
    line.service.answers = []
    line(90_000, camera="cam3")
    assert "since the last alert: 1" in line.tick()[0]


def test_an_outage_ends_after_ten_minutes_of_tries(settings, monkeypatch) -> None:  # noqa: F811
    line = Line(settings, Service(FINE, *[GONE] * 10_000))
    now = [0.0]
    monkeypatch.setattr(alerts, "monotonic", lambda: now[0])
    line.sender._wait = lambda seconds: now.__setitem__(0, now[0] + seconds)
    line(0)
    line(10)
    line.tick()
    tries = len(line.tick(600))
    assert 100 <= tries <= 121 and now[0] <= alerts._MAX_AGE_S
    assert line.tick(5000) == [] and "could not be reached" in recent_alerts(settings)[0]["detail"]
    # The age counts on: when something else gets through, there is one more try and not ten more minutes.
    line.service.answers = [FINE, GONE, *[GONE] * 100]
    now[0] += 3000
    line(5000, camera="cam2")
    line.tick()
    assert len(line.tick()) == 1
    line.service.answers = []
    line(9000)
    assert "since the last alert: 1" in line.tick()[0]


def test_a_summary_without_an_answer_is_never_sent_twice(settings) -> None:  # noqa: F811
    import httpx2 as httpx

    class Mute(Service):
        def __call__(self, request):
            answer = super().__call__(request)
            if len(self.sent) == 2:
                raise httpx.ReadTimeout("no answer")
            return answer

    line = Line(settings, Mute())
    line(0)
    line(10)
    line.tick()
    assert len(line.tick(600)) == 1 and line.tick(601) == []
    newest = recent_alerts(settings)[0]
    assert newest["status"] == "failed" and "may have arrived" in newest["detail"]
    line(700)
    assert "since the last alert" not in line.tick()[0]
    # An alert is worth coming twice.
    line.service.sent.clear()
    line(5000)
    line(5001, camera="cam2")
    assert len(line.tick()) == 3


def test_a_full_queue_keeps_summaries_for_later(line, monkeypatch) -> None:
    line(0)
    line(10)
    line.tick()
    monkeypatch.setattr(alerts, "_MAX_WAITING", 0)
    assert line.tick(600) == []
    line(601)
    assert recent_alerts(line.settings)[0]["detail"] == "Too many alerts were waiting."
    monkeypatch.setattr(alerts, "_MAX_WAITING", 100)
    assert "held back: 1" in line.tick(602)[0]


def test_the_thread_sends_a_summary_by_itself(settings) -> None:  # noqa: F811
    service, now = Service(), [0.0]
    save_rules(settings, load_rules(settings).model_copy(update={"summaries": True}))
    send = AlertSender(settings, client=service.client(), clock=lambda: now[0])
    for _ in range(3):
        send(Alert(EventType.POSSIBLE_PHONE_USE, "cam1", "Line 1", START))
    now[0] = 600.0
    for _ in range(80):
        if len(service.sent) == 2:
            break
        alerts.sleep(0.05)
    assert "held back: 2" in service.sent[1]["text"]
    send.finish()
    send._thread.join(5)
    assert not send._thread.is_alive()


def test_stopping_tells_or_logs_what_was_held(settings) -> None:  # noqa: F811
    service = Service()
    save_rules(settings, load_rules(settings).model_copy(update={"summaries": True}))
    send = AlertSender(settings, client=service.client(), clock=lambda: 0.0)
    for _ in range(2):
        send(Alert(EventType.POSSIBLE_PHONE_USE, "cam1", "Line 1", START))
    send.flush(5)
    assert len(service.sent) == 2 and "held back: 1" in service.sent[1]["text"]


@pytest.mark.parametrize("language", ["en", "ar"])
def test_a_summary_holds_nothing_private(language) -> None:
    alert = Alert(EventType.POSSIBLE_MISSING_PPE, "cam1", "Line 1", START, zone_id="press", missing_items=("helmet",))
    text = format_summary(Held(2, alert, alert), language, 10)
    assert "Line 1" in text and "press" in text and "2" in text and "cam1" not in text
    assert ("Check it before you act" if language == "en" else "تحقق منه") in text
