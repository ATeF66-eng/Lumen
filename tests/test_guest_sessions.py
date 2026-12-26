"""Turns and the waiting line of the visitor camera, with a clock the test controls."""

from __future__ import annotations

from threading import Barrier, Thread
from types import SimpleNamespace

import pytest

from lumen.dashboard import guest_sessions
from lumen.dashboard.guest_sessions import Blocked, GuestDesk, Phase, RateLimits
from lumen.dashboard.guest_settings import GuestChoices


class Camera:
    def __init__(self, clock) -> None:
        self.last_picture, self.running, self.gone, self.closed = clock(), True, False, 0
        self.slow, self.last_frame = False, 0

    def close(self) -> None:
        self.running = False
        self.closed += 1
        self.gone = not self.slow


@pytest.fixture
def world():
    state = SimpleNamespace(
        now=1000.0, capacity=1, blocked=None, room=True, cameras=[], choices=GuestChoices(),
    )
    state.desk = GuestDesk(
        capacity=lambda: state.capacity, choices=lambda: state.choices,
        blocked=lambda: state.blocked, room=lambda: state.room, clock=lambda: state.now,
    )

    def camera():
        state.cameras.append(Camera(lambda: state.now))
        return state.cameras[-1]

    def start(user):
        assert state.desk.request(user).phase is Phase.RESERVED
        return state.desk.begin(user, camera)

    def later(seconds, *awake):
        """Let time pass while the browsers named in ``awake`` keep asking or sending."""
        end = state.now + seconds
        while state.now < end:
            state.now = min(end, state.now + 5)
            for user in awake:
                turn = next((item for item in state.desk.turns() if item.user == user), None)
                if turn is not None:
                    turn.camera.last_picture = state.now
                else:
                    state.desk.view(user)
            state.desk.tick()

    state.camera, state.start, state.later = camera, start, later
    return state


def test_first_come_first_served(world) -> None:
    turn = world.start("ann")
    assert [world.desk.request(user).position for user in ("bob", "cat", "dan")] == [1, 2, 3]
    # Asking again, from any tab, neither adds a place nor moves one.
    assert world.desk.request("cat").position == 2
    assert world.desk.view("cat").waiting == 3
    world.desk.stop("ann", turn.id)
    assert world.desk.view("bob").phase is Phase.RESERVED
    assert world.desk.view("cat").position == 1
    # Cat cannot start before Bob, and cannot start without a reservation.
    assert world.desk.begin("cat", world.camera) is None
    assert world.desk.begin("bob", world.camera) is not None
    assert world.desk.counts()["active"] == 1


def test_a_place_that_nobody_claims_goes_to_the_next(world) -> None:
    turn = world.start("ann")
    world.desk.request("bob")
    world.desk.request("cat")
    world.desk.stop("ann", turn.id)
    assert world.desk.view("bob").seconds == 30
    world.later(31, "bob", "cat")
    assert world.desk.view("bob").phase is Phase.NONE
    assert world.desk.view("cat").phase is Phase.RESERVED


def test_people_who_left_lose_their_place(world) -> None:
    world.start("ann")
    world.desk.request("bob")
    world.desk.request("cat")
    world.later(50, "ann", "cat")  # Bob's browser stopped asking.
    assert world.desk.view("cat").position == 1
    world.desk.leave("cat")
    assert world.desk.counts()["waiting"] == 0


def test_a_turn_ends_on_time_and_cannot_be_stretched(world) -> None:
    turn = world.start("ann")
    world.later(200, "ann")
    world.desk.stop("ann", turn.id)
    # Straight back: the same end as before.
    again = world.start("ann")
    assert again.deadline == turn.deadline
    assert world.desk.take_over("ann").deadline == turn.deadline
    world.later(400, "ann")
    assert world.desk.turns() == []
    assert world.desk.end_reason("ann", again.id) == "expired"
    # A new turn needs a pause first, even with nobody waiting.
    view = world.desk.request("ann")
    assert (view.phase, round(view.seconds)) == (Phase.WAITING, 60)
    world.later(61, "ann")
    assert world.desk.view("ann").phase is Phase.RESERVED
    assert world.desk.begin("ann", world.camera).deadline == world.now + 600


@pytest.mark.parametrize("remaining", [6, 4])
def test_stopping_just_before_the_end_gains_nothing(world, remaining) -> None:
    turn = world.start("ann")
    turn.camera.slow = True
    world.later(600 - remaining, "ann")
    world.desk.stop("ann", turn.id)
    assert world.desk.request("ann").phase is Phase.WAITING  # The old process still stops.
    world.now += 3
    turn.camera.gone = True
    view = world.desk.view("ann")
    assert view.phase is Phase.WAITING
    assert view.seconds > 50


def test_after_somebody_else_a_new_full_turn_is_fair(world) -> None:
    turn = world.start("ann")
    world.desk.request("bob")
    world.desk.stop("ann", turn.id)
    assert world.desk.request("ann").position == 1  # Behind Bob, who holds the place now.
    bob = world.desk.begin("bob", world.camera)
    world.later(100, "ann", "bob")
    world.desk.stop("bob", bob.id)
    assert world.desk.view("ann").phase is Phase.RESERVED
    assert world.desk.begin("ann", world.camera).deadline == world.now + 600


def test_one_turn_per_account(world) -> None:
    turn = world.start("ann")
    first, end = turn.id, turn.deadline
    other = world.desk.request("ann")
    assert other.phase is Phase.ELSEWHERE
    assert other.turn_id == ""
    world.cameras[0].last_frame = 41
    moved = world.desk.take_over("ann")
    assert world.desk.view("ann", moved.id).last_frame == 41
    assert (len(world.cameras), moved.deadline) == (1, end)
    assert world.desk.turn("ann", first) is None
    assert world.desk.end_reason("ann", first) == "moved"
    assert world.desk.turn("ann", moved.id) is moved


def test_late_messages_do_not_touch_a_newer_turn(world) -> None:
    old = world.start("ann").id
    world.desk.stop("ann", old)
    new = world.start("ann")
    world.desk.stop("ann", old)
    assert world.desk.turn("ann", new.id) is new
    assert world.desk.end_reason("ann", old) == "stopped"


def test_a_silent_browser_and_a_crash_free_the_place(world) -> None:
    turn = world.start("ann")
    world.now += 16
    world.desk.tick()
    assert world.desk.end_reason("ann", turn.id) == "idle"
    turn = world.start("ann")
    world.cameras[-1].running = False
    world.desk.request("bob")
    assert world.desk.end_reason("ann", turn.id) == "failed"
    assert world.desk.view("bob").phase is Phase.RESERVED


def test_the_place_is_free_only_when_the_memory_is(world) -> None:
    turn = world.start("ann")
    turn.camera.slow = True
    world.desk.stop("ann", turn.id)
    view = world.desk.request("bob")
    assert (view.phase, view.soon) == (Phase.WAITING, True)
    assert not world.desk.request("cat").soon
    turn.camera.gone = True
    assert world.desk.view("bob").phase is Phase.RESERVED


def test_a_failed_start_keeps_the_reservation(world) -> None:
    world.desk.request("ann")

    def broken():
        raise OSError("no process")

    with pytest.raises(OSError):
        world.desk.begin("ann", broken)
    assert world.desk.view("ann").phase is Phase.RESERVED


@pytest.mark.parametrize(("why", "ends"), [
    (Blocked.TRAINING, True), (Blocked.LIVE, True), (Blocked.PAUSED, False),
])
def test_higher_priorities(world, why, ends) -> None:
    turn = world.start("ann")
    world.capacity = 2
    assert world.desk.request("bob").phase is Phase.RESERVED
    world.desk.request("cat")
    if why is Blocked.PAUSED:
        world.desk.paused = True
    else:
        world.blocked = why
    # Bob did not start yet: he goes back to the front instead of losing his place.
    assert world.desk.begin("bob", world.camera) is None
    view = world.desk.view("bob")
    assert (view.phase, view.position, view.blocked) == (Phase.WAITING, 1, why)
    assert view.estimate_seconds is None
    assert bool(world.desk.turns()) is not ends
    if ends:
        assert world.desk.end_reason("ann", turn.id) == why
    world.blocked, world.desk.paused = None, False
    assert world.desk.view("bob").phase is Phase.RESERVED


def test_closing_for_visitors_ends_everything(world) -> None:
    turn = world.start("ann")
    world.desk.request("bob")
    world.choices = GuestChoices(enabled=False)
    world.desk.tick()
    assert world.desk.counts() == {"active": 0, "reserved": 0, "waiting": 0, "stopping": 0}
    assert world.desk.end_reason("ann", turn.id) == "disabled"
    assert world.desk.request("cat").reason == "disabled"


def test_too_little_memory_only_delays(world) -> None:
    world.room = False
    view = world.desk.request("ann")
    assert (view.phase, view.blocked) == (Phase.WAITING, Blocked.MEMORY)
    world.room = True
    assert world.desk.view("ann").phase is Phase.RESERVED


def test_line_limits(world) -> None:
    world.choices = GuestChoices(queue_max_size=2)
    world.start("ann")
    assert [world.desk.request(user).phase for user in ("bob", "cat")] == [Phase.WAITING] * 2
    assert world.desk.request("dan").reason == "full"
    world.desk.clear_line()
    world.choices = GuestChoices(queue_enabled=False)
    assert world.desk.request("dan").reason == "busy"
    assert world.desk.counts()["waiting"] == 0


def test_the_estimate_is_an_upper_limit(world) -> None:
    world.start("ann")
    world.later(100, "ann")
    assert world.desk.request("bob").estimate_seconds == 500
    assert world.desk.request("cat").estimate_seconds == 1100


def test_an_ended_turn_waits_like_everybody(world) -> None:
    turn = world.start("ann")
    assert world.desk.end_by_admin(turn.started)
    assert not world.desk.end_by_admin(turn.started)
    assert world.desk.end_reason("ann", turn.id) == "admin"
    assert world.desk.request("ann").phase is Phase.WAITING


def test_requests_at_the_same_moment_get_one_place() -> None:
    desk = GuestDesk(capacity=lambda: 1, choices=GuestChoices)
    gate, started = Barrier(12), []

    def visitor(name: str) -> None:
        gate.wait()
        desk.request(name)
        turn = desk.begin(name, lambda: Camera(guest_sessions.monotonic))
        if turn is not None:
            started.append(name)

    threads = [Thread(target=visitor, args=(f"visitor-{n % 6}",)) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(started) == 1
    assert desk.counts() == {"active": 1, "reserved": 0, "waiting": 5, "stopping": 0}


def test_memory_of_the_desk_is_bounded(monkeypatch) -> None:
    monkeypatch.setattr(guest_sessions, "_MAX_REMEMBERED", 10)
    now = [0.0]
    desk = GuestDesk(capacity=lambda: 1, choices=GuestChoices, clock=lambda: now[0])
    limits = RateLimits(lambda: now[0])
    for number in range(50):
        user = f"user-{number}"
        desk.request(user)
        desk.stop(user, desk.begin(user, lambda: Camera(lambda: now[0])).id)
        limits.take(user, "begin", 1, 1)
    assert len(desk._ended) == len(limits._buckets) == 10


def test_rate_limits_recover() -> None:
    now = [0.0]
    limits = RateLimits(lambda: now[0])
    assert [limits.take("ann", "begin", 0.5, 2) for _ in range(3)] == [0, 0, 2]
    assert limits.take("bob", "begin", 0.5, 2) == 0
    now[0] = 2.0
    assert limits.take("ann", "begin", 0.5, 2) == 0
