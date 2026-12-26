"""Turns and the waiting line for the visitor camera.

Every decision is made here, on the server, with a clock that never jumps. People are known only by an
account key, and nobody learns anything about the others except how many are waiting.

A visitor asks for a turn, waits if needed, gets a short reservation, and starts. A turn has one fixed
end. Stopping, starting again, switching cameras, or opening another tab never moves that end.

State lives in this process. Lumen runs one dashboard process per computer; if a second one is started,
the locks in :mod:`lumen.dashboard.inference_resources` still limit how many sets of models run.
"""

from __future__ import annotations

import logging
import secrets
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from threading import RLock
from time import monotonic
from typing import Protocol

from lumen.dashboard.guest_settings import GuestChoices

logger = logging.getLogger(__name__)
_MAX_REMEMBERED = 1024
#: A turn with less than this left is not worth loading models for.
_MIN_RESUME_SECONDS = 5.0


class Camera(Protocol):
    """The detection behind one turn."""

    last_picture: float
    #: Number of the newest picture. Pictures with a lower number are too late.
    last_frame: int

    @property
    def running(self) -> bool: ...

    @property
    def gone(self) -> bool:
        """Whether its memory is free again."""
        ...

    def close(self) -> None:
        """Begin to stop. Returns at once."""
        ...


class Phase(StrEnum):
    """Where one person stands."""

    NONE = "none"
    WAITING = "waiting"
    RESERVED = "reserved"
    ACTIVE = "active"
    #: The same account uses detection in another tab or on another device.
    ELSEWHERE = "elsewhere"
    #: Not possible now, and there is no place in the line either.
    REFUSED = "refused"


class Blocked(StrEnum):
    """Why nobody can start now."""

    DISABLED = "disabled"
    PAUSED = "paused"
    TRAINING = "training"
    LIVE = "live"
    MEMORY = "memory"


#: These also end turns that are already running.
_ENDING = {Blocked.DISABLED, Blocked.TRAINING, Blocked.LIVE}


@dataclass(frozen=True)
class View:
    """What one person may know."""

    phase: Phase
    seconds: float = 0.0
    position: int = 0
    waiting: int = 0
    blocked: Blocked | None = None
    reason: str = ""
    estimate_seconds: float | None = None
    turn_id: str = ""
    #: Continue counting pictures from here, for example after a pause or in another tab.
    last_frame: int = 0
    #: The place is only waiting for the last detection to stop, which takes a moment.
    soon: bool = False


@dataclass
class Turn:
    """One person's use of detection."""

    user: str
    deadline: float
    camera: Camera
    started: float
    id: str = field(default_factory=lambda: secrets.token_hex(16))


@dataclass
class _Waiting:
    seen: float
    #: Somebody else was first when this person came, so the next turn is a new one.
    behind_others: bool


@dataclass
class _Reservation:
    until: float
    #: The end of the old turn when someone came straight back to it.
    deadline: float | None


@dataclass
class _Ended:
    turn_id: str
    deadline: float
    ended_at: float
    reason: str


class Bucket:
    """Allow ``per_second`` on average and short bursts up to ``burst``."""

    def __init__(self, per_second: float, burst: float, now: float) -> None:
        self._rate, self._burst = per_second, burst
        self._left, self._at = burst, now

    def take(self, now: float) -> float:
        """Use one place. Return 0, or the seconds to wait."""
        self._left = min(self._burst, self._left + (now - self._at) * self._rate)
        self._at = now
        if self._left >= 1:
            self._left -= 1
            return 0.0
        return (1 - self._left) / self._rate


class RateLimits:
    """One bucket per person and action. Remembers a limited number of them."""

    def __init__(self, clock: Callable[[], float] = monotonic) -> None:
        self._clock = clock
        self._buckets: OrderedDict[tuple[str, str], Bucket] = OrderedDict()
        self._lock = RLock()

    def take(self, user: str, action: str, per_second: float, burst: float) -> float:
        now = self._clock()
        with self._lock:
            bucket = self._buckets.pop((user, action), None) or Bucket(per_second, burst, now)
            self._buckets[user, action] = bucket
            if len(self._buckets) > _MAX_REMEMBERED:
                self._buckets.popitem(last=False)
            return bucket.take(now)


class GuestDesk:
    """Hand out turns fairly: first come, first served, at most ``capacity`` at once."""

    def __init__(
        self,
        *,
        capacity: Callable[[], int],
        choices: Callable[[], GuestChoices],
        blocked: Callable[[], Blocked | None] = lambda: None,
        room: Callable[[], bool] = lambda: True,
        queue_timeout: Callable[[], float] = lambda: 45.0,
        idle_seconds: Callable[[], float] = lambda: 15.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._capacity, self._choices = capacity, choices
        self._blocked_now, self._room = blocked, room
        self._queue_timeout, self._idle_seconds = queue_timeout, idle_seconds
        self._clock = clock
        self._lock = RLock()
        self._waiting: OrderedDict[str, _Waiting] = OrderedDict()
        self._reserved: dict[str, _Reservation] = {}
        self._turns: dict[str, Turn] = {}
        self._closing: list[Camera] = []
        self._ended: OrderedDict[str, _Ended] = OrderedDict()
        self.paused = False
        self.blocked: Blocked | None = None

    # ---------- What a visitor does ----------

    def request(self, user: str, turn_id: str = "") -> View:
        """Ask for a turn, or continue the own one."""
        with self._lock:
            self.tick()
            now = self._clock()
            if user not in self._turns and user not in self._reserved and user not in self._waiting:
                refusal = self._refusal()
                if refusal:
                    return View(Phase.REFUSED, blocked=self.blocked, reason=refusal)
                full = len(self._turns) >= self._capacity()
                self._waiting[user] = _Waiting(
                    now, bool(self._waiting or self._reserved) or full
                )
                self._hand_out(now)
                if user in self._waiting and not self._choices().queue_enabled:
                    # Without a line, only a free place helps.
                    del self._waiting[user]
                    return View(Phase.REFUSED, blocked=self.blocked, reason="busy")
            return self._view(user, turn_id)

    def view(self, user: str, turn_id: str = "") -> View:
        """Say where someone stands. Asking also keeps their place in the line."""
        with self._lock:
            self.tick()
            return self._view(user, turn_id)

    def begin(self, user: str, start: Callable[[], Camera]) -> Turn | None:
        """Turn a reservation into a turn. None without a reservation."""
        with self._lock:
            self.tick()
            reservation = self._reserved.get(user)
            if reservation is None or self.blocked not in {None, Blocked.MEMORY}:
                return None
            # The reservation stays until detection really starts, so a failure costs nothing.
            camera = start()
            del self._reserved[user]
            now = self._clock()
            deadline = reservation.deadline or now + self._choices().session_seconds
            turn = Turn(user, deadline, camera, now)
            self._turns[user] = turn
            return turn

    def take_over(self, user: str) -> Turn | None:
        """Continue the own turn in this tab. The other tab loses it, and the end stays the same."""
        with self._lock:
            self.tick()
            turn = self._turns.get(user)
            if turn is not None:
                turn.id = secrets.token_hex(16)
            return turn

    def turn(self, user: str, turn_id: str) -> Turn | None:
        """Return the running turn when ``turn_id`` is its current name."""
        with self._lock:
            turn = self._turns.get(user)
            if turn is None or not secrets.compare_digest(turn.id.encode(), turn_id.encode()):
                return None
            if self._clock() >= turn.deadline:
                self._end(turn, "expired")
                return None
            return turn

    def seconds_left(self, turn: Turn) -> float:
        return max(0.0, turn.deadline - self._clock())

    def end_reason(self, user: str, turn_id: str) -> str:
        """Why a turn is no longer usable."""
        with self._lock:
            ended = self._ended.get(user)
            if ended is not None and ended.turn_id == turn_id:
                return ended.reason
            return "moved" if user in self._turns else "ended"

    def leave(self, user: str) -> None:
        """Give up a place in the line or a reservation."""
        with self._lock:
            self._waiting.pop(user, None)
            self._reserved.pop(user, None)
            self._hand_out(self._clock())

    def stop(self, user: str, turn_id: str) -> None:
        """End the own turn. A late message about an older turn changes nothing."""
        with self._lock:
            turn = self._turns.get(user)
            if turn is not None and secrets.compare_digest(turn.id.encode(), turn_id.encode()):
                self._end(turn, "stopped")

    def drop(self, user: str, reason: str) -> None:
        """Remove someone completely, for example after their access ended."""
        with self._lock:
            self._waiting.pop(user, None)
            self._reserved.pop(user, None)
            if turn := self._turns.get(user):
                self._end(turn, reason)

    # ---------- What an administrator or the system does ----------

    def end_all(self, reason: str) -> None:
        with self._lock:
            for turn in list(self._turns.values()):
                self._end(turn, reason)

    def end_by_admin(self, started: float) -> bool:
        """End the turn that began at ``started``. Its owner then waits like anyone else."""
        with self._lock:
            for turn in self._turns.values():
                if turn.started == started:
                    turn.deadline = self._clock()
                    self._end(turn, "admin")
                    return True
            return False

    def clear_line(self) -> int:
        """Remove everybody who waits or holds a reservation."""
        with self._lock:
            count = len(self._waiting) + len(self._reserved)
            self._waiting.clear()
            self._reserved.clear()
            return count

    def clear_reservations(self) -> int:
        with self._lock:
            count = len(self._reserved)
            self._reserved.clear()
            self._hand_out(self._clock())
            return count

    def turns(self) -> list[Turn]:
        with self._lock:
            return list(self._turns.values())

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": len(self._turns), "reserved": len(self._reserved),
                "waiting": len(self._waiting), "stopping": len(self._closing),
            }

    @property
    def idle(self) -> bool:
        """Whether nothing needs watching."""
        with self._lock:
            return not (self._turns or self._reserved or self._waiting or self._closing)

    def tick(self) -> None:
        """Apply every limit that depends on time, then hand out free places."""
        with self._lock:
            now = self._clock()
            self.blocked = self._why_blocked()
            for user in [u for u, item in self._waiting.items()
                         if now - item.seen > self._queue_timeout()]:
                del self._waiting[user]
            for user in [u for u, item in self._reserved.items() if now >= item.until]:
                del self._reserved[user]
            for turn in list(self._turns.values()):
                if now >= turn.deadline:
                    self._end(turn, "expired")
                elif not turn.camera.running:
                    self._end(turn, "failed")
                elif now - turn.camera.last_picture > self._idle_seconds():
                    self._end(turn, "idle")
                elif self.blocked in _ENDING:
                    self._end(turn, str(self.blocked))
            self._closing = [camera for camera in self._closing if not camera.gone]
            if self.blocked is Blocked.DISABLED:
                self.clear_line()
            elif self.blocked is not None:
                # Reserved people go back to the front instead of losing their place.
                for user in reversed(list(self._reserved)):
                    resumed = self._reserved.pop(user).deadline is not None
                    self._waiting[user] = _Waiting(now, not resumed)
                    self._waiting.move_to_end(user, last=False)
            self._hand_out(now)

    # ---------- Inside ----------

    def _why_blocked(self) -> Blocked | None:
        if not self._choices().enabled or self._capacity() < 1:
            return Blocked.DISABLED
        return self._blocked_now() or (Blocked.PAUSED if self.paused else None)

    def _refusal(self) -> str:
        if self.blocked is Blocked.DISABLED:
            return "disabled"
        if len(self._waiting) >= self._choices().queue_max_size:
            return "full"
        return ""

    def _old_deadline(self, user: str, item: _Waiting, now: float) -> float | None:
        """Coming straight back continues the old turn, so stopping never buys more time."""
        ended = self._ended.get(user)
        if ended is None or item.behind_others or now >= ended.deadline - _MIN_RESUME_SECONDS:
            return None
        return ended.deadline

    def _pause_left(self, user: str, item: _Waiting, now: float) -> float:
        """Seconds before a new turn is allowed after the last one, so that others get in first."""
        ended = self._ended.get(user)
        if ended is None or self._old_deadline(user, item, now) is not None:
            return 0.0
        return max(0.0, ended.ended_at + self._choices().cooldown_seconds - now)

    def _hand_out(self, now: float) -> None:
        if self.blocked is not None or not self._waiting:
            return
        checked = False
        for user, item in list(self._waiting.items()):
            used = len(self._turns) + len(self._reserved) + len(self._closing)
            if used >= self._capacity():
                return
            if self._pause_left(user, item, now) > 0:
                continue
            if not checked and not self._room():
                self.blocked = Blocked.MEMORY
                return
            checked = True
            deadline = self._old_deadline(user, item, now)
            del self._waiting[user]
            self._reserved[user] = _Reservation(
                now + self._choices().reservation_seconds, deadline
            )

    def _view(self, user: str, turn_id: str) -> View:
        now = self._clock()
        waiting = len(self._waiting)
        if turn := self._turns.get(user):
            own = secrets.compare_digest(turn.id.encode(), turn_id.encode())
            return View(
                Phase.ACTIVE if own else Phase.ELSEWHERE, self.seconds_left(turn),
                waiting=waiting, turn_id=turn.id if own else "",
                last_frame=turn.camera.last_frame,
            )
        if reservation := self._reserved.get(user):
            return View(Phase.RESERVED, max(0.0, reservation.until - now), waiting=waiting)
        if item := self._waiting.get(user):
            item.seen = now
            position = list(self._waiting).index(user) + 1
            pause = self._pause_left(user, item, now)
            taken = len(self._turns) + len(self._reserved)
            return View(
                Phase.WAITING, pause, position, waiting, self.blocked,
                estimate_seconds=self._estimate(position, now),
                soon=self.blocked is None and not pause and bool(self._closing)
                and taken + position <= self._capacity(),
            )
        return View(Phase.NONE, waiting=waiting, blocked=self.blocked)

    def _estimate(self, position: int, now: float) -> float | None:
        """The longest wait if everybody ahead uses a full turn. Unknown while nobody can start."""
        if self.blocked is not None:
            return None
        ends = sorted(turn.deadline - now for turn in self._turns.values())
        length = self._choices().session_seconds
        ends += [length + max(0.0, item.until - now) for item in self._reserved.values()]
        if not ends:
            return None
        for _ in range(position - 1):
            ends.sort()
            ends[0] += length
        return max(0.0, min(ends))

    def _end(self, turn: Turn, reason: str) -> None:
        if self._turns.get(turn.user) is not turn:
            return
        del self._turns[turn.user]
        self._ended.pop(turn.user, None)
        self._ended[turn.user] = _Ended(turn.id, turn.deadline, self._clock(), reason)
        if len(self._ended) > _MAX_REMEMBERED:
            self._ended.popitem(last=False)
        turn.camera.close()
        if not turn.camera.gone:
            self._closing.append(turn.camera)
