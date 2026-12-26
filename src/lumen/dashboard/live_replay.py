"""The last seconds of the site's own live camera, in memory only.

Off unless ``LUMEN_LIVE_REPLAY_SECONDS`` is set. It holds the same small pictures people already watch, never a file, and it
belongs to one run of one camera. It empties itself when the camera stops, when another one starts, and when pictures stop
coming, so nothing older than the chosen seconds stays in memory.
"""

from __future__ import annotations

from collections import deque
from threading import Lock, Timer
from time import monotonic

#: Whatever the settings say. A picture of the live view is about 60 KB.
MOST_SECONDS = 30
MOST_BYTES = 64 * 1024 * 1024


class ReplayBuffer:
    """A few seconds of pictures of one camera run."""

    def __init__(self, camera_id: str, seconds: float) -> None:
        self.camera_id, self.seconds = camera_id, min(max(0.0, seconds), MOST_SECONDS)
        self._lock = Lock()
        self._pictures: deque[tuple[float, str]] = deque()
        self._bytes = 0
        self._timer: Timer | None = None
        self.closed = self.seconds == 0

    def add(self, picture: str, *, now: float | None = None) -> None:
        """Keep one picture and let go of what became too old or too much."""
        moment = monotonic() if now is None else now
        with self._lock:
            if self.closed:
                return
            self._pictures.append((moment, picture))
            self._bytes += len(picture)
            self._trim(moment)
            if self._timer is None:
                self._watch()

    def _trim(self, now: float) -> None:
        while self._pictures and (self._pictures[0][0] <= now - self.seconds or self._bytes > MOST_BYTES):
            self._bytes -= len(self._pictures.popleft()[1])

    def _watch(self) -> None:
        self._timer = Timer(self.seconds, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self) -> None:
        """Empty the buffer also when no new picture pushes the old ones out."""
        with self._lock:
            self._timer = None
            self._trim(monotonic())
            if self._pictures and not self.closed:
                self._watch()

    def pictures(self, *, now: float | None = None) -> list[tuple[float, str]]:
        """Return the pictures that are still young enough, oldest first, with their times."""
        moment = monotonic() if now is None else now
        with self._lock:
            self._trim(moment)
            return list(self._pictures)

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self._pictures.clear()
            self._bytes = 0
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None


__all__ = ["MOST_BYTES", "MOST_SECONDS", "ReplayBuffer"]
