"""Give a second model a few pictures of a running camera, without ever making the camera wait.

**Not connected to live detection.** The reasons are in :data:`LIVE_SHADOW_OFF_BECAUSE`. The part that touches the
running pipeline is finished and tested, so that the promise "nothing changes" is proven before anyone connects it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter
from typing import Any

import numpy as np

from lumen.eval.shadow import ClassAgreement, agreement, out_of_memory
from lumen.perception.base import Detector
from lumen.schemas import Detection

LIVE_SHADOW_OFF_BECAUSE = (
    # Windows gives no program a lower rank on a graphics card, so a second model delays the first one.
    "one_graphics_card_without_ranks",
    # The Windows camera process does not report how long its own steps take, so a slowdown would go unnoticed.
    "camera_process_reports_no_timing",
    "never_measured_with_a_real_camera",
)
_Rows = dict[str, list[list[float]]]
_SLOW_LIMIT = 3
#: Pictures that count. Older ones make room.
_KEPT = 5000


@dataclass(frozen=True)
class TapSummary:
    """Totals of a tap. Nothing else is kept."""

    offered: int
    compared: int
    dropped: int
    stopped: str | None
    classes: tuple[ClassAgreement, ...]


def _rows(detections: Sequence[Detection]) -> _Rows:
    rows: _Rows = {}
    for item in detections:
        rows.setdefault(item.class_name, []).append([*item.bbox, 0.0, item.confidence])
    return rows


class ShadowTap:
    """Stand in for a detector: same answers, and now and then a copy of the picture for a second model.

    The copy goes into a short queue. When it is full, the picture is dropped. No error of the second model and no
    delay reaches the caller.
    """

    def __init__(
        self, detector: Detector, candidate: Callable[[np.ndarray], Sequence[Detection]], *, every: int = 15,
        waiting: int = 2, budget_ms: float = 500.0, allowed: Callable[[], bool] = lambda: True,
    ) -> None:
        self._detector, self._candidate, self._allowed = detector, candidate, allowed
        self._every, self._budget_ms = max(1, every), budget_ms
        self._queue: Queue[tuple[np.ndarray, _Rows]] = Queue(maxsize=max(1, waiting))
        self._seen = self._offered = self._dropped = 0
        self._pairs: deque[tuple[_Rows, _Rows]] = deque(maxlen=_KEPT)
        self._stop = Event()
        self.stopped: str | None = None
        self._thread = Thread(target=self._work, name="lumen-shadow-tap", daemon=True)
        self._thread.start()

    def __getattr__(self, name: str) -> Any:
        # The pipeline asks a detector for more than the protocol says, such as its classes.
        return getattr(self.__dict__["_detector"], name)

    def detect(self, frame: np.ndarray, *, frame_index: int, camera_id: str) -> list[Detection]:
        """Return exactly what the detector in use says."""
        result = self._detector.detect(frame, frame_index=frame_index, camera_id=camera_id)
        try:
            self._offer(frame, result)
        except Exception as exc:
            self._end("out_of_memory" if out_of_memory(exc) else "failed")
        return result

    def _offer(self, frame: np.ndarray, result: Sequence[Detection]) -> None:
        self._seen += 1
        if self._stop.is_set() or (self._seen - 1) % self._every:
            return
        self._offered += 1
        if self._queue.full():
            self._dropped += 1
            return
        try:
            self._queue.put_nowait((frame.copy(), _rows(result)))
        except Full:
            self._dropped += 1

    def _end(self, reason: str) -> None:
        self.stopped = self.stopped or reason
        self._stop.set()

    def _work(self) -> None:
        slow = 0
        while not self._stop.is_set():
            try:
                frame, expected = self._queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                if not self._allowed():
                    self._end("no_longer_allowed")
                    break
                begin = perf_counter()
                found = _rows(self._candidate(frame))
                slow = slow + 1 if (perf_counter() - begin) * 1000 > self._budget_ms else 0
                if not self._stop.is_set():
                    self._pairs.append((expected, found))
                if slow >= _SLOW_LIMIT:
                    self._end("too_slow")
            except Exception as exc:
                self._end("out_of_memory" if out_of_memory(exc) else "failed")
        self._empty()

    def _empty(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def close(self, timeout: float = 2.0) -> bool:
        """Stop, drop what waits, and say whether the second model has let go."""
        self._end("closed")
        self._thread.join(timeout)
        self._empty()
        return not self._thread.is_alive()

    def summary(self) -> TapSummary:
        """Return the totals so far."""
        pairs = list(self._pairs)
        names = sorted({name for pair in pairs for rows in pair for name in rows})
        return TapSummary(
            offered=self._offered, compared=len(pairs), dropped=self._dropped, stopped=self.stopped,
            classes=tuple(agreement(
                name, [first.get(name, []) for first, _ in pairs], [second.get(name, []) for _, second in pairs],
            ) for name in names),
        )
