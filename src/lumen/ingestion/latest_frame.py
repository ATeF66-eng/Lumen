"""Thread-safe single-frame buffer shared by capture and preview adapters."""

from threading import Condition
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestFrameBuffer(Generic[T]):
    """Keep one value. Readers have independent cursors and can skip obsolete frames."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._sequence = 0
        self._value: T | None = None
        self.closed = False

    def publish(self, value: T) -> None:
        with self._condition:
            if not self.closed:
                self._sequence += 1
                self._value = value
                self._condition.notify_all()

    def clear(self) -> None:
        with self._condition:
            self._value = None

    def wait(self, after: int, timeout: float) -> tuple[int, T] | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self.closed or (self._value is not None and self._sequence > after),
                timeout=timeout,
            )
            if self.closed or self._value is None or self._sequence <= after:
                return None
            return self._sequence, self._value

    def close(self) -> None:
        with self._condition:
            self.closed = True
            self._value = None
            self._condition.notify_all()
