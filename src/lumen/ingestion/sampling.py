"""Target-FPS sampling decisions for decoded video frames."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingSchedule:
    """Decide which decoded frames to process at a target frame rate.

    The schedule is driven by video timestamps, not by a fixed stride, so it also behaves
    predictably for slightly irregular frame timing. If the target rate exceeds the source rate,
    every source frame is accepted and ``effective_fps`` reports the real ceiling.
    """

    source_fps: float
    target_fps: float
    tolerance: float = 1e-6
    _next_time_s: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.source_fps <= 0:
            raise ValueError("source_fps must be positive")
        if self.target_fps <= 0:
            raise ValueError("target_fps must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")

    @property
    def interval_s(self) -> float:
        """Requested interval between processed frames."""
        return 1.0 / self.target_fps

    @property
    def effective_fps(self) -> float:
        """The achievable processing rate for this source/target pair."""
        return min(self.source_fps, self.target_fps)

    def accept(self, video_time_s: float) -> bool:
        """Return true when a frame at ``video_time_s`` should be processed."""
        if video_time_s < 0:
            raise ValueError("video_time_s must be non-negative")
        if video_time_s + self.tolerance < self._next_time_s:
            return False
        while self._next_time_s <= video_time_s + self.tolerance:
            self._next_time_s += self.interval_s
        return True
