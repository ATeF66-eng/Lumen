"""Shared rule protocol and timing helpers.

Rules evaluate one processed frame and return observations. The event engine owns debounce,
hysteresis, cooldown, merging, and export.
"""

from __future__ import annotations

import math
from typing import Protocol

from lumen.events.lifecycle import Observation
from lumen.events.runtime_coverage import RuleEvidence
from lumen.schemas import FrameResult


class Rule(Protocol):
    """A rule that can observe one frame and report candidate observations."""

    rule_id: str
    rule_version: str

    def observe(
        self, frame_result: FrameResult, *, evidence: RuleEvidence | None = None,
    ) -> list[Observation]:
        """Return observations for this frame; return an empty list when nothing applies."""
        ...


def debounce_frames_for_seconds(seconds: float, fps: float) -> int:
    """Return the frame streak that spans at least ``seconds`` at ``fps``.

    A streak of ``N`` frames at ``fps`` spans ``(N - 1) / fps`` seconds, so a duration threshold
    needs one more frame than a naive ``seconds * fps`` product. The epsilon keeps exact
    multiples from being rounded up a second time by floating-point noise.
    """
    if seconds <= 0.0 or fps <= 0.0:
        raise ValueError("seconds and fps must be positive")
    return max(1, math.ceil(seconds * fps - 1e-9) + 1)
