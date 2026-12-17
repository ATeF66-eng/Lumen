"""Find reviewable pauses in visible work at one assembly bench."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

WorkState = Literal["active", "quiet", "unknown", "allowed_wait"]


def changed_pixel_fraction(
    current: np.ndarray, previous: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Measure changes on a surface or around a hand in grayscale frames."""
    changed = cv2.absdiff(current, previous)
    if mask is not None:
        changed = changed[mask]
    return float(np.mean(changed >= 15))


@dataclass(frozen=True)
class PauseInterval:
    start_s: float
    end_s: float
    detected_at_s: float


def find_work_pauses(
    samples: Sequence[tuple[float, WorkState]],
    *,
    minimum_pause_s: float,
    maximum_unknown_s: float,
    sample_period_s: float,
) -> list[PauseInterval]:
    """Count observed quiet time and tolerate only short interruptions in visibility."""
    pauses = []
    start_s = None
    detected_at_s = None
    previous_time = None
    previous_state = None
    last_quiet_s = None
    quiet_s = 0.0

    for time_s, state in samples:
        if previous_time is not None and not time_s > previous_time:
            raise ValueError("pause samples must be strictly increasing")

        visibility_gap = 0.0 if last_quiet_s is None else time_s - last_quiet_s - sample_period_s
        if state in ("active", "allowed_wait") or visibility_gap > maximum_unknown_s + 1e-6:
            if detected_at_s is not None:
                pauses.append(PauseInterval(start_s, last_quiet_s, detected_at_s))
            start_s = detected_at_s = last_quiet_s = None
            quiet_s = 0.0

        if state == "quiet":
            if start_s is None:
                start_s = time_s
            elif previous_state == "quiet":
                quiet_s += min(time_s - previous_time, sample_period_s)
            if quiet_s + 1e-6 >= minimum_pause_s and detected_at_s is None:
                detected_at_s = time_s
            last_quiet_s = time_s
        previous_time, previous_state = time_s, state

    if detected_at_s is not None:
        pauses.append(PauseInterval(start_s, last_quiet_s, detected_at_s))
    return pauses
