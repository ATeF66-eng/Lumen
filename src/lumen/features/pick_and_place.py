"""Offline baseline for one visible component at a single assembly workstation."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


class ComponentRegion(StrEnum):
    SOURCE = "source"
    TRANSFER = "transfer"
    FIXTURE = "fixture"


@dataclass(frozen=True)
class AssemblySample:
    """Precomputed component location and visible hand contact at one video sample."""

    video_time_s: float
    component_region: ComponentRegion | None
    hand_contact: bool | None


@dataclass(frozen=True)
class ActivityInterval:
    action: Literal["pick", "place"]
    start_video_time_s: float
    end_video_time_s: float


_PICK = (
    (ComponentRegion.SOURCE, False),
    (ComponentRegion.SOURCE, True),
    (ComponentRegion.TRANSFER, True),
)
_PLACE = (*_PICK, (ComponentRegion.FIXTURE, True), (ComponentRegion.FIXTURE, False))


def replay_pick_and_place(samples: Iterable[AssemblySample]) -> list[ActivityInterval]:
    """Derive intervals from ordered samples of the same component and operator."""
    recent = deque[AssemblySample](maxlen=len(_PLACE))
    intervals: list[ActivityInterval] = []
    previous_time = -1.0
    for sample in samples:
        time_s = sample.video_time_s
        if not math.isfinite(time_s) or time_s < 0 or time_s <= previous_time:
            raise ValueError("sample times must be finite, non-negative, and strictly increasing")
        previous_time = time_s

        if sample.component_region is None or sample.hand_contact is None:
            recent.clear()
            continue

        state = (sample.component_region, sample.hand_contact)
        states = tuple((item.component_region, item.hand_contact) for item in recent)
        if states and state == states[-1]:
            # A second released sample confirms the component stayed in the fixture.
            if states == _PLACE:
                intervals.append(
                    ActivityInterval("place", recent[-2].video_time_s, recent[-1].video_time_s)
                )
                recent.clear()
            continue

        recent.append(sample)
        if (*states[-2:], state) == _PICK:
            intervals.append(ActivityInterval("pick", recent[-2].video_time_s, time_s))

    return intervals
