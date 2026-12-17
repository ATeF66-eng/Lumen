"""Infer one panel transfer from component boxes and wrist distances."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from lumen.features.pick_and_place import ActivityInterval

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class ComponentSample:
    video_time_s: float
    box: Box | None
    wrist_distance_px: float | None

    @property
    def center(self) -> tuple[float, float] | None:
        if self.box is None:
            return None
        left, top, right, bottom = self.box
        return ((left + right) / 2, (top + bottom) / 2)


def detect_panel_transfer(
    samples: Sequence[ComponentSample],
    destination: Box,
    *,
    relative_release: bool = False,
    allow_source_acquisition: bool = False,
) -> list[ActivityInterval]:
    """Find an observed pickup followed by a stable release within the calibrated destination."""
    left, top, right, bottom = destination
    if not (0 <= left < right and 0 <= top < bottom):
        raise ValueError("destination must be a nonempty native XYXY rectangle")
    previous_time = -1.0
    for sample in samples:
        time_s = sample.video_time_s
        if not math.isfinite(time_s) or time_s < 0 or time_s <= previous_time:
            raise ValueError("sample times must be finite, non-negative, and strictly increasing")
        if sample.box is not None:
            x1, y1, x2, y2 = sample.box
            if not (0 <= x1 < x2 and 0 <= y1 < y2):
                raise ValueError("component boxes must be nonempty native XYXY rectangles")
        distance = sample.wrist_distance_px
        if distance is not None and (not math.isfinite(distance) or distance < 0):
            raise ValueError("wrist distance must be finite and non-negative")
        previous_time = time_s
    if allow_source_acquisition:
        # A learned detector can acquire the panel after one or more initial missed frames.
        first_detection = next(
            (index for index, sample in enumerate(samples) if sample.box is not None), len(samples)
        )
        samples = samples[first_detection:]
    if not samples or samples[0].box is None:
        return []

    first = samples[0]
    x1, y1, x2, y2 = first.box
    origin = ((x1 + x2) / 2, (y1 + y2) / 2)
    scale = math.hypot(x2 - x1, y2 - y1)
    contact_px = 0.24 * scale
    release_px = 0.52 * scale

    contact_start: float | None = None
    departure_index: int | None = None
    events: list[ActivityInterval] = []
    for index, sample in enumerate(samples[:-1]):
        center = sample.center
        next_center = samples[index + 1].center
        distance = sample.wrist_distance_px
        if center is None or distance is None or distance > contact_px:
            contact_start = None
            continue
        if contact_start is None:
            contact_start = sample.video_time_s
        if (
            next_center is not None
            and math.dist(center, origin) >= 0.13 * scale
            and math.dist(next_center, origin) >= 0.13 * scale
        ):
            departure_index = index
            start = max(contact_start, sample.video_time_s - 0.65)
            events.append(ActivityInterval("pick", start, sample.video_time_s))
            break
    if departure_index is None:
        return events

    destination_entry: float | None = None
    hand_was_near = False
    recent_distances: deque[tuple[float, float]] = deque()
    for sample, following in pairwise(samples[departure_index:]):
        center = sample.center
        if center is None or not (left <= center[0] <= right and top <= center[1] <= bottom):
            destination_entry = None
            hand_was_near = False
            recent_distances.clear()
            continue
        if destination_entry is None:
            destination_entry = sample.video_time_s
        distance = sample.wrist_distance_px
        if distance is not None and distance < release_px:
            hand_was_near = True
        next_center = following.center
        next_distance = following.wrist_distance_px
        while recent_distances and sample.video_time_s - recent_distances[0][0] > 0.35:
            recent_distances.popleft()
        release_distance = (
            min(distance, next_distance)
            if distance is not None and next_distance is not None
            else 0.0
        )
        separated = release_distance >= release_px
        if relative_release and len(recent_distances) >= 2 and sample.box is not None:
            # Use the recent grip distance as a baseline when a wrist stays near the bench.
            grip_distance = median(value for _, value in recent_distances)
            x1, y1, x2, y2 = sample.box
            destination_scale = math.hypot(x2 - x1, y2 - y1)
            separated |= release_distance >= grip_distance + 0.09 * destination_scale
        if (
            hand_was_near
            and separated
            and next_center is not None
            and left <= next_center[0] <= right
            and top <= next_center[1] <= bottom
            and math.dist(center, next_center) <= (0.09 if relative_release else 0.06) * scale
        ):
            events.append(ActivityInterval("place", destination_entry, sample.video_time_s))
            break
        if distance is not None:
            recent_distances.append((sample.video_time_s, distance))
        else:
            recent_distances.clear()
    return events
