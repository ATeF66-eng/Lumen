"""The arithmetic of the maps. It sees pictures one by one and keeps only the grid.

**Time.** A picture speaks for the time until the next one. If the next one is too far away, that time was not
observed: nobody is counted, and every track starts again. The last picture of a run speaks for no time.

**Position.** The foot point of the person box, as the zone rules use it, in native pixels.

**Movement.** A track counts once in every cell it enters after its first one, until it is lost. To enter, the
foot point has to be a fifth of a cell beyond the border, so a person who stands on a border does not walk all
day. Cells that were crossed between two pictures are unknown and not counted. Zones follow the same idea with
a border that is never wider than the zone allows.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LinearRing, Point

from lumen.context.zones import ZoneIndex, foot_point, zone_polygon
from lumen.spatial.models import MAX_CELLS_PER_SIDE, MAX_INTERVALS

JITTER_MARGIN = 0.2
#: More positions outside the picture than this mean that the stored size is not the real one.
MAX_OUTSIDE_SHARE = 0.01
Box = tuple[float, float, float, float]
Cell = tuple[int, int]


@dataclass(frozen=True)
class Grid:
    """Cells over a picture. Row and column 0 are at the top left."""

    columns: int
    rows: int
    width: int
    height: int

    @classmethod
    def fit(cls, width: int, height: int, columns: int) -> Grid:
        """Make the cells as square as possible."""
        rows = min(MAX_CELLS_PER_SIDE, max(1, round(columns * height / width)))
        return cls(columns, rows, width, height)

    def place(self, x: float, y: float) -> tuple[float, float] | None:
        """Return the position in cells, or None outside. The right and lower edge belong to the picture."""
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            return None
        return x / self.width * self.columns, y / self.height * self.rows

    def cell(self, place: tuple[float, float]) -> Cell:
        return min(int(place[1]), self.rows - 1), min(int(place[0]), self.columns - 1)


class TimeFilter:
    """The part of a run that was asked for, minus stretches that cannot be trusted. In run seconds."""

    def __init__(
        self, window: tuple[float, float] | None = None,
        excluded: Iterable[tuple[float, float, str]] = (),
    ) -> None:
        self._window = window or (0.0, float("inf"))
        self._excluded = sorted(item for item in excluded if item[1] > item[0])

    def split(self, start: float, end: float) -> tuple[list[tuple[float, float]], dict[str, float]]:
        """Return the usable parts of a stretch, and the excluded seconds by reason."""
        at, last = max(start, self._window[0]), min(end, self._window[1])
        parts: list[tuple[float, float]] = []
        lost: dict[str, float] = {}
        for first, until, reason in self._excluded:
            if until <= at or first >= last:
                continue
            if first > at:
                parts.append((at, first))
            stop = min(until, last)
            begin = max(first, at)
            lost[reason] = lost.get(reason, 0.0) + stop - begin
            at = stop
        if last > at:
            parts.append((at, last))
        return parts, lost

    def usable(self, moment: float) -> bool:
        return self._window[0] <= moment <= self._window[1] and not any(
            first <= moment < until for first, until, _ in self._excluded
        )


def _border(polygon, cell_side: float) -> tuple[LinearRing, float]:
    """Return the edge of a zone and how far inside counts as entered. Narrow zones get a narrower border."""
    ring = LinearRing(polygon.exterior)
    return ring, min(JITTER_MARGIN * cell_side, 0.5 * polygon.area / ring.length)


@dataclass
class _Segment:
    cell: Cell
    seen: float
    entered: set[Cell] = field(default_factory=set)


@dataclass(frozen=True)
class EventPoint:
    """An event that has a place."""

    at: float
    box: Box
    confirmed: bool


class SpatialAccumulator:
    """Collect one or more runs of the same view. Memory does not grow with their length."""

    def __init__(self, grid: Grid, zones: ZoneIndex | None, occupancy_threshold: int) -> None:
        self.grid, self._zones, self._threshold = grid, zones, occupancy_threshold
        shape = grid.rows, grid.columns
        self.dwell = np.zeros(shape)
        self.entries = np.zeros(shape, dtype=np.int64)
        self.crowded = np.zeros(shape)
        self.confirmed = np.zeros(shape, dtype=np.int64)
        self.unreviewed = np.zeros(shape, dtype=np.int64)
        names = [zone.id for zone in zones.zones] if zones else []
        self.zone_dwell = dict.fromkeys(names, 0.0)
        self.zone_entries = dict.fromkeys(names, 0)
        self.zone_crowded = dict.fromkeys(names, 0.0)
        self.zone_confirmed = dict.fromkeys(names, 0)
        self.zone_unreviewed = dict.fromkeys(names, 0)
        self._borders = {
            zone.id: _border(zone_polygon(zone), min(grid.width / grid.columns, grid.height / grid.rows))
            for zone in (zones.zones if zones else ())
        }
        self.observed_s = self.person_s = self.missing_s = 0.0
        self.pictures = self.positions = self._outside = self.interval_count = 0
        #: (run, start, end) in run seconds. Only the first ones are kept.
        self.intervals: list[tuple[str, float, float]] = []
        self.excluded_seconds: Counter[str] = Counter()
        self.excluded: Counter[tuple[str, str]] = Counter()

    def begin(
        self, run_id: str, time_filter: TimeFilter, gap_cap_s: float, events: Sequence[EventPoint] = ()
    ) -> None:
        """Start a run. Tracks never continue from the run before."""
        self._run, self._filter, self._cap = run_id, time_filter, gap_cap_s
        self._last: float | None = None
        self._cells: Counter[Cell] = Counter()
        self._zone_counts: Counter[str] = Counter()
        self._people = 0
        self._segments: dict[int, _Segment] = {}
        #: Zones in which a track began, or which it entered already.
        self._in_zone: dict[int, set[str]] = {}
        self._events = sorted(events, key=lambda item: item.at)
        self._open_end: float | None = None

    def add(self, time_s: float, people: Iterable[tuple[int | None, Box]]) -> None:
        """Add the people of one picture."""
        # Only what lies in the asked and trusted time is reported.
        usable = self._filter.usable(time_s)
        if self._last is not None:
            if time_s <= self._last:
                self.excluded["repeated_or_backward_picture", "pictures"] += usable
                return
            self._credit(self._last, time_s)
        self.pictures += usable
        self._last = time_s
        self._cells, self._zone_counts, self._people = Counter(), Counter(), 0
        counted: set[int] = set()
        for track, box in people:
            if track is None:
                self.excluded["person_without_track", "positions"] += usable
                continue
            if track in counted:
                self.excluded["track_twice_in_one_picture", "positions"] += usable
                continue
            foot = foot_point(box)
            place = self.grid.place(*foot)
            self.positions += 1
            if place is None:
                self._outside += 1
                self.excluded["position_outside_picture", "positions"] += usable
                continue
            counted.add(track)
            self._people += 1
            self._cells[self.grid.cell(place)] += 1
            zones = {zone.id for zone in self._zones.containing(*foot)} if self._zones else set()
            self._zone_counts.update(zones)
            self._move(track, time_s, foot, place, zones, usable)
        if len(self._segments) > len(counted):
            gone = [key for key, item in self._segments.items() if time_s - item.seen > self._cap]
            for track in gone:
                self._forget(track)

    def end(self, duration_s: float = 0.0) -> None:
        """Finish a run. The last picture closes the observed time and adds none of its own."""
        for event in self._events:
            if event.at == self._last == self._open_end:
                self._count_event(event)
            else:
                self.excluded["event_outside_observed_time", "events"] += 1
        self._events = []
        parts, lost = self._filter.split(self._last or 0.0, duration_s)
        rest = sum(last - first for first, last in parts)
        # Up to one step after the last picture is normal.
        if rest > self._cap:
            self.excluded_seconds["after_the_last_picture"] += rest
            self.missing_s += rest

    @property
    def size_mismatch(self) -> bool:
        """Whether too many positions lie outside for the stored picture size to be right."""
        return self._outside > MAX_OUTSIDE_SHARE * max(1, self.positions)

    def _credit(self, start: float, end: float) -> None:
        parts, lost = self._filter.split(start, end)
        self.excluded_seconds.update(lost)
        self.missing_s += sum(lost.values())
        gap = end - start > self._cap
        if gap:
            self.missing_s += sum(last - first for first, last in parts)
            self.excluded_seconds["gap_between_pictures"] += sum(last - first for first, last in parts)
            parts = []
        if not parts or lost:
            # Nobody knows where these people went meanwhile.
            self._segments.clear()
            self._in_zone.clear()
        for first, last in parts:
            seconds = last - first
            self.observed_s += seconds
            self.person_s += seconds * self._people
            for cell, count in self._cells.items():
                self.dwell[cell] += seconds * count
                if count >= self._threshold:
                    self.crowded[cell] += seconds
            for zone, count in self._zone_counts.items():
                self.zone_dwell[zone] += seconds * count
                if count >= self._threshold:
                    self.zone_crowded[zone] += seconds
            if self._open_end != first:
                self.interval_count += 1
                if self.interval_count <= MAX_INTERVALS:
                    self.intervals.append((self._run, first, last))
            elif self.interval_count <= MAX_INTERVALS:
                self.intervals[-1] = self._run, self.intervals[-1][1], last
            self._open_end = last
        while self._events and self._events[0].at < end:
            event = self._events.pop(0)
            if any(first <= event.at < last for first, last in parts):
                self._count_event(event)
            else:
                self.excluded["event_outside_observed_time", "events"] += 1

    def _forget(self, track: int) -> None:
        self._segments.pop(track, None)
        self._in_zone.pop(track, None)

    def _move(
        self, track: int, now: float, foot: tuple[float, float], place: tuple[float, float],
        zones: set[str], usable: bool,
    ) -> None:
        if not usable:
            self._forget(track)
            return
        segment = self._segments.get(track)
        if segment is None or now - segment.seen > self._cap:
            self._forget(track)
            self._segments[track] = _Segment(self.grid.cell(place), now)
            self._in_zone[track] = set(zones)
            return
        segment.seen = now
        for zone in zones - self._in_zone[track]:
            ring, margin = self._borders[zone]
            if ring.distance(Point(*foot)) >= margin:
                self._in_zone[track].add(zone)
                self.zone_entries[zone] += 1
        row, column = segment.cell
        stays = (
            column - JITTER_MARGIN <= place[0] <= column + 1 + JITTER_MARGIN
            and row - JITTER_MARGIN <= place[1] <= row + 1 + JITTER_MARGIN
        )
        if stays:
            return
        cell = segment.cell = self.grid.cell(place)
        if cell not in segment.entered:
            segment.entered.add(cell)
            self.entries[cell] += 1

    def _count_event(self, event: EventPoint) -> None:
        foot = foot_point(event.box)
        place = self.grid.place(*foot)
        if place is None:
            self.excluded["event_outside_picture", "events"] += 1
            return
        cells, zones = (
            (self.confirmed, self.zone_confirmed) if event.confirmed else (self.unreviewed, self.zone_unreviewed)
        )
        cells[self.grid.cell(place)] += 1
        for zone in self._zones.containing(*foot) if self._zones else ():
            zones[zone.id] += 1
