"""Recognize registered workers by a printed tag, and stay silent whenever there is doubt.

A tag is a 5x5 ArUco code worn on the chest and back. No face or appearance feature is used.

A worker ID belongs to a *segment*: a stretch in which one track certainly followed one person.
Repeated readings of one code confirm a segment. Anything that could move the track to somebody else
starts a new, unknown segment: a close overlap, a gap, a jump, a different code, or the same worker
appearing twice. During an overlap the ID is withheld at once, and only a prompt new reading of the
same tag keeps the segment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from lumen.config import WorkerIdConfig
from lumen.perception.filters import PERSON_CLASS
from lumen.schemas import Detection, Event, EventType, WorkerIdentity

TAG_DICTIONARY = cv2.aruco.DICT_5X5_250
_MIN_TAG_PX = 14.0
_TAG_TO_PERSON_HEIGHT = (0.03, 0.5)
_COVERAGE_TOLERANCE_S = 0.5
_RECHECK_EVERY_S = 0.4
_CONTESTED_HOLD_S = 2.0

Box = tuple[float, float, float, float]


def tag_dictionary() -> cv2.aruco.Dictionary:
    """Return the dictionary shared by the reader and the printed sheets."""
    return cv2.aruco.getPredefinedDictionary(TAG_DICTIONARY)


@dataclass(frozen=True)
class TagReading:
    """One decoded tag in native frame coordinates."""

    code: int
    center: tuple[float, float]
    side_px: float


class TagReader:
    """Find worker tags inside tracked person boxes. Crops are memory-only."""

    def __init__(self) -> None:
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(tag_dictionary(), parameters)

    def read(self, frame: np.ndarray, boxes: Sequence[Box]) -> list[TagReading]:
        """Return each distinct tag seen in the given person boxes."""
        height, width = frame.shape[:2]
        found: list[TagReading] = []
        for x1, y1, x2, y2 in boxes:
            left, top = int(max(x1, 0)), int(max(y1, 0))
            crop = frame[top : int(min(y2, height)), left : int(min(x2, width))]
            if min(crop.shape[:2]) < _MIN_TAG_PX:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            # Small codes decode far more often after enlarging; close-up people do not need it.
            zoom = 3 if gray.shape[0] < 400 else 2 if gray.shape[0] < 800 else 1
            if zoom > 1:
                gray = cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            corners, codes, _ = self._detector.detectMarkers(gray)
            if codes is None:
                continue
            for quad, code in zip(corners, codes.ravel().tolist(), strict=True):
                points = quad.reshape(4, 2) / zoom
                side = float(np.mean(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)))
                low, high = _TAG_TO_PERSON_HEIGHT
                if side < _MIN_TAG_PX or not low <= side / (y2 - y1) <= high:
                    continue
                center = (float(points[:, 0].mean()) + left, float(points[:, 1].mean()) + top)
                if not any(
                    code == other.code
                    and abs(center[0] - other.center[0]) < side
                    and abs(center[1] - other.center[1]) < side
                    for other in found
                ):
                    found.append(TagReading(int(code), center, side))
        return found


@dataclass
class _Segment:
    start_s: float
    end_s: float
    worker_id: str | None = None
    code: int | None = None
    reads: int = 0
    last_read_s: float = float("-inf")
    votes: list[tuple[int, float]] = field(default_factory=list)
    doubt: bool = False

    @property
    def certain_end_s(self) -> float:
        """Last moment this segment surely followed one person."""
        return self.last_read_s if self.worker_id and (self.doubt or self.votes) else self.end_s


@dataclass
class _Track:
    segments: list[_Segment]
    box: Box
    seen_s: float
    frames: list[tuple[float, bool]] = field(default_factory=list)  # Time and whether crowded.
    contested_s: list[float] = field(default_factory=list)

    @property
    def current(self) -> _Segment:
        return self.segments[-1]


def _overlap(first: Box, second: Box) -> float:
    """Return the shared area as a fraction of the smaller box."""
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((box[2] - box[0]) * (box[3] - box[1]) for box in (first, second))
    return width * height / smaller if smaller > 0 else 0.0


class WorkerIdentifier:
    """Turn tag readings into worker IDs per track, preferring unknown over a guess."""

    def __init__(self, config: WorkerIdConfig, workers: Mapping[int, str]) -> None:
        self._config = config
        self._workers = dict(workers)
        self._tracks: dict[int, _Track] = {}

    def update(
        self,
        persons: Mapping[int, Box],
        readings: Sequence[TagReading],
        time_s: float,
        *,
        nearby: Mapping[int, Box] | None = None,
    ) -> dict[int, str]:
        """Process one frame and return the worker ID of every track known right now.

        ``nearby`` adds boxes that are not reported as persons but could still swap tracks.
        """
        everyone = {**(nearby or {}), **persons}
        codes = self._assign(everyone, readings)
        crowded = {
            first
            for first, box in persons.items()
            for second, other in everyone.items()
            if first != second and _overlap(box, other) >= self._config.overlap_ratio
        }
        for track_id, box in persons.items():
            track = self._tracks.get(track_id)
            if track is None:
                track = _Track([_Segment(time_s, time_s)], box, time_s)
                self._tracks[track_id] = track
            elif time_s - track.seen_s > self._config.max_gap_s or self._jumped(track.box, box):
                self._restart(track, time_s)
            track.box, track.seen_s = box, time_s
            track.frames.append((time_s, track_id in crowded))
            code = codes.get(track_id)
            if code is not None:
                self._vote(track, code, time_s)
            segment = track.current
            fresh = time_s - segment.last_read_s <= self._config.fresh_s
            if track_id in crowded and code is None:
                if not fresh:
                    self._restart(track, time_s)
                elif segment.worker_id is None:
                    segment.start_s = segment.votes[0][1]  # Do not reach back past the overlap.
                else:
                    segment.doubt = True
            elif segment.doubt and not fresh:
                self._restart(track, time_s)
            elif not segment.doubt:
                segment.end_s = time_s
        self._drop_duplicates(persons, time_s)
        return {
            track_id: worker_id
            for track_id in persons
            if (worker_id := self._tracks[track_id].current.worker_id) is not None
            and not self._tracks[track_id].current.doubt
            and not self._tracks[track_id].current.votes  # Another code was read: also doubt.
        }

    def needs_reading(self, track_id: int, box: Box, others: Mapping[int, Box], time_s: float) -> bool:
        """Say whether this frame's tag matters. A worker standing clear is only rechecked."""
        track = self._tracks.get(track_id)
        if track is None or track.current.worker_id is None or track.current.doubt:
            return True
        if track.current.votes or time_s - track.current.last_read_s >= _RECHECK_EVERY_S:
            return True
        return any(key != track_id and _overlap(box, other) > 0 for key, other in others.items())

    def note_contested_phone(self, track_id: int, time_s: float) -> None:
        """Remember that somebody else may be holding the phone assigned to this track."""
        if track_id in self._tracks:
            self._tracks[track_id].contested_s.append(time_s)

    def phone_is_contested(self, track_id: int, start_s: float, end_s: float) -> bool:
        """Say whether this track's phone was contested in the interval."""
        track = self._tracks.get(track_id)
        return track is not None and any(start_s <= time_s <= end_s for time_s in track.contested_s)

    def mostly_crowded(self, track_id: int, start_s: float, end_s: float) -> bool:
        """Say whether another person overlapped this one for at least half of the interval."""
        track = self._tracks.get(track_id)
        flags = [crowd for time_s, crowd in track.frames if start_s <= time_s <= end_s] if track else []
        return bool(flags) and 2 * sum(flags) >= len(flags)

    def resolve(self, track_id: int, start_s: float, end_s: float) -> WorkerIdentity | None:
        """Return the one worker who was certainly on this track from start to end, if any."""
        track = self._tracks.get(track_id)
        if track is None:
            return None
        end_s = max(start_s, min(end_s, track.seen_s))
        parts = [
            segment
            for segment in track.segments
            if segment.start_s <= end_s + _COVERAGE_TOLERANCE_S
            and segment.certain_end_s >= start_s - _COVERAGE_TOLERANCE_S
        ]
        if (
            not parts
            or parts[0].worker_id is None
            or parts[-1].worker_id is None
            or parts[0].start_s > start_s + _COVERAGE_TOLERANCE_S
            or parts[-1].certain_end_s < end_s - _COVERAGE_TOLERANCE_S
            or len({segment.worker_id for segment in parts} - {None}) != 1
        ):
            return None
        first = parts[0]
        return WorkerIdentity(
            worker_id=first.worker_id,
            tag_code=first.code or 0,
            tag_reads=sum(segment.reads for segment in parts if segment.worker_id is not None),
        )

    @staticmethod
    def _assign(persons: Mapping[int, Box], readings: Sequence[TagReading]) -> dict[int, int]:
        """Give a tag to a person only when exactly one box holds it and it is their only code."""
        seen: dict[int, set[int]] = {}
        for reading in readings:
            x, y = reading.center
            holders = [
                track_id
                for track_id, (x1, y1, x2, y2) in persons.items()
                if x1 <= x <= x2 and y1 <= y <= y2
            ]
            if len(holders) == 1:
                seen.setdefault(holders[0], set()).add(reading.code)
        return {track_id: next(iter(found)) for track_id, found in seen.items() if len(found) == 1}

    @staticmethod
    def _jumped(before: Box, after: Box) -> bool:
        reach = max(before[3] - before[1], after[3] - after[1])
        moved_x = abs((before[0] + before[2]) - (after[0] + after[2])) / 2
        moved_y = abs((before[1] + before[3]) - (after[1] + after[3])) / 2
        return max(moved_x, moved_y) > reach * 0.75

    @staticmethod
    def _restart(track: _Track, time_s: float) -> None:
        """Begin an unknown segment. An empty one is replaced so long overlaps stay small."""
        segment = track.current
        if segment.worker_id is None:
            track.segments.pop()
        else:
            segment.end_s, segment.doubt, segment.votes = segment.certain_end_s, False, []
        track.segments.append(_Segment(time_s, time_s))

    def _vote(self, track: _Track, code: int, time_s: float) -> None:
        segment = track.current
        if segment.worker_id is not None and code == segment.code:
            segment.reads += 1
            segment.last_read_s = time_s
            segment.votes.clear()
            segment.doubt = False
            return
        if segment.votes and segment.votes[-1][0] != code:
            segment.votes.clear()
        segment.votes.append((code, time_s))
        if segment.worker_id is None:
            segment.last_read_s = time_s
        if len(segment.votes) < self._config.min_reads:
            return
        votes, worker_id = segment.votes, self._workers.get(code)
        if segment.worker_id is not None:
            # The track moved to somebody else some time after the last matching reading.
            segment.end_s, segment.votes, segment.doubt = segment.last_read_s, [], False
            segment = _Segment(votes[0][1], time_s)
            track.segments.append(segment)
        if worker_id is None:
            segment.votes = votes[-self._config.min_reads :]  # Unregistered or retired tag.
            return
        segment.worker_id, segment.code, segment.votes = worker_id, code, []
        segment.reads, segment.last_read_s = len(votes), time_s

    def _drop_duplicates(self, persons: Mapping[int, Box], time_s: float) -> None:
        """One worker cannot be in two places: keep a clearly fresher reading, or neither."""
        holders: dict[str, list[_Track]] = {}
        for track_id in persons:
            track = self._tracks[track_id]
            if track.current.worker_id is not None:
                holders.setdefault(track.current.worker_id, []).append(track)
        for tracks in holders.values():
            if len(tracks) < 2:
                continue
            tracks.sort(key=lambda track: track.current.last_read_s, reverse=True)
            newest, second = (track.current.last_read_s for track in tracks[:2])
            keep = 1 if newest - second > self._config.fresh_s else 0
            for track in tracks[keep:]:
                track.current.end_s = min(track.current.end_s, track.current.last_read_s)
                self._restart(track, time_s)


class WorkerIdStage:
    """Attach confirmed worker IDs to tracked person detections."""

    def __init__(self, config: WorkerIdConfig, workers: Mapping[int, str]) -> None:
        self._reader = TagReader()
        self.identifier = WorkerIdentifier(config, workers)

    def process(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        time_s: float,
        *,
        tracked: Sequence[Detection] = (),
    ) -> list[Detection]:
        """Return the detections with ``worker_id`` set where a worker is certain.

        ``tracked`` lists every track before the person check, so withheld people still count as
        somebody who may cross.
        """
        persons = {
            item.track_id: item.bbox
            for item in detections
            if item.class_name == PERSON_CLASS and item.track_id is not None
        }
        nearby = {
            item.track_id: item.bbox
            for item in tracked
            if item.class_name == PERSON_CLASS and item.track_id is not None
        }
        everyone = {**nearby, **persons}
        boxes = [
            box
            for track_id, box in persons.items()
            if self.identifier.needs_reading(track_id, box, everyone, time_s)
        ]
        known = self.identifier.update(
            persons, self._reader.read(frame, boxes), time_s, nearby=nearby
        )
        return [
            item.model_copy(update={"worker_id": known[item.track_id]})
            if item.class_name == PERSON_CLASS and item.track_id in known
            else item
            for item in detections
        ]

    def withhold_contested(self, detections: Sequence[Detection], time_s: float) -> list[Detection]:
        """Hide the ID of anyone whose confirmed phone may be in somebody else's hand."""
        for item in detections:
            if item.phone_confirmation is not None and item.phone_confirmation.contested:
                self.identifier.note_contested_phone(item.phone_confirmation.person_track_id, time_s)
        return [
            item.model_copy(update={"worker_id": None})
            if item.worker_id is not None
            and item.track_id is not None
            and self.identifier.phone_is_contested(
                item.track_id, time_s - _CONTESTED_HOLD_S, time_s
            )
            else item
            for item in detections
        ]

    def worker_for(self, event: Event) -> WorkerIdentity | None:
        """Return the worker an event surely concerns, or ``None`` when it could be somebody else."""
        track_id, start_s, end_s = event.track_id, event.start_video_time_s, event.end_video_time_s
        if track_id is None:
            return None
        if event.event_type is EventType.POSSIBLE_PHONE_USE and self.identifier.phone_is_contested(
            track_id, start_s - _CONTESTED_HOLD_S, end_s
        ):
            return None
        if event.event_type is EventType.POSSIBLE_MISSING_PPE and self.identifier.mostly_crowded(
            track_id, start_s, end_s
        ):
            return None
        return self.identifier.resolve(track_id, start_s, end_s)
