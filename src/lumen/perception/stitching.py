"""Motion-only tracklet stitching for temporary person tracks.

Stitching joins a newly assigned track id to a recently lost id when all of these hold:

* the video-time gap is at most ``max_gap_s``;
* a constant-velocity prediction of the lost track's centre is within
  ``max_dist_person_heights`` person heights of the new box;
* the two boxes have similar width and height.

The decision uses only time and geometry. No appearance embedding, face feature, or cross-camera
state is involved. A stitcher wraps one tracker instance for one camera, so it cannot merge tracks
from different cameras.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lumen.config import TrackStitchingConfig
from lumen.perception.base import PerceptionError, Tracker
from lumen.schemas import Detection, ModelInfo

__all__ = ["TrackStitcher"]


def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _size_similarity(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return the worst width/height ratio, where 1.0 means identical dimensions."""
    ratios: list[float] = []
    for index in (2, 3):
        first_size = first[index] - first[index - 2]
        second_size = second[index] - second[index - 2]
        if first_size <= 0.0 or second_size <= 0.0:
            return 0.0
        ratios.append(min(first_size, second_size) / max(first_size, second_size))
    return min(ratios)


@dataclass(frozen=True)
class _TrackSample:
    time_s: float
    bbox: tuple[float, float, float, float]


@dataclass
class _TrackHistory:
    last: _TrackSample
    previous: _TrackSample | None = None

    def observe(self, sample: _TrackSample) -> None:
        if sample.time_s > self.last.time_s:
            self.previous = self.last
            self.last = sample
        else:
            self.last = sample

    def predicted_center(self, time_s: float) -> tuple[float, float]:
        center_x, center_y = _center(self.last.bbox)
        if self.previous is None:
            return (center_x, center_y)
        elapsed = self.last.time_s - self.previous.time_s
        if elapsed <= 0.0:
            return (center_x, center_y)
        previous_x, previous_y = _center(self.previous.bbox)
        velocity_x = (center_x - previous_x) / elapsed
        velocity_y = (center_y - previous_y) / elapsed
        gap = time_s - self.last.time_s
        return (center_x + velocity_x * gap, center_y + velocity_y * gap)


class TrackStitcher:
    """Wrap a tracker and merge motion-consistent new ids into recently lost ids."""

    def __init__(self, tracker: Tracker, config: TrackStitchingConfig) -> None:
        """Create a stitcher for one tracker and one camera.

        Args:
            tracker: Base tracker that assigns raw temporary ids.
            config: Enabled stitching thresholds.
        """
        if not config.enabled:
            raise ValueError("TrackStitcher requires stitching.enabled")
        self._tracker = tracker
        self._config = config
        self._history: dict[int, _TrackHistory] = {}
        self._aliases: dict[int, int] = {}
        self._last_time_s: float | None = None

    @property
    def model_info(self) -> ModelInfo | None:
        """Identity of the wrapped tracking algorithm."""
        return self._tracker.model_info

    def update(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
        video_time_s: float | None = None,
    ) -> list[Detection]:
        """Assign ids through the base tracker, then stitch motion-consistent tracklets."""
        if video_time_s is None:
            raise PerceptionError("track stitching requires video_time_s")
        if not math.isfinite(video_time_s) or video_time_s < 0.0:
            raise PerceptionError("video_time_s must be a finite non-negative number")
        if self._last_time_s is not None and video_time_s < self._last_time_s:
            raise PerceptionError("video_time_s must be non-decreasing for track stitching")

        tracked = self._tracker.update(
            detections,
            frame=frame,
            video_time_s=video_time_s,
        )
        result = self._stitch(tracked, video_time_s)
        self._last_time_s = video_time_s
        return result

    def _stitch(self, detections: list[Detection], time_s: float) -> list[Detection]:
        entries: list[tuple[Detection, int]] = []
        for detection in detections:
            if detection.class_name != "person" or detection.track_id is None:
                continue
            canonical = self._aliases.get(detection.track_id, detection.track_id)
            entries.append((detection, canonical))

        seen = {canonical for _, canonical in entries}
        for track_id in list(self._history):
            if track_id in seen:
                continue
            if time_s - self._history[track_id].last.time_s > self._config.max_gap_s:
                del self._history[track_id]

        new_boxes: dict[int, tuple[float, float, float, float]] = {}
        for detection, canonical in entries:
            if canonical in self._history:
                continue
            current = new_boxes.get(canonical)
            if current is None or _area(detection.bbox) > _area(current):
                new_boxes[canonical] = detection.bbox

        candidates = {
            track_id: history
            for track_id, history in self._history.items()
            if track_id not in seen
        }
        for new_id in sorted(new_boxes):
            bbox = new_boxes[new_id]
            best_id: int | None = None
            best_score = math.inf
            for old_id, history in candidates.items():
                score = self._match_score(history, bbox, time_s)
                if score is not None and score < best_score:
                    best_id = old_id
                    best_score = score
            if best_id is None:
                continue
            self._aliases[new_id] = best_id
            del candidates[best_id]

        rewritten: list[Detection] = []
        for detection in detections:
            if detection.class_name != "person" or detection.track_id is None:
                rewritten.append(detection)
                continue
            raw_id = detection.track_id
            canonical = self._aliases.get(raw_id, raw_id)
            stitched_from = raw_id if canonical != raw_id else detection.stitched_from
            if canonical != raw_id or stitched_from != detection.stitched_from:
                detection = detection.model_copy(
                    update={"track_id": canonical, "stitched_from": stitched_from}
                )
            rewritten.append(detection)

        for detection in rewritten:
            if detection.class_name != "person" or detection.track_id is None:
                continue
            sample = _TrackSample(time_s=time_s, bbox=detection.bbox)
            history = self._history.get(detection.track_id)
            if history is None:
                self._history[detection.track_id] = _TrackHistory(last=sample)
            else:
                history.observe(sample)
        return rewritten

    def _match_score(
        self,
        history: _TrackHistory,
        bbox: tuple[float, float, float, float],
        time_s: float,
    ) -> float | None:
        gap = time_s - history.last.time_s
        if gap < 0.0 or gap > self._config.max_gap_s:
            return None
        if _size_similarity(history.last.bbox, bbox) < self._config.min_size_similarity:
            return None
        predicted_x, predicted_y = history.predicted_center(time_s)
        center_x, center_y = _center(bbox)
        old_height = history.last.bbox[3] - history.last.bbox[1]
        new_height = bbox[3] - bbox[1]
        height = (old_height + new_height) / 2.0
        if height <= 0.0:
            return None
        distance = math.hypot(center_x - predicted_x, center_y - predicted_y)
        if distance > self._config.max_dist_person_heights * height:
            return None
        return distance / height

    def reset(self) -> None:
        """Clear stitching history, aliases, and the wrapped tracker state."""
        self._tracker.reset()
        self._history.clear()
        self._aliases.clear()
        self._last_time_s = None
