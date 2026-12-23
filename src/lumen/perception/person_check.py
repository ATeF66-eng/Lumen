"""Second opinion on person boxes before they reach phone, PPE, and event processing.

A person detector tuned to find partly hidden workers also boxes some barrels, machines, and hands.
Each new track stays hidden until it is confirmed as a person:

* a close-up box needs visible body points from the full-frame pose model, or a confident
  detection that the crop check below also recognizes clearly (dark clothing hides body points);
* a smaller box is cropped, enlarged, and checked by an independent general-purpose detector.

Confirmation is remembered per track, so a worker who is later partly hidden stays visible. Crops
are memory-only.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from lumen.config import PersonCheckConfig
from lumen.perception.base import Detector
from lumen.perception.filters import PERSON_CLASS, visible_keypoint_count
from lumen.perception.geometry import bbox_iou
from lumen.schemas import Detection, Keypoints

_CROP_MARGIN = 0.75  # Half side of the square crop, relative to the longer box side.
_MATCH_IOU = 0.4
_WINDOW = 5  # Recent looks that count towards confirmation.
_POSE_HITS = 3
_POINT_VISIBILITY = 0.5
_CLOSE_UP_DETECTION = 0.65
_CLOSE_UP_CROP = 0.5
_FORGET_AFTER_FRAMES = 1000


@dataclass
class _Track:
    confirmed: bool = False
    looks: int = 0
    crops: deque[bool] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    pose: deque[bool] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    last_frame: int = 0


class PersonCheckStage:
    """Withhold tracked person boxes until independent evidence supports them."""

    def __init__(
        self, *, config: PersonCheckConfig, checker: Detector, pose_available: bool
    ) -> None:
        self._config = config
        self._checker = checker
        self._pose_available = pose_available
        self._tracks: dict[int, _Track] = {}

    def process(
        self,
        *,
        frame: np.ndarray,
        detections: Sequence[Detection],
        keypoints: Sequence[Keypoints],
        frame_index: int,
        camera_id: str,
    ) -> tuple[list[Detection], list[Keypoints], float]:
        """Return detections and keypoints without unconfirmed persons, and the elapsed time."""
        started = perf_counter()
        poses = {pose.track_id: pose for pose in keypoints}
        persons = [item for item in detections if item.class_name == PERSON_CLASS]
        kept: list[Detection] = []
        hidden: set[int] = set()
        for detection in detections:
            track_id = detection.track_id
            if detection.class_name != PERSON_CLASS or track_id is None:
                kept.append(detection)
                continue
            track = self._tracks.setdefault(track_id, _Track())
            track.last_frame = frame_index
            if not track.confirmed:
                track.confirmed = self._look(
                    track, detection, persons, poses.get(track_id), frame, frame_index, camera_id
                )
            if track.confirmed:
                kept.append(detection)
            else:
                hidden.add(track_id)
        if len(self._tracks) > len(detections):
            self._tracks = {
                key: track
                for key, track in self._tracks.items()
                if frame_index - track.last_frame <= _FORGET_AFTER_FRAMES
            }
        return (
            kept,
            [pose for pose in keypoints if pose.track_id not in hidden],
            (perf_counter() - started) * 1000.0,
        )

    def _look(
        self,
        track: _Track,
        detection: Detection,
        persons: Sequence[Detection],
        pose: Keypoints | None,
        frame: np.ndarray,
        frame_index: int,
        camera_id: str,
    ) -> bool:
        config = self._config
        if detection.confidence >= config.trust_confidence:
            return True
        height = detection.bbox[3] - detection.bbox[1]
        needed = config.confidence
        if self._pose_available and height >= config.close_up_height_ratio * frame.shape[0]:
            track.pose.append(
                visible_keypoint_count(pose, _POINT_VISIBILITY) >= config.min_body_points
            )
            if sum(track.pose) >= _POSE_HITS:
                return True
            if detection.confidence < _CLOSE_UP_DETECTION:
                return False
            needed = max(needed, _CLOSE_UP_CROP)
        # After the first looks, retry only now and then so a fixed object costs almost nothing.
        if track.looks >= config.quick_looks and frame_index % config.retry_every_n_frames:
            return False
        track.looks += 1
        track.crops.append(
            self._crop_shows_person(detection, persons, needed, frame, frame_index, camera_id)
        )
        return sum(track.crops) >= config.required_hits

    def _crop_shows_person(
        self,
        detection: Detection,
        persons: Sequence[Detection],
        needed: float,
        frame: np.ndarray,
        frame_index: int,
        camera_id: str,
    ) -> bool:
        x1, y1, x2, y2 = detection.bbox
        reach = max(x2 - x1, y2 - y1) * _CROP_MARGIN
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        left, top = int(max(center_x - reach, 0)), int(max(center_y - reach, 0))
        crop = frame[top : int(center_y + reach), left : int(center_x + reach)]
        if crop.size == 0:
            return False
        found = self._checker.detect(
            np.ascontiguousarray(crop), frame_index=frame_index, camera_id=camera_id
        )
        for other in found:
            if other.class_name != PERSON_CLASS or other.confidence < needed:
                continue
            a, b, c, d = other.bbox
            box = (a + left, b + top, c + left, d + top)
            overlap = bbox_iou(box, detection.bbox)
            # A worker walking past an object must not vouch for it.
            if overlap >= _MATCH_IOU and all(
                overlap >= bbox_iou(box, person.bbox) for person in persons
            ):
                return True
        return False


class PersonNumbers:
    """Number confirmed people 1, 2, 3 in the order they first appear.

    Tracker ids skip values because withheld objects use them too. Ids that are not reported keep a
    separate range so they can never equal a person's number.
    """

    _UNREPORTED = 1_000_000

    def __init__(self) -> None:
        self._numbers: dict[int, int] = {}

    def assign(self, detections: Sequence[Detection]) -> None:
        """Give the next number to every person not seen before."""
        for item in detections:
            if item.class_name == PERSON_CLASS and item.track_id is not None:
                self._numbers.setdefault(item.track_id, len(self._numbers) + 1)

    def number(self, track_id: int) -> int:
        """Return a person's number, or a value outside the numbered range."""
        return self._numbers.get(track_id, track_id + self._UNREPORTED)

    def detections(self, items: Sequence[Detection]) -> list[Detection]:
        """Return the detections with numbers in place of tracker ids."""
        return [
            item
            if item.track_id is None
            else item.model_copy(update={
                "track_id": self.number(item.track_id),
                "stitched_from": (
                    None if item.stitched_from is None else item.stitched_from + self._UNREPORTED
                ),
            })
            for item in items
        ]

    def keypoints(self, items: Sequence[Keypoints]) -> list[Keypoints]:
        """Return the poses with numbers in place of tracker ids."""
        return [
            item
            if item.track_id is None
            else item.model_copy(update={"track_id": self.number(item.track_id)})
            for item in items
        ]
