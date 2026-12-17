"""Deterministic fake perception backends for offline tests and demos.

These backends never download weights, use a GPU, or depend on a model file. They are deliberately
simple: the fake detector moves one person box across the frame, the fake tracker assigns stable
ids by greedy IoU matching, and the fake pose estimator returns deterministic COCO-17 keypoints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from lumen.perception.geometry import bbox_iou
from lumen.schemas import COCO_KEYPOINT_NAMES, Detection, Keypoint, Keypoints, ModelInfo

FAKE_DETECTOR_MODEL = ModelInfo(
    name="fake-detector",
    version="1.0",
    backend="fake",
    device="cpu",
)
FAKE_TRACKER_MODEL = ModelInfo(
    name="fake-tracker",
    version="1.0",
    backend="fake",
    device="cpu",
)
FAKE_POSE_MODEL = ModelInfo(
    name="fake-pose",
    version="1.0",
    backend="fake",
    device="cpu",
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


class FakeDetector:
    """Deterministic detector with an optional explicit per-frame script."""

    def __init__(
        self,
        script: Mapping[int, Sequence[Detection]] | None = None,
        *,
        phone_targets: Mapping[int, Sequence[Detection]] | None = None,
    ) -> None:
        """Create a fake detector.

        Args:
            script: Optional mapping from source frame index to full-frame detections. Missing
                frames yield no detections. When omitted, one person box moves slowly across the
                frame.
            phone_targets: Optional mapping from source frame index to phone detections in native
                full-frame coordinates. These are returned only by :meth:`detect_phones`, clipped
                and translated into the requested tile or wrist crop.
        """
        self._script = (
            {int(index): list(detections) for index, detections in script.items()}
            if script is not None
            else None
        )
        self._phone_targets = (
            {
                int(index): [detection.model_copy(deep=True) for detection in detections]
                for index, detections in phone_targets.items()
            }
            if phone_targets is not None
            else None
        )
        self._model_info = FAKE_DETECTOR_MODEL

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the deterministic detector."""
        return self._model_info

    @property
    def classes(self) -> tuple[str, ...]:
        """Class vocabulary of the default detector or supplied frame script."""
        if self._script is None:
            return ("person",)
        return tuple(sorted({item.class_name for frame in self._script.values() for item in frame}))

    @property
    def crop_classes(self) -> tuple[str, ...]:
        """Class vocabulary of the separately scripted crop pass."""
        return tuple(sorted({
            item.class_name for frame in (self._phone_targets or {}).values() for item in frame
        }))

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        """Return scripted detections or one slowly moving person box."""
        del camera_id
        if self._script is not None:
            return [
                detection.model_copy(deep=True) for detection in self._script.get(frame_index, [])
            ]

        height, width = frame.shape[:2]
        if height < 2 or width < 2:
            return []
        progress = min(max(frame_index, 0), 100) / 100.0
        center_x = width * (0.2 + 0.5 * progress)
        box_width = max(8.0, width * 0.08)
        box_height = max(16.0, height * 0.35)
        x1 = _clamp(center_x - box_width / 2.0, 0.0, width - 1.0)
        x2 = _clamp(center_x + box_width / 2.0, x1 + 1.0, float(width))
        bottom = height * 0.9
        y1 = _clamp(bottom - box_height, 0.0, height - 1.0)
        y2 = _clamp(bottom, y1 + 1.0, float(height))
        return [
            Detection(
                class_id=0,
                class_name="person",
                bbox=(x1, y1, x2, y2),
                confidence=0.9,
                track_id=None,
                model=self._model_info,
            )
        ]

    def detect_phones(
        self,
        frame: np.ndarray,
        *,
        confidence: float,
        class_names: Sequence[str],
        region: tuple[int, int, int, int] | None,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        """Clip native-frame phone targets to ``region`` and translate them into crop pixels."""
        del camera_id
        if self._phone_targets is None:
            return []
        height, width = frame.shape[:2]
        left, top, right, bottom = region if region is not None else (0, 0, width, height)
        candidates = self._phone_targets.get(frame_index, [])
        detections: list[Detection] = []
        for target in candidates:
            if target.class_name not in class_names or target.confidence < confidence:
                continue
            x1 = max(target.bbox[0], float(left))
            y1 = max(target.bbox[1], float(top))
            x2 = min(target.bbox[2], float(right))
            y2 = min(target.bbox[3], float(bottom))
            x1 = _clamp(x1 - left, 0.0, width)
            x2 = _clamp(x2 - left, 0.0, width)
            y1 = _clamp(y1 - top, 0.0, height)
            y2 = _clamp(y2 - top, 0.0, height)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                target.model_copy(
                    deep=True,
                    update={
                        "bbox": (x1, y1, x2, y2),
                        "track_id": None,
                        "phone_confirmation": None,
                    },
                )
            )
        return detections


@dataclass
class _TrackState:
    bbox: tuple[float, float, float, float]
    missed: int = 0


class FakeTracker:
    """Greedy IoU tracker used for deterministic tests and the offline demo."""

    def __init__(self, *, iou_threshold: float = 0.1, max_age: int = 2) -> None:
        """Create a fake tracker.

        Args:
            iou_threshold: Minimum IoU for matching a person detection to an existing track.
            max_age: Number of consecutive missed updates before a track is discarded.
        """
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in [0, 1]")
        if max_age < 0:
            raise ValueError("max_age must be non-negative")
        self._iou_threshold = iou_threshold
        self._max_age = max_age
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}
        self._model_info = FAKE_TRACKER_MODEL

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the deterministic tracker."""
        return self._model_info

    def update(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
        video_time_s: float | None = None,
    ) -> list[Detection]:
        """Assign stable track ids to person detections and leave other classes unchanged."""
        del frame, video_time_s
        persons = [detection for detection in detections if detection.class_name == "person"]
        others = [detection for detection in detections if detection.class_name != "person"]

        candidates: list[tuple[float, int, int]] = []
        for track_id, state in self._tracks.items():
            for index, detection in enumerate(persons):
                score = bbox_iou(state.bbox, detection.bbox)
                if score >= self._iou_threshold:
                    candidates.append((score, track_id, index))
        candidates.sort(reverse=True)

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        assignments: dict[int, int] = {}
        for _, track_id, index in candidates:
            if track_id in matched_tracks or index in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections.add(index)
            assignments[index] = track_id

        tracked: list[Detection] = []
        for index, detection in enumerate(persons):
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
            self._tracks[track_id] = _TrackState(bbox=detection.bbox, missed=0)
            tracked.append(detection.model_copy(update={"track_id": track_id}))

        for track_id in list(self._tracks):
            if track_id in matched_tracks:
                continue
            state = self._tracks[track_id]
            state.missed += 1
            if state.missed > self._max_age:
                del self._tracks[track_id]

        return tracked + others

    def reset(self) -> None:
        """Clear all tracks and restart ids at 1."""
        self._next_id = 1
        self._tracks.clear()


_STANDING_KEYPOINTS: dict[str, tuple[float, float]] = {
    "nose": (0.0, 0.08),
    "left_eye": (-0.03, 0.06),
    "right_eye": (0.03, 0.06),
    "left_ear": (-0.05, 0.07),
    "right_ear": (0.05, 0.07),
    "left_shoulder": (-0.18, 0.22),
    "right_shoulder": (0.18, 0.22),
    "left_elbow": (-0.22, 0.40),
    "right_elbow": (0.22, 0.40),
    "left_wrist": (-0.24, 0.55),
    "right_wrist": (0.24, 0.55),
    "left_hip": (-0.14, 0.52),
    "right_hip": (0.14, 0.52),
    "left_knee": (-0.15, 0.75),
    "right_knee": (0.15, 0.75),
    "left_ankle": (-0.16, 0.95),
    "right_ankle": (0.16, 0.95),
}


def fake_keypoints(
    bbox: tuple[float, float, float, float],
    *,
    track_id: int | None = None,
    visibility: float = 0.95,
) -> Keypoints:
    """Build a deterministic standing COCO-17 pose inside ``bbox``."""
    if not 0.0 <= visibility <= 1.0:
        raise ValueError("visibility must be in [0, 1]")
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    center_x = (x1 + x2) / 2.0
    points = [
        Keypoint(
            name=name,
            x=center_x + _STANDING_KEYPOINTS[name][0] * width,
            y=y1 + _STANDING_KEYPOINTS[name][1] * height,
            visibility=visibility,
        )
        for name in COCO_KEYPOINT_NAMES
    ]
    return Keypoints(track_id=track_id, points=points, model=FAKE_POSE_MODEL)


class FakePose:
    """Deterministic pose estimator for offline tests and the synthetic demo."""

    def __init__(
        self,
        script: Mapping[int, Sequence[Keypoints]] | None = None,
        *,
        visibility: float = 0.95,
    ) -> None:
        """Create a fake pose estimator.

        Args:
            script: Optional mapping from source frame index to keypoints. Scripted entries must
                carry a track id to be associated with a tracked person. Missing frames yield no
                keypoints. When omitted, every tracked person gets a standing pose.
            visibility: Visibility assigned to generated keypoints.
        """
        if not 0.0 <= visibility <= 1.0:
            raise ValueError("visibility must be in [0, 1]")
        self._script = (
            {int(index): list(keypoints) for index, keypoints in script.items()}
            if script is not None
            else None
        )
        self._visibility = visibility
        self._model_info = FAKE_POSE_MODEL

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the deterministic pose estimator."""
        return self._model_info

    @property
    def keypoint_visibilities(self) -> dict[str, float]:
        """Maximum visibility the deterministic pose adapter can provide by keypoint."""
        if self._script is None:
            return dict.fromkeys(COCO_KEYPOINT_NAMES, self._visibility)
        maxima: dict[str, float] = {}
        for frame in self._script.values():
            for pose in frame:
                if pose.track_id is None:
                    continue
                for point in pose.points:
                    if point.x is not None and point.y is not None:
                        maxima[point.name] = max(maxima.get(point.name, 0.0), point.visibility)
        return maxima

    def estimate(
        self,
        frame: np.ndarray,
        *,
        detections: list[Detection],
        frame_index: int,
        camera_id: str,
    ) -> list[Keypoints]:
        """Return scripted keypoints or a standing pose for each tracked person."""
        del frame, camera_id
        if self._script is not None:
            return [keypoints.model_copy(deep=True) for keypoints in self._script.get(frame_index, [])]
        return [
            fake_keypoints(
                detection.bbox,
                track_id=detection.track_id,
                visibility=self._visibility,
            )
            for detection in detections
            if detection.class_name == "person" and detection.track_id is not None
        ]
