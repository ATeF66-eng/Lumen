"""Sliding-window movement features derived from tracked persons and pose keypoints.

Features are observations for a temporary track over a time window. They are never worker scores,
intent, or productivity measures. Missing or low-visibility keypoints stay null; posture is
``unknown`` when the evidence is insufficient.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from statistics import median

from lumen.config import FeatureConfig
from lumen.schemas import (
    COCO_KEYPOINT_NAMES,
    FrameResult,
    Keypoint,
    Keypoints,
    ModelInfo,
    MovementFeatures,
    Posture,
    TimestampSource,
    utcnow,
)

_POSTURE_STANDING_MIN_DEGREES = 150.0
_POSTURE_SITTING_MAX_DEGREES = 110.0


@dataclass(frozen=True)
class TrackSample:
    """One tracked-person observation used to build a feature window."""

    video_time_s: float
    frame_index: int
    timestamp: datetime | None
    bbox: tuple[float, float, float, float]
    keypoints: Keypoints | None

    @property
    def center(self) -> tuple[float, float]:
        """Return the bounding-box center in native pixels."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def height(self) -> float:
        """Return the bounding-box height in native pixels."""
        return self.bbox[3] - self.bbox[1]


def _angle_degrees(first: Keypoint, vertex: Keypoint, last: Keypoint) -> float | None:
    """Return the angle at ``vertex`` in image coordinates, or ``None`` if a point is missing."""
    if (
        first.x is None
        or first.y is None
        or vertex.x is None
        or vertex.y is None
        or last.x is None
        or last.y is None
    ):
        return None
    first_vector = (first.x - vertex.x, first.y - vertex.y)
    last_vector = (last.x - vertex.x, last.y - vertex.y)
    first_length = math.hypot(*first_vector)
    last_length = math.hypot(*last_vector)
    if first_length == 0.0 or last_length == 0.0:
        return None
    cosine = (
        first_vector[0] * last_vector[0] + first_vector[1] * last_vector[1]
    ) / (first_length * last_length)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def classify_posture(
    samples: Sequence[TrackSample],
    min_visibility: float,
) -> Posture:
    """Classify coarse posture from visible hip-knee-ankle angles.

    A straight leg (angle near 180 degrees) is standing; a strongly bent leg is sitting. The
    heuristic is deliberately conservative: no visible side means ``unknown``, and an ambiguous
    angle also stays ``unknown`` rather than guessing.
    """
    angles: list[float] = []
    for sample in samples:
        if sample.keypoints is None:
            continue
        points = {point.name: point for point in sample.keypoints.points}
        for side in ("left", "right"):
            hip = points.get(f"{side}_hip")
            knee = points.get(f"{side}_knee")
            ankle = points.get(f"{side}_ankle")
            if hip is None or knee is None or ankle is None:
                continue
            if any(point.visibility < min_visibility for point in (hip, knee, ankle)):
                continue
            angle = _angle_degrees(hip, knee, ankle)
            if angle is not None:
                angles.append(angle)
    if not angles:
        return Posture.UNKNOWN
    mean_angle = sum(angles) / len(angles)
    if mean_angle >= _POSTURE_STANDING_MIN_DEGREES:
        return Posture.STANDING
    if mean_angle <= _POSTURE_SITTING_MAX_DEGREES:
        return Posture.SITTING
    return Posture.UNKNOWN


def compute_movement_features(
    *,
    run_id: str,
    camera_id: str,
    track_id: int,
    samples: Sequence[TrackSample],
    config: FeatureConfig,
    model_info: Sequence[ModelInfo],
    timestamp_source: TimestampSource,
) -> MovementFeatures | None:
    """Build one feature record from samples, or ``None`` when there are too few samples."""
    if len(samples) < config.min_frames:
        return None

    first = samples[0]
    last = samples[-1]
    pose_samples = [sample for sample in samples if sample.keypoints is not None]
    heights = [sample.height for sample in samples if sample.height > 0.0]
    person_height = median(heights) if heights else None

    visibility_coverage: float | None = None
    if pose_samples:
        visibilities: list[float] = []
        for sample in pose_samples:
            if sample.keypoints is None:  # pragma: no cover - filtered above
                continue
            visibilities.extend(point.visibility for point in sample.keypoints.points)
        if visibilities:
            visibility_coverage = sum(visibilities) / len(visibilities)

    centroid_speed: float | None = None
    normalized_centroid_speed: float | None = None
    duration = last.video_time_s - first.video_time_s
    if len(samples) >= 2 and duration > 0.0:
        path_length = 0.0
        for previous, current in zip(samples, samples[1:], strict=False):
            previous_x, previous_y = previous.center
            current_x, current_y = current.center
            path_length += math.hypot(current_x - previous_x, current_y - previous_y)
        centroid_speed = path_length / duration
        if person_height is not None and person_height > 0.0:
            normalized_centroid_speed = centroid_speed / person_height

    normalized_displacement: float | None = None
    if pose_samples and person_height is not None and person_height > 0.0:
        displacements: list[float] = []
        for index in range(len(COCO_KEYPOINT_NAMES)):
            visible: list[Keypoint] = []
            for sample in pose_samples:
                if sample.keypoints is None:  # pragma: no cover - filtered above
                    continue
                point = sample.keypoints.points[index]
                if (
                    point.x is not None
                    and point.y is not None
                    and point.visibility >= config.min_visibility
                ):
                    visible.append(point)
            if len(visible) < 2:
                continue
            first_point = visible[0]
            last_point = visible[-1]
            if (
                first_point.x is None
                or first_point.y is None
                or last_point.x is None
                or last_point.y is None
            ):  # pragma: no cover - filtered above
                continue
            distance = math.hypot(
                last_point.x - first_point.x,
                last_point.y - first_point.y,
            )
            displacements.append(distance / person_height)
        if displacements:
            normalized_displacement = sum(displacements) / len(displacements)

    return MovementFeatures(
        run_id=run_id,
        camera_id=camera_id,
        track_id=track_id,
        window_start_frame=first.frame_index,
        window_end_frame=last.frame_index,
        window_start_video_time_s=first.video_time_s,
        window_end_video_time_s=last.video_time_s,
        start_timestamp=first.timestamp,
        end_timestamp=last.timestamp,
        timestamp_source=timestamp_source,
        frame_count=len(samples),
        pose_frame_count=len(pose_samples),
        visibility_coverage=visibility_coverage,
        normalized_keypoint_displacement=normalized_displacement,
        centroid_speed_px_s=centroid_speed,
        normalized_centroid_speed=normalized_centroid_speed,
        person_height_px=person_height,
        posture=classify_posture(pose_samples, config.posture_min_visibility),
        model_info=list(model_info),
        created_at=utcnow(),
    )


@dataclass
class _TrackState:
    samples: list[TrackSample] = field(default_factory=list)
    window_start_s: float | None = None
    last_emitted_end_s: float | None = None


class FeatureExtractor:
    """Buffer tracked persons and emit sliding-window movement features."""

    def __init__(
        self,
        *,
        run_id: str,
        camera_id: str,
        config: FeatureConfig,
        model_info: Sequence[ModelInfo],
        timestamp_source: TimestampSource,
    ) -> None:
        """Create an extractor bound to one run's provenance."""
        self._run_id = run_id
        self._camera_id = camera_id
        self._config = config
        self._model_info = list(model_info)
        self._timestamp_source = timestamp_source
        self._states: dict[int, _TrackState] = {}

    def observe(self, frame: FrameResult) -> list[MovementFeatures]:
        """Add one processed frame and return any full windows completed by it."""
        keypoints_by_track = {
            keypoints.track_id: keypoints
            for keypoints in frame.keypoints
            if keypoints.track_id is not None
        }
        emitted: list[MovementFeatures] = []
        for detection in frame.detections:
            if detection.class_name != "person" or detection.track_id is None:
                continue
            sample = TrackSample(
                video_time_s=frame.video_time_s,
                frame_index=frame.frame_index,
                timestamp=frame.timestamp,
                bbox=detection.bbox,
                keypoints=keypoints_by_track.get(detection.track_id),
            )
            state = self._states.setdefault(detection.track_id, _TrackState())
            state.samples.append(sample)
            if state.window_start_s is None:
                state.window_start_s = sample.video_time_s
            emitted.extend(self._emit_full_windows(detection.track_id, state, sample.video_time_s))
        return emitted

    def finalize(self) -> list[MovementFeatures]:
        """Emit one trailing window for samples after the last full window."""
        emitted: list[MovementFeatures] = []
        for track_id, state in self._states.items():
            if not state.samples:
                continue
            if state.last_emitted_end_s is None:
                candidates = list(state.samples)
            else:
                # The previous window ended exclusively at ``last_emitted_end_s``, so a sample
                # exactly on that boundary belongs to the trailing window.
                candidates = [
                    sample
                    for sample in state.samples
                    if sample.video_time_s >= state.last_emitted_end_s - 1e-9
                ]
            record = compute_movement_features(
                run_id=self._run_id,
                camera_id=self._camera_id,
                track_id=track_id,
                samples=candidates,
                config=self._config,
                model_info=self._model_info,
                timestamp_source=self._timestamp_source,
            )
            if record is not None:
                emitted.append(record)
        self._states.clear()
        emitted.sort(key=lambda record: (record.window_start_video_time_s, record.track_id))
        return emitted

    def _emit_full_windows(
        self,
        track_id: int,
        state: _TrackState,
        current_time_s: float,
    ) -> list[MovementFeatures]:
        emitted: list[MovementFeatures] = []
        if state.window_start_s is None:
            return emitted
        while current_time_s + 1e-9 >= state.window_start_s + self._config.window_s:
            window_start = state.window_start_s
            window_end = window_start + self._config.window_s
            selected = [
                sample
                for sample in state.samples
                if window_start - 1e-9 <= sample.video_time_s < window_end - 1e-9
            ]
            record = compute_movement_features(
                run_id=self._run_id,
                camera_id=self._camera_id,
                track_id=track_id,
                samples=selected,
                config=self._config,
                model_info=self._model_info,
                timestamp_source=self._timestamp_source,
            )
            if record is not None:
                emitted.append(record)
            state.last_emitted_end_s = window_end
            state.window_start_s = window_start + self._config.stride_s
            state.samples = [
                sample
                for sample in state.samples
                if sample.video_time_s >= state.window_start_s - 1e-9
            ]
        return emitted


__all__ = [
    "FeatureExtractor",
    "TrackSample",
    "classify_posture",
    "compute_movement_features",
]
