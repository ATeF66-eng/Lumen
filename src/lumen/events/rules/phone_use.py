"""Possible-phone-use rule.

The rule associates a visible cell-phone detection with a tracked person's visible wrist, using
elbows as additional distance anchors. It reports a candidate only; it never decides that a person
is using a phone, distracted, or unproductive.
"""

from __future__ import annotations

import math

from lumen.config import PhoneUseConfig
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.events.rules.base import debounce_frames_for_seconds
from lumen.schemas import Detection, EventType, FrameResult, Keypoint, Keypoints

_PHONE_CLASS = "cell phone"
_WRIST_NAMES = ("left_wrist", "right_wrist")
_ELBOW_NAMES = ("left_elbow", "right_elbow")


def _visible(point: Keypoint | None, min_visibility: float) -> bool:
    return (
        point is not None
        and point.x is not None
        and point.y is not None
        and point.visibility >= min_visibility
    )


def _point_to_bbox_distance(point: Keypoint, bbox: tuple[float, float, float, float]) -> float:
    """Return the shortest distance from a keypoint to a phone box (zero when inside)."""
    if point.x is None or point.y is None:  # pragma: no cover - guarded by _visible
        raise ValueError("keypoint coordinates are required")
    dx = max(bbox[0] - point.x, 0.0, point.x - bbox[2])
    dy = max(bbox[1] - point.y, 0.0, point.y - bbox[3])
    return math.hypot(dx, dy)


class PhoneUseRule:
    """Observe phone detections near visible wrist keypoints of tracked persons."""

    rule_id = "possible_phone_use"
    rule_version = "1.0"

    def __init__(self, config: PhoneUseConfig, *, fps: float) -> None:
        """Store effective parameters and convert persistence seconds to a frame streak."""
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._config = config
        self._policy = LifecyclePolicy(
            debounce_frames=debounce_frames_for_seconds(config.persistence_s, fps),
            hysteresis_frames=1,
            cooldown_s=config.cooldown_s,
        )

    def observe(self, frame_result: FrameResult) -> list[Observation]:
        """Return one observation per tracked person with a nearby visible phone."""
        if not self._config.enabled:
            return []

        phones = [
            detection
            for detection in frame_result.detections
            if detection.class_name == _PHONE_CLASS
        ]
        if not phones:
            return []

        keypoints_by_track = {
            keypoints.track_id: keypoints
            for keypoints in frame_result.keypoints
            if keypoints.track_id is not None
        }
        observations: list[Observation] = []
        for person in frame_result.detections:
            if person.class_name != "person" or person.track_id is None:
                continue
            keypoints = keypoints_by_track.get(person.track_id)
            if keypoints is None:
                continue
            observation = self._observe_person(person, keypoints, phones)
            if observation is not None:
                observations.append(observation)
        return observations

    def _observe_person(
        self,
        person: Detection,
        keypoints: Keypoints,
        phones: list[Detection],
    ) -> Observation | None:
        height = person.bbox[3] - person.bbox[1]
        if height <= 0.0:
            return None
        points = {point.name: point for point in keypoints.points}
        wrists = [
            points[name]
            for name in _WRIST_NAMES
            if _visible(points.get(name), self._config.min_wrist_visibility)
        ]
        if not wrists:
            return None

        anchors = list(wrists)
        anchors.extend(
            points[name]
            for name in _ELBOW_NAMES
            if _visible(points.get(name), self._config.min_wrist_visibility)
        )
        upper_body_min = person.bbox[1] + 0.15 * height
        upper_body_max = person.bbox[1] + 0.75 * height

        best: tuple[float, Detection, Keypoint] | None = None
        for phone in phones:
            phone_center_y = (phone.bbox[1] + phone.bbox[3]) / 2.0
            if not upper_body_min <= phone_center_y <= upper_body_max:
                continue
            for anchor in anchors:
                distance = _point_to_bbox_distance(anchor, phone.bbox)
                if best is None or distance < best[0]:
                    best = (distance, phone, anchor)
        if best is None:
            return None

        distance, phone, anchor = best
        normalized_distance = distance / height
        if normalized_distance > self._config.wrist_distance_person_heights:
            return None

        confidence = min(person.confidence, phone.confidence)
        return Observation(
            key=EventKey(rule_id=self.rule_id, track_id=person.track_id),
            event_type=EventType.POSSIBLE_PHONE_USE,
            policy=self._policy,
            confidence=confidence,
            confidence_basis="mean_min_person_phone_detection_confidence",
            params={
                "persistence_s": self._config.persistence_s,
                "debounce_frames": self._policy.debounce_frames,
                "wrist_distance_person_heights": self._config.wrist_distance_person_heights,
                "min_wrist_visibility": self._config.min_wrist_visibility,
                "normalized_distance": round(normalized_distance, 6),
                "distance_px": round(distance, 3),
                "person_height_px": round(height, 3),
                "phone_confidence": phone.confidence,
                "phone_bbox": [round(value, 3) for value in phone.bbox],
                "anchor_keypoint": anchor.name,
            },
            context_label=(
                f"Person track {person.track_id} had a cell-phone detection "
                f"{normalized_distance:.2f} person-heights from the {anchor.name}."
            ),
            bbox=person.bbox,
            rule_version=self.rule_version,
        )
