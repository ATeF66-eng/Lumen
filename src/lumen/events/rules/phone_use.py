"""Possible-phone-use rule.

The rule associates a temporally confirmed cell-phone detection with a tracked person's visible
wrist, using elbows as additional distance anchors. It reports a candidate only; it never decides
that a person is using a phone, distracted, or unproductive.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from lumen.config import PhoneUseConfig
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.events.rules.base import debounce_frames_for_seconds
from lumen.events.runtime_coverage import RuleEvidence
from lumen.perception.phone import visible_wrists
from lumen.schemas import Detection, EventType, FrameResult, Keypoint, Keypoints

_DEFAULT_PHONE_CLASSES: tuple[str, ...] = ("cell phone",)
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
    """Observe confirmed phones near visible wrist keypoints of tracked persons."""

    rule_id = "possible_phone_use"
    rule_version = "2.1"

    def __init__(
        self,
        config: PhoneUseConfig,
        *,
        fps: float,
        phone_classes: Sequence[str] = _DEFAULT_PHONE_CLASSES,
    ) -> None:
        """Store effective parameters and convert persistence seconds to a frame streak."""
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._config = config
        self._phone_classes = tuple(phone_classes)
        # A hand or a turn of the body often hides the phone briefly. Misses up to the tolerance
        # neither restart the persistence timer nor close an open candidate. Explicit frame counts win.
        gap_frames = math.floor(config.gap_tolerance_s * fps + 1e-9)
        self._policy = LifecyclePolicy(
            debounce_frames=debounce_frames_for_seconds(config.persistence_s, fps),
            hysteresis_frames=(
                gap_frames + 1 if config.hysteresis_frames is None else config.hysteresis_frames
            ),
            cooldown_s=config.cooldown_s,
            debounce_gap_frames=(
                gap_frames if config.debounce_gap_frames is None else config.debounce_gap_frames
            ),
        )

    def observe(
        self, frame_result: FrameResult, *, evidence: RuleEvidence | None = None,
    ) -> list[Observation]:
        """Return one observation per tracked person with a nearby confirmed phone."""
        if not self._config.enabled:
            return []

        phones = [
            detection
            for detection in frame_result.detections
            if detection.class_name in self._phone_classes
            and detection.phone_confirmation is not None
        ]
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
            if evidence is not None:
                target = evidence.camera
                target.count("subject_opportunities")
                usable_pose = keypoints is not None and any(
                    point.x is not None and point.y is not None for point in keypoints.points
                )
                wrists = visible_wrists(
                    keypoints, min_visibility=self._config.min_wrist_visibility,
                )
                target.count("usable_poses", int(usable_pose))
                target.count("eligible_wrists", len(wrists))
                target.decision(
                    evidence.pose_executed and bool(wrists)
                    and evidence.phone.get(person.track_id, False)
                )
            if keypoints is None:
                continue
            person_phones = [
                phone
                for phone in phones
                if phone.phone_confirmation is not None
                and phone.phone_confirmation.person_track_id == person.track_id
            ]
            observation = self._observe_person(person, keypoints, person_phones)
            if observation is not None:
                observations.append(observation)
                if evidence is not None:
                    evidence.camera.count("rule_matches")
        if evidence is not None and evidence.pose_executed:
            evidence.camera.count("pose_passes")
        return observations

    def _observe_person(
        self,
        person: Detection,
        keypoints: Keypoints,
        phones: list[Detection],
    ) -> Observation | None:
        if not phones:
            return None
        height = person.bbox[3] - person.bbox[1]
        if height <= 0.0:
            return None
        points = {point.name: point for point in keypoints.points}
        wrists = [
            point for _, point in visible_wrists(
                keypoints, min_visibility=self._config.min_wrist_visibility,
            )
        ]
        if not wrists:
            return None

        anchors = list(wrists)
        anchors.extend(
            points[name]
            for name in _ELBOW_NAMES
            if _visible(points.get(name), self._config.min_wrist_visibility)
        )
        upper_body_min = person.bbox[1] + self._config.upper_body_min_fraction * height
        upper_body_max = person.bbox[1] + self._config.upper_body_max_fraction * height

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

        confirmation = phone.phone_confirmation
        if confirmation is None:  # pragma: no cover - filtered in observe
            return None
        phone_height = phone.bbox[3] - phone.bbox[1]
        phone_height_ratio = phone_height / height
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
                "gap_tolerance_s": self._config.gap_tolerance_s,
                "debounce_gap_frames": self._policy.debounce_gap_frames,
                "hysteresis_frames": self._policy.hysteresis_frames,
                "upper_body_min_fraction": self._config.upper_body_min_fraction,
                "upper_body_max_fraction": self._config.upper_body_max_fraction,
                "wrist_distance_person_heights": self._config.wrist_distance_person_heights,
                "min_wrist_visibility": self._config.min_wrist_visibility,
                "normalized_distance": round(normalized_distance, 6),
                "distance_px": round(distance, 3),
                "person_height_px": round(height, 3),
                "phone_confidence": phone.confidence,
                "phone_bbox": [round(value, 3) for value in phone.bbox],
                "anchor_keypoint": anchor.name,
                "detection_mode": confirmation.mode,
                "confirmation_hits": confirmation.hits,
                "confirmation_window": confirmation.window,
                "confirmation_wrist": confirmation.wrist,
                "phone_height_px": round(phone_height, 3),
                "phone_height_person_ratio": round(phone_height_ratio, 6),
            },
            context_label=(
                f"Person track {person.track_id} had a confirmed cell-phone detection "
                f"(phone height {phone_height_ratio:.2f} person-heights, "
                f"{confirmation.hits}/{confirmation.window} in {confirmation.mode} mode) "
                f"{normalized_distance:.2f} person-heights from the {anchor.name}."
            ),
            bbox=person.bbox,
            rule_version=self.rule_version,
        )
