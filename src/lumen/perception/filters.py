"""Opt-in detection-quality filters for person boxes and low-confidence poses.

Every filter is disabled by default. Confidence overrides use ``detector.confidence`` as the
per-class fallback. Geometry filters run on native-pixel person boxes before tracking; pose
verification runs after pose association and before feature/event processing. None of these
filters changes a non-person detection, and none turns a filtered detection into a conclusion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from shapely.geometry import Point, Polygon

from lumen.config import DetectorConfig, PoseConfig
from lumen.schemas import Detection, Keypoints

PERSON_CLASS = "person"
PHONE_CLASS = "cell phone"


def class_confidence_threshold(
    config: DetectorConfig,
    class_name: str,
    *,
    phone_classes: Sequence[str] = (PHONE_CLASS,),
) -> float:
    """Return the effective confidence threshold for one detector class."""
    if class_name == PERSON_CLASS and config.person_confidence is not None:
        return config.person_confidence
    if class_name in phone_classes and config.phone_confidence is not None:
        return config.phone_confidence
    return config.confidence


def minimum_detection_confidence(config: DetectorConfig) -> float:
    """Return the lowest configured class threshold, for the backend's coarse pre-filter."""
    values = [config.confidence]
    if config.person_confidence is not None:
        values.append(config.person_confidence)
    if config.phone_confidence is not None:
        values.append(config.phone_confidence)
    return min(values)


def filter_class_confidences(
    detections: Sequence[Detection],
    config: DetectorConfig,
    *,
    phone_classes: Sequence[str] = (PHONE_CLASS,),
) -> list[Detection]:
    """Drop detections below their class-specific threshold.

    The comparison is inclusive: a detection exactly at the threshold is kept. Classes without an
    override use ``detector.confidence``.
    """
    return [
        detection
        for detection in detections
        if detection.confidence
        >= class_confidence_threshold(
            config,
            detection.class_name,
            phone_classes=phone_classes,
        )
    ]


def bbox_foot_point(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return the bottom-center point used for ignore-region and zone containment."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


@dataclass(frozen=True)
class PersonFilter:
    """Person-only geometry filter with optional native-pixel ignore regions."""

    min_box_height_px: float = 0.0
    min_box_area_ratio: float = 0.0
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float = 0.0
    ignore_regions: tuple[Polygon, ...] = field(default_factory=tuple, repr=False)

    @classmethod
    def from_config(cls, config: DetectorConfig) -> PersonFilter:
        """Build the filter once per run, compiling ignore-region polygons up front."""
        return cls(
            min_box_height_px=config.min_box_height_px,
            min_box_area_ratio=config.min_box_area_ratio,
            min_aspect_ratio=config.min_aspect_ratio,
            max_aspect_ratio=config.max_aspect_ratio,
            ignore_regions=tuple(Polygon(points) for points in config.ignore_regions),
        )

    @property
    def enabled(self) -> bool:
        """Return true when at least one person geometry filter is active."""
        return (
            self.min_box_height_px > 0.0
            or self.min_box_area_ratio > 0.0
            or self.min_aspect_ratio > 0.0
            or self.max_aspect_ratio > 0.0
            or bool(self.ignore_regions)
        )

    def apply(
        self,
        detections: Sequence[Detection],
        *,
        frame_size: tuple[int, int],
    ) -> list[Detection]:
        """Apply geometry and ignore-region filters to person detections only.

        ``frame_size`` and boxes are native pixels. Threshold comparisons are inclusive; a box on a
        threshold boundary is kept. A foot point on an ignore-region boundary counts as inside.
        """
        if not self.enabled:
            return list(detections)
        frame_width, frame_height = frame_size
        frame_area = float(frame_width * frame_height)
        kept: list[Detection] = []
        for detection in detections:
            if detection.class_name != PERSON_CLASS or self._keep(
                detection.bbox, frame_area
            ):
                kept.append(detection)
        return kept

    def _keep(self, bbox: tuple[float, float, float, float], frame_area: float) -> bool:
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        if width <= 0.0 or height <= 0.0:
            return False
        if self.min_box_height_px > 0.0 and height < self.min_box_height_px:
            return False
        if self.min_box_area_ratio > 0.0 and width * height / frame_area < self.min_box_area_ratio:
            return False
        aspect_ratio = width / height
        if self.min_aspect_ratio > 0.0 and aspect_ratio < self.min_aspect_ratio:
            return False
        if self.max_aspect_ratio > 0.0 and aspect_ratio > self.max_aspect_ratio:
            return False
        if self.ignore_regions:
            foot_point = Point(bbox_foot_point(bbox))
            if any(region.covers(foot_point) for region in self.ignore_regions):
                return False
        return True


def merge_nested_persons(detections: Sequence[Detection]) -> list[Detection]:
    """Keep the larger of two boxes that describe the same partly hidden person.

    The detector can return both the visible part and the estimated full body. Such boxes start at
    the same head, are about equally wide, and one lies almost entirely inside the other. Always
    keeping the larger one stops the track from switching between them.
    """
    persons = sorted(
        (item for item in detections if item.class_name == PERSON_CLASS),
        key=lambda item: _area(item.bbox),
        reverse=True,
    )
    kept: list[Detection] = []
    for person in persons:
        if not any(_same_person(person.bbox, other.bbox) for other in kept):
            kept.append(person)
    survivors = {id(person) for person in kept}
    return [
        item for item in detections if item.class_name != PERSON_CLASS or id(item) in survivors
    ]


def _area(box: tuple[float, float, float, float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _same_person(
    first: tuple[float, float, float, float], second: tuple[float, float, float, float]
) -> bool:
    small, large = sorted((first, second), key=_area)
    overlap_w = min(small[2], large[2]) - max(small[0], large[0])
    overlap_h = min(small[3], large[3]) - max(small[1], large[1])
    return (
        overlap_w > 0
        and overlap_h > 0
        and overlap_w * overlap_h >= 0.9 * _area(small)
        and abs(small[1] - large[1]) <= 0.08 * (small[3] - small[1])
        and small[2] - small[0] >= 0.7 * (large[2] - large[0])
    )


def visible_keypoint_count(keypoints: Keypoints | None, min_visibility: float) -> int:
    """Count keypoints with a coordinate pair and visibility at or above the threshold."""
    if keypoints is None:
        return 0
    return sum(
        1
        for point in keypoints.points
        if point.x is not None
        and point.y is not None
        and point.visibility >= min_visibility
    )


def verify_low_confidence_persons(
    detections: Sequence[Detection],
    keypoints: Sequence[Keypoints],
    config: PoseConfig,
) -> tuple[list[Detection], list[Keypoints]]:
    """Drop low-confidence persons whose matched pose has too few visible keypoints.

    Verification is off unless ``verify_low_confidence`` is true. Only persons strictly below
    ``verify_below_conf`` are checked; a person at the threshold is kept unchanged. A person with
    no associated pose has zero visible keypoints and is dropped when verification is enabled.
    Keypoints belonging to a dropped track are removed with it.
    """
    if not config.verify_low_confidence:
        return list(detections), list(keypoints)

    poses_by_track = {
        pose.track_id: pose for pose in keypoints if pose.track_id is not None
    }
    kept_detections: list[Detection] = []
    dropped_track_ids: set[int] = set()
    for detection in detections:
        if (
            detection.class_name == PERSON_CLASS
            and detection.confidence < config.verify_below_conf
        ):
            pose = (
                poses_by_track.get(detection.track_id)
                if detection.track_id is not None
                else None
            )
            visible = visible_keypoint_count(pose, config.min_keypoint_visibility)
            if visible < config.min_visible_keypoints:
                if detection.track_id is not None:
                    dropped_track_ids.add(detection.track_id)
                continue
        kept_detections.append(detection)

    kept_keypoints = [
        pose for pose in keypoints if pose.track_id not in dropped_track_ids
    ]
    return kept_detections, kept_keypoints
