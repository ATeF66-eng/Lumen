"""Unit tests for opt-in confidence, geometry, ignore-region, and pose-verification filters."""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from lumen.config import DetectorConfig, PoseConfig
from lumen.perception.fake import fake_keypoints
from lumen.perception.filters import (
    PersonFilter,
    bbox_foot_point,
    class_confidence_threshold,
    filter_class_confidences,
    minimum_detection_confidence,
    verify_low_confidence_persons,
    visible_keypoint_count,
)
from lumen.schemas import Detection, Keypoints, ModelInfo

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")
BBOX = (10.0, 20.0, 50.0, 120.0)


def person(
    bbox: tuple[float, float, float, float] = BBOX,
    *,
    confidence: float = 0.9,
    track_id: int | None = 1,
) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=confidence,
        track_id=track_id,
        model=MODEL,
    )


def phone(
    bbox: tuple[float, float, float, float] = (20.0, 30.0, 30.0, 35.0),
    *,
    confidence: float = 0.8,
) -> Detection:
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=bbox,
        confidence=confidence,
        track_id=None,
        model=MODEL,
    )


def other(
    bbox: tuple[float, float, float, float] = (20.0, 30.0, 30.0, 35.0),
    *,
    confidence: float = 0.5,
) -> Detection:
    return Detection(
        class_id=1,
        class_name="forklift",
        bbox=bbox,
        confidence=confidence,
        track_id=None,
        model=MODEL,
    )


def make_pose(
    *,
    track_id: int = 1,
    visible: int = 17,
    visibility: float = 0.9,
) -> Keypoints:
    base = fake_keypoints(BBOX, track_id=track_id)
    points = [
        point.model_copy(update={"visibility": visibility if index < visible else 0.0})
        for index, point in enumerate(base.points)
    ]
    return base.model_copy(update={"points": points})


def test_class_confidence_overrides_use_base_as_fallback() -> None:
    config = DetectorConfig(
        confidence=0.3,
        person_confidence=0.5,
        phone_confidence=0.2,
    )
    assert class_confidence_threshold(config, "person") == pytest.approx(0.5)
    assert class_confidence_threshold(config, "cell phone") == pytest.approx(0.2)
    assert class_confidence_threshold(config, "forklift") == pytest.approx(0.3)
    assert minimum_detection_confidence(config) == pytest.approx(0.2)

    fallback = DetectorConfig(confidence=0.3)
    assert class_confidence_threshold(fallback, "person") == pytest.approx(0.3)
    assert class_confidence_threshold(fallback, "cell phone") == pytest.approx(0.3)
    assert minimum_detection_confidence(fallback) == pytest.approx(0.3)


def test_class_confidence_filter_keeps_boundary_values_and_other_classes() -> None:
    config = DetectorConfig(
        confidence=0.3,
        person_confidence=0.5,
        phone_confidence=0.2,
    )
    detections = [
        person(confidence=0.5),
        person(confidence=0.499),
        phone(confidence=0.2),
        phone(confidence=0.199),
        other(confidence=0.3),
    ]
    kept = filter_class_confidences(detections, config)
    assert kept == [detections[0], detections[2], detections[4]]


def test_person_geometry_filters_are_off_by_default() -> None:
    person_filter = PersonFilter.from_config(DetectorConfig())
    detections = [person((0.0, 0.0, 1.0, 1.0), confidence=0.9), phone()]
    assert person_filter.enabled is False
    assert person_filter.apply(detections, frame_size=(320, 240)) == detections


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        ((10.0, 20.0, 30.0, 70.0), True),  # height exactly 50
        ((10.0, 20.0, 30.0, 69.9), False),  # below the minimum
        ((10.0, 20.0, 30.0, 80.0), True),
    ],
)
def test_min_box_height_boundary(
    bbox: tuple[float, float, float, float], expected: bool
) -> None:
    person_filter = PersonFilter(min_box_height_px=50.0)
    assert bool(person_filter.apply([person(bbox)], frame_size=(320, 240))) is expected


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        ((0.0, 0.0, 10.0, 10.0), True),  # area ratio exactly 0.01
        ((0.0, 0.0, 9.9, 10.0), False),  # just below the minimum ratio
        ((0.0, 0.0, 20.0, 10.0), True),
    ],
)
def test_min_box_area_ratio_boundary(
    bbox: tuple[float, float, float, float], expected: bool
) -> None:
    person_filter = PersonFilter(min_box_area_ratio=0.01)
    assert bool(person_filter.apply([person(bbox)], frame_size=(100, 100))) is expected


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        ((0.0, 0.0, 50.0, 100.0), True),  # width/height exactly 0.5
        ((0.0, 0.0, 49.9, 100.0), False),  # below the minimum aspect ratio
        ((0.0, 0.0, 100.0, 100.0), True),  # exactly 1.0
        ((0.0, 0.0, 100.1, 100.0), False),  # above the maximum aspect ratio
    ],
)
def test_aspect_ratio_boundaries(
    bbox: tuple[float, float, float, float], expected: bool
) -> None:
    person_filter = PersonFilter(min_aspect_ratio=0.5, max_aspect_ratio=1.0)
    assert bool(person_filter.apply([person(bbox)], frame_size=(320, 240))) is expected


def test_min_aspect_ratio_only_and_max_aspect_ratio_only() -> None:
    assert PersonFilter(min_aspect_ratio=0.5).apply(
        [person((0.0, 0.0, 20.0, 100.0))], frame_size=(320, 240)
    ) == []
    assert PersonFilter(max_aspect_ratio=0.5).apply(
        [person((0.0, 0.0, 60.0, 100.0))], frame_size=(320, 240)
    ) == []


def test_ignore_region_uses_foot_point_and_includes_boundary() -> None:
    region = Polygon([(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)])
    person_filter = PersonFilter(ignore_regions=(region,))

    inside = person((140.0, 100.0, 160.0, 150.0))  # foot point (150, 150)
    boundary = person((90.0, 100.0, 110.0, 150.0))  # foot point (100, 150)
    outside = person((89.0, 100.0, 109.0, 150.0))  # foot point (99, 150)
    ignored_phone = phone((140.0, 100.0, 160.0, 150.0))

    kept = person_filter.apply(
        [inside, boundary, outside, ignored_phone], frame_size=(320, 240)
    )
    assert kept == [outside, ignored_phone]
    assert bbox_foot_point((140.0, 100.0, 160.0, 150.0)) == pytest.approx((150.0, 150.0))


def test_ignore_region_from_config_is_compiled_once() -> None:
    person_filter = PersonFilter.from_config(
        DetectorConfig(
            ignore_regions=[[[0.0, 0.0], [50.0, 0.0], [50.0, 240.0], [0.0, 240.0]]]
        )
    )
    assert person_filter.enabled is True
    assert person_filter.apply(
        [person((10.0, 100.0, 30.0, 200.0))], frame_size=(320, 240)
    ) == []


def test_pose_verification_is_off_by_default() -> None:
    detection = person(confidence=0.1)
    keypoints = [make_pose(visible=0)]
    kept, kept_keypoints = verify_low_confidence_persons(
        [detection], keypoints, PoseConfig(verify_low_confidence=False)
    )
    assert kept == [detection]
    assert kept_keypoints == keypoints


def test_pose_verification_keeps_low_confidence_person_with_enough_keypoints() -> None:
    config = PoseConfig(
        verify_low_confidence=True,
        verify_below_conf=0.65,
        min_visible_keypoints=4,
        min_keypoint_visibility=0.4,
    )
    detection = person(confidence=0.5, track_id=1)
    pose = make_pose(track_id=1, visible=4, visibility=0.4)
    kept, kept_keypoints = verify_low_confidence_persons([detection], [pose], config)
    assert kept == [detection]
    assert kept_keypoints == [pose]


def test_pose_verification_drops_low_confidence_person_with_too_few_keypoints() -> None:
    config = PoseConfig(
        verify_low_confidence=True,
        verify_below_conf=0.65,
        min_visible_keypoints=4,
        min_keypoint_visibility=0.4,
    )
    low = person(confidence=0.5, track_id=1)
    high = person(confidence=0.9, track_id=2)
    low_pose = make_pose(track_id=1, visible=3, visibility=0.9)
    high_pose = make_pose(track_id=2, visible=17, visibility=0.9)

    kept, kept_keypoints = verify_low_confidence_persons(
        [low, high], [low_pose, high_pose], config
    )
    assert kept == [high]
    assert kept_keypoints == [high_pose]


def test_pose_verification_keeps_person_at_or_above_confidence_threshold() -> None:
    config = PoseConfig(verify_low_confidence=True, verify_below_conf=0.65)
    at_threshold = person(confidence=0.65, track_id=1)
    above = person(confidence=0.8, track_id=2)
    kept, kept_keypoints = verify_low_confidence_persons(
        [at_threshold, above], [], config
    )
    assert kept == [at_threshold, above]
    assert kept_keypoints == []


def test_pose_verification_drops_unmatched_and_low_visibility_poses() -> None:
    config = PoseConfig(
        verify_low_confidence=True,
        verify_below_conf=0.65,
        min_visible_keypoints=4,
        min_keypoint_visibility=0.4,
    )
    unmatched = person(confidence=0.4, track_id=None)
    dim = person(confidence=0.4, track_id=1)
    dim_pose = make_pose(track_id=1, visible=17, visibility=0.39)

    kept, kept_keypoints = verify_low_confidence_persons(
        [unmatched, dim], [dim_pose], config
    )
    assert kept == []
    assert kept_keypoints == []


def test_visible_keypoint_count_requires_coordinates() -> None:
    pose = make_pose(visible=17, visibility=0.9)
    assert visible_keypoint_count(pose, 0.4) == 17
    assert visible_keypoint_count(pose, 0.95) == 0
    assert visible_keypoint_count(None, 0.4) == 0
