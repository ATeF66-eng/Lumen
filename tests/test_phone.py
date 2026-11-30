"""Unit tests for phone tiling, ROI mapping, NMS, size plausibility, and confirmation."""

from __future__ import annotations

import numpy as np
import pytest

from lumen.config import DetectorConfig, PerceptionConfig, PhoneDetectionConfig, PoseConfig
from lumen.perception.base import PerceptionError
from lumen.perception.fake import FAKE_DETECTOR_MODEL, FakeDetector, fake_keypoints
from lumen.perception.phone import (
    PhoneConfirmationTracker,
    PhoneDetectionStage,
    hand_roi_region,
    nearest_wrist_association,
    nms_detections,
    phone_size_plausible,
    resolve_phone_mode,
    tile_regions,
    translate_detection,
    visible_wrists,
)
from lumen.schemas import Detection, PhoneConfirmation


def phone(
    bbox: tuple[float, float, float, float],
    confidence: float = 0.8,
) -> Detection:
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=bbox,
        confidence=confidence,
        model=FAKE_DETECTOR_MODEL,
    )


def test_tile_regions_cover_the_frame_and_flush_the_far_edge() -> None:
    regions = tile_regions(1000, 600, tile_size=400, overlap=0.25)

    assert regions[0] == (0, 0, 400, 400)
    assert all(region[2] - region[0] == 400 for region in regions)
    assert all(region[3] - region[1] == 400 for region in regions)
    assert (600, 200, 1000, 600) in regions
    assert len({region[0] for region in regions}) == 3


def test_tile_size_larger_than_frame_yields_one_full_region() -> None:
    assert tile_regions(320, 240, tile_size=640, overlap=0.2) == [(0, 0, 320, 240)]
    assert tile_regions(0, 240, tile_size=640, overlap=0.2) == []


@pytest.mark.parametrize("overlap", [-0.1, 1.0, 2.0])
def test_tile_regions_reject_invalid_overlap(overlap: float) -> None:
    with pytest.raises(ValueError):
        tile_regions(320, 240, tile_size=160, overlap=overlap)


def test_hand_roi_is_a_square_scaled_by_person_height() -> None:
    pose = fake_keypoints((10.0, 10.0, 50.0, 110.0), track_id=1)
    wrist = next(point for point in pose.points if point.name == "right_wrist")
    assert wrist.x is not None and wrist.y is not None

    region = hand_roi_region(
        (10.0, 10.0, 50.0, 110.0),
        wrist,
        roi_factor=0.35,
        frame_size=(320, 240),
    )

    assert region == (22, 47, 58, 83)
    assert region[2] - region[0] == 36
    assert region[3] - region[1] == 36


def test_hand_roi_clips_to_the_frame_and_rejects_degenerate_people() -> None:
    pose = fake_keypoints((0.0, 0.0, 40.0, 100.0), track_id=1)
    wrist = next(point for point in pose.points if point.name == "left_wrist")
    wrist = wrist.model_copy(update={"x": 2.0, "y": 3.0})

    assert hand_roi_region(
        (0.0, 0.0, 40.0, 100.0),
        wrist,
        roi_factor=0.35,
        frame_size=(320, 240),
    ) == (0, 0, 20, 21)
    assert (
        hand_roi_region(
            (0.0, 10.0, 40.0, 10.0),
            wrist,
            roi_factor=0.35,
            frame_size=(320, 240),
        )
        is None
    )


def test_visible_wrists_use_the_visibility_threshold() -> None:
    pose = fake_keypoints((10.0, 10.0, 50.0, 110.0), track_id=1)
    points = [
        point.model_copy(update={"visibility": 0.0})
        if point.name == "left_wrist"
        else point
        for point in pose.points
    ]
    pose = pose.model_copy(update={"points": points})

    assert [side for side, _ in visible_wrists(pose, min_visibility=0.5)] == ["right"]
    assert visible_wrists(None, min_visibility=0.5) == []


def test_translate_detection_maps_to_native_and_clears_crop_metadata() -> None:
    confirmation = PhoneConfirmation(
        mode="hand_roi",
        person_track_id=1,
        wrist="right",
        hits=3,
        window=5,
    )
    detection = phone((10.0, 20.0, 30.0, 40.0)).model_copy(
        update={"track_id": 9, "phone_confirmation": confirmation}
    )

    translated = translate_detection(detection, (100, 50, 200, 150))

    assert translated is not None
    assert translated.bbox == (110.0, 70.0, 130.0, 90.0)
    assert translated.track_id is None
    assert translated.phone_confirmation is None


def test_nms_keeps_the_highest_confidence_duplicate_and_disjoint_boxes() -> None:
    kept = nms_detections(
        [
            phone((10.0, 10.0, 30.0, 30.0), confidence=0.8),
            phone((11.0, 11.0, 29.0, 29.0), confidence=0.9),
            phone((100.0, 100.0, 120.0, 120.0), confidence=0.7),
        ],
        iou_threshold=0.5,
    )

    assert [detection.confidence for detection in kept] == pytest.approx([0.9, 0.7])


def test_phone_size_plausibility_is_inclusive_at_both_bounds() -> None:
    person = (0.0, 0.0, 40.0, 100.0)

    assert phone_size_plausible(
        (0.0, 0.0, 5.0, 2.0),
        person,
        min_height_ratio=0.02,
        max_height_ratio=0.4,
    )
    assert phone_size_plausible(
        (0.0, 0.0, 5.0, 40.0),
        person,
        min_height_ratio=0.02,
        max_height_ratio=0.4,
    )
    assert not phone_size_plausible(
        (0.0, 0.0, 5.0, 1.0),
        person,
        min_height_ratio=0.02,
        max_height_ratio=0.4,
    )
    assert not phone_size_plausible(
        (0.0, 0.0, 5.0, 41.0),
        person,
        min_height_ratio=0.02,
        max_height_ratio=0.4,
    )


def test_nearest_wrist_association_respects_distance_and_visibility() -> None:
    person = Detection(
        class_id=0,
        class_name="person",
        bbox=(100.0, 50.0, 140.0, 150.0),
        confidence=0.9,
        track_id=1,
        model=FAKE_DETECTOR_MODEL,
    )
    poses = {(1): fake_keypoints((100.0, 50.0, 140.0, 150.0), track_id=1)}

    association = nearest_wrist_association(
        (128.0, 98.0, 138.0, 108.0),
        [person],
        poses,
        min_visibility=0.5,
        max_distance_person_heights=0.35,
    )
    assert association is not None
    assert association.person.track_id == 1
    assert association.wrist == "right"

    assert (
        nearest_wrist_association(
            (300.0, 98.0, 310.0, 108.0),
            [person],
            poses,
            min_visibility=0.5,
            max_distance_person_heights=0.35,
        )
        is None
    )


def test_confirmation_requires_n_hits_and_ages_out_misses() -> None:
    tracker = PhoneConfirmationTracker(hits=3, window=5)
    key = (1, "right")

    assert tracker.update({key: True}) == {}
    assert tracker.update({key: True}) == {}
    assert tracker.update({key: True}) == {key: 3}
    assert tracker.update({key: False}) == {key: 3}
    assert tracker.update({key: False}) == {key: 3}
    assert tracker.update({key: False}) == {}


def test_confirmation_below_n_never_confirms() -> None:
    tracker = PhoneConfirmationTracker(hits=3, window=5)
    key = (1, "left")

    assert tracker.update({key: True}) == {}
    assert tracker.update({key: True}) == {}
    assert tracker.update({key: False}) == {}
    assert tracker.update({key: False}) == {}
    assert tracker.update({key: False}) == {}


def test_confirmation_resets_when_a_track_or_wrist_disappears() -> None:
    tracker = PhoneConfirmationTracker(hits=3, window=5)
    key = (1, "right")

    for _ in range(3):
        tracker.update({key: True})
    assert tracker.update({key: True}) == {key: 4}

    assert tracker.update({}) == {}
    assert tracker.update({key: True}) == {}
    assert tracker.update({key: True}) == {}
    assert tracker.update({key: True}) == {key: 3}


def test_confirmation_tracks_are_independent() -> None:
    tracker = PhoneConfirmationTracker(hits=2, window=3)
    first = (1, "left")
    second = (2, "right")

    assert tracker.update({first: True, second: False}) == {}
    assert tracker.update({first: True, second: True}) == {first: 2}
    assert tracker.update({first: False, second: True}) == {first: 2, second: 2}


@pytest.mark.parametrize(
    ("mode", "pose_available", "expected"),
    [
        ("full_frame", True, "full_frame"),
        ("tiled", True, "tiled"),
        ("hand_roi", True, "hand_roi"),
        ("auto", True, "hand_roi"),
        ("auto", False, "tiled"),
    ],
)
def test_resolve_phone_mode(mode: str, pose_available: bool, expected: str) -> None:
    assert resolve_phone_mode(mode, pose_available=pose_available) == expected


def test_phone_detection_config_rejects_impossible_confirmation_and_size_ranges() -> None:
    with pytest.raises(ValueError, match="confirmation_hits"):
        PhoneDetectionConfig(confirmation_hits=6, confirmation_window=5)
    with pytest.raises(ValueError, match="min_phone_height_ratio"):
        PhoneDetectionConfig(
            min_phone_height_ratio=0.5,
            max_phone_height_ratio=0.4,
        )


def test_hand_roi_mode_requires_pose() -> None:
    with pytest.raises(ValueError, match="requires pose"):
        PerceptionConfig(
            pose=PoseConfig(enabled=False),
            phone_detection=PhoneDetectionConfig(mode="hand_roi"),
        )


def test_phone_only_modes_require_a_configured_phone_class() -> None:
    with pytest.raises(ValueError, match="class_names"):
        PerceptionConfig(
            detector=DetectorConfig(classes=["person"]),
            phone_detection=PhoneDetectionConfig(mode="tiled"),
        )


def _tracked_person() -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=(100.0, 50.0, 140.0, 150.0),
        confidence=0.9,
        track_id=1,
        model=FAKE_DETECTOR_MODEL,
    )


def _stage(
    detector: FakeDetector,
    config: PhoneDetectionConfig,
) -> PhoneDetectionStage:
    return PhoneDetectionStage(
        config=config,
        detector=detector,
        detector_config=DetectorConfig(),
        phone_classes=("cell phone",),
        pose_available=True,
        wrist_distance_person_heights=0.35,
        min_wrist_visibility=0.5,
    )


@pytest.mark.parametrize(
    ("threshold", "expected_count"),
    [(0.1, 1), (0.15, 1), (0.2, 0)],
)
def test_hand_roi_uses_the_configured_lower_confidence(
    threshold: float,
    expected_count: int,
) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    person = _tracked_person()
    pose = fake_keypoints(person.bbox, track_id=1)
    detector = FakeDetector(
        phone_targets={0: [phone((128.0, 98.0, 138.0, 108.0), confidence=0.18)]}
    )
    stage = _stage(
        detector,
        PhoneDetectionConfig(mode="hand_roi", hand_roi_confidence=threshold),
    )

    detections, elapsed_ms = stage.process(
        frame=frame,
        detections=[person],
        keypoints=[pose],
        frame_index=0,
        camera_id="cam01",
    )

    assert len([item for item in detections if item.class_name == "cell phone"]) == expected_count
    assert elapsed_ms is not None


def test_implausible_phone_size_never_confirms() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    person = _tracked_person()
    pose = fake_keypoints(person.bbox, track_id=1)
    tall_phone = phone((120.0, 90.0, 140.0, 150.0), confidence=0.8)
    detector = FakeDetector(phone_targets={index: [tall_phone] for index in range(3)})
    stage = _stage(detector, PhoneDetectionConfig(mode="tiled"))

    for frame_index in range(3):
        detections, _ = stage.process(
            frame=frame,
            detections=[person],
            keypoints=[pose],
            frame_index=frame_index,
            camera_id="cam01",
        )
        phones = [item for item in detections if item.class_name == "cell phone"]
        assert len(phones) == 1
        assert phones[0].phone_confirmation is None


class _DetectorWithoutPhonePass:
    """A detector that only implements the main detection boundary."""

    model_info = FAKE_DETECTOR_MODEL

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        del frame, frame_index, camera_id
        return []


def test_phone_only_modes_require_a_detector_phone_pass() -> None:
    with pytest.raises(PerceptionError, match="detect_phones"):
        PhoneDetectionStage(
            config=PhoneDetectionConfig(mode="tiled"),
            detector=_DetectorWithoutPhonePass(),  # type: ignore[arg-type]
            detector_config=DetectorConfig(),
            phone_classes=("cell phone",),
            pose_available=True,
            wrist_distance_person_heights=0.35,
            min_wrist_visibility=0.5,
        )
