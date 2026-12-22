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
    PhoneOwnerTracker,
    _Association,
    hand_roi_region,
    nearest_wrist_association,
    nms_detections,
    person_upper_region,
    phone_size_plausible,
    resolve_phone_mode,
    tile_regions,
    translate_detection,
    visible_wrists,
    wrist_associations,
)
from lumen.schemas import (
    COCO_KEYPOINT_NAMES,
    Detection,
    Keypoint,
    Keypoints,
    PhoneConfirmation,
)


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
        ("person_upper", True, "person_upper"),
        ("person_upper", False, "person_upper"),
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


def test_per_track_confirmation_avoids_left_right_wrist_split() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    person = _tracked_person()
    pose = fake_keypoints(person.bbox, track_id=1)
    left_wrist = next(pt for pt in pose.points if pt.name == "left_wrist")
    right_wrist = next(pt for pt in pose.points if pt.name == "right_wrist")
    assert left_wrist.x is not None and left_wrist.y is not None
    assert right_wrist.x is not None and right_wrist.y is not None

    near_left = phone(
        (left_wrist.x - 4, left_wrist.y - 4, left_wrist.x + 4, left_wrist.y + 4),
        confidence=0.8,
    )
    near_right = phone(
        (right_wrist.x - 4, right_wrist.y - 4, right_wrist.x + 4, right_wrist.y + 4),
        confidence=0.8,
    )
    detector = FakeDetector(
        phone_targets={0: [near_left], 1: [near_right], 2: [near_left]}
    )
    stage = _stage(
        detector,
        PhoneDetectionConfig(
            mode="tiled",
            confirmation_hits=3,
            confirmation_window=5,
            confirm_per_track=True,
        ),
    )

    confirmed = []
    for idx in range(3):
        dets, _ = stage.process(
            frame=frame,
            detections=[person],
            keypoints=[pose],
            frame_index=idx,
            camera_id="cam01",
        )
        confirmed.append([d for d in dets if d.class_name == "cell phone"][0].phone_confirmation)

    assert confirmed[0] is None
    assert confirmed[1] is None
    assert confirmed[2] is not None
    assert confirmed[2].person_track_id == 1
    assert confirmed[2].wrist == "left"
    assert confirmed[2].hits == 3


def test_overlapping_hand_rois_merge_into_single_pass_with_min_roi_px() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    person = _tracked_person()
    pose = fake_keypoints(person.bbox, track_id=1)
    # Put both wrists close together so min_roi_px=128 crops overlap completely.
    points = [
        pt.model_copy(update={"x": 120.0, "y": 90.0, "visibility": 0.9})
        if "wrist" in pt.name
        else pt
        for pt in pose.points
    ]
    pose = pose.model_copy(update={"points": points})
    calls: list[tuple[int, int]] = []

    class _CountingPhoneDetector:
        def detect_phones(self, crop: np.ndarray, **kwargs: object) -> list[Detection]:
            del kwargs
            calls.append((crop.shape[1], crop.shape[0]))
            return []

    stage = PhoneDetectionStage(
        config=PhoneDetectionConfig(
            mode="hand_roi",
            roi_factor=0.35,
            min_roi_px=128,
            merge_overlapping_rois=True,
        ),
        detector=FakeDetector(),
        detector_config=DetectorConfig(),
        phone_classes=("phone",),
        pose_available=True,
        wrist_distance_person_heights=0.35,
        min_wrist_visibility=0.5,
        phone_detector=_CountingPhoneDetector(),
    )

    stage.process(
        frame=frame,
        detections=[person],
        keypoints=[pose],
        frame_index=0,
        camera_id="cam01",
    )

    assert len(calls) == 1
    assert calls[0] == (128, 128)


def test_person_upper_region_crops_head_torso_and_padded_arms() -> None:
    region = person_upper_region(
        (100.0, 40.0, 200.0, 240.0),
        height_fraction=0.75,
        pad_x=0.15,
        frame_size=(640, 480),
        min_size_px=0,
    )
    assert region == (85, 40, 215, 190)

    padded = person_upper_region(
        (100.0, 40.0, 140.0, 120.0),
        height_fraction=0.75,
        pad_x=0.15,
        frame_size=(640, 480),
        min_size_px=128,
    )
    assert padded is not None
    assert padded[2] - padded[0] >= 128
    assert padded[3] - padded[1] >= 128


def test_person_upper_stage_runs_one_crop_per_tracked_person_and_confirms() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    person = _tracked_person()
    pose = fake_keypoints(person.bbox, track_id=1)
    detector = FakeDetector(
        phone_targets={idx: [phone((128.0, 98.0, 138.0, 108.0), confidence=0.8)] for idx in range(3)}
    )
    stage = _stage(
        detector,
        PhoneDetectionConfig(
            mode="person_upper",
            min_roi_px=0,
            confirmation_hits=3,
            confirmation_window=5,
        ),
    )

    confirmed = None
    for idx in range(3):
        detections, elapsed_ms = stage.process(
            frame=frame,
            detections=[person],
            keypoints=[pose],
            frame_index=idx,
            camera_id="cam01",
        )
        assert elapsed_ms is not None
        phones_found = [d for d in detections if d.class_name == "cell phone"]
        assert len(phones_found) == 1
        confirmed = phones_found[0].phone_confirmation

    assert confirmed is not None
    assert confirmed.mode == "person_upper"
    assert confirmed.person_track_id == 1
    assert confirmed.hits == 3


def _reach(track_id: int, center_distance: float) -> _Association:
    return _Association(
        person=Detection(
            class_name="person",
            class_id=0,
            confidence=0.9,
            bbox=(0.0, 0.0, 100.0, 200.0),
            track_id=track_id,
            model=FAKE_DETECTOR_MODEL,
        ),
        wrist="left",
        distance_px=0.0,
        normalized_distance=0.0,
        center_distance=center_distance,
    )


def _owner(tracker: PhoneOwnerTracker, *options: _Association, x: float = 50.0) -> int | None:
    selected = tracker.assign([(x, 50.0, x + 10.0, 60.0)], [list(options)])[0]
    return None if selected is None else selected.person.track_id


def test_touching_wrists_are_ranked_by_phone_center_not_track_number() -> None:
    people = [_reach(track, 0.0).person for track in (1, 2)]
    poses = {
        track: Keypoints(
            track_id=track,
            points=[
                Keypoint(name=name, x=x, y=55.0, visibility=0.9 if name == "left_wrist" else 0.0)
                for name in COCO_KEYPOINT_NAMES
            ],
            model=FAKE_DETECTOR_MODEL,
        )
        for track, x in ((1, 59.0), (2, 54.0))
    }
    result = wrist_associations(
        (50.0, 50.0, 60.0, 60.0),
        people,
        poses,
        min_visibility=0.5,
        max_distance_person_heights=0.35,
    )
    assert [item.person.track_id for item in result] == [2, 1]


def test_phone_owner_survives_jitter_and_missed_detections() -> None:
    tracker = PhoneOwnerTracker(memory_frames=3, switch_frames=3)
    assert _owner(tracker, _reach(2, 0.02), _reach(1, 0.04)) == 2
    assert _owner(tracker, _reach(1, 0.02), _reach(2, 0.05)) == 2
    for _ in range(3):
        tracker.assign([], [])
    assert _owner(tracker, _reach(1, 0.02), _reach(2, 0.05)) == 2
    for _ in range(4):
        tracker.assign([], [])
    assert _owner(tracker, _reach(1, 0.02), _reach(2, 0.05)) == 1


def test_neighbor_hand_nearby_does_not_take_a_phone_still_in_the_owners_hand() -> None:
    tracker = PhoneOwnerTracker(memory_frames=3, switch_frames=3)
    assert _owner(tracker, _reach(2, 0.04), _reach(1, 0.06)) == 2
    assert {_owner(tracker, _reach(1, 0.02), _reach(2, 0.12)) for _ in range(10)} == {2}


def test_phone_owner_changes_only_after_a_sustained_handover() -> None:
    tracker = PhoneOwnerTracker(memory_frames=3, switch_frames=3)
    assert _owner(tracker, _reach(2, 0.02)) == 2
    closer = (_reach(1, 0.01), _reach(2, 0.20))
    assert [_owner(tracker, *closer) for _ in range(3)] == [2, 2, 1]


def test_hidden_owner_wrist_does_not_give_the_phone_to_a_neighbor() -> None:
    tracker = PhoneOwnerTracker(memory_frames=3, switch_frames=3)
    assert _owner(tracker, _reach(2, 0.02)) == 2
    assert _owner(tracker, _reach(1, 0.10)) is None
    assert _owner(tracker, _reach(2, 0.02), _reach(1, 0.10)) == 2
    assert [_owner(tracker, _reach(1, 0.10)) for _ in range(3)] == [None, None, 1]


def test_two_phones_keep_separate_owners_and_a_distant_phone_is_new() -> None:
    tracker = PhoneOwnerTracker(memory_frames=3, switch_frames=3)
    boxes = [(50.0, 50.0, 60.0, 60.0), (150.0, 50.0, 160.0, 60.0)]
    first = tracker.assign(boxes, [[_reach(1, 0.0)], [_reach(2, 0.0)]])
    second = tracker.assign(boxes[::-1], [[_reach(2, 0.0)], [_reach(1, 0.0)]])
    assert [item.person.track_id for item in first if item] == [1, 2]
    assert [item.person.track_id for item in second if item] == [2, 1]
    assert _owner(tracker, _reach(3, 0.0), x=400.0) == 3
