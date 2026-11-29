"""Sliding-window movement feature tests on deterministic synthetic poses."""

from __future__ import annotations

import math

import pytest

from lumen.config import FeatureConfig
from lumen.features import (
    FeatureExtractor,
    TrackSample,
    classify_posture,
    compute_movement_features,
)
from lumen.perception import fake_keypoints
from lumen.schemas import (
    COCO_KEYPOINT_NAMES,
    Detection,
    FrameResult,
    Keypoint,
    Keypoints,
    ModelInfo,
    Posture,
    TimestampSource,
)

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")
POSE_MODEL = ModelInfo(name="fake-pose", version="1.0", backend="fake", device="cpu")
BBOX = (10.0, 20.0, 50.0, 120.0)


def person(bbox: tuple[float, float, float, float], track_id: int = 1) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=0.9,
        track_id=track_id,
        model=MODEL,
    )


def sample(
    video_time_s: float,
    frame_index: int,
    bbox: tuple[float, float, float, float],
    keypoints: Keypoints | None,
) -> TrackSample:
    return TrackSample(
        video_time_s=video_time_s,
        frame_index=frame_index,
        timestamp=None,
        bbox=bbox,
        keypoints=keypoints,
    )


def moving_samples(
    *,
    visibility: float = 0.9,
    with_pose: bool = True,
) -> list[TrackSample]:
    samples: list[TrackSample] = []
    for index in range(3):
        bbox = (10.0 + index * 10.0, 20.0, 50.0 + index * 10.0, 120.0)
        keypoints = fake_keypoints(bbox, track_id=1, visibility=visibility) if with_pose else None
        samples.append(sample(index * 0.5, index, bbox, keypoints))
    return samples


def bent_leg_pose(bbox: tuple[float, float, float, float]) -> Keypoints:
    """Build a pose whose hip-knee-ankle angle is about 90 degrees on both sides."""
    standing = fake_keypoints(bbox, track_id=1)
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    center_x = (x1 + x2) / 2.0
    replacements = {
        "left_hip": (center_x - 0.10 * width, y1 + 0.50 * height),
        "right_hip": (center_x + 0.10 * width, y1 + 0.50 * height),
        "left_knee": (center_x - 0.20 * width, y1 + 0.50 * height),
        "right_knee": (center_x + 0.20 * width, y1 + 0.50 * height),
        "left_ankle": (center_x - 0.20 * width, y1 + 0.70 * height),
        "right_ankle": (center_x + 0.20 * width, y1 + 0.70 * height),
    }
    points = [
        Keypoint(
            name=point.name,
            x=replacements[point.name][0],
            y=replacements[point.name][1],
            visibility=point.visibility,
        )
        if point.name in replacements
        else point
        for point in standing.points
    ]
    return Keypoints(track_id=1, points=points, model=POSE_MODEL)


def features(samples: list[TrackSample], **config: object):
    return compute_movement_features(
        run_id="run-1",
        camera_id="cam01",
        track_id=1,
        samples=samples,
        config=FeatureConfig(**config),
        model_info=[MODEL, POSE_MODEL],
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
    )


def test_movement_features_are_deterministic_and_normalized() -> None:
    samples = moving_samples()
    first = features(samples)
    second = features(samples)

    assert first is not None and second is not None
    assert first.model_dump(exclude={"created_at"}) == second.model_dump(exclude={"created_at"})
    assert first.window_start_frame == 0
    assert first.window_end_frame == 2
    assert first.window_start_video_time_s == pytest.approx(0.0)
    assert first.window_end_video_time_s == pytest.approx(1.0)
    assert first.frame_count == 3
    assert first.pose_frame_count == 3
    assert first.person_height_px == pytest.approx(100.0)
    assert first.visibility_coverage == pytest.approx(0.9)
    assert first.centroid_speed_px_s == pytest.approx(20.0)
    assert first.normalized_centroid_speed == pytest.approx(0.2)
    assert first.normalized_keypoint_displacement == pytest.approx(0.2)
    assert first.posture is Posture.STANDING
    assert [model.name for model in first.model_info] == ["test-model", "fake-pose"]
    assert first.timestamp_source is TimestampSource.VIDEO_RELATIVE
    assert first.start_timestamp is None and first.end_timestamp is None


def test_low_visibility_keeps_keypoint_values_null_and_posture_unknown() -> None:
    record = features(moving_samples(visibility=0.1))

    assert record is not None
    assert record.pose_frame_count == 3
    assert record.visibility_coverage == pytest.approx(0.1)
    assert record.normalized_keypoint_displacement is None
    assert record.posture is Posture.UNKNOWN
    # Box-only movement remains a measured value, not a keypoint guess.
    assert record.centroid_speed_px_s == pytest.approx(20.0)


def test_missing_keypoints_do_not_fabricate_pose_values() -> None:
    record = features(moving_samples(with_pose=False))

    assert record is not None
    assert record.pose_frame_count == 0
    assert record.visibility_coverage is None
    assert record.normalized_keypoint_displacement is None
    assert record.posture is Posture.UNKNOWN


def test_too_few_samples_produce_no_window() -> None:
    assert features(moving_samples(), min_frames=4) is None


def test_bent_legs_classify_as_sitting() -> None:
    samples = [
        sample(index * 0.5, index, BBOX, bent_leg_pose(BBOX))
        for index in range(3)
    ]
    record = features(samples)

    assert record is not None
    assert record.posture is Posture.SITTING


def test_ambiguous_or_hidden_legs_stay_unknown() -> None:
    points = {point.name: point for point in fake_keypoints(BBOX, track_id=1).points}
    ambiguous = [
        Keypoint(
            name=name,
            x=point.x,
            y=point.y,
            visibility=0.0 if name.endswith(("hip", "knee", "ankle")) else point.visibility,
        )
        for name, point in points.items()
    ]
    pose = Keypoints(track_id=1, points=ambiguous, model=POSE_MODEL)
    assert classify_posture([sample(0.0, 0, BBOX, pose)], 0.5) is Posture.UNKNOWN


def make_frame(
    *,
    video_time_s: float,
    frame_index: int,
    bbox: tuple[float, float, float, float],
    keypoints: Keypoints | None,
    track_id: int = 1,
) -> FrameResult:
    return FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=frame_index,
        video_time_s=video_time_s,
        timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        detections=[person(bbox, track_id=track_id)],
        keypoints=[] if keypoints is None else [keypoints],
    )


def extractor(config: FeatureConfig) -> FeatureExtractor:
    return FeatureExtractor(
        run_id="run-1",
        camera_id="cam01",
        config=config,
        model_info=[MODEL, POSE_MODEL],
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
    )


def test_extractor_emits_deterministic_overlapping_windows() -> None:
    feature_extractor = extractor(
        FeatureConfig(enabled=True, window_s=1.0, stride_s=0.5, min_frames=2)
    )
    records = []
    for index in range(11):
        video_time_s = index * 0.2
        bbox = (10.0 + index * 2.0, 20.0, 50.0 + index * 2.0, 120.0)
        records.extend(
            feature_extractor.observe(
                make_frame(
                    video_time_s=video_time_s,
                    frame_index=index,
                    bbox=bbox,
                    keypoints=fake_keypoints(bbox, track_id=1),
                )
            )
        )
    records.extend(feature_extractor.finalize())

    assert len(records) == 3
    # Window bounds describe the samples actually used, so the overlapping window starts at 0.6.
    assert [record.window_start_video_time_s for record in records] == pytest.approx(
        [0.0, 0.6, 1.0]
    )
    assert [record.window_end_video_time_s for record in records] == pytest.approx(
        [0.8, 1.4, 1.8]
    )
    assert all(record.frame_count == 5 for record in records)
    assert all(record.track_id == 1 for record in records)
    assert all(record.posture is Posture.STANDING for record in records)
    assert all(record.centroid_speed_px_s == pytest.approx(10.0) for record in records)
    assert all(record.normalized_keypoint_displacement is not None for record in records)


def test_extractor_emits_a_trailing_window_at_end_of_stream() -> None:
    feature_extractor = extractor(
        FeatureConfig(enabled=True, window_s=1.0, stride_s=1.0, min_frames=2)
    )
    records = []
    for index in range(8):
        video_time_s = index * 0.2
        bbox = (10.0 + index * 2.0, 20.0, 50.0 + index * 2.0, 120.0)
        records.extend(
            feature_extractor.observe(
                make_frame(
                    video_time_s=video_time_s,
                    frame_index=index,
                    bbox=bbox,
                    keypoints=fake_keypoints(bbox, track_id=1),
                )
            )
        )
    records.extend(feature_extractor.finalize())

    assert len(records) == 2
    assert records[0].window_start_video_time_s == pytest.approx(0.0)
    assert records[0].window_end_video_time_s == pytest.approx(0.8)
    assert records[1].window_start_video_time_s == pytest.approx(1.0)
    assert records[1].window_end_video_time_s == pytest.approx(1.4)
    assert records[1].frame_count == 3


def test_keypoint_names_remain_coco17() -> None:
    keypoints = fake_keypoints(BBOX, track_id=1)
    assert [point.name for point in keypoints.points] == list(COCO_KEYPOINT_NAMES)
    assert all(not math.isnan(point.x or 0.0) for point in keypoints.points)
