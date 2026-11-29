"""Pose protocol, deterministic fake pose, and track association tests."""

from __future__ import annotations

import numpy as np
import pytest

from lumen.config import PoseConfig
from lumen.perception import (
    FakePose,
    PoseEstimator,
    PoseObservation,
    associate_poses,
    build_pose_estimator,
    fake_keypoints,
)
from lumen.perception.pose import _keypoint
from lumen.schemas import COCO_KEYPOINT_NAMES, Detection, ModelInfo

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")


def person(bbox: tuple[float, float, float, float], track_id: int | None = 1) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=0.9,
        track_id=track_id,
        model=MODEL,
    )


def phone(bbox: tuple[float, float, float, float]) -> Detection:
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=bbox,
        confidence=0.8,
        track_id=None,
        model=MODEL,
    )


def pose_points(bbox: tuple[float, float, float, float]) -> tuple:
    return tuple(fake_keypoints(bbox, track_id=1).points)


def test_fake_keypoints_are_coco17_and_deterministic() -> None:
    first = fake_keypoints((10.0, 20.0, 50.0, 120.0), track_id=7)
    second = fake_keypoints((10.0, 20.0, 50.0, 120.0), track_id=7)

    assert first.track_id == 7
    assert [point.name for point in first.points] == list(COCO_KEYPOINT_NAMES)
    assert all(point.visibility == pytest.approx(0.95) for point in first.points)
    assert first.model.name == "fake-pose"
    assert first.model_dump() == second.model_dump()


def test_fake_pose_returns_one_pose_per_tracked_person() -> None:
    estimator = FakePose()
    assert isinstance(estimator, PoseEstimator)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        person((10.0, 20.0, 50.0, 120.0), track_id=1),
        person((100.0, 20.0, 140.0, 120.0), track_id=2),
        person((200.0, 20.0, 240.0, 120.0), track_id=None),
        phone((20.0, 30.0, 30.0, 40.0)),
    ]

    poses = estimator.estimate(
        frame,
        detections=detections,
        frame_index=0,
        camera_id="cam01",
    )

    assert [pose.track_id for pose in poses] == [1, 2]
    assert all(len(pose.points) == 17 for pose in poses)


def test_fake_pose_script_is_frame_specific_and_copied() -> None:
    scripted = fake_keypoints((0.0, 0.0, 10.0, 20.0), track_id=9)
    estimator = FakePose({3: [scripted]})
    frame = np.zeros((20, 10, 3), dtype=np.uint8)

    assert estimator.estimate(frame, detections=[], frame_index=0, camera_id="c") == []
    result = estimator.estimate(frame, detections=[], frame_index=3, camera_id="c")
    assert result[0].track_id == 9
    assert result[0] is not scripted


def test_associate_poses_matches_by_iou_and_keeps_track_ids() -> None:
    detections = [
        person((0.0, 0.0, 100.0, 200.0), track_id=1),
        person((200.0, 0.0, 300.0, 200.0), track_id=2),
    ]
    poses = [
        PoseObservation(bbox=(5.0, 0.0, 105.0, 200.0), points=pose_points((5.0, 0.0, 105.0, 200.0))),
        PoseObservation(
            bbox=(195.0, 0.0, 295.0, 200.0),
            points=pose_points((195.0, 0.0, 295.0, 200.0)),
        ),
    ]

    associated = associate_poses(detections, poses, model=MODEL, min_iou=0.3)

    assert [entry.track_id for entry in associated] == [1, 2]
    assert all(entry.model == MODEL for entry in associated)
    assert all(len(entry.points) == 17 for entry in associated)


def test_associate_poses_ignores_unmatched_and_untracked_people() -> None:
    detections = [
        person((0.0, 0.0, 100.0, 200.0), track_id=1),
        person((500.0, 0.0, 600.0, 200.0), track_id=None),
        phone((20.0, 30.0, 30.0, 40.0)),
    ]
    poses = [
        PoseObservation(bbox=(300.0, 0.0, 400.0, 200.0), points=pose_points((300.0, 0.0, 400.0, 200.0))),
    ]

    assert associate_poses(detections, poses, model=MODEL, min_iou=0.3) == []
    with pytest.raises(ValueError, match="min_iou"):
        associate_poses(detections, poses, model=MODEL, min_iou=2.0)


def test_factory_builds_the_fake_pose_backend() -> None:
    estimator = build_pose_estimator(PoseConfig(backend="fake"))
    assert isinstance(estimator, FakePose)
    assert estimator.model_info.name == "fake-pose"


def test_keypoint_helper_turns_missing_values_into_explicit_nulls() -> None:
    visible = _keypoint("nose", 10.0, 20.0, 0.9)
    assert visible.x == 10.0
    assert visible.visibility == pytest.approx(0.9)

    for x, y, confidence in (
        (float("nan"), 20.0, 0.9),
        (10.0, float("inf"), 0.9),
        (10.0, 20.0, 0.0),
        (10.0, 20.0, float("nan")),
    ):
        missing = _keypoint("nose", x, y, confidence)
        assert missing.x is None
        assert missing.y is None
        assert missing.visibility == 0.0
