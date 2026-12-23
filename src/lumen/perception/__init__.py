"""Perception contracts and backend factories."""

from lumen.perception.base import (
    Detector,
    PerceptionError,
    PhoneDetector,
    PoseEstimator,
    Tracker,
)
from lumen.perception.factory import (
    build_detector,
    build_person_checker,
    build_phone_detector,
    build_pose_estimator,
    build_ppe_detector,
    build_tracker,
)
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker, fake_keypoints
from lumen.perception.phone import PhoneConfirmationTracker, PhoneDetectionStage
from lumen.perception.pose import PoseObservation, YoloPoseEstimator, associate_poses
from lumen.perception.ppe import PPE_CLASSES, PpeDetectionStage
from lumen.perception.stitching import TrackStitcher
from lumen.perception.tracker import BotSortTracker, ByteTrackTracker

__all__ = [
    "BotSortTracker",
    "ByteTrackTracker",
    "Detector",
    "FakeDetector",
    "FakePose",
    "FakeTracker",
    "PPE_CLASSES",
    "PerceptionError",
    "PhoneConfirmationTracker",
    "PhoneDetectionStage",
    "PhoneDetector",
    "PoseEstimator",
    "PoseObservation",
    "PpeDetectionStage",
    "Tracker",
    "TrackStitcher",
    "YoloPoseEstimator",
    "associate_poses",
    "build_detector",
    "build_person_checker",
    "build_phone_detector",
    "build_pose_estimator",
    "build_ppe_detector",
    "build_tracker",
    "fake_keypoints",
]
