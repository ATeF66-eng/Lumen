"""Backend factories. Configuration chooses the implementation; the pipeline sees Protocols."""

from __future__ import annotations

from lumen.config import DetectorConfig, PoseConfig, TrackerConfig
from lumen.perception.base import Detector, PerceptionError, PoseEstimator, Tracker
from lumen.perception.detector import YoloDetector
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.perception.pose import YoloPoseEstimator
from lumen.perception.stitching import TrackStitcher
from lumen.perception.tracker import BotSortTracker, ByteTrackTracker


def build_detector(config: DetectorConfig) -> Detector:
    """Create the configured detector backend."""
    if config.backend == "fake":
        return FakeDetector()
    if config.backend == "yolo":
        return YoloDetector(config)
    raise PerceptionError(f"unknown detector backend: {config.backend!r}")


def build_tracker(config: TrackerConfig) -> Tracker:
    """Create the configured tracker backend and optional motion-only stitching."""
    if config.backend == "fake":
        tracker: Tracker = FakeTracker()
    elif config.backend == "bytetrack":
        tracker = ByteTrackTracker(config)
    elif config.backend == "botsort":
        tracker = BotSortTracker(config)
    else:
        raise PerceptionError(
            f"tracker backend {config.backend!r} is not implemented; "
            "use bytetrack, botsort, or fake"
        )
    if config.stitching.enabled:
        return TrackStitcher(tracker, config.stitching)
    return tracker


def build_pose_estimator(config: PoseConfig) -> PoseEstimator:
    """Create the configured pose backend."""
    if config.backend == "fake":
        return FakePose()
    if config.backend == "yolo":
        return YoloPoseEstimator(config)
    raise PerceptionError(f"unknown pose backend: {config.backend!r}")
