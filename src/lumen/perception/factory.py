"""Backend factories. Configuration chooses the implementation; the pipeline sees Protocols."""

from __future__ import annotations

from lumen.config import (
    DetectorConfig,
    HalfPrecision,
    PersonCheckConfig,
    PhoneDetectionConfig,
    PoseConfig,
    PpeConfig,
    TrackerConfig,
)
from lumen.perception.base import Detector, PerceptionError, PoseEstimator, Tracker
from lumen.perception.detector import YoloDetector
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.perception.pose import YoloPoseEstimator
from lumen.perception.stitching import TrackStitcher
from lumen.perception.tracker import BotSortTracker, ByteTrackTracker


def build_detector(
    config: DetectorConfig, *, allowed_missing_classes: frozenset[str] = frozenset()
) -> Detector:
    """Create the configured detector backend."""
    if config.backend == "fake":
        return FakeDetector()
    if config.backend == "yolo":
        return YoloDetector(config, allowed_missing_classes=allowed_missing_classes)
    raise PerceptionError(f"unknown detector backend: {config.backend!r}")


def _build_aux_detector(
    *,
    role: str,
    model: str | None,
    backend_override: str | None,
    class_names: list[str],
    imgsz: int | None,
    device: str | None,
    half: HalfPrecision | None,
    detector_config: DetectorConfig,
) -> Detector | None:
    if model is None and backend_override != "fake":
        return None
    backend = backend_override or detector_config.backend
    if backend == "fake":
        return FakeDetector()
    if backend == "yolo":
        if model is None:  # pragma: no cover - guarded above
            raise PerceptionError(f"{role} model is required for yolo backend")
        derived = detector_config.model_copy(
            update={
                "backend": "yolo",
                "model": model,
                "classes": list(class_names),
                "imgsz": imgsz if imgsz is not None else detector_config.imgsz,
                "device": device if device is not None else detector_config.device,
                "half": half if half is not None else detector_config.half,
            }
        )
        return YoloDetector(derived, require_all_classes=False)
    raise PerceptionError(f"unknown {role} detector backend: {backend!r}")


def build_phone_detector(
    phone_config: PhoneDetectionConfig,
    detector_config: DetectorConfig,
) -> Detector | None:
    """Create an optional dedicated phone-only detector backend."""
    if phone_config.model is None:
        return None
    return _build_aux_detector(
        role="phone",
        model=phone_config.model,
        backend_override=phone_config.backend,
        class_names=phone_config.class_names,
        imgsz=phone_config.imgsz,
        device=phone_config.device,
        half=phone_config.half,
        detector_config=detector_config,
    )


def build_ppe_detector(
    ppe_config: PpeConfig,
    detector_config: DetectorConfig,
) -> Detector | None:
    """Create an optional PPE (helmet/vest) detector backend."""
    if not ppe_config.enabled:
        return None
    return _build_aux_detector(
        role="ppe",
        model=ppe_config.model,
        backend_override=ppe_config.backend,
        class_names=ppe_config.class_names,
        imgsz=ppe_config.imgsz,
        device=ppe_config.device,
        half=ppe_config.half,
        detector_config=detector_config,
    )


def build_person_checker(
    check_config: PersonCheckConfig,
    detector_config: DetectorConfig,
) -> Detector | None:
    """Create the optional independent detector that confirms new person tracks."""
    if not check_config.enabled:
        return None
    return _build_aux_detector(
        role="person check",
        model=check_config.model,
        backend_override=check_config.backend,
        class_names=["person"],
        imgsz=check_config.imgsz,
        device=check_config.device,
        half=check_config.half,
        detector_config=detector_config,
    )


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
