"""Translate configured stages and initialized backend metadata into rule capabilities."""

from __future__ import annotations

from lumen.config import AppConfig
from lumen.events.coverage import RuleCapabilities
from lumen.perception.base import Detector, PhoneDetector, PoseEstimator, Tracker
from lumen.perception.filters import PERSON_CLASS
from lumen.perception.phone import WRIST_KEYPOINT_NAMES, resolve_phone_mode


def configured_capabilities(
    config: AppConfig, *, has_phone_override: bool, has_ppe_override: bool
) -> RuleCapabilities:
    """Determine prerequisites that cannot be fixed by loading model weights."""
    perception = config.perception
    phone = perception.phone_detection
    ppe = perception.ppe
    main_classes = set(perception.detector.classes)
    dedicated = phone.model is not None or has_phone_override
    ppe_configured = ppe.enabled and (
        ppe.model is not None or ppe.backend == "fake" or has_ppe_override
    )
    return RuleCapabilities(
        person=PERSON_CLASS in main_classes,
        pose=perception.pose.enabled,
        wrists=perception.pose.enabled,
        phone_classes=tuple(
            name for name in phone.class_names if dedicated or name in main_classes
        ),
        ppe_classes=frozenset(ppe.class_names) if ppe_configured else frozenset(),
    )


def _classes(backend: object, *, crop: bool = False) -> frozenset[str]:
    reported = getattr(backend, "classes", ())
    if crop:
        reported = getattr(backend, "crop_classes", reported)
    return frozenset(reported)


def loaded_capabilities(
    config: AppConfig,
    detector: Detector,
    tracker: Tracker,
    pose: PoseEstimator | None,
    phone_detector: Detector | PhoneDetector | None,
    ppe_detector: Detector | PhoneDetector | None,
) -> tuple[RuleCapabilities, Detector | PhoneDetector | None]:
    """Resolve the usable stage routes and class vocabulary from actual backend metadata."""
    perception = config.perception
    phone = perception.phone_detection
    ppe = perception.ppe
    main_classes = _classes(detector) & set(perception.detector.classes)
    pose_visibility = getattr(pose, "keypoint_visibilities", {})
    pose_usable = any(value > 0 for value in pose_visibility.values())
    min_wrist = config.events.possible_phone_use.min_wrist_visibility
    wrists = any(
        value > 0 and value >= min_wrist and name in WRIST_KEYPOINT_NAMES
        for name, value in pose_visibility.items()
    )
    pose_config = perception.pose
    verification_supported = (
        not pose_config.verify_low_confidence
        or sum(value >= pose_config.min_keypoint_visibility for value in pose_visibility.values())
        >= pose_config.min_visible_keypoints
    )
    mode = resolve_phone_mode(phone.mode, pose_available=pose_usable)
    dedicated_classes = frozenset()
    if callable(getattr(phone_detector, "detect_phones", None)):
        dedicated_classes = _classes(phone_detector, crop=True).intersection(phone.class_names)
    if not dedicated_classes:
        phone_detector = None

    eligible_phones = main_classes | dedicated_classes
    if mode != "full_frame":
        source = phone_detector if phone_detector is not None else detector
        if not callable(getattr(source, "detect_phones", None)) or (
            mode == "hand_roi" and not wrists
        ):
            eligible_phones = frozenset()
        else:
            eligible_phones |= _classes(source, crop=True) & (
                set(phone.class_names)
                if phone_detector is not None
                else set(perception.detector.classes)
            )
    actual_ppe_classes = frozenset()
    if ppe.enabled and (
        callable(getattr(ppe_detector, "detect_phones", None))
        or callable(getattr(ppe_detector, "detect", None))
    ):
        actual_ppe_classes = _classes(
            ppe_detector, crop=callable(getattr(ppe_detector, "detect_phones", None))
        ).intersection(ppe.class_names)

    return (
        RuleCapabilities(
            person=PERSON_CLASS in main_classes,
            pose=pose_usable,
            wrists=wrists,
            phone_classes=tuple(name for name in phone.class_names if name in eligible_phones),
            ppe_classes=actual_ppe_classes,
            track_ids=getattr(tracker, "supports_track_ids", True),
            person_filter_supported=verification_supported,
        ),
        phone_detector,
    )
