"""Configuration loading, validation, and environment settings.

YAML configuration is strict: unknown keys fail validation instead of being ignored. Referenced
zones and workstation files are resolved relative to the configuration file, validated, and
included in a deterministic configuration hash used by run manifests.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict
from shapely.geometry import Polygon
from sqlalchemy.engine import make_url

from lumen.context.telemetry import TelemetryError, read_machine_telemetry_file
from lumen.context.zones import ZoneError, validate_zones_file
from lumen.schemas import (
    SCHEMA_VERSION,
    CameraMetadata,
    EventType,
    MachineTelemetryFile,
    SchemaVersion,
    WorkstationProfile,
    ZonesFile,
)


class ConfigError(ValueError):
    """Raised when a configuration file or referenced context file is invalid."""


HalfPrecision = bool | Literal["auto"]


def _validate_device_str(value: str) -> str:
    if value == "auto":
        return value
    if not re.fullmatch(r"(cpu|mps|cuda(:\d+)?)", value):
        raise ValueError("device must be auto, cpu, mps, cuda, or cuda:N")
    return value


def _normalize_half(value: Any) -> Any:
    """Normalize the tri-state ``half`` setting to ``auto``, ``True``, or ``False``.

    YAML unquoted ``true``/``false`` arrive as booleans, while quoted or CLI-style values arrive
    as strings. Rejecting every other value keeps the setting explicit instead of relying on
    Python truthiness.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "auto":
            return "auto"
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise ValueError("half must be auto, true, or false")


def is_loopback_host(host: str | None) -> bool:
    """Return true only for ``localhost`` or an IP literal in a loopback range.

    This is a *configuration / request-peer* check, never proof that an ASGI
    server actually bound to a loopback interface.
    """
    if host is None:
        return False
    normalized = str(host).strip().lower()
    if not normalized:
        return False
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestionConfig(_ConfigModel):
    """Video sampling and inference-resize settings."""

    target_fps: float = Field(default=5.0, gt=0.0, le=120.0)
    max_inference_width: int = Field(default=1280, ge=0)


class DetectorConfig(_ConfigModel):
    """Object detector settings. The backend is swappable behind a Protocol.

    ``person_confidence`` and ``phone_confidence`` override ``confidence`` for one class. All
    person-plausibility filters are opt-in and run on native-pixel boxes before tracking. Aspect
    ratio is ``bbox_width / bbox_height``. Ignore regions drop person detections whose bottom-center
    foot point lies inside the polygon, including its boundary. Non-person detections are never
    changed by these filters.

    ``edge_min_confidence`` is opt-in. When set, person boxes that touch or lie within
    ``edge_margin_px`` native pixels of a frame border are dropped below that confidence.
    ``merge_nested_persons`` keeps one box when two describe the same partly hidden person.
    """

    backend: Literal["yolo", "fake"] = "yolo"
    model: str = "yolo11n.pt"
    classes: list[str] = Field(default_factory=lambda: ["person", "cell phone"], min_length=1)
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    person_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    phone_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, ge=32)
    device: str = "auto"
    half: HalfPrecision = "auto"
    max_det: int = Field(default=100, ge=1)
    min_box_height_px: float = Field(default=0.0, ge=0.0)
    min_box_area_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    min_aspect_ratio: float = Field(default=0.0, ge=0.0)
    max_aspect_ratio: float = Field(default=0.0, ge=0.0)
    ignore_regions: list[list[tuple[float, float]]] = Field(default_factory=list)
    edge_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    edge_margin_px: int = Field(default=8, ge=0)
    merge_nested_persons: bool = False

    @field_validator("classes")
    @classmethod
    def _unique_classes(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("classes must be unique")
        return value

    @field_validator("ignore_regions")
    @classmethod
    def _valid_ignore_regions(
        cls, value: list[list[tuple[float, float]]]
    ) -> list[list[tuple[float, float]]]:
        for index, points in enumerate(value):
            if len(points) < 3:
                raise ValueError(f"ignore_regions[{index}] must have at least 3 points")
            if any(not math.isfinite(coord) for point in points for coord in point):
                raise ValueError(f"ignore_regions[{index}] coordinates must be finite")
            polygon = Polygon(points)
            if not polygon.is_valid or polygon.area <= 0.0:
                raise ValueError(f"ignore_regions[{index}] must be a valid non-degenerate polygon")
        return value

    @model_validator(mode="after")
    def _aspect_ratio_bounds(self) -> DetectorConfig:
        if (
            self.min_aspect_ratio > 0.0
            and self.max_aspect_ratio > 0.0
            and self.min_aspect_ratio > self.max_aspect_ratio
        ):
            raise ValueError("min_aspect_ratio must not exceed max_aspect_ratio")
        return self

    @field_validator("device")
    @classmethod
    def _valid_device(cls, value: str) -> str:
        return _validate_device_str(value)

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)


class PhoneDetectionConfig(_ConfigModel):
    """Phone-only detection passes, confirmation, and plausibility settings.

    ``full_frame`` keeps the existing detector path unless ``model`` is set to a dedicated
    phone-only checkpoint. ``tiled``, ``hand_roi``, and ``person_upper`` run after person
    tracking; ``hand_roi`` additionally requires pose so wrist locations are available, while
    ``person_upper`` crops each tracked person's upper torso, head, and hands for full context.
    ``auto`` resolves to hand ROI when pose is enabled and tiled otherwise. Crops are memory-only
    and are never written to disk. ``every_n_frames`` applies to the phone-only passes, not
    full-frame on the main detector.
    """

    filter_upper_body_lookalikes: bool = False
    mode: Literal["full_frame", "tiled", "hand_roi", "person_upper", "auto"] = "full_frame"
    model: str | None = None
    backend: Literal["yolo", "fake"] | None = None
    imgsz: int | None = Field(default=None, ge=32)
    device: str | None = None
    half: HalfPrecision | None = None
    class_names: list[str] = Field(
        default_factory=lambda: ["cell phone", "phone"],
        min_length=1,
    )
    tile_size: int = Field(default=640, ge=32)
    overlap: float = Field(default=0.2, ge=0.0, lt=1.0)
    every_n_frames: int = Field(default=1, ge=1)
    roi_factor: float = Field(default=0.35, gt=0.0, le=2.0)
    min_roi_px: int = Field(default=128, ge=0)
    upper_body_height_fraction: float = Field(default=0.75, gt=0.0, le=1.0)
    upper_body_pad_x: float = Field(default=0.15, ge=0.0, le=1.0)
    merge_overlapping_rois: bool = True
    confirm_per_track: bool = True
    hand_roi_confidence: float = Field(default=0.20, ge=0.0, le=1.0)
    confirmation_hits: int = Field(default=3, ge=1)
    confirmation_window: int = Field(default=5, ge=1)
    owner_memory_frames: int = Field(default=30, ge=0)
    min_phone_height_ratio: float = Field(default=0.02, gt=0.0, le=1.0)
    max_phone_height_ratio: float = Field(default=0.40, gt=0.0, le=1.0)
    nms_iou: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("device")
    @classmethod
    def _valid_device(cls, value: str | None) -> str | None:
        return _validate_device_str(value) if value is not None else None

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)

    @field_validator("class_names")
    @classmethod
    def _unique_class_names(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("class_names must be unique")
        return value

    @model_validator(mode="after")
    def _confirmation_and_size_bounds(self) -> PhoneDetectionConfig:
        if self.confirmation_hits > self.confirmation_window:
            raise ValueError("confirmation_hits must not exceed confirmation_window")
        if self.min_phone_height_ratio > self.max_phone_height_ratio:
            raise ValueError(
                "min_phone_height_ratio must not exceed max_phone_height_ratio"
            )
        return self


class TrackStitchingConfig(_ConfigModel):
    """Motion-only tracklet stitching settings.

    Stitching never uses appearance embeddings. It joins a lost track to a new track only when
    the gap, constant-velocity predicted position, and box size all fit. The feature is off by
    default and is scoped to one tracker instance, so it cannot merge tracks across cameras.
    """

    enabled: bool = False
    max_gap_s: float = Field(default=2.0, gt=0.0)
    max_dist_person_heights: float = Field(default=1.5, gt=0.0)
    min_size_similarity: float = Field(default=0.5, gt=0.0, le=1.0)


class TrackerConfig(_ConfigModel):
    """Multi-object tracker settings."""

    backend: Literal["bytetrack", "botsort", "fake"] = "bytetrack"
    tracker_yaml: str = "bytetrack.yaml"
    persist: bool = False
    stitching: TrackStitchingConfig = Field(default_factory=TrackStitchingConfig)


class PoseConfig(_ConfigModel):
    """Pose estimator settings. Pose can be disabled for detector-only runs.

    ``verify_low_confidence`` is opt-in. When enabled, person boxes below ``verify_below_conf``
    must have at least ``min_visible_keypoints`` keypoints with visibility at least
    ``min_keypoint_visibility`` in their matched pose. Unverified persons are dropped after pose
    association, before feature and event processing. Partly occluded real people may be dropped.
    """

    enabled: bool = True
    backend: Literal["yolo", "fake"] = "yolo"
    model: str = "yolo11n-pose.pt"
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, ge=32)
    device: str = "auto"
    half: HalfPrecision = "auto"
    match_iou: float = Field(default=0.3, ge=0.0, le=1.0)
    verify_low_confidence: bool = False
    verify_below_conf: float = Field(default=0.65, ge=0.0, le=1.0)
    min_visible_keypoints: int = Field(default=4, ge=0, le=17)
    min_keypoint_visibility: float = Field(default=0.4, ge=0.0, le=1.0)

    @field_validator("device")
    @classmethod
    def _valid_device(cls, value: str) -> str:
        return _validate_device_str(value)

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)

    @model_validator(mode="after")
    def _verification_requires_pose(self) -> PoseConfig:
        if self.verify_low_confidence and not self.enabled:
            raise ValueError("verify_low_confidence requires pose.enabled")
        return self


class FeatureConfig(_ConfigModel):
    """Sliding-window movement feature settings."""

    enabled: bool = True
    window_s: float = Field(default=2.0, gt=0.0)
    stride_s: float = Field(default=1.0, gt=0.0)
    min_frames: int = Field(default=3, ge=1)
    min_visibility: float = Field(default=0.5, ge=0.0, le=1.0)
    posture_min_visibility: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _stride_within_window(self) -> FeatureConfig:
        if self.stride_s > self.window_s:
            raise ValueError("stride_s must be less than or equal to window_s")
        return self


class PpeConfig(_ConfigModel):
    """Person-crop PPE (helmet and safety vest) detection settings. Opt-in and memory-only."""

    enabled: bool = False
    backend: Literal["yolo", "fake"] | None = None
    model: str | None = None
    confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    imgsz: int | None = Field(default=512, ge=32)
    device: str | None = None
    half: HalfPrecision | None = None
    class_names: list[str] = Field(
        default_factory=lambda: ["helmet", "no_helmet", "vest", "no_vest"],
        min_length=1,
    )
    every_n_frames: int = Field(default=1, ge=1)
    pad_x: float = Field(default=0.15, ge=0.0, le=1.0)
    pad_top: float = Field(default=0.18, ge=0.0, le=1.0)
    pad_bottom: float = Field(default=0.05, ge=0.0, le=1.0)
    min_person_height_px: float = Field(default=48.0, ge=0.0)

    @field_validator("device")
    @classmethod
    def _valid_device(cls, value: str | None) -> str | None:
        return _validate_device_str(value) if value is not None else None

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)

    @field_validator("class_names")
    @classmethod
    def _unique_class_names(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("class_names must be unique")
        return value


class PersonCheckConfig(_ConfigModel):
    """Independent confirmation of new person tracks. Opt-in and memory-only.

    A track is shown once a person detection reaches ``trust_confidence``, once pose finds at least
    ``min_body_points`` on a box taller than ``close_up_height_ratio`` of the frame, or once
    ``model`` recognizes a person in ``required_hits`` of five enlarged crops of a smaller box.
    """

    enabled: bool = False
    backend: Literal["yolo", "fake"] | None = None
    model: str | None = None
    imgsz: int = Field(default=320, ge=32)
    device: str | None = None
    half: HalfPrecision | None = None
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    trust_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    close_up_height_ratio: float = Field(default=0.33, gt=0.0, le=1.0)
    min_body_points: int = Field(default=3, ge=1, le=17)
    required_hits: int = Field(default=2, ge=1, le=5)
    quick_looks: int = Field(default=15, ge=1)
    retry_every_n_frames: int = Field(default=5, ge=1)

    @field_validator("device")
    @classmethod
    def _valid_device(cls, value: str | None) -> str | None:
        return _validate_device_str(value) if value is not None else None

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)


class WorkerIdConfig(_ConfigModel):
    """Recognition of registered workers by printed tag. Opt-in, and idle without registered tags.

    ``min_reads`` matching readings confirm a worker. After people overlap by ``overlap_ratio`` of
    the smaller box, the tag must be read again within ``fresh_s`` or the worker becomes unknown. A
    person unseen for ``max_gap_s`` also becomes unknown.
    """

    enabled: bool = False
    min_reads: int = Field(default=3, ge=2)
    fresh_s: float = Field(default=1.0, gt=0.0, le=5.0)
    max_gap_s: float = Field(default=0.5, gt=0.0, le=5.0)
    overlap_ratio: float = Field(default=0.3, gt=0.0, le=1.0)


class PerceptionConfig(_ConfigModel):
    """Perception backend configuration."""

    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    phone_detection: PhoneDetectionConfig = Field(default_factory=PhoneDetectionConfig)
    ppe: PpeConfig = Field(default_factory=PpeConfig)
    person_check: PersonCheckConfig = Field(default_factory=PersonCheckConfig)
    worker_id: WorkerIdConfig = Field(default_factory=WorkerIdConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)

    @model_validator(mode="after")
    def _phone_detection_requirements(self) -> PerceptionConfig:
        mode = self.phone_detection.mode
        if mode == "hand_roi" and not self.pose.enabled:
            raise ValueError("phone_detection.mode hand_roi requires pose.enabled")
        if mode != "full_frame" and self.phone_detection.model is None:
            configured = set(self.phone_detection.class_names) & set(self.detector.classes)
            if not configured:
                raise ValueError(
                    "phone_detection.mode requires at least one phone_detection.class_names "
                    "entry in detector.classes"
                )
        if self.ppe.enabled:
            ppe_backend = self.ppe.backend or self.detector.backend
            if ppe_backend == "yolo" and self.ppe.model is None:
                raise ValueError("perception.ppe.model is required when perception.ppe.enabled")
        check = self.person_check
        check_backend = check.backend or self.detector.backend
        if check.enabled and check_backend == "yolo" and check.model is None:
            raise ValueError("perception.person_check.model is required when it is enabled")
        return self


class ZoneEntryConfig(_ConfigModel):
    """Zone-entry rule parameters."""

    enabled: bool = True
    debounce_frames: int = Field(default=3, ge=1)
    hysteresis_frames: int = Field(default=3, ge=0)
    cooldown_s: float = Field(default=10.0, ge=0.0)


class RestrictedZoneEntryConfig(_ConfigModel):
    """Restricted-zone entry rule parameters. Produces reviewable candidates only."""

    enabled: bool = True
    debounce_frames: int = Field(default=2, ge=1)
    hysteresis_frames: int = Field(default=2, ge=0)
    cooldown_s: float = Field(default=10.0, ge=0.0)


class PhoneUseConfig(_ConfigModel):
    """Possible-phone-use rule parameters. This is a candidate, not a conclusion."""

    enabled: bool = True
    persistence_s: float = Field(default=3.0, gt=0.0)
    wrist_distance_person_heights: float = Field(default=0.35, gt=0.0)
    min_wrist_visibility: float = Field(default=0.5, ge=0.0, le=1.0)
    cooldown_s: float = Field(default=30.0, ge=0.0)
    gap_tolerance_s: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    # Explicit frame counts override the time-based tolerance.
    hysteresis_frames: int | None = Field(default=None, ge=1)
    debounce_gap_frames: int | None = Field(default=None, ge=0)
    upper_body_min_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    upper_body_max_fraction: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _upper_body_bounds(self) -> PhoneUseConfig:
        if self.upper_body_min_fraction > self.upper_body_max_fraction:
            raise ValueError(
                "upper_body_min_fraction must not exceed upper_body_max_fraction"
            )
        return self


class AbsenceConfig(_ConfigModel):
    """Unexpected-absence rule parameters.

    The rule always requires a trusted wall clock; there is no untrusted-clock fallback.
    """

    enabled: bool = True
    threshold_s: float = Field(default=30.0, gt=0.0)


class InactivityConfig(_ConfigModel):
    """Inactivity candidate parameters. Disabled by default by design."""

    enabled: bool = False
    threshold_s: float = Field(default=60.0, gt=0.0)
    movement_threshold: float = Field(default=0.01, ge=0.0)
    cooldown_s: float = Field(default=60.0, ge=0.0)
    require_pose: bool = True


class MissingPpeConfig(_ConfigModel):
    """Possible-missing-PPE candidate parameters. Disabled by default."""

    enabled: bool = False
    required_items: list[Literal["helmet", "vest"]] = Field(
        default_factory=lambda: ["helmet", "vest"],
        min_length=1,
    )
    require_explicit_negative: bool = True
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    persistence_s: float = Field(default=2.0, gt=0.0)
    debounce_gap_frames: int = Field(default=2, ge=0)
    hysteresis_frames: int = Field(default=3, ge=0)
    cooldown_s: float = Field(default=30.0, ge=0.0)
    zones_only: bool = False

    @field_validator("required_items")
    @classmethod
    def _unique_items(
        cls, value: list[Literal["helmet", "vest"]]
    ) -> list[Literal["helmet", "vest"]]:
        if len(value) != len(set(value)):
            raise ValueError("required_items must be unique")
        return value


class EventsConfig(_ConfigModel):
    """All rule parameters."""

    required_rules: list[EventType] = Field(default_factory=list)
    zone_entry: ZoneEntryConfig = Field(default_factory=ZoneEntryConfig)
    restricted_zone_entry: RestrictedZoneEntryConfig = Field(
        default_factory=RestrictedZoneEntryConfig
    )
    possible_phone_use: PhoneUseConfig = Field(default_factory=PhoneUseConfig)
    unexpected_absence: AbsenceConfig = Field(default_factory=AbsenceConfig)
    inactivity_candidate: InactivityConfig = Field(default_factory=InactivityConfig)
    possible_missing_ppe: MissingPpeConfig = Field(default_factory=MissingPpeConfig)

    @field_validator("required_rules")
    @classmethod
    def _unique_required_rules(cls, value: list[EventType]) -> list[EventType]:
        if len(value) != len(set(value)):
            raise ValueError("required_rules must contain unique rule identifiers")
        return value

    @model_validator(mode="after")
    def _required_rules_are_enabled(self) -> EventsConfig:
        disabled = [
            rule.value for rule in self.required_rules if not getattr(self, rule.value).enabled
        ]
        if disabled:
            raise ValueError(f"required_rules includes disabled rules: {', '.join(disabled)}")
        return self


class HeadBlurConfig(_ConfigModel):
    """Head-blur privacy settings for rendered video and evidence clips."""

    enabled: bool = True
    bbox_top_fraction: float = Field(default=0.18, gt=0.0, le=1.0)
    pose_keypoint_visibility: float = Field(default=0.5, ge=0.0, le=1.0)
    kernel: int = Field(default=31, ge=1)
    apply_to_annotated_video: bool = True
    apply_to_evidence: bool = True

    @field_validator("kernel")
    @classmethod
    def _odd_kernel(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("blur kernel must be odd")
        return value


class EvidenceConfig(_ConfigModel):
    """Evidence clip and keyframe settings."""

    pre_roll_s: float = Field(default=5.0, ge=0.0)
    post_roll_s: float = Field(default=8.0, ge=0.0)
    keyframes: bool = True
    # Unannotated frames kept per event for training. Never saved while evidence is blurred.
    training_frames: int = Field(default=0, ge=0, le=10)
    head_blur: HeadBlurConfig = Field(default_factory=HeadBlurConfig)


class OutputConfig(_ConfigModel):
    """Run output settings."""

    annotated_video: bool = True
    draw_unconfirmed_phones: bool = False
    draw_ppe_boxes: bool = False
    draw_pose_keypoints: bool = False
    compact_overlay: bool = True
    person_only_overlay: bool = False
    write_jsonl: bool = True
    write_db: bool = True
    codec: str = "libx264"
    crf: int = Field(default=23, ge=0, le=51)
    preset: str = "veryfast"


class LoggingConfig(_ConfigModel):
    """Structured logging settings."""

    level: str = "INFO"
    format: Literal["json", "text"] = "json"

    @field_validator("level")
    @classmethod
    def _valid_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("log level must be DEBUG, INFO, WARNING, ERROR, or CRITICAL")
        return normalized


class ContextConfig(_ConfigModel):
    """Optional zone, workstation, and telemetry files referenced by a run configuration."""

    zones_file: Path | None = None
    workstation_files: list[Path] = Field(default_factory=list)
    machine_telemetry_file: Path | None = None


class PreprocessConfig(_ConfigModel):
    """Optional deterministic preprocessing. Every step is off by default.

    Stabilization aligns frames to the first accepted frame. Outputs keep the source dimensions
    and native coordinate space; zones drawn on the first frame stay valid.
    """

    stabilize: bool = False
    enhance: bool = False
    denoise: bool = False
    sharpen: bool = False
    deinterlace: bool = False
    clahe_clip_limit: float = Field(default=2.0, gt=0.0, le=40.0)
    sharpen_amount: float = Field(default=0.5, ge=0.0, le=3.0)
    stabilize_max_corners: int = Field(default=300, ge=4)
    stabilize_min_inliers: int = Field(default=8, ge=4)

    @model_validator(mode="after")
    def _stabilizer_bounds(self) -> PreprocessConfig:
        if self.stabilize_min_inliers > self.stabilize_max_corners:
            raise ValueError("stabilize_min_inliers must not exceed stabilize_max_corners")
        return self

    @property
    def enabled(self) -> bool:
        """Return true when at least one preprocessing step is on."""
        return any(
            (
                self.stabilize,
                self.enhance,
                self.denoise,
                self.sharpen,
                self.deinterlace,
            )
        )


class AppConfig(_ConfigModel):
    """Root YAML configuration for one camera run."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    seed: int = 42
    camera: CameraMetadata
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)


class IngestionPreset(_ConfigModel):
    """Optional ingestion overrides in a named preset."""

    target_fps: float | None = Field(default=None, gt=0.0, le=120.0)
    max_inference_width: int | None = Field(default=None, ge=0)


class DetectorPreset(_ConfigModel):
    """Optional detector overrides in a named preset."""

    model: str | None = None
    imgsz: int | None = Field(default=None, ge=32)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    person_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    phone_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    iou: float | None = Field(default=None, ge=0.0, le=1.0)
    half: HalfPrecision | None = None
    max_det: int | None = Field(default=None, ge=1)
    device: str | None = None
    min_box_height_px: float | None = Field(default=None, ge=0.0)
    min_box_area_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    min_aspect_ratio: float | None = Field(default=None, ge=0.0)
    max_aspect_ratio: float | None = Field(default=None, ge=0.0)
    ignore_regions: list[list[tuple[float, float]]] | None = None
    edge_min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    edge_margin_px: int | None = Field(default=None, ge=0)
    classes: list[str] | None = Field(default=None, min_length=1)

    @field_validator("classes")
    @classmethod
    def _unique_classes(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("classes must be unique")
        return value

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)


class TrackStitchingPreset(_ConfigModel):
    """Optional motion-only stitching overrides in a named preset."""

    enabled: bool | None = None
    max_gap_s: float | None = Field(default=None, gt=0.0)
    max_dist_person_heights: float | None = Field(default=None, gt=0.0)
    min_size_similarity: float | None = Field(default=None, gt=0.0, le=1.0)


class TrackerPreset(_ConfigModel):
    """Optional tracker overrides in a named preset."""

    backend: Literal["bytetrack", "botsort", "fake"] | None = None
    tracker_yaml: str | None = None
    persist: bool | None = None
    stitching: TrackStitchingPreset = Field(default_factory=TrackStitchingPreset)


class PosePreset(_ConfigModel):
    """Optional pose overrides in a named preset."""

    enabled: bool | None = None
    model: str | None = None
    imgsz: int | None = Field(default=None, ge=32)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    device: str | None = None
    half: HalfPrecision | None = None
    match_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    verify_low_confidence: bool | None = None
    verify_below_conf: float | None = Field(default=None, ge=0.0, le=1.0)
    min_visible_keypoints: int | None = Field(default=None, ge=0, le=17)
    min_keypoint_visibility: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)


class FeaturePreset(_ConfigModel):
    """Optional movement-feature overrides in a named preset."""

    enabled: bool | None = None


class PhoneDetectionPreset(_ConfigModel):
    """Optional phone-detection overrides in a named preset."""

    mode: Literal["full_frame", "tiled", "hand_roi", "person_upper", "auto"] | None = None
    model: str | None = None
    backend: Literal["yolo", "fake"] | None = None
    imgsz: int | None = Field(default=None, ge=32)
    device: str | None = None
    half: HalfPrecision | None = None
    class_names: list[str] | None = Field(default=None, min_length=1)
    tile_size: int | None = Field(default=None, ge=32)
    overlap: float | None = Field(default=None, ge=0.0, lt=1.0)
    every_n_frames: int | None = Field(default=None, ge=1)
    roi_factor: float | None = Field(default=None, gt=0.0, le=2.0)
    min_roi_px: int | None = Field(default=None, ge=0)
    upper_body_height_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    upper_body_pad_x: float | None = Field(default=None, ge=0.0, le=1.0)
    merge_overlapping_rois: bool | None = None
    confirm_per_track: bool | None = None
    hand_roi_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confirmation_hits: int | None = Field(default=None, ge=1)
    confirmation_window: int | None = Field(default=None, ge=1)
    min_phone_height_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    max_phone_height_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    nms_iou: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("device")
    @classmethod
    def _valid_device(cls, value: str | None) -> str | None:
        return _validate_device_str(value) if value is not None else None

    @field_validator("half", mode="before")
    @classmethod
    def _valid_half(cls, value: Any) -> Any:
        return _normalize_half(value)


class PerceptionPreset(_ConfigModel):
    """Optional perception overrides in a named preset."""

    detector: DetectorPreset = Field(default_factory=DetectorPreset)
    tracker: TrackerPreset = Field(default_factory=TrackerPreset)
    pose: PosePreset = Field(default_factory=PosePreset)
    phone_detection: PhoneDetectionPreset = Field(default_factory=PhoneDetectionPreset)
    features: FeaturePreset = Field(default_factory=FeaturePreset)


class PresetConfig(_ConfigModel):
    """A named tuning overlay applied to a complete base run configuration.

    Presets intentionally cover tuning knobs only. Camera identity, zone files, rules, privacy
    settings, and output policy stay owned by the base configuration so a preset cannot silently
    change what a run is allowed to produce.
    """

    ingestion: IngestionPreset = Field(default_factory=IngestionPreset)
    perception: PerceptionPreset = Field(default_factory=PerceptionPreset)


@dataclass(frozen=True)
class PublicDemoPaths:
    """Validated, isolated storage locations for public demonstration mode."""

    output_dir: Path
    database_url: str
    database_path: Path
    session_path: Path


def _unnormalized_absolute(value: Path) -> Path:
    """Return an absolute path preserving ``..`` and symlink components."""
    raw_str = str(value)
    if "\x00" in raw_str:
        raise ConfigError("path must not contain null bytes")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _has_parent_traversal(value: Path) -> bool:
    """Return true if the unnormalized path contains any ``..`` component."""
    return ".." in Path(value).expanduser().parts


def _lexically_absolute(value: Path) -> Path:
    """Return an absolute normalized path without resolving symlinks."""
    path = _unnormalized_absolute(value)
    return Path(os.path.abspath(path))


def _resolved_path(value: Path) -> Path:
    return _lexically_absolute(value).resolve()


def _detect_workspace_root() -> Path | None:
    """Locate the repository workspace root from package location or cwd."""
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "lumen").is_dir():
                return candidate
    return None


_SYSTEM_SYMLINK_STOP_PARENTS: frozenset[Path] = frozenset(
    {
        Path("/"),
        Path("/tmp"),
        Path("/var"),
        Path("/var/tmp"),
        Path("/private"),
        Path("/private/tmp"),
        Path("/private/var"),
        Path("/private/var/tmp"),
    }
)

_FORBIDDEN_SYSTEM_SUBTREES: tuple[str, ...] = (
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/lib",
    "/lib64",
    "/proc",
    "/sbin",
    "/sys",
    "/usr",
)

_PROTECTED_REPO_DIRS: tuple[str, ...] = (
    ".git",
    ".github",
    ".streamlit",
    ".venv",
    "configs",
    "data",
    "demo",
    "deploy",
    "docs",
    "landing",
    "models",
    "reports",
    "schemas",
    "src",
    "tests",
)


def _has_user_symlink_component(raw_abs: Path) -> bool:
    """Return true if ``raw_abs`` or any user-controlled ancestor is a symlink."""
    stop_dirs = {
        *_SYSTEM_SYMLINK_STOP_PARENTS,
        Path(tempfile.gettempdir()),
        Path(tempfile.gettempdir()).resolve(),
    }
    for ancestor in (raw_abs, *raw_abs.parents):
        if ancestor in stop_dirs:
            break
        if ancestor.is_symlink():
            return True
    return False


def _shared_system_exact_dirs(*, include_cwd: bool = True) -> set[Path]:
    home = Path.home().resolve()
    shared_exact: set[Path] = {
        home,
        Path(tempfile.gettempdir()),
        Path(tempfile.gettempdir()).resolve(),
    }
    if include_cwd:
        shared_exact.add(Path.cwd().resolve())
    if home.parent != home:
        shared_exact.add(home.parent)
    for env_var in ("TMPDIR", "TEMP", "TMP"):
        env_val = os.environ.get(env_var)
        if env_val:
            env_path = Path(env_val).expanduser()
            shared_exact.add(env_path)
            shared_exact.add(env_path.resolve())
    for shared in (
        "/tmp",
        "/private/tmp",
        "/var",
        "/var/tmp",
        "/private/var/tmp",
        "/var/log",
        "/var/run",
        "/var/cache",
        "/var/lib",
        "/var/spool",
        "/dev/shm",
        "/opt",
        "/srv",
        "/home",
        "/root",
        "/run",
        "/media",
        "/mnt",
    ):
        shared_path = Path(shared)
        shared_exact.add(shared_path)
        shared_exact.add(shared_path.resolve())
    return shared_exact


def _in_forbidden_system_subtree(resolved: Path) -> str | None:
    for prefix in _FORBIDDEN_SYSTEM_SUBTREES:
        prefix_path = Path(prefix)
        for candidate_prefix in (prefix_path, prefix_path.resolve()):
            if resolved == candidate_prefix or resolved.is_relative_to(candidate_prefix):
                return prefix
    return None


def unsafe_demo_output_reason(value: Path) -> str | None:
    """Return a rejection reason if ``value`` is a shared, system, or symlinked path."""
    if "\x00" in str(value):
        return "demo output directory must not contain null bytes"
    unnormalized = _unnormalized_absolute(value)
    if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
        return "demo output directory must not be a symlink"
    if _has_parent_traversal(value):
        return "demo output directory must not contain '..' path traversal"
    raw_abs = _lexically_absolute(value)
    if raw_abs.is_symlink() or _has_user_symlink_component(raw_abs):
        return "demo output directory must not be a symlink"
    resolved = raw_abs.resolve()
    if resolved.is_symlink():
        return "demo output directory must not be a symlink"
    if resolved == Path(resolved.anchor) or resolved.parent == resolved:
        return "demo output directory must not be a filesystem root"

    home = Path.home().resolve()
    cwd = Path.cwd().resolve()
    workspace_root = _detect_workspace_root()

    if home.is_relative_to(resolved):
        return "demo output must be a dedicated leaf directory, not home or its parent"
    if cwd.is_relative_to(resolved):
        return "demo output must be a dedicated leaf directory, not the working directory"
    if workspace_root is not None and workspace_root.is_relative_to(resolved):
        return "demo output must be a dedicated leaf directory, not the repository workspace"

    forbidden_prefix = _in_forbidden_system_subtree(resolved)
    if forbidden_prefix is not None:
        return f"demo output directory must not be inside system path {forbidden_prefix}"

    shared_exact = _shared_system_exact_dirs()
    if resolved in shared_exact or raw_abs in shared_exact:
        return "demo output must be a dedicated leaf directory, not a shared system directory"

    if workspace_root is not None:
        for name in _PROTECTED_REPO_DIRS:
            repo_subdir = (workspace_root / name).resolve()
            if _paths_overlap(resolved, repo_subdir):
                return f"demo output directory must not overlap repository directory {name!r}"
        if resolved == (workspace_root / "outputs").resolve():
            return "demo output directory must not be the repository outputs root"

    return None


def _sqlite_database_path(
    database_url: str,
    *,
    reject_symlink: bool = False,
    resolve_file_uri: bool = False,
    reject_query: bool = False,
) -> Path | None:
    """Return a SQLite file path, or ``None`` for non-SQLite/memory URLs."""
    try:
        url = make_url(database_url)
    except Exception as exc:
        raise ConfigError(f"invalid public demo database URL: {exc}") from exc
    if url.get_backend_name() != "sqlite":
        return None
    if reject_query and url.query:
        raise ConfigError("public demo database URL must not contain query parameters")
    database = url.database or ""
    if database in {"", ":memory:"}:
        return None
    if database.startswith("file:"):
        if not resolve_file_uri:
            return None

        uri_path = urlsplit(database).path
        if not uri_path or uri_path == ":memory:":
            return None
        database = uri_path
    raw_path = Path(database)
    unnormalized = _unnormalized_absolute(raw_path)
    if reject_symlink:
        if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
            raise ConfigError("public demo database path must not be a symlink")
        if _has_parent_traversal(raw_path):
            raise ConfigError("public demo database path must not contain '..' path traversal")
    raw_db = _lexically_absolute(raw_path)
    if reject_symlink and (raw_db.is_symlink() or _has_user_symlink_component(raw_db)):
        raise ConfigError("public demo database path must not be a symlink")
    return raw_db.resolve()


def validate_demo_database_url(database_url: str) -> Path:
    """Validate a custom or derived public-demo SQLite URL against protected locations."""
    configured = database_url.strip()
    if not configured:
        raise ConfigError("LUMEN_DEMO_DATABASE_URL must be a non-empty SQLite URL")
    database_path = _sqlite_database_path(
        configured,
        reject_symlink=True,
        reject_query=True,
    )
    if database_path is None:
        raise ConfigError(
            "public demo mode requires a file-backed SQLite LUMEN_DEMO_DATABASE_URL"
        )
    db_parent = database_path.parent
    if db_parent == Path(database_path.anchor) or db_parent == database_path:
        raise ConfigError("public demo database must not live in the filesystem root")
    forbidden_prefix = _in_forbidden_system_subtree(db_parent)
    if forbidden_prefix is not None:
        raise ConfigError(
            f"public demo database must not live inside system path {forbidden_prefix}"
        )
    shared_db_parents = _shared_system_exact_dirs(include_cwd=False)
    if db_parent in shared_db_parents:
        raise ConfigError(
            "public demo database must not live directly in a shared system directory"
        )
    home = Path.home().resolve()
    if home.is_relative_to(db_parent):
        raise ConfigError(
            "public demo database must not live in home or its parent"
        )
    workspace_root = _detect_workspace_root()
    if workspace_root is not None:
        if workspace_root.is_relative_to(db_parent) and db_parent != workspace_root:
            raise ConfigError(
                "public demo database must not live in a parent of the repository workspace"
            )
        if (
            _db_paths_collide(database_path, (workspace_root / "lumen.db").resolve())
            or database_path.is_relative_to((workspace_root / "outputs").resolve())
        ):
            raise ConfigError(
                "public demo database must not reuse repository operational storage"
            )
        for name in _PROTECTED_REPO_DIRS:
            repo_subdir = (workspace_root / name).resolve()
            if database_path.is_relative_to(repo_subdir):
                raise ConfigError(
                    f"public demo database must not live inside repository directory {name!r}"
                )
    if database_path.exists() and database_path.is_dir():
        raise ConfigError("public demo database path is a directory, not a file")
    return database_path


def _db_paths_collide(demo_db: Path, operational_db: Path) -> bool:
    if demo_db == operational_db:
        return True
    if demo_db.parent == operational_db.parent:
        sidecar_suffixes = ("-wal", "-shm", "-journal")
        operational_sidecars = {f"{operational_db.name}{suffix}" for suffix in sidecar_suffixes}
        demo_sidecars = {f"{demo_db.name}{suffix}" for suffix in sidecar_suffixes}
        if demo_db.name in operational_sidecars or operational_db.name in demo_sidecars:
            return True
    return False


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def public_demo_paths(settings: Settings) -> PublicDemoPaths:
    """Resolve and validate isolated public-demo storage, failing closed.

    Public mode must never point at operational storage or shared directories. The
    validation rejects symlinks, filesystem roots, shared OS directories such as
    ``/tmp``, ``/var``, and ``/usr``, the current workspace, home itself, any path
    that overlaps ``LUMEN_OUTPUT_DIR``, and SQLite databases that reuse the
    operational database.
    """
    if settings.demo_mode != "public":
        raise ConfigError("public demo paths are only valid when LUMEN_DEMO_MODE=public")

    unsafe_reason = unsafe_demo_output_reason(settings.demo_output_dir)
    if unsafe_reason is not None:
        raise ConfigError(f"public {unsafe_reason}")

    output_dir = _resolved_path(settings.demo_output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise ConfigError("public demo output path is not a directory")

    operational_output = _resolved_path(settings.output_dir)
    if _paths_overlap(output_dir, operational_output):
        raise ConfigError(
            "public demo output directory must not overlap LUMEN_OUTPUT_DIR"
        )

    operational_database = _sqlite_database_path(
        settings.database_url,
        resolve_file_uri=True,
    )
    workspace_root = _detect_workspace_root()
    if workspace_root is not None and _paths_overlap(
        output_dir, (workspace_root / "outputs").resolve()
    ):
        raise ConfigError(
            "public demo output directory must not overlap repository outputs"
        )
    if operational_database is not None and operational_database.is_relative_to(output_dir):
        raise ConfigError(
            "public demo output directory must not contain the operational database"
        )

    configured_database_url = (
        settings.demo_database_url.strip()
        if settings.demo_database_url is not None
        else f"sqlite:///{(output_dir / 'lumen_demo.db').as_posix()}"
    )
    database_path = validate_demo_database_url(configured_database_url)
    if operational_database is not None and _db_paths_collide(database_path, operational_database):
        raise ConfigError(
            "public demo database must not reuse the operational database"
        )
    if database_path.is_relative_to(operational_output):
        raise ConfigError(
            "public demo database must not live under LUMEN_OUTPUT_DIR"
        )

    # Normalize relative SQLite URLs so validation, bootstrap, and read-only
    # dashboard connections all resolve the exact same isolated file.
    database_url = f"sqlite:///{database_path.as_posix()}"
    return PublicDemoPaths(
        output_dir=output_dir,
        database_url=database_url,
        database_path=database_path,
        session_path=output_dir / "demo_session.json",
    )


def validate_public_demo_paths_against_active_settings(paths: PublicDemoPaths) -> None:
    """Reject custom Settings scopes that collide with active environment storage."""
    active = get_settings()
    active_output = _resolved_path(active.output_dir)
    if _paths_overlap(paths.output_dir, active_output):
        raise ConfigError(
            "public demo output directory must not overlap active LUMEN_OUTPUT_DIR"
        )
    if paths.database_path.is_relative_to(active_output):
        raise ConfigError(
            "public demo database must not live under active LUMEN_OUTPUT_DIR"
        )
    active_database = _sqlite_database_path(active.database_url, resolve_file_uri=True)
    if active_database is not None:
        if active_database.is_relative_to(paths.output_dir):
            raise ConfigError(
                "public demo output directory must not contain the active operational database"
            )
        if _db_paths_collide(paths.database_path, active_database):
            raise ConfigError(
                "public demo database must not reuse the active operational database"
            )
    if active.auth_database_url is not None and active.auth_database_url.strip():
        active_auth_db = _sqlite_database_path(
            active.auth_database_url.strip(), resolve_file_uri=True
        )
        if active_auth_db is not None:
            if active_auth_db.is_relative_to(paths.output_dir):
                raise ConfigError(
                    "public demo output directory must not contain the active auth database"
                )
            if _db_paths_collide(paths.database_path, active_auth_db):
                raise ConfigError(
                    "public demo database must not reuse the active auth database"
                )


_UNSAFE_AUTH_SECRET_MARKERS: tuple[str, ...] = (
    "changeme",
    "change-me",
    "change_me",
    "replace-with",
    "replace_me",
    "replace-me",
    "your-secret",
    "your_secret",
    "example-secret",
    "example_secret",
    "placeholder",
    "not-a-secret",
    "not_a_secret",
    "default-secret",
    "default_secret",
    "insecure-secret",
    "insecure_secret",
)
_UNSAFE_AUTH_SECRET_VALUES: frozenset[str] = frozenset(
    {
        "password",
        "secret",
        "secrets",
        "test",
        "testing",
        "development",
        "dev",
        "lumen",
        "admin",
        "auth",
        "changeme",
        "example",
    }
)


class Settings(BaseSettings):
    """Environment-driven settings. No secret is ever written to the repository."""

    model_config = SettingsConfigDict(
        env_prefix="LUMEN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    database_url: str = Field(
        default="sqlite:///./lumen.db",
        validation_alias=AliasChoices("LUMEN_DATABASE_URL", "DATABASE_URL"),
    )
    api_key: SecretStr | None = None
    viewer_api_key: SecretStr | None = None
    reviewer_api_key: SecretStr | None = None
    admin_api_key: SecretStr | None = None
    output_dir: Path = Path("outputs")
    host: str = "127.0.0.1"
    port: int = 8000
    dashboard_port: int = 8501
    dashboard_camera_preview_enabled: bool = False
    dashboard_live_stream_enabled: bool = False
    data_root: Path = Path("data")
    dashboard_usb_camera: bool = False
    # Camera health: measure the site's running cameras, show them on System Health, and keep the summaries.
    # Hiding the panel does not stop the measuring.
    camera_health_monitoring: bool = True
    camera_health_panel: bool = True
    camera_health_retention_days: int = Field(default=30, ge=1, le=3650)
    # Visitor camera (Try Lumen). How many people may use detection at once; 0 turns it off.
    guest_cameras: int = Field(default=1, ge=0, le=4)
    guest_session_seconds: int = Field(default=600, ge=30, le=7200)
    guest_idle_seconds: int = Field(default=15, ge=5, le=120)
    guest_queue_enabled: bool = True
    guest_queue_max_size: int = Field(default=20, ge=1, le=200)
    guest_queue_heartbeat_seconds: int = Field(default=10, ge=1, le=60)
    guest_queue_timeout_seconds: int = Field(default=45, ge=5, le=600)
    guest_reservation_seconds: int = Field(default=30, ge=10, le=300)
    guest_cooldown_seconds: int = Field(default=60, ge=0, le=3600)
    guest_max_requests: int = Field(default=3, ge=1, le=4)
    guest_max_fps: int = Field(default=20, ge=5, le=60)
    guest_max_picture_bytes: int = Field(default=400_000, ge=50_000, le=2_000_000)
    guest_max_side: int = Field(default=1920, ge=640, le=4096)
    guest_max_pixels: int = Field(default=2_073_600, ge=230_400, le=8_294_400)
    guest_starts_per_minute: int = Field(default=5, ge=1, le=60)
    guest_default_quality: Literal["auto", "low", "medium", "high"] = "auto"
    # Off: visitors wait while the site's own live detection runs.
    guest_during_live: bool = False
    # Off: cameras use the installed rules, whatever was released on Rule Builder. See docs/RULE_RELEASE.md.
    rule_releases: bool = False
    # Reports. The clock on the wall of the site, the day its week starts, and its shifts, such as
    # {"Night": "22:00-06:00"}. See docs/REPORTS.md.
    site_timezone: str = "UTC"
    site_week_starts: Literal["monday", "saturday", "sunday"] = "monday"
    site_shifts: dict[str, str] = Field(default_factory=dict)
    # On: phones and computers can install the dashboard like an app. Off also removes what was installed before.
    app_install: bool = True
    # 0: off. Up to 30: people who may watch the live camera can look back this many seconds. Only in memory.
    live_replay_seconds: int = Field(default=0, ge=0, le=30)
    # Off: schedules can be planned, but no report is made. Notices go only to the chats named here, such as
    # {"Safety team": -1001234567890}, and never to the chat for alerts. See docs/REPORT_SCHEDULES.md.
    report_schedules: bool = False
    report_notice_chats: dict[str, int] = Field(default_factory=dict)
    # "shared" keeps one set of models for all visitors. It is optional; see docs/GUEST_EXPERIENCE.md.
    guest_inference_mode: Literal["isolated", "shared"] = "isolated"
    guest_shared_idle_seconds: int = Field(default=120, ge=0, le=3600)
    # Do not start a visitor with less free memory than this. 0 skips the check.
    guest_min_free_memory_mb: int = Field(default=4500, ge=0)
    guest_min_free_gpu_mb: int = Field(default=1000, ge=0)
    usb_model_root: Path = Path(".")
    live_ingestion_enabled: bool = False
    live_worker_camera_keys: dict[str, str] | None = None
    live_stream_upstream_url: str = ""
    live_stream_camera_id: str | None = None
    live_stream_upstream_token: SecretStr | None = None
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    demo_mode: Literal["normal", "public"] = "public"
    demo_auto_seed: bool = True
    demo_output_dir: Path = Path("demo_public")
    demo_database_url: str | None = None
    require_dashboard_auth: bool | None = None
    # The chat assistant is off without a key. See docs/PRIVACY.md for what it sends.
    assistant_api_key: SecretStr | None = None
    assistant_base_url: str = "https://api.groq.com/openai/v1"
    assistant_model: str = Field(default="openai/gpt-oss-120b", min_length=1)
    # Secret of the bot that sends live alerts. The chat is chosen on the Alerts page.
    telegram_bot_token: SecretStr | None = None
    # Legacy/local shared-password gate. Never a production RBAC substitute.
    dashboard_password: SecretStr | None = None

    deployment_profile: Literal["local", "production", "container"] = "local"
    auth_enabled: bool | None = None
    require_api_auth: bool | None = None
    auth_secret: SecretStr | None = None
    allow_insecure_local_api: bool = False
    auth_database_url: str | None = None
    session_ttl_seconds: int = Field(default=28800, ge=60, le=2592000)
    session_idle_timeout_seconds: int = Field(default=3600, ge=30, le=86400)
    max_concurrent_sessions: int = Field(default=5, ge=0, le=100)
    max_failed_login_attempts: int = Field(default=5, ge=1, le=50)
    login_lockout_seconds: int = Field(default=300, ge=0, le=86400)
    api_key_max_ttl_days: int = Field(default=365, ge=1, le=3650)
    scrypt_n: int = Field(default=16384, ge=16384, le=1048576)
    scrypt_r: int = Field(default=8, ge=8, le=64)
    scrypt_p: int = Field(default=1, ge=1, le=16)
    trusted_proxy_headers: bool = False

    @field_validator(
        "api_key",
        "viewer_api_key",
        "reviewer_api_key",
        "admin_api_key",
        "dashboard_password",
        "live_stream_upstream_token",
        mode="before",
    )
    @classmethod
    def _blank_secret_as_none(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            return value if value.get_secret_value().strip() else None
        if isinstance(value, str):
            return value if value.strip() else None
        return value

    @field_validator("demo_mode", mode="before")
    @classmethod
    def _validate_demo_mode(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("LUMEN_DEMO_MODE must be 'normal' or 'public'")
        normalized = value.strip().lower()
        if normalized not in {"normal", "public"}:
            raise ValueError("LUMEN_DEMO_MODE must be 'normal' or 'public'")
        return normalized

    @field_validator("deployment_profile", mode="before")
    @classmethod
    def _validate_deployment_profile(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("LUMEN_DEPLOYMENT_PROFILE must be local, production, or container")
        normalized = value.strip().lower()
        if normalized not in {"local", "production", "container"}:
            raise ValueError("LUMEN_DEPLOYMENT_PROFILE must be local, production, or container")
        return normalized

    @field_validator(
        "require_dashboard_auth",
        "auth_enabled",
        "require_api_auth",
        "allow_insecure_local_api",
        mode="before",
    )
    @classmethod
    def _validate_bool_flag(cls, value: Any, info: Any) -> bool | None:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"} and info.field_name != "require_dashboard_auth":
                return True
            if normalized in {"0", "false", "no", "off"} and info.field_name != "require_dashboard_auth":
                return False
            if normalized == "1":
                return True
            if normalized == "0":
                return False
        if info.field_name == "require_dashboard_auth":
            raise ValueError("LUMEN_REQUIRE_DASHBOARD_AUTH must be '0' or '1'")
        raise ValueError(f"LUMEN_{info.field_name.upper()} must be a boolean ('0'/'1' or 'true'/'false')")

    @field_validator("assistant_api_key", "telegram_bot_token", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, value: Any) -> Any:
        return (value.strip() or None) if isinstance(value, str) else value

    @field_validator("assistant_base_url")
    @classmethod
    def _validate_assistant_base_url(cls, value: str) -> str:
        parts = urlsplit(value)
        local = parts.hostname in {"localhost", "127.0.0.1", "::1"}
        if not parts.hostname or not (parts.scheme == "https" or (parts.scheme == "http" and local)):
            raise ValueError("LUMEN_ASSISTANT_BASE_URL must use https, or http on this computer")
        return value

    @field_validator("auth_secret", mode="before")
    @classmethod
    def _validate_auth_secret(cls, value: Any) -> Any:
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        stripped = raw.strip()
        if not stripped:
            raise ValueError("LUMEN_AUTH_SECRET must not be blank")
        if len(stripped) < 32:
            raise ValueError("LUMEN_AUTH_SECRET must be at least 32 characters")
        normalized = stripped.lower()
        if normalized in _UNSAFE_AUTH_SECRET_VALUES or any(
            marker in normalized for marker in _UNSAFE_AUTH_SECRET_MARKERS
        ):
            raise ValueError(
                "LUMEN_AUTH_SECRET looks like a placeholder or unsafe default; "
                "generate a unique random secret"
            )
        if len(set(normalized)) < 8:
            raise ValueError(
                "LUMEN_AUTH_SECRET looks like a repeated or low-diversity placeholder; "
                "generate a unique random secret"
            )
        return value

    @field_validator("site_timezone")
    @classmethod
    def _known_site_timezone(cls, value: str) -> str:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ValueError("LUMEN_SITE_TIMEZONE must be a name such as Africa/Cairo") from exc
        return value

    @field_validator("site_shifts")
    @classmethod
    def _readable_shifts(cls, value: dict[str, str]) -> dict[str, str]:
        for name, hours in value.items():
            if not name.strip() or not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d-([01]\d|2[0-3]):[0-5]\d", hours):
                raise ValueError('LUMEN_SITE_SHIFTS must look like {"Night": "22:00-06:00"}')
        return value

    @field_validator("scrypt_n")
    @classmethod
    def _validate_scrypt_n(cls, value: int) -> int:
        if value & (value - 1) != 0:
            raise ValueError("LUMEN_SCRYPT_N must be a power of 2")
        return value

    @model_validator(mode="after")
    def _validate_public_demo_storage(self) -> Settings:
        if self.demo_mode == "public":
            demo_paths = public_demo_paths(self)
            if self.auth_database_url is not None and self.auth_database_url.strip():
                auth_url_stripped = self.auth_database_url.strip()
                if auth_url_stripped == self.database_url.strip():
                    raise ConfigError(
                        "LUMEN_AUTH_DATABASE_URL must not reuse the operational database in public mode"
                    )
                auth_db_path = _sqlite_database_path(
                    auth_url_stripped,
                    reject_symlink=True,
                    resolve_file_uri=True,
                )
                op_db_path = _sqlite_database_path(self.database_url, resolve_file_uri=True)
                op_output_path = _resolved_path(self.output_dir)
                if auth_db_path is not None:
                    if _db_paths_collide(auth_db_path, demo_paths.database_path):
                        raise ConfigError(
                            "LUMEN_AUTH_DATABASE_URL must not reuse the read-only public demo database"
                        )
                    if op_db_path is not None and _db_paths_collide(auth_db_path, op_db_path):
                        raise ConfigError(
                            "LUMEN_AUTH_DATABASE_URL must not reuse the operational database in public mode"
                        )
                    if auth_db_path.is_relative_to(op_output_path) or auth_db_path.is_relative_to(
                        demo_paths.output_dir
                    ):
                        raise ConfigError(
                            "LUMEN_AUTH_DATABASE_URL must not live under LUMEN_OUTPUT_DIR or demo output"
                        )
        if self.guest_queue_timeout_seconds <= self.guest_queue_heartbeat_seconds:
            raise ValueError(
                "LUMEN_GUEST_QUEUE_TIMEOUT_SECONDS must be longer than "
                "LUMEN_GUEST_QUEUE_HEARTBEAT_SECONDS"
            )
        if self.session_idle_timeout_seconds > self.session_ttl_seconds:
            raise ValueError(
                "LUMEN_SESSION_IDLE_TIMEOUT_SECONDS must not exceed LUMEN_SESSION_TTL_SECONDS"
            )
        if self.auth_enabled is False and (
            self.require_api_auth is True
            or (self.demo_mode == "normal" and self.require_dashboard_auth is True)
        ):
            raise ValueError(
                "LUMEN_AUTH_ENABLED=0 conflicts with required authentication settings"
            )
        if self.demo_mode == "normal":
            if self.auth_enabled is True and self.auth_secret is None:
                raise ValueError(
                    "LUMEN_AUTH_SECRET must be set (at least 32 characters) when LUMEN_AUTH_ENABLED=1"
                )
            if self.require_api_auth is True and self.auth_secret is None and not self.has_static_api_keys:
                raise ValueError(
                    "LUMEN_AUTH_SECRET or an API key must be set when LUMEN_REQUIRE_API_AUTH=1"
                )
        if self.deployment_profile != "local":
            profile = self.deployment_profile
            if self.allow_insecure_local_api:
                raise ValueError(
                    "LUMEN_ALLOW_INSECURE_LOCAL_API is only valid with "
                    "LUMEN_DEPLOYMENT_PROFILE=local; production and container profiles must "
                    "always require authentication"
                )
            if self.demo_mode == "normal":
                if self.auth_enabled is not True:
                    raise ValueError(
                        f"LUMEN_AUTH_ENABLED=1 is required when LUMEN_DEPLOYMENT_PROFILE={profile} "
                        "in normal mode; per-user RBAC is the production authentication default"
                    )
                if self.dashboard_password is not None:
                    raise ValueError(
                        "LUMEN_DASHBOARD_PASSWORD is a legacy shared-password setting and must not "
                        f"be combined with per-user RBAC in the {profile} profile"
                    )
        return self

    @property
    def has_static_api_keys(self) -> bool:
        """Return true when at least one non-blank static API key is set."""
        return any(
            key is not None and bool(key.get_secret_value().strip())
            for key in (
                self.api_key,
                self.viewer_api_key,
                self.reviewer_api_key,
                self.admin_api_key,
            )
        )

    @property
    def has_auth_configured(self) -> bool:
        """Return true when static API keys, token secret, or explicit auth enforcement is set."""
        return (
            self.has_static_api_keys
            or self.auth_secret is not None
            or self.auth_enabled is True
            or self.require_api_auth is True
        )

    @property
    def auth_startup_required(self) -> bool:
        """Return true when startup must verify (and may bootstrap) an active administrator.

        Public demonstration mode never provisions identities. Otherwise per-user
        authentication is active when explicitly enabled, when a signing secret is
        configured, or when a production/container profile is in normal mode.
        """
        if self.is_public_demo:
            return False
        if self.auth_enabled is True or self.auth_secret is not None:
            return True
        return self.deployment_profile in {"production", "container"}

    @property
    def local_unauthenticated_api_allowed(self) -> bool:
        """Return true when the explicit local-only API opt-in is safely scoped."""
        return (
            self.allow_insecure_local_api
            and not self.is_public_demo
            and self.deployment_profile == "local"
            and not self.has_auth_configured
            and not self.trusted_proxy_headers
            and is_loopback_host(self.host)
        )

    @property
    def effective_auth_database_url(self) -> str:
        """Database URL used for identity, sessions, API keys, and security audit."""
        if self.auth_database_url is not None and self.auth_database_url.strip():
            return self.auth_database_url.strip()
        return self.effective_database_url

    @property
    def is_public_demo(self) -> bool:
        """Return true when the isolated, read-only public demonstration is active."""
        return self.demo_mode == "public"

    @property
    def public_demo_paths(self) -> PublicDemoPaths:
        """Validated public demonstration storage paths."""
        return public_demo_paths(self)

    @property
    def public_demo_session_path(self) -> Path:
        """Completion marker and session index for the public demo dataset."""
        return self.public_demo_paths.session_path

    @property
    def effective_database_url(self) -> str:
        """Operational URL in normal mode, isolated public URL in public mode.

        Public mode intentionally ignores ``DATABASE_URL`` and ``LUMEN_DATABASE_URL``
        so the demonstration can never connect to the operational repository.
        """
        if self.is_public_demo:
            return self.public_demo_paths.database_url
        return self.database_url

    @property
    def effective_output_dir(self) -> Path:
        """Operational output directory in normal mode, isolated demo storage in public mode."""
        if self.is_public_demo:
            return self.public_demo_paths.output_dir
        return self.output_dir


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached environment settings."""
    return Settings()


@dataclass(frozen=True)
class PublicDemoSeedScope:
    """Narrowly scoped internal context authorizing isolated public-demo seeding."""

    output_dir: Path
    database_url: str
    sqlite_creator: Callable[[], object] | None = None


_PUBLIC_DEMO_SEED_SCOPE: ContextVar[PublicDemoSeedScope | None] = ContextVar(
    "lumen_public_demo_seed_scope",
    default=None,
)


def current_public_demo_seed_scope() -> PublicDemoSeedScope | None:
    """Return the active isolated public-demo seed scope, or ``None``."""
    return _PUBLIC_DEMO_SEED_SCOPE.get()


@contextmanager
def public_demo_seed_scope(
    settings: Settings,
    *,
    sqlite_creator: Callable[[], object] | None = None,
) -> Iterator[PublicDemoSeedScope]:
    """Authorize isolated synthetic seeding exclusively for validated public-demo paths."""
    paths = settings.public_demo_paths
    validate_public_demo_paths_against_active_settings(paths)
    scope = PublicDemoSeedScope(
        output_dir=paths.output_dir,
        database_url=paths.database_url,
        sqlite_creator=sqlite_creator,
    )
    token = _PUBLIC_DEMO_SEED_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _PUBLIC_DEMO_SEED_SCOPE.reset(token)


@dataclass(frozen=True)
class DeclaredRuleScope:
    """Immutable profile intent captured before a caller replaces run context."""

    camera_id: str
    events_json: str
    zones_json: str | None
    workstations_json: tuple[str, ...]

    @classmethod
    def from_config(cls, loaded: LoadedConfig) -> DeclaredRuleScope:
        return cls(
            camera_id=loaded.config.camera.id,
            events_json=loaded.config.events.model_dump_json(),
            zones_json=loaded.zones.model_dump_json() if loaded.zones else None,
            workstations_json=tuple(profile.model_dump_json() for profile in loaded.workstations),
        )


@dataclass(frozen=True)
class RuleReleaseRef:
    """Which released rules a configuration holds. A run keeps it next to its settings."""

    camera_id: str
    version: int
    digest: str


@dataclass(frozen=True)
class LoadedConfig:
    """Validated configuration plus resolved context files and a content hash."""

    config: AppConfig
    path: Path
    config_hash: str
    zones: ZonesFile | None
    zones_path: Path | None
    workstations: tuple[WorkstationProfile, ...]
    workstation_paths: tuple[Path, ...]
    config_text: str | None = None
    machine_telemetry: MachineTelemetryFile | None = None
    machine_telemetry_path: Path | None = None
    declared_rule_scope: DeclaredRuleScope | None = None
    autofit_excluded_zones_json: str | None = None
    rule_release: RuleReleaseRef | None = None


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if payload is None:
        raise ConfigError(f"config file is empty: {path}")
    if not isinstance(payload, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return payload


def _load_model(model_type: type[BaseModel], payload: Any, source: Path) -> Any:
    try:
        return model_type.model_validate(payload)
    except ValidationError as exc:
        raise ConfigError(f"invalid {model_type.__name__} in {source}:\n{exc}") from exc


def _resolve_path(base_dir: Path, value: Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    relative_to_config = (base_dir / path).resolve()
    if relative_to_config.exists():
        return relative_to_config
    return (Path.cwd() / path).resolve()


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def _prune_empty(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    pruned = {key: _prune_empty(item) for key, item in value.items()}
    return {key: item for key, item in pruned.items() if item != {}}


def load_preset(path: Path) -> PresetConfig:
    """Load and validate a named tuning preset.

    Args:
        path: YAML preset path, usually under ``configs/presets``.

    Returns:
        A validated :class:`PresetConfig` overlay.

    Raises:
        ConfigError: If the file cannot be read or contains unknown or invalid fields.
    """
    preset_path = Path(path).resolve()
    if not preset_path.is_file():
        raise ConfigError(f"preset file does not exist: {preset_path}")
    payload = _read_yaml(preset_path)
    return _load_model(PresetConfig, payload, preset_path)


def apply_preset(config: AppConfig, preset: PresetConfig) -> AppConfig:
    """Overlay a validated preset on a complete configuration.

    Only explicitly set preset fields are applied, so omitted fields keep the base value. The
    merged document is validated again, which catches combinations that are individually valid but
    inconsistent after the overlay.
    """
    updates = _prune_empty(preset.model_dump(mode="json", exclude_none=True))
    if not updates:
        raise ConfigError("preset does not set any values")
    merged = _deep_merge(config.model_dump(mode="json"), updates)
    try:
        return AppConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(f"preset produced an invalid configuration:\n{exc}") from exc


def _config_payload(config: AppConfig) -> dict[str, Any]:
    payload = config.model_dump(mode="json")
    # Preserve existing config hashes and YAML snapshots for unused optional settings.
    if not payload["events"]["required_rules"]:
        del payload["events"]["required_rules"]
    if not config.output.person_only_overlay:
        del payload["output"]["person_only_overlay"]
    return payload


def render_config_text(config: AppConfig, *, comment: str | None = None) -> str:
    """Serialize a validated configuration as deterministic YAML for run provenance."""
    text = yaml.safe_dump(
        _config_payload(config),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    if comment:
        return f"# {comment}\n{text}"
    return text


_CONTEXT_UNSET: object = object()


def with_config(
    loaded: LoadedConfig,
    config: AppConfig,
    *,
    comment: str | None = None,
    zones: ZonesFile | None | object = _CONTEXT_UNSET,
    zones_path: Path | None | object = _CONTEXT_UNSET,
    workstations: tuple[WorkstationProfile, ...] | object = _CONTEXT_UNSET,
    workstation_paths: tuple[Path, ...] | object = _CONTEXT_UNSET,
) -> LoadedConfig:
    """Return a loaded configuration with replaced settings and a recomputed content hash.

    Context overrides let callers substitute zones or workstation profiles while keeping the
    manifest hash aligned with the context actually used for the run. Omitted arguments keep
    the values from ``loaded``.
    """
    # A caller can supply an EventsConfig built with model_copy(), which bypasses validation.
    try:
        events = EventsConfig.model_validate(config.events.model_dump(warnings=False))
    except ValidationError as exc:
        raise ConfigError(f"invalid events configuration override:\n{exc}") from exc
    config = config.model_copy(update={"events": events})

    resolved_zones = loaded.zones if zones is _CONTEXT_UNSET else cast(ZonesFile | None, zones)
    resolved_zones_path = (
        loaded.zones_path if zones_path is _CONTEXT_UNSET else cast(Path | None, zones_path)
    )
    resolved_workstations = (
        loaded.workstations
        if workstations is _CONTEXT_UNSET
        else cast(tuple[WorkstationProfile, ...], workstations)
    )
    resolved_workstation_paths = (
        loaded.workstation_paths
        if workstation_paths is _CONTEXT_UNSET
        else cast(tuple[Path, ...], workstation_paths)
    )
    declared_scope = loaded.declared_rule_scope
    if declared_scope is None and (
        config.camera.id != loaded.config.camera.id
        or events != loaded.config.events
        or resolved_zones != loaded.zones
        or resolved_workstations != loaded.workstations
    ):
        declared_scope = DeclaredRuleScope.from_config(loaded)
    return LoadedConfig(
        config=config,
        path=loaded.path,
        config_hash=_config_hash(
            config,
            resolved_zones,
            resolved_workstations,
            loaded.machine_telemetry,
        ),
        zones=resolved_zones,
        zones_path=resolved_zones_path,
        workstations=tuple(resolved_workstations),
        workstation_paths=tuple(resolved_workstation_paths),
        config_text=render_config_text(config, comment=comment),
        machine_telemetry=loaded.machine_telemetry,
        machine_telemetry_path=loaded.machine_telemetry_path,
        declared_rule_scope=declared_scope,
        autofit_excluded_zones_json=loaded.autofit_excluded_zones_json,
        rule_release=loaded.rule_release,
    )


def _config_hash(
    config: AppConfig,
    zones: ZonesFile | None,
    workstations: list[WorkstationProfile] | tuple[WorkstationProfile, ...],
    machine_telemetry: MachineTelemetryFile | None = None,
) -> str:
    payload: dict[str, Any] = {
        "config": _config_payload(config),
        "zones": zones.model_dump(mode="json") if zones is not None else None,
        "workstations": [profile.model_dump(mode="json") for profile in workstations],
    }
    if machine_telemetry is not None:
        payload["machine_telemetry"] = machine_telemetry.model_dump(mode="json")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(
    path: Path,
    *,
    check_files: bool = True,
    preset: PresetConfig | None = None,
    zones: ZonesFile | None | object = _CONTEXT_UNSET,
) -> LoadedConfig:
    """Load and validate a YAML run configuration and its context files.

    Args:
        path: Path to the root YAML configuration.
        check_files: When true, referenced zone/workstation files must exist.
        preset: Optional tuning overlay applied after the base configuration validates.
        zones: Zones to use instead of the referenced file, which is not read then.

    Returns:
        A :class:`LoadedConfig` with resolved paths and a deterministic content hash.

    Raises:
        ConfigError: If the YAML, a referenced file, or a cross-file invariant is invalid.
    """
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise ConfigError(f"config file does not exist: {config_path}")

    payload = _read_yaml(config_path)
    config = _load_model(AppConfig, payload, config_path)
    return load_config_context(config, config_path, check_files=check_files, preset=preset, zones=zones)


def load_config_context(
    config: AppConfig,
    config_path: Path,
    *,
    check_files: bool = True,
    preset: PresetConfig | None = None,
    zones: ZonesFile | None | object = _CONTEXT_UNSET,
) -> LoadedConfig:
    """Validate and bind the context files for an already parsed configuration."""
    base_dir = config_path.parent

    zones_path = _resolve_path(base_dir, config.context.zones_file)
    given, zones = zones, None
    if zones_path is not None and given is not None:
        if given is _CONTEXT_UNSET:
            if check_files and not zones_path.exists():
                raise ConfigError(f"zones file does not exist: {zones_path}")
            zones_payload = _read_yaml(zones_path)
            zones = _load_model(ZonesFile, zones_payload, zones_path)
        else:
            zones = cast(ZonesFile, given)
        try:
            validate_zones_file(zones)
        except ZoneError as exc:
            raise ConfigError(f"invalid zones file {zones_path}: {exc}") from exc
        if zones.camera_id != config.camera.id:
            raise ConfigError(
                f"zones file camera_id {zones.camera_id!r} does not match "
                f"camera {config.camera.id!r}"
            )
        if config.camera.resolution is not None and tuple(zones.resolution) != tuple(
            config.camera.resolution
        ):
            raise ConfigError(
                f"zones resolution {tuple(zones.resolution)} does not match camera "
                f"resolution {tuple(config.camera.resolution)}"
            )

    workstation_paths: list[Path] = []
    workstations: list[WorkstationProfile] = []
    for workstation_ref in config.context.workstation_files:
        workstation_path = _resolve_path(base_dir, workstation_ref)
        if workstation_path is None:
            continue
        if check_files and not workstation_path.exists():
            raise ConfigError(f"workstation file does not exist: {workstation_path}")
        workstation_payload = _read_yaml(workstation_path)
        profile = _load_model(WorkstationProfile, workstation_payload, workstation_path)
        if profile.camera_id != config.camera.id:
            raise ConfigError(
                f"workstation {profile.id!r} camera_id {profile.camera_id!r} does not match "
                f"camera {config.camera.id!r}"
            )
        if zones is None:
            raise ConfigError(
                f"workstation {profile.id!r} references zones but no zones file is configured"
            )
        known_zone_ids = {zone.id for zone in zones.zones}
        missing = set(profile.zone_ids) - known_zone_ids
        if missing:
            raise ConfigError(
                f"workstation {profile.id!r} references unknown zones: {sorted(missing)}"
            )
        workstation_paths.append(workstation_path)
        workstations.append(profile)

    ids = [profile.id for profile in workstations]
    if len(ids) != len(set(ids)):
        raise ConfigError("workstation ids must be unique across configured files")

    machine_telemetry_path = _resolve_path(base_dir, config.context.machine_telemetry_file)
    machine_telemetry: MachineTelemetryFile | None = None
    if machine_telemetry_path is not None:
        if check_files and not machine_telemetry_path.exists():
            raise ConfigError(
                f"machine telemetry file does not exist: {machine_telemetry_path}"
            )
        try:
            machine_telemetry = read_machine_telemetry_file(machine_telemetry_path)
        except TelemetryError as exc:
            raise ConfigError(str(exc)) from exc

    if preset is not None:
        config = apply_preset(config, preset)

    return LoadedConfig(
        config=config,
        path=config_path,
        config_hash=_config_hash(config, zones, workstations, machine_telemetry),
        zones=zones,
        zones_path=zones_path,
        workstations=tuple(workstations),
        workstation_paths=tuple(workstation_paths),
        config_text=(
            render_config_text(
                config,
                comment=(
                    f"Effective Lumen configuration: {config_path.name} with a named preset "
                    "overlay."
                ),
            )
            if preset is not None
            else None
        ),
        machine_telemetry=machine_telemetry,
        machine_telemetry_path=machine_telemetry_path,
    )
