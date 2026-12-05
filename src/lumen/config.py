"""Configuration loading, validation, and environment settings.

YAML configuration is strict: unknown keys fail validation instead of being ignored. Referenced
zones and workstation files are resolved relative to the configuration file, validated, and
included in a deterministic configuration hash used by run manifests.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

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


class PerceptionConfig(_ConfigModel):
    """Perception backend configuration."""

    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    phone_detection: PhoneDetectionConfig = Field(default_factory=PhoneDetectionConfig)
    ppe: PpeConfig = Field(default_factory=PpeConfig)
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
    hysteresis_frames: int = Field(default=1, ge=1)
    debounce_gap_frames: int = Field(default=0, ge=0)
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

    zone_entry: ZoneEntryConfig = Field(default_factory=ZoneEntryConfig)
    restricted_zone_entry: RestrictedZoneEntryConfig = Field(
        default_factory=RestrictedZoneEntryConfig
    )
    possible_phone_use: PhoneUseConfig = Field(default_factory=PhoneUseConfig)
    unexpected_absence: AbsenceConfig = Field(default_factory=AbsenceConfig)
    inactivity_candidate: InactivityConfig = Field(default_factory=InactivityConfig)
    possible_missing_ppe: MissingPpeConfig = Field(default_factory=MissingPpeConfig)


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
    head_blur: HeadBlurConfig = Field(default_factory=HeadBlurConfig)


class OutputConfig(_ConfigModel):
    """Run output settings."""

    annotated_video: bool = True
    draw_unconfirmed_phones: bool = False
    draw_ppe_boxes: bool = False
    compact_overlay: bool = True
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


def _lexically_absolute(value: Path) -> Path:
    """Return an absolute normalized path without resolving symlinks."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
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


def unsafe_demo_output_reason(value: Path) -> str | None:
    """Return a rejection reason if ``value`` is a shared, system, or symlinked path."""
    raw_abs = _lexically_absolute(value)
    if raw_abs.is_symlink():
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

    forbidden_subtrees = (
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
    for prefix in forbidden_subtrees:
        prefix_path = Path(prefix)
        for candidate_prefix in (prefix_path, prefix_path.resolve()):
            if resolved == candidate_prefix or resolved.is_relative_to(candidate_prefix):
                return f"demo output directory must not be inside system path {prefix}"

    shared_exact: set[Path] = {
        home,
        cwd,
        Path(tempfile.gettempdir()),
        Path(tempfile.gettempdir()).resolve(),
    }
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

    if resolved in shared_exact or raw_abs in shared_exact:
        return "demo output must be a dedicated leaf directory, not a shared system directory"

    if workspace_root is not None:
        protected_repo_dirs = (
            ".git",
            ".venv",
            "configs",
            "data",
            "demo",
            "docs",
            "landing",
            "models",
            "reports",
            "schemas",
            "src",
            "tests",
        )
        for name in protected_repo_dirs:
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
) -> Path | None:
    """Return a SQLite file path, or ``None`` for non-SQLite/memory URLs."""
    try:
        url = make_url(database_url)
    except Exception as exc:
        raise ConfigError(f"invalid public demo database URL: {exc}") from exc
    if url.get_backend_name() != "sqlite":
        return None
    database = url.database or ""
    if database in {"", ":memory:"} or database.startswith("file:"):
        return None
    raw_db = _lexically_absolute(Path(database))
    if reject_symlink and raw_db.is_symlink():
        raise ConfigError("public demo database path must not be a symlink")
    return raw_db.resolve()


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

    operational_database = _sqlite_database_path(settings.database_url)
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
    if not configured_database_url:
        raise ConfigError("LUMEN_DEMO_DATABASE_URL must be a non-empty SQLite URL")
    database_path = _sqlite_database_path(configured_database_url, reject_symlink=True)
    if database_path is None:
        raise ConfigError(
            "public demo mode requires a file-backed SQLite LUMEN_DEMO_DATABASE_URL"
        )
    if database_path.parent == Path(database_path.anchor):
        raise ConfigError("public demo database must not live in the filesystem root")
    if database_path == operational_database:
        raise ConfigError(
            "public demo database must not reuse the operational database"
        )
    if database_path.is_relative_to(operational_output):
        raise ConfigError(
            "public demo database must not live under LUMEN_OUTPUT_DIR"
        )
    if workspace_root is not None and (
        database_path == (workspace_root / "lumen.db").resolve()
        or database_path.is_relative_to((workspace_root / "outputs").resolve())
    ):
        raise ConfigError(
            "public demo database must not reuse repository operational storage"
        )
    if database_path.exists() and database_path.is_dir():
        raise ConfigError("public demo database path is a directory, not a file")

    # Normalize relative SQLite URLs so validation, bootstrap, and read-only
    # dashboard connections all resolve the exact same isolated file.
    database_url = f"sqlite:///{database_path.as_posix()}"
    return PublicDemoPaths(
        output_dir=output_dir,
        database_url=database_url,
        database_path=database_path,
        session_path=output_dir / "demo_session.json",
    )


class Settings(BaseSettings):
    """Environment-driven settings. No secret is ever written to the repository."""

    model_config = SettingsConfigDict(
        env_prefix="LUMEN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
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
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"

    demo_mode: Literal["normal", "public"] = "normal"
    demo_auto_seed: bool = True
    demo_output_dir: Path = Path("demo_public")
    demo_database_url: str | None = None

    @model_validator(mode="after")
    def _validate_public_demo_storage(self) -> Settings:
        if self.demo_mode == "public":
            public_demo_paths(self)
        return self

    @property
    def has_auth_configured(self) -> bool:
        """Return true when at least one API key (single or role-scoped) is set."""
        return any(
            key is not None
            for key in (
                self.api_key,
                self.viewer_api_key,
                self.reviewer_api_key,
                self.admin_api_key,
            )
        )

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


def render_config_text(config: AppConfig, *, comment: str | None = None) -> str:
    """Serialize a validated configuration as deterministic YAML for run provenance."""
    text = yaml.safe_dump(
        config.model_dump(mode="json"),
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
    )


def _config_hash(
    config: AppConfig,
    zones: ZonesFile | None,
    workstations: list[WorkstationProfile] | tuple[WorkstationProfile, ...],
    machine_telemetry: MachineTelemetryFile | None = None,
) -> str:
    payload: dict[str, Any] = {
        "config": config.model_dump(mode="json"),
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
) -> LoadedConfig:
    """Load and validate a YAML run configuration and its context files.

    Args:
        path: Path to the root YAML configuration.
        check_files: When true, referenced zone/workstation files must exist.
        preset: Optional tuning overlay applied after the base configuration validates.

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
    base_dir = config_path.parent

    zones_path = _resolve_path(base_dir, config.context.zones_file)
    zones: ZonesFile | None = None
    if zones_path is not None:
        if check_files and not zones_path.exists():
            raise ConfigError(f"zones file does not exist: {zones_path}")
        zones_payload = _read_yaml(zones_path)
        zones = _load_model(ZonesFile, zones_payload, zones_path)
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
