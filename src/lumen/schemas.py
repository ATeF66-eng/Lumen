"""Pydantic contracts shared by ingestion, perception, events, storage, and the API.

Phase 1 emits schema version ``1.5``. Records are intentionally explicit: unknown values are
``null`` rather than guessed, and every record that describes a moment in a video carries its
camera, video time, and timestamp provenance.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

SCHEMA_VERSION = "1.5"
SchemaVersion = Literal["1.0", "1.1", "1.2", "1.3", "1.4", "1.5"]
WORKER_ID_PATTERN = r"^W-[0-9]{3,8}$"
DEFAULT_MOTION_THRESHOLD_PX = 3.0

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def ensure_utc(value: datetime | None) -> datetime | None:
    """Validate that a datetime is timezone-aware and normalize it to UTC."""
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware (include an offset or Z)")
    return value.astimezone(UTC)


def _validate_bbox(value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(part) for part in value)
    if not all(math.isfinite(part) for part in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must satisfy x2 > x1 and y2 > y1")
    return (x1, y1, x2, y2)


def _validate_relative_path(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if (
        not value
        or path.is_absolute()
        or PureWindowsPath(value).is_absolute()
        or ".." in path.parts
    ):
        raise ValueError("path must be a non-empty relative path without '..'")
    return path.as_posix()


class LumenModel(BaseModel):
    """Base model with strict unknown-key handling."""

    model_config = ConfigDict(extra="forbid")


class TimestampSource(StrEnum):
    """Where the wall-clock anchor for a record came from."""

    CLI = "cli"
    CONTAINER_METADATA = "container_metadata"
    VIDEO_RELATIVE = "video_relative"
    SYNTHETIC = "synthetic"


TRUSTED_TIMESTAMP_SOURCES: frozenset[TimestampSource] = frozenset(
    {
        TimestampSource.CLI,
        TimestampSource.CONTAINER_METADATA,
        TimestampSource.SYNTHETIC,
    }
)


class ReviewStatus(StrEnum):
    """Human review state. Events are candidates until a person reviews them."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"
    UNCERTAIN = "uncertain"


class EventType(StrEnum):
    """Candidate event names used in Phase 1."""

    ZONE_ENTRY = "zone_entry"
    RESTRICTED_ZONE_ENTRY = "restricted_zone_entry"
    POSSIBLE_PHONE_USE = "possible_phone_use"
    UNEXPECTED_ABSENCE = "unexpected_absence"
    INACTIVITY_CANDIDATE = "inactivity_candidate"
    POSSIBLE_MISSING_PPE = "possible_missing_ppe"


class DismissalReason(StrEnum):
    """What a reviewer says was wrong with a dismissed candidate."""

    TABLET = "tablet"
    OTHER_OBJECT = "other_object"
    NOTHING_THERE = "nothing_there"
    PHONE_NOT_USED = "phone_not_used"
    PHONE_OF_SOMEONE_ELSE = "phone_of_someone_else"
    PPE_WORN = "ppe_worn"
    PPE_NOT_REQUIRED = "ppe_not_required"
    PERSON_MISSED = "person_missed"
    NOT_A_PERSON = "not_a_person"
    RULE_SETTING = "rule_setting"
    OTHER = "other"


_PERSON_REASONS = (
    DismissalReason.NOT_A_PERSON, DismissalReason.RULE_SETTING, DismissalReason.OTHER,
)
DISMISSAL_REASONS: dict[EventType, tuple[DismissalReason, ...]] = {
    EventType.POSSIBLE_PHONE_USE: (
        DismissalReason.TABLET,
        DismissalReason.OTHER_OBJECT,
        DismissalReason.NOTHING_THERE,
        DismissalReason.PHONE_NOT_USED,
        DismissalReason.PHONE_OF_SOMEONE_ELSE,
        DismissalReason.NOT_A_PERSON,
        DismissalReason.OTHER,
    ),
    EventType.POSSIBLE_MISSING_PPE: (
        DismissalReason.PPE_WORN,
        DismissalReason.PPE_NOT_REQUIRED,
        DismissalReason.NOT_A_PERSON,
        DismissalReason.OTHER,
    ),
    EventType.UNEXPECTED_ABSENCE: (
        DismissalReason.PERSON_MISSED, DismissalReason.RULE_SETTING, DismissalReason.OTHER,
    ),
    EventType.ZONE_ENTRY: _PERSON_REASONS,
    EventType.RESTRICTED_ZONE_ENTRY: _PERSON_REASONS,
    EventType.INACTIVITY_CANDIDATE: _PERSON_REASONS,
}


RULE_IDS: frozenset[str] = frozenset(event_type.value for event_type in EventType)


class Posture(StrEnum):
    """Coarse posture from visible leg keypoints. Insufficient evidence is ``unknown``."""

    STANDING = "standing"
    SITTING = "sitting"
    UNKNOWN = "unknown"


class EventStatus(StrEnum):
    """Lifecycle state of an exported event."""

    CLOSED = "closed"
    OPEN_AT_END = "open_at_end"


class RunStatus(StrEnum):
    """Status of a pipeline run manifest."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ZoneKind(StrEnum):
    """Coarse zone purpose. Zone kind does not change the geometry."""

    WORK_AREA = "work_area"
    WALKWAY = "walkway"
    RESTRICTED = "restricted"
    STATION = "station"
    OTHER = "other"


class MachineState(StrEnum):
    """Timestamped machine-cycle state received from KAI or machine telemetry feeds."""

    RUNNING = "running"
    WAITING = "waiting"
    IDLE = "idle"
    MAINTENANCE = "maintenance"
    FAULT = "fault"
    OFF = "off"


WAIT_MACHINE_STATES: frozenset[MachineState] = frozenset(
    {
        MachineState.WAITING,
        MachineState.IDLE,
        MachineState.MAINTENANCE,
        MachineState.FAULT,
        MachineState.OFF,
    }
)


class ModelInfo(LumenModel):
    """Model identity and runtime metadata. Unknown values are explicit nulls."""

    name: str = Field(min_length=1)
    version: str | None = None
    backend: str | None = None
    device: str | None = None


class CameraMetadata(LumenModel):
    """Static camera metadata supplied by configuration."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    location: str | None = None
    resolution: tuple[int, int] | None = None
    timezone: str = "UTC"
    fps: float | None = Field(default=None, gt=0)
    expected_static: bool = True
    motion_threshold_px: float = Field(default=DEFAULT_MOTION_THRESHOLD_PX, gt=0.0)

    @field_validator("resolution")
    @classmethod
    def _valid_resolution(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None and (value[0] <= 0 or value[1] <= 0):
            raise ValueError("resolution must contain positive integers")
        return value

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone: {value}") from exc
        return value


class PhoneConfirmation(LumenModel):
    """Temporal confirmation attached to a raw phone detection.

    Confirmation never changes the phone class, bbox, or confidence. It records that the same
    person track and wrist side produced a plausible phone in at least ``hits`` of the last
    ``window`` processed phone frames. ``contested`` means somebody else could be holding it.
    """

    mode: Literal["full_frame", "tiled", "hand_roi", "person_upper"]
    person_track_id: int = Field(ge=0)
    wrist: Literal["left", "right"]
    hits: int = Field(ge=1)
    window: int = Field(ge=1)
    contested: bool = False

    @model_validator(mode="after")
    def _hits_within_window(self) -> PhoneConfirmation:
        if self.hits > self.window:
            raise ValueError("confirmation hits must not exceed the window")
        return self


class Detection(LumenModel):
    """A single object detection inside a :class:`FrameResult`.

    ``phone_confirmation`` is optional and only present on raw cell-phone detections that reached
    the temporal confirmation threshold. The raw class name, bbox, and confidence stay unchanged.

    ``stitched_from`` is optional and only present on person detections whose newly assigned
    tracker id was merged into a recently lost track by motion-only stitching. It records the
    replaced (newer) id so offline evaluation can count tracklets before stitching. It is never
    an appearance embedding and never links tracks across cameras.

    ``worker_id`` is present only on a person whose printed worker tag is currently confirmed.
    ``None`` means unknown. It never comes from a face or from appearance.
    """

    class_id: int | None = Field(default=None, ge=0)
    class_name: str = Field(min_length=1)
    bbox: tuple[float, float, float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    track_id: int | None = Field(default=None, ge=0)
    stitched_from: int | None = Field(default=None, ge=0)
    model: ModelInfo
    phone_confirmation: PhoneConfirmation | None = None
    worker_id: str | None = Field(default=None, pattern=WORKER_ID_PATTERN)

    @field_validator("bbox")
    @classmethod
    def _valid_bbox(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        return _validate_bbox(value)


class DetectionRecord(Detection):
    """A flat detection row with the frame context needed for ``detections.jsonl``.

    ``FrameResult`` embeds detections for convenient frame-level reads. This record repeats the
    frame and timestamp provenance so detection rows can be filtered or evaluated without
    joining against another file.
    """

    schema_version: SchemaVersion = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    video_time_s: float = Field(ge=0.0)
    timestamp: datetime | None = None
    timestamp_source: TimestampSource

    @field_validator("timestamp")
    @classmethod
    def _utc_timestamp(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value)

    @model_validator(mode="after")
    def _timestamp_consistency(self) -> DetectionRecord:
        if self.timestamp_source is TimestampSource.VIDEO_RELATIVE:
            if self.timestamp is not None:
                raise ValueError("video_relative detections must have timestamp=null")
        elif self.timestamp is None:
            raise ValueError("wall-clock timestamp sources require a timestamp")
        return self


class Keypoint(LumenModel):
    """One COCO-17 keypoint. Missing coordinates are explicit nulls."""

    name: str = Field(min_length=1)
    x: float | None = None
    y: float | None = None
    visibility: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("x", "y")
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("keypoint coordinate must be finite")
        return value

    @model_validator(mode="after")
    def _coordinates_together(self) -> Keypoint:
        if (self.x is None) != (self.y is None):
            raise ValueError("keypoint x and y must both be present or both be null")
        if self.x is None and self.visibility != 0.0:
            raise ValueError("missing keypoint coordinates must have visibility 0")
        return self


class Keypoints(LumenModel):
    """COCO-17 keypoints for one tracked person."""

    track_id: int | None = Field(default=None, ge=0)
    points: list[Keypoint]
    model: ModelInfo

    @field_validator("points")
    @classmethod
    def _coco17(cls, value: list[Keypoint]) -> list[Keypoint]:
        if len(value) != len(COCO_KEYPOINT_NAMES):
            raise ValueError(
                f"expected {len(COCO_KEYPOINT_NAMES)} COCO keypoints, got {len(value)}"
            )
        names = [point.name for point in value]
        if names != list(COCO_KEYPOINT_NAMES):
            raise ValueError("keypoint names must follow COCO-17 order")
        return value


class FrameResult(LumenModel):
    """One processed frame and everything observed in it."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    video_time_s: float = Field(ge=0.0)
    timestamp: datetime | None = None
    timestamp_source: TimestampSource
    detections: list[Detection] = Field(default_factory=list)
    keypoints: list[Keypoints] = Field(default_factory=list)
    processing_ms: float | None = Field(default=None, ge=0.0)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _utc_timestamp(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value)

    @field_validator("stage_timings_ms")
    @classmethod
    def _valid_stage_timings(cls, value: dict[str, float]) -> dict[str, float]:
        for stage, duration in value.items():
            if not stage:
                raise ValueError("stage timing names must be non-empty")
            if not math.isfinite(duration) or duration < 0.0:
                raise ValueError("stage timings must be finite and non-negative")
        return value

    @model_validator(mode="after")
    def _timestamp_consistency(self) -> FrameResult:
        if self.timestamp_source is TimestampSource.VIDEO_RELATIVE:
            if self.timestamp is not None:
                raise ValueError("video_relative frames must have timestamp=null")
        elif self.timestamp is None:
            raise ValueError("wall-clock timestamp sources require a timestamp")
        return self


class MovementFeatures(LumenModel):
    """Sliding-window movement features for one temporary track.

    These are observations derived from tracked boxes and COCO-17 keypoints, not worker scores,
    intent, or productivity measures. Window bounds describe the samples actually used, so a
    short or sparse window stays visible to consumers. Keypoint-derived values are null when the
    evidence is insufficient; posture is ``unknown`` rather than guessed.
    """

    schema_version: SchemaVersion = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    track_id: int = Field(ge=0)
    window_start_frame: int = Field(ge=0)
    window_end_frame: int = Field(ge=0)
    window_start_video_time_s: float = Field(ge=0.0)
    window_end_video_time_s: float = Field(ge=0.0)
    start_timestamp: datetime | None = None
    end_timestamp: datetime | None = None
    timestamp_source: TimestampSource
    frame_count: int = Field(ge=1)
    pose_frame_count: int = Field(ge=0)
    visibility_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    normalized_keypoint_displacement: float | None = Field(default=None, ge=0.0)
    centroid_speed_px_s: float | None = Field(default=None, ge=0.0)
    normalized_centroid_speed: float | None = Field(default=None, ge=0.0)
    person_height_px: float | None = Field(default=None, gt=0.0)
    posture: Posture = Posture.UNKNOWN
    model_info: list[ModelInfo] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("start_timestamp", "end_timestamp", "created_at")
    @classmethod
    def _utc_timestamps(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value)

    @model_validator(mode="after")
    def _window_consistency(self) -> MovementFeatures:
        if self.window_end_frame < self.window_start_frame:
            raise ValueError(
                "window_end_frame must be greater than or equal to window_start_frame"
            )
        if self.window_end_video_time_s < self.window_start_video_time_s:
            raise ValueError(
                "window_end_video_time_s must be greater than or equal to "
                "window_start_video_time_s"
            )
        if self.pose_frame_count > self.frame_count:
            raise ValueError("pose_frame_count must not exceed frame_count")
        if self.timestamp_source is TimestampSource.VIDEO_RELATIVE:
            if self.start_timestamp is not None or self.end_timestamp is not None:
                raise ValueError(
                    "video_relative feature windows must have null wall-clock timestamps"
                )
        elif self.start_timestamp is None or self.end_timestamp is None:
            raise ValueError("wall-clock timestamp sources require start and end timestamps")
        return self


class TrainingFrame(LumenModel):
    """A frame saved without drawn boxes, so a reviewed event can become a training image."""

    path: str
    frame_index: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def _path(cls, value: str) -> str:
        return _validate_relative_path(value)


class EventEvidence(LumenModel):
    """Paths and frame references supporting an event. Paths are run-relative."""

    clip_path: str | None = None
    keyframe_paths: list[str] = Field(default_factory=list)
    training_frames: list[TrainingFrame] = Field(default_factory=list)
    start_frame: int | None = Field(default=None, ge=0)
    end_frame: int | None = Field(default=None, ge=0)
    frame_count: int | None = Field(default=None, ge=0)
    bbox: tuple[float, float, float, float] | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def image_paths(self) -> list[str]:
        """Every image file belonging to the event, for storage and deletion."""
        return [*self.keyframe_paths, *(frame.path for frame in self.training_frames)]

    @field_validator("clip_path")
    @classmethod
    def _clip_path(cls, value: str | None) -> str | None:
        return None if value is None else _validate_relative_path(value)

    @field_validator("keyframe_paths")
    @classmethod
    def _keyframe_paths(cls, value: list[str]) -> list[str]:
        return [_validate_relative_path(path) for path in value]

    @field_validator("bbox")
    @classmethod
    def _bbox(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        return None if value is None else _validate_bbox(value)

    @model_validator(mode="after")
    def _frame_range(self) -> EventEvidence:
        if (
            self.start_frame is not None
            and self.end_frame is not None
            and self.end_frame < self.start_frame
        ):
            raise ValueError("end_frame must be greater than or equal to start_frame")
        return self


class WorkerIdentity(LumenModel):
    """A registered worker recognized by repeated readings of their printed tag."""

    worker_id: str = Field(pattern=WORKER_ID_PATTERN)
    method: Literal["tag"] = "tag"
    tag_code: int = Field(ge=0)
    tag_reads: int = Field(ge=1)


class Event(LumenModel):
    """A reviewable candidate event. Never a conclusion about a person.

    ``worker`` is set only when one worker was confirmed for the whole event. ``None`` means
    unknown. Reviewer corrections are stored separately and never change this automatic result.
    """

    schema_version: SchemaVersion = SCHEMA_VERSION
    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    event_type: EventType
    event_status: EventStatus = EventStatus.CLOSED
    track_id: int | None = Field(default=None, ge=0)
    zone_id: str | None = None
    workstation_id: str | None = None
    start_video_time_s: float = Field(ge=0.0)
    end_video_time_s: float = Field(ge=0.0)
    start_timestamp: datetime | None = None
    end_timestamp: datetime | None = None
    timestamp_source: TimestampSource
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_basis: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    rule_version: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    explanation: str = Field(min_length=1)
    evidence: EventEvidence = Field(default_factory=EventEvidence)
    worker: WorkerIdentity | None = None
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_note: str | None = None
    dismissal_reason: DismissalReason | None = None
    reviewed_at: datetime | None = None
    model_info: list[ModelInfo] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("start_timestamp", "end_timestamp", "reviewed_at", "created_at")
    @classmethod
    def _utc_timestamps(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value)

    @field_validator("params")
    @classmethod
    def _json_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("params must be JSON-serializable") from exc
        return value

    @model_validator(mode="after")
    def _event_consistency(self) -> Event:
        if self.end_video_time_s < self.start_video_time_s:
            raise ValueError("end_video_time_s must be greater than or equal to start_video_time_s")
        if self.timestamp_source is TimestampSource.VIDEO_RELATIVE:
            if self.start_timestamp is not None or self.end_timestamp is not None:
                raise ValueError("video_relative events must have null wall-clock timestamps")
        elif self.start_timestamp is None or self.end_timestamp is None:
            raise ValueError("wall-clock timestamp sources require start and end timestamps")
        if self.review_status is not ReviewStatus.PENDING and self.reviewed_at is None:
            raise ValueError("reviewed events must include reviewed_at")
        if self.dismissal_reason is not None and self.review_status is not ReviewStatus.DISMISSED:
            raise ValueError("only dismissed events can have a dismissal_reason")
        return self


class Zone(LumenModel):
    """A static polygon zone in native video pixel coordinates."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    resolution: tuple[int, int]
    polygon: list[tuple[float, float]]
    kind: ZoneKind = ZoneKind.WORK_AREA
    emit_entry: bool = True
    enabled: bool = True
    notes: str | None = None

    @field_validator("resolution")
    @classmethod
    def _valid_resolution(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("resolution must contain positive integers")
        return value

    @field_validator("polygon")
    @classmethod
    def _valid_polygon(cls, value: list[tuple[float, float]]) -> list[tuple[float, float]]:
        points = [(float(x), float(y)) for x, y in value]
        if len(points) >= 2 and points[0] == points[-1]:
            points = points[:-1]
        if len(points) < 3:
            raise ValueError("polygon must contain at least three distinct points")
        if len(set(points)) < 3:
            raise ValueError("polygon must contain at least three distinct points")
        for x, y in points:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("polygon coordinates must be finite")
            if x < 0 or y < 0:
                raise ValueError("polygon coordinates must be non-negative native pixels")
        return points

    @model_validator(mode="after")
    def _within_resolution(self) -> Zone:
        width, height = self.resolution
        for x, y in self.polygon:
            if x > width or y > height:
                raise ValueError(
                    f"polygon point ({x}, {y}) lies outside resolution {width}x{height}"
                )
        return self


class ZonesFile(LumenModel):
    """A camera-specific zones YAML document."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    camera_id: str = Field(min_length=1)
    resolution: tuple[int, int]
    zones: list[Zone] = Field(default_factory=list)

    @field_validator("resolution")
    @classmethod
    def _valid_resolution(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError("resolution must contain positive integers")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> ZonesFile:
        ids = [zone.id for zone in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError("zone ids must be unique within a zones file")
        for zone in self.zones:
            if zone.camera_id != self.camera_id:
                raise ValueError(f"zone {zone.id!r} camera_id does not match the zones file")
            if tuple(zone.resolution) != tuple(self.resolution):
                raise ValueError(f"zone {zone.id!r} resolution does not match the zones file")
        return self


class OccupancyWindow(LumenModel):
    """A weekly wall-clock window when a workstation is expected to be occupied.

    Windows are same-day and use a half-open interval: ``start_time`` is inside the window and
    ``end_time`` is not.
    """

    days: list[str]
    start_time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end_time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    timezone: str = "UTC"

    @field_validator("days")
    @classmethod
    def _valid_days(cls, value: list[str]) -> list[str]:
        allowed = {"mon", "tue", "wed", "thu", "fri", "sat", "sun"}
        normalized = [day.lower() for day in value]
        if not normalized or any(day not in allowed for day in normalized):
            raise ValueError("days must use mon..sun")
        if len(normalized) != len(set(normalized)):
            raise ValueError("days must be unique")
        return normalized

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone: {value}") from exc
        return value

    @model_validator(mode="after")
    def _ordered(self) -> OccupancyWindow:
        if self.start_time >= self.end_time:
            raise ValueError("occupancy windows cannot cross midnight in Phase 1")
        return self


class WorkstationProfile(LumenModel):
    """Task context for a station. Rules read this context; it never scores people."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    zone_ids: list[str] = Field(min_length=1)
    expected_occupancy: list[OccupancyWindow] = Field(default_factory=list)
    stationary_task: bool = False
    allowed_wait: bool = False
    rule_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    notes: str | None = None

    @field_validator("zone_ids")
    @classmethod
    def _unique_zone_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("zone_ids must be unique")
        return value

    @field_validator("rule_overrides")
    @classmethod
    def _known_rules(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        unknown = set(value) - RULE_IDS
        if unknown:
            raise ValueError(f"unknown rule ids in rule_overrides: {sorted(unknown)}")
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("rule_overrides must be JSON-serializable") from exc
        return value


class MachineStateRecord(LumenModel):
    """One timestamped machine state from KAI telemetry or PLC bridge feeds."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    workstation_id: str = Field(min_length=1)
    camera_id: str | None = None
    state: MachineState
    timestamp: datetime
    source: str = Field(default="kai", min_length=1)
    cycle_id: str | None = None
    notes: str | None = None

    @field_validator("timestamp")
    @classmethod
    def _utc_timestamp(cls, value: datetime) -> datetime:
        result = ensure_utc(value)
        if result is None:  # pragma: no cover - pydantic prevents null
            raise ValueError("timestamp is required")
        return result


class MachineTelemetryFile(LumenModel):
    """Collection of timestamped machine-state records loaded for offline or batch runs."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    states: list[MachineStateRecord] = Field(default_factory=list)


class CameraMotionStats(LumenModel):
    """Global camera-motion statistics for one run.

    Motion is measured between consecutive processed frames in native pixels. ``exceeded`` means
    sustained motion crossed ``threshold_px``; it never suppresses events.
    """

    expected_static: bool
    threshold_px: float = Field(gt=0.0)
    frames_analyzed: int = Field(ge=0)
    frames_with_motion: int = Field(ge=0)
    median_motion_px: float | None = Field(default=None, ge=0.0)
    p95_motion_px: float | None = Field(default=None, ge=0.0)
    max_motion_px: float | None = Field(default=None, ge=0.0)
    exceeded: bool = False

    @model_validator(mode="after")
    def _consistent_counts(self) -> CameraMotionStats:
        if self.frames_with_motion > self.frames_analyzed:
            raise ValueError("frames_with_motion must not exceed frames_analyzed")
        values = [
            value
            for value in (self.median_motion_px, self.p95_motion_px, self.max_motion_px)
            if value is not None
        ]
        if self.frames_analyzed == 0 and values:
            raise ValueError("motion values require at least one analyzed frame")
        if self.frames_analyzed > 0 and not values:
            raise ValueError("analyzed frames require motion values")
        return self


RuleCoverageCount = Annotated[int, Field(ge=0, strict=True)]
CoverageHash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
CoverageReason = Literal[
    "disabled_by_config",
    "missing_context",
    "missing_backend",
    "untrusted_clock",
    "unsupported_target",
    "no_applicable_opportunities",
    "insufficient_observations",
    "processing_interrupted",
    "evaluation_error",
    "decode_failure",
    "temporal_alignment_unverified",
    "candidate_attribution_unavailable",
]

CoverageTermination = Literal[
    "end_of_input", "processing_limit", "interval_limit", "coverage_blocked", "cancelled",
    "processing_error", "evaluation_error", "premature_decode_failure", "decode_exception",
    "unknown",
]


class CoverageMeasurement(LumenModel):
    """Readiness and explicit evaluation evidence for a rule or a target."""

    readiness: Literal["pending", "ready", "skipped", "blocked"]
    evaluation: Literal["evaluated", "partial", "not_applicable", "not_started"]
    reason_codes: list[CoverageReason] = Field(default_factory=list)
    candidate_count: RuleCoverageCount | None = None
    applicable_opportunities: RuleCoverageCount | None = None
    evaluated_opportunities: RuleCoverageCount | None = None
    runtime_counts: dict[str, RuleCoverageCount | None] | None = None

    @model_validator(mode="after")
    def _measurement_consistency(self) -> CoverageMeasurement:
        applicable, evaluated = self.applicable_opportunities, self.evaluated_opportunities
        if applicable is not None and evaluated is not None and evaluated > applicable:
            raise ValueError("evaluated_opportunities must not exceed applicable_opportunities")
        if self.readiness != "ready" and self.evaluation != "not_started":
            raise ValueError("evaluation requires ready readiness")
        if (
            self.readiness in {"skipped", "blocked"}
            or self.evaluation in {"partial", "not_applicable"}
        ) and not self.reason_codes:
            raise ValueError("skipped, blocked, partial, or not_applicable requires a reason code")
        if len(self.reason_codes) != len(set(self.reason_codes)):
            raise ValueError("reason_codes must be unique")
        if self.evaluation in {"not_started", "not_applicable"}:
            if evaluated or self.candidate_count:
                raise ValueError("evaluation state does not allow evaluated work or candidates")
            if self.evaluation == "not_applicable" and applicable:
                raise ValueError("not_applicable does not allow applicable opportunities")
        if self.evaluation == "evaluated" and (
            applicable == 0
            or evaluated == 0
            or (applicable is not None and evaluated is not None and evaluated != applicable)
        ):
            raise ValueError(
                "evaluated requires full coverage of measured applicable opportunities"
            )
        return self


class RuleTargetCoverage(CoverageMeasurement):
    """Coverage for one camera, zone, workstation, or PPE item."""

    scope: Literal["camera", "zone", "workstation", "ppe_item"]
    target_id: str = Field(min_length=1)
    zone_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _target_identity(self) -> RuleTargetCoverage:
        if self.zone_id is not None and self.scope != "ppe_item":
            raise ValueError("zone_id qualifies only a ppe_item target")
        return self


class RuleCoverage(CoverageMeasurement):
    """Coverage for one configured rule, with independent measurements for its targets."""

    rule_id: EventType
    rule_version: str = Field(min_length=1)
    intent: Literal["required", "optional", "disabled"]
    targets: list[RuleTargetCoverage] = Field(default_factory=list)

    @model_validator(mode="after")
    def _rule_consistency(self) -> RuleCoverage:
        if self.intent == "disabled":
            if self.readiness != "skipped" or "disabled_by_config" not in self.reason_codes:
                raise ValueError("disabled rules must be skipped with reason disabled_by_config")
            if any(target.readiness != "skipped" for target in self.targets):
                raise ValueError("disabled rules cannot have active targets")
        elif "disabled_by_config" in self.reason_codes:
            raise ValueError("disabled_by_config requires disabled rule intent")
        if self.intent == "required" and self.readiness == "skipped":
            raise ValueError("an unavailable required rule must be blocked, not skipped")
        if self.intent == "optional" and self.readiness == "blocked":
            raise ValueError("an unavailable optional rule must be skipped, not blocked")
        identity = {(target.scope, target.target_id, target.zone_id) for target in self.targets}
        if len(identity) != len(self.targets):
            raise ValueError("rule targets must have unique identities")
        states = {
            target.evaluation for target in self.targets
            if not (self.intent == "optional" and target.readiness == "skipped")
        }
        if (
            self.evaluation == "evaluated"
            and states
            and ("evaluated" not in states or states - {"evaluated", "not_applicable"})
        ):
            raise ValueError("evaluated rule has targets without complete evaluation")
        if self.evaluation in {"not_started", "not_applicable"} and states - {self.evaluation}:
            raise ValueError("rule evaluation is inconsistent with target evaluation")
        return self


class CoverageInterval(LumenModel):
    """Processed interval in seconds relative to the start of the source video."""

    start_video_time_s: float = Field(ge=0.0, allow_inf_nan=False)
    end_video_time_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _interval_order(self) -> CoverageInterval:
        if self.end_video_time_s is not None and self.end_video_time_s < self.start_video_time_s:
            raise ValueError("end_video_time_s must not precede start_video_time_s")
        return self


class CoverageVideoEvidence(LumenModel):
    """Observed source and sampling progress, using zero-based frame indices."""

    source_frame_count: RuleCoverageCount | None = None
    reported_source_frame_count: RuleCoverageCount | None = None
    decoded_frames: RuleCoverageCount | None = None
    sampled_frames: RuleCoverageCount
    processed_frames: RuleCoverageCount
    inference_frames: RuleCoverageCount
    evaluation_errors: RuleCoverageCount
    expected_processed_frames: RuleCoverageCount | None = None
    last_decoded_frame: RuleCoverageCount | None = None
    last_processed_frame: RuleCoverageCount | None = None
    timing: Literal["verified_nominal", "nominal_only", "divergent", "unknown"]

    @model_validator(mode="after")
    def _frame_progress(self) -> CoverageVideoEvidence:
        if max(self.processed_frames, self.inference_frames) > self.sampled_frames:
            raise ValueError("processed and inference frames must have been sampled")
        if self.decoded_frames is not None and self.sampled_frames > self.decoded_frames:
            raise ValueError("sampled frames must have been decoded")
        return self


class CoverageCandidateTarget(LumenModel):
    scope: Literal["camera", "zone", "workstation", "ppe_item"]
    target_id: str = Field(min_length=1)
    zone_id: str | None = None


class CoverageCandidate(LumenModel):
    event_id: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    rule_version: str = Field(min_length=1)
    targets: list[CoverageCandidateTarget]
    unattributed_reason: Literal["unknown_rule_version", "missing_stable_target"] | None = None


class CoverageProvenance(LumenModel):
    input_kind: Literal["synthetic", "unverified"]
    perception: Literal["real_model", "fake", "unverified"]


class RunRuleCoverage(LumenModel):
    """Versioned coverage report for the effective configuration of a run."""

    schema_version: Literal["1.0"]
    outcome: Literal["complete", "complete_with_skips", "blocked", "incomplete", "unknown"]
    config_hash: CoverageHash
    profile_id: str | None = Field(default=None, min_length=1)
    context_hash: CoverageHash | None = None
    processing_interval: CoverageInterval | None = None
    termination_reason: CoverageTermination | None = None
    rules: list[RuleCoverage] = Field(default_factory=list)
    video_evidence: CoverageVideoEvidence | None = None
    provenance: CoverageProvenance | None = None
    finalized_candidates: list[CoverageCandidate] | None = None
    unattributed_candidate_count: RuleCoverageCount | None = None

    @model_validator(mode="after")
    def _outcome_consistency(self) -> RunRuleCoverage:
        if len({rule.rule_id for rule in self.rules}) != len(self.rules):
            raise ValueError("coverage rules must have unique rule IDs")
        if self.outcome != "unknown" and not self.rules:
            raise ValueError("a known coverage outcome requires rule records")
        blocked = any(rule.readiness == "blocked" for rule in self.rules)
        if blocked != (self.outcome == "blocked"):
            raise ValueError("a blocked rule requires a blocked outcome and vice versa")
        if self.termination_reason == "coverage_blocked" and not blocked:
            raise ValueError("coverage_blocked termination requires a blocked rule")
        if self.video_evidence is not None and self.termination_reason is None:
            raise ValueError("runtime video evidence requires a termination reason")
        if self.outcome in {"blocked", "unknown"}:
            return self
        interrupted = self.termination_reason in {
            "cancelled", "processing_error", "evaluation_error", "premature_decode_failure",
            "decode_exception", "unknown",
        }
        applicable_rules = [rule for rule in self.rules if rule.intent != "disabled"]
        skips = any(
            rule.readiness == "skipped"
            or any(target.readiness == "skipped" for target in rule.targets)
            for rule in applicable_rules
        )
        unfinished = any(
            rule.readiness != "skipped" and rule.evaluation in {"not_started", "partial"}
            for rule in applicable_rules
        )
        if interrupted or unfinished or self.unattributed_candidate_count or (
            self.video_evidence is not None and not self.video_evidence.processed_frames
        ):
            expected = "incomplete"
        else:
            expected = "complete_with_skips" if skips else "complete"
        if self.outcome != expected:
            raise ValueError(f"coverage outcome must be {expected} for the supplied evidence")
        return self


class TimingDistribution(LumenModel):
    """Milliseconds accumulated for one run timing series."""

    count: int = Field(ge=0)
    total_ms: float = Field(ge=0, allow_inf_nan=False)
    p50_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    p95_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class RunTimings(LumenModel):
    """Run-level timing summary, available even when JSONL output is disabled."""

    perception: TimingDistribution
    stages: dict[str, TimingDistribution]


class WorkerAliasBinding(LumenModel):
    """One reviewer-created camera/run/temporary-track association."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    camera_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    track_id: int = Field(ge=0)
    alias: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    updated_by: str = Field(min_length=1, max_length=64)
    updated_at: datetime

    @field_validator("updated_at")
    @classmethod
    def _utc_updated_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


KpiUnit = Literal["ratio", "count", "s", "ms", "MiB", "fps", "per_camera_hour", "percent"]
KpiState = Literal["measured", "not_evaluated", "undefined"]



class RunManifest(LumenModel):
    """Traceability record written next to every run's outputs."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    lumen_version: str = Field(min_length=1)
    git_commit: str | None = None
    git_dirty: bool = False
    config_path: str = Field(min_length=1)
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    video_path: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    timestamp_anchor: datetime | None = None
    timestamp_source: TimestampSource
    target_fps: float = Field(gt=0.0)
    source_fps: float = Field(gt=0.0)
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    processed_frames: int = Field(ge=0)
    duration_s: float = Field(ge=0.0)
    started_at: datetime
    finished_at: datetime
    device: str = Field(min_length=1)
    peak_rss_mb: float | None = Field(default=None, ge=0.0)
    models: list[ModelInfo] = Field(default_factory=list)
    outputs: dict[str, str] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    camera_motion: CameraMotionStats | None = None
    rule_coverage: RunRuleCoverage | None = None
    timings: RunTimings | None = None
    status: RunStatus = RunStatus.RUNNING
    error: str | None = None
    python_version: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    seed: int

    @model_serializer(mode="wrap")
    def _omit_absent_coverage(self, handler: SerializerFunctionWrapHandler):
        payload = handler(self)
        for name in ("rule_coverage", "timings"):
            if payload.get(name) is None:
                payload.pop(name, None)
        return payload

    @field_validator("timestamp_anchor", "started_at", "finished_at")
    @classmethod
    def _utc_timestamps(cls, value: datetime | None) -> datetime | None:
        return ensure_utc(value)

    @field_validator("peak_rss_mb")
    @classmethod
    def _finite_peak_rss(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("peak_rss_mb must be finite")
        return value

    @model_validator(mode="after")
    def _manifest_consistency(self) -> RunManifest:
        if self.rule_coverage is not None and self.rule_coverage.config_hash != self.config_hash:
            raise ValueError("rule_coverage.config_hash must match the manifest config_hash")
        if self.finished_at < self.started_at:
            raise ValueError("finished_at must be greater than or equal to started_at")
        if self.timestamp_source is TimestampSource.VIDEO_RELATIVE:
            if self.timestamp_anchor is not None:
                raise ValueError("video_relative manifests must have timestamp_anchor=null")
        elif self.timestamp_anchor is None:
            raise ValueError("wall-clock timestamp sources require timestamp_anchor")
        if self.status is RunStatus.FAILED and not self.error:
            raise ValueError("failed runs must include an error message")
        if self.status is RunStatus.COMPLETED and self.error is not None:
            raise ValueError("completed runs must not include an error message")
        return self


class AuditEntry(LumenModel):
    """One immutable audit record for a review or purge action."""

    schema_version: SchemaVersion = SCHEMA_VERSION
    audit_id: int = Field(ge=1)
    event_id: str | None = None
    run_id: str | None = None
    action: str = Field(min_length=1)
    previous_value: dict[str, Any] | None = None
    new_value: dict[str, Any] | None = None
    note: str | None = None
    actor: str = Field(min_length=1)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _utc_created_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "audit_entry": AuditEntry,
    "camera_metadata": CameraMetadata,
    "detection": Detection,
    "detection_record": DetectionRecord,
    "event": Event,
    "frame_result": FrameResult,
    "keypoints": Keypoints,
    "machine_state_record": MachineStateRecord,
    "machine_telemetry_file": MachineTelemetryFile,
    "model_info": ModelInfo,
    "movement_features": MovementFeatures,
    "phone_confirmation": PhoneConfirmation,
    "run_manifest": RunManifest,
    "worker_alias_binding": WorkerAliasBinding,
    "worker_identity": WorkerIdentity,
    "workstation_profile": WorkstationProfile,
    "zone": Zone,
    "zones_file": ZonesFile,
}


def export_schemas(out_dir: Path) -> list[Path]:
    """Write deterministic JSON Schemas for all public contracts.

    Args:
        out_dir: Directory that receives one JSON file per schema.

    Returns:
        Paths written, sorted by filename.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in sorted(SCHEMA_MODELS):
        model = SCHEMA_MODELS[name]
        schema = model.model_json_schema()
        payload = {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}
        path = out_dir / f"{name}.json"
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        written.append(path)
    return written
