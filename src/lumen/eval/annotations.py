"""Load run artifacts and evaluation ground truth.

Detection ground truth uses COCO JSON, tracking ground truth uses MOT ``gt.txt`` rows, and event
ground truth uses a small Lumen JSON document of labeled video-time intervals. The loaders reject
ambiguous inputs instead of silently guessing frame or category mappings.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from lumen.eval.errors import EvalError
from lumen.schemas import DetectionRecord, Event, EventType, LumenModel, RunManifest


@dataclass(frozen=True)
class CocoBox:
    """One non-crowd COCO annotation mapped to a run frame."""

    image_id: int
    frame_index: int
    category: str
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class CocoGroundTruth:
    """COCO detection annotations with an explicit image-to-frame mapping."""

    categories: dict[int, str]
    image_frames: dict[int, int]
    boxes: tuple[CocoBox, ...]
    crowd_count: int

    @property
    def frame_indices(self) -> frozenset[int]:
        """Frames covered by the ground truth."""
        return frozenset(self.image_frames.values())


@dataclass(frozen=True)
class MotBox:
    """One active MOT ground-truth box for a processed frame."""

    frame_index: int
    track_id: int
    bbox: tuple[float, float, float, float]
    visibility: float


class EventInterval(LumenModel):
    """One labeled event interval in video-relative seconds."""

    event_type: EventType
    start_video_time_s: float = Field(ge=0.0)
    end_video_time_s: float = Field(ge=0.0)
    zone_id: str | None = None
    workstation_id: str | None = None
    track_id: int | None = Field(default=None, ge=0)
    notes: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> EventInterval:
        if self.end_video_time_s < self.start_video_time_s:
            raise ValueError("end_video_time_s must be greater than or equal to start")
        return self


class EventAnnotationFile(LumenModel):
    """A camera-scoped event annotation document."""

    schema_version: Literal["1.0"]
    camera_id: str = Field(min_length=1)
    events: list[EventInterval] = Field(default_factory=list)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvalError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvalError(f"invalid JSON in {path}: {exc}") from exc


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvalError(f"{context} must be a JSON object")
    return value


def _require_list(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise EvalError(f"{context} must be a JSON array")
    return value


def _require_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalError(f"{context} must be an integer")
    return value


def _require_number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalError(f"{context} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise EvalError(f"{context} must be finite")
    return number


def load_coco_ground_truth(path: Path) -> CocoGroundTruth:
    """Load COCO detection annotations.

    Image ``id`` values are used as run frame indices unless an integer ``frame_index`` field is
    present. Category names must match detector class names. Crowd annotations are counted but
    never matched.
    """
    path = Path(path)
    payload = _require_mapping(_read_json(path), str(path))

    categories_raw = _require_list(payload.get("categories"), f"{path}: categories")
    categories: dict[int, str] = {}
    category_names: set[str] = set()
    for index, item in enumerate(categories_raw):
        category = _require_mapping(item, f"{path}: categories[{index}]")
        category_id = _require_int(
            category.get("id"), f"{path}: categories[{index}].id"
        )
        name = category.get("name")
        if not isinstance(name, str) or not name:
            raise EvalError(f"{path}: categories[{index}].name must be a non-empty string")
        if category_id in categories:
            raise EvalError(f"{path}: duplicate category id {category_id}")
        if name in category_names:
            raise EvalError(f"{path}: duplicate category name {name!r}")
        categories[category_id] = name
        category_names.add(name)

    images_raw = _require_list(payload.get("images"), f"{path}: images")
    image_frames: dict[int, int] = {}
    frame_images: dict[int, int] = {}
    for index, item in enumerate(images_raw):
        image = _require_mapping(item, f"{path}: images[{index}]")
        image_id = _require_int(image.get("id"), f"{path}: images[{index}].id")
        raw_frame = image.get("frame_index", image_id)
        frame_index = _require_int(raw_frame, f"{path}: images[{index}].frame_index")
        if image_id in image_frames:
            raise EvalError(f"{path}: duplicate image id {image_id}")
        if frame_index < 0:
            raise EvalError(f"{path}: frame_index must be non-negative")
        if frame_index in frame_images:
            raise EvalError(
                f"{path}: image ids {frame_images[frame_index]} and {image_id} map to the same "
                f"frame_index {frame_index}"
            )
        image_frames[image_id] = frame_index
        frame_images[frame_index] = image_id

    annotations_raw = _require_list(payload.get("annotations"), f"{path}: annotations")
    boxes: list[CocoBox] = []
    crowd_count = 0
    for index, item in enumerate(annotations_raw):
        annotation = _require_mapping(item, f"{path}: annotations[{index}]")
        image_id = _require_int(
            annotation.get("image_id"), f"{path}: annotations[{index}].image_id"
        )
        if image_id not in image_frames:
            raise EvalError(
                f"{path}: annotations[{index}] references unknown image id {image_id}"
            )
        category_id = _require_int(
            annotation.get("category_id"), f"{path}: annotations[{index}].category_id"
        )
        if category_id not in categories:
            raise EvalError(
                f"{path}: annotations[{index}] references unknown category id {category_id}"
            )
        bbox_raw = _require_list(
            annotation.get("bbox"), f"{path}: annotations[{index}].bbox"
        )
        if len(bbox_raw) != 4:
            raise EvalError(f"{path}: annotations[{index}].bbox must have four values")
        x, y, width, height = (
            _require_number(value, f"{path}: annotations[{index}].bbox[{position}]")
            for position, value in enumerate(bbox_raw)
        )
        if width <= 0.0 or height <= 0.0:
            raise EvalError(f"{path}: annotations[{index}].bbox must have positive size")
        is_crowd = annotation.get("iscrowd", 0) in (1, True)
        if is_crowd:
            crowd_count += 1
            continue
        boxes.append(
            CocoBox(
                image_id=image_id,
                frame_index=image_frames[image_id],
                category=categories[category_id],
                bbox=(x, y, x + width, y + height),
            )
        )

    boxes.sort(key=lambda box: (box.frame_index, box.category, box.bbox))
    return CocoGroundTruth(
        categories=categories,
        image_frames=image_frames,
        boxes=tuple(boxes),
        crowd_count=crowd_count,
    )


def load_mot_ground_truth(
    path: Path,
    *,
    mot_class: int = 1,
    min_visibility: float = 0.0,
) -> tuple[MotBox, ...]:
    """Load MOT ``gt.txt`` rows for one class.

    MOT frame numbers are 1-based and are mapped to the run's 0-based ``frame_index``. Rows with
    ``conf < 1``, another class, or visibility below ``min_visibility`` are ignored. Ground truth
    must describe the frames the run actually processed.
    """
    path = Path(path)
    if not 0.0 <= min_visibility <= 1.0:
        raise EvalError("min_visibility must be between 0 and 1")
    if mot_class < 0:
        raise EvalError("mot_class must be non-negative")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvalError(f"cannot read {path}: {exc}") from exc

    boxes: list[MotBox] = []
    seen: set[tuple[int, int]] = set()
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 6:
            raise EvalError(
                f"{path}:{line_number}: expected at least six MOT fields "
                "(frame,id,x,y,width,height)"
            )
        try:
            frame = int(parts[0])
            track_id = int(parts[1])
            x = float(parts[2])
            y = float(parts[3])
            width = float(parts[4])
            height = float(parts[5])
            confidence = float(parts[6]) if len(parts) > 6 else 1.0
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
        except ValueError as exc:
            raise EvalError(f"{path}:{line_number}: invalid MOT row: {exc}") from exc
        if frame < 1 or track_id < 1:
            raise EvalError(f"{path}:{line_number}: frame and track id must be positive")
        if not all(math.isfinite(value) for value in (x, y, width, height, confidence, visibility)):
            raise EvalError(f"{path}:{line_number}: MOT values must be finite")
        if width <= 0.0 or height <= 0.0:
            raise EvalError(f"{path}:{line_number}: MOT box must have positive size")
        if not 0.0 <= visibility <= 1.0:
            raise EvalError(f"{path}:{line_number}: visibility must be between 0 and 1")
        if confidence < 1.0 or class_id != mot_class or visibility < min_visibility:
            continue
        key = (frame - 1, track_id)
        if key in seen:
            raise EvalError(
                f"{path}:{line_number}: duplicate track id {track_id} in frame {frame}"
            )
        seen.add(key)
        boxes.append(
            MotBox(
                frame_index=frame - 1,
                track_id=track_id,
                bbox=(x, y, x + width, y + height),
                visibility=visibility,
            )
        )

    boxes.sort(key=lambda box: (box.frame_index, box.track_id))
    return tuple(boxes)


def load_event_annotations(path: Path) -> EventAnnotationFile:
    """Load a Lumen event annotation document."""
    path = Path(path)
    payload = _read_json(path)
    try:
        return EventAnnotationFile.model_validate(payload)
    except ValidationError as exc:
        raise EvalError(f"invalid event annotations in {path}: {exc}") from exc


def resolve_run_artifact(
    run_dir: Path,
    manifest_outputs: dict[str, str],
    key: str,
    default: str,
) -> Path | None:
    """Resolve an optional generated artifact inside its run directory."""
    relative = manifest_outputs.get(key, default)
    if not relative:
        return None
    candidate = Path(relative)
    if candidate.is_absolute():
        raise EvalError(f"manifest output {key!r} must be a relative path")
    root = Path(run_dir).resolve()
    resolved = (root / candidate).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise EvalError(f"manifest output {key!r} escapes the run directory")
    return resolved if resolved.is_file() else None


def read_manifest(run_dir: Path) -> RunManifest:
    """Read and validate ``manifest.json`` from a run directory."""
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        raise EvalError(f"run manifest not found: {path}")
    try:
        return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise EvalError(f"invalid run manifest {path}: {exc}") from exc


def _read_jsonl(path: Path, model: type[DetectionRecord] | type[Event]) -> list[Any]:
    if not path.is_file():
        raise EvalError(f"run artifact not found: {path}")
    records: list[Any] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(model.model_validate_json(line))
                except (ValidationError, ValueError) as exc:
                    raise EvalError(
                        f"{path}:{line_number}: invalid {model.__name__} record: {exc}"
                    ) from exc
    except OSError as exc:
        raise EvalError(f"cannot read {path}: {exc}") from exc
    return records


def read_detections(path: Path) -> list[DetectionRecord]:
    """Read and validate ``detections.jsonl``."""
    return _read_jsonl(Path(path), DetectionRecord)


def read_events(path: Path) -> list[Event]:
    """Read and validate ``events.jsonl``."""
    return _read_jsonl(Path(path), Event)
