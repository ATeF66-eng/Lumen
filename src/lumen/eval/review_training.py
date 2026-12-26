"""Turn reviewed events into labelled YOLO training images.

Only what the reviewer actually decided becomes a label. A frame is skipped when it also contains
something the review says nothing about, such as a second phone, because a wrong label would teach
the model the same mistake. Images are the crops each model sees at run time.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lumen.config import PhoneDetectionConfig, PpeConfig
from lumen.perception.phone import person_upper_region
from lumen.perception.ppe import person_ppe_region
from lumen.schemas import (
    DetectionRecord,
    DismissalReason,
    Event,
    EventType,
    ReviewStatus,
    TrainingFrame,
    utcnow,
)
from lumen.storage import EventFilter, Repository, StoredRun

PHONE_NAMES = frozenset({"phone", "cell phone"})
MODEL_CLASSES: dict[str, tuple[str, ...]] = {
    "phone": ("phone",),
    "ppe": ("helmet", "no_helmet", "vest", "no_vest"),
    "person": ("person",),
}
_NO_PHONE = frozenset(
    {DismissalReason.TABLET, DismissalReason.OTHER_OBJECT, DismissalReason.NOTHING_THERE}
)
_REAL_PHONE = frozenset({DismissalReason.PHONE_NOT_USED, DismissalReason.PHONE_OF_SOMEONE_ELSE})
_PERSON_CONTEXT_PX = 640

Box = tuple[float, float, float, float]
Region = tuple[int, int, int, int]


class _Skip(Exception):
    """A reviewed frame that cannot be labelled with certainty."""


@dataclass(frozen=True)
class _Sample:
    model: str
    region: Region
    boxes: tuple[tuple[str, Box], ...]

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Cut the crop a model sees. The person model sees whole frames, so the rest is greyed."""
        left, top, right, bottom = self.region
        part = image[top:bottom, left:right]
        if self.model != "person":
            return part
        frame = np.full_like(image, 114)
        frame[top:bottom, left:right] = part
        return frame


@dataclass(frozen=True)
class ReviewTrainingResult:
    """What an export wrote and why other reviewed events were left out."""

    out_dir: Path | None
    images: dict[str, int]
    skipped: dict[str, int]

    def summary(self) -> str:
        """Return a short plain-text report."""
        lines = [f"{model}: {count} image(s)" for model, count in sorted(self.images.items())]
        lines += [f"Left out, {reason}: {count}" for reason, count in sorted(self.skipped.items())]
        lines.append(f"Folder: {self.out_dir}" if self.out_dir else "No training images to write.")
        return "\n".join(lines)


class ExportGate:
    """Decide what an export may use besides the review itself. Return a reason to leave something out."""

    def event(self, event: Event, run: StoredRun) -> str | None:
        """Judge a reviewed event before its images are read."""
        return None

    def picture(self, model: str, image: np.ndarray) -> str | None:
        """Judge the picture a model would learn from."""
        return None


def new_export_dir(output_dir: Path) -> Path:
    """Name a new export folder under the run output directory."""
    return output_dir / "review-training" / utcnow().strftime("%Y%m%dT%H%M%S%fZ")


def _overlaps(first: Sequence[float], second: Sequence[float]) -> bool:
    return (
        min(first[2], second[2]) > max(first[0], second[0])
        and min(first[3], second[3]) > max(first[1], second[1])
    )


def _well_inside(box: Box, region: Region) -> bool:
    """Whether over a quarter of a box is in the crop, enough for a neighbour's helmet to show."""
    width = min(box[2], region[2]) - max(box[0], region[0])
    height = min(box[3], region[3]) - max(box[1], region[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    return width > 0 and height > 0 and width * height > 0.25 * area


def _phone_sample(
    event: Event, person: DetectionRecord, detections: list[DetectionRecord], size: tuple[int, int],
) -> _Sample:
    confirmed = event.review_status is ReviewStatus.CONFIRMED
    if not confirmed and event.dismissal_reason not in _NO_PHONE | _REAL_PHONE:
        raise _Skip("the reason says nothing about the phone")
    config = PhoneDetectionConfig()
    region = person_upper_region(
        person.bbox, height_fraction=config.upper_body_height_fraction,
        pad_x=config.upper_body_pad_x, frame_size=size, min_size_px=config.min_roi_px,
    )
    phones = [item for item in detections if item.class_name in PHONE_NAMES]
    reviewed = [
        item for item in phones
        if item.phone_confirmation is not None
        and item.phone_confirmation.person_track_id == event.track_id
    ]
    if region is None or not reviewed:
        raise _Skip("the detection is not in the saved image")
    if any(item not in reviewed and _overlaps(item.bbox, region) for item in phones):
        raise _Skip("another possible phone is in the image")
    keep = confirmed or event.dismissal_reason in _REAL_PHONE
    return _Sample(
        "phone", region, tuple(("phone", item.bbox) for item in reviewed) if keep else (),
    )


def _ppe_sample(
    event: Event, person: DetectionRecord, detections: list[DetectionRecord], size: tuple[int, int],
) -> _Sample:
    worn = event.dismissal_reason is DismissalReason.PPE_WORN
    if (
        event.review_status is ReviewStatus.DISMISSED
        and not worn
        and event.dismissal_reason is not DismissalReason.PPE_NOT_REQUIRED
    ):
        raise _Skip("the reason says nothing about the helmet or vest")
    config = PpeConfig()
    region = person_ppe_region(
        person.bbox, pad_x=config.pad_x, pad_top=config.pad_top, pad_bottom=config.pad_bottom,
        frame_size=size,
    )
    missing = set(event.params.get("missing_items", ()))
    own = [
        item for item in detections
        if item.track_id == event.track_id and item.class_name in MODEL_CLASSES["ppe"]
    ]
    if region is None or not missing or missing - {
        item.class_name.removeprefix("no_") for item in own
    }:
        raise _Skip("the detection is not in the saved image")
    if any(
        item.class_name == "person"
        and item.track_id != event.track_id
        and _well_inside(item.bbox, region)
        for item in detections
    ):
        raise _Skip("another person is in the image")
    boxes = []
    for item in own:
        name = item.class_name
        kind = name.removeprefix("no_")
        if kind in missing:
            # The reviewer decided this item, whatever the model said on this one frame.
            name = kind if worn else f"no_{kind}"
        boxes.append((name, item.bbox))
    return _Sample("ppe", region, tuple(boxes))


def _person_sample(
    event: Event, person: DetectionRecord, detections: list[DetectionRecord], size: tuple[int, int],
) -> _Sample:
    x1, y1, x2, y2 = person.bbox
    width, height = size
    half_w = max(x2 - x1, _PERSON_CONTEXT_PX / 2)
    half_h = max(y2 - y1, _PERSON_CONTEXT_PX / 2)
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    region = (
        max(0, int(center_x - half_w)), max(0, int(center_y - half_h)),
        min(width, int(center_x + half_w)), min(height, int(center_y + half_h)),
    )
    if any(
        item.class_name == "person"
        and item.track_id != event.track_id
        and _overlaps(item.bbox, region)
        for item in detections
    ):
        raise _Skip("another person is in the image")
    return _Sample("person", region, ())


def _sample(event: Event, detections: list[DetectionRecord], size: tuple[int, int]) -> _Sample:
    person = next(
        (
            item for item in detections
            if item.class_name == "person" and item.track_id == event.track_id
        ),
        None,
    )
    if person is None:
        raise _Skip("the person is not in the saved image")
    if event.dismissal_reason is DismissalReason.NOT_A_PERSON:
        return _person_sample(event, person, detections, size)
    if event.event_type is EventType.POSSIBLE_PHONE_USE:
        return _phone_sample(event, person, detections, size)
    if event.event_type is EventType.POSSIBLE_MISSING_PPE:
        return _ppe_sample(event, person, detections, size)
    raise _Skip("no model learns from this kind of review")


def _label_lines(sample: _Sample) -> str:
    left, top, right, bottom = sample.region
    width, height = right - left, bottom - top
    lines = []
    for name, (x1, y1, x2, y2) in sample.boxes:
        x1, x2 = (min(max(value - left, 0.0), width) / width for value in (x1, x2))
        y1, y2 = (min(max(value - top, 0.0), height) / height for value in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            raise _Skip("the detection is not in the saved image")
        index = MODEL_CLASSES[sample.model].index(name)
        lines.append(
            f"{index} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"
        )
    return "".join(lines)


def _reviewed_events(repository: Repository) -> Iterator[Event]:
    for status in (ReviewStatus.CONFIRMED, ReviewStatus.DISMISSED):
        cursor = None
        while True:
            page = repository.event_page(EventFilter(review_status=status, limit=200), cursor)
            yield from page.events
            cursor = page.next_cursor
            if cursor is None:
                break


def reviewed_model(event: Event) -> str | None:
    """Name the model that can learn from this review, or ``None``."""
    reason = event.dismissal_reason
    dismissed = event.review_status is ReviewStatus.DISMISSED
    if reason is DismissalReason.NOT_A_PERSON:
        return "person"
    if event.event_type is EventType.POSSIBLE_PHONE_USE:
        return "phone" if not dismissed or reason in _NO_PHONE | _REAL_PHONE else None
    if event.event_type is EventType.POSSIBLE_MISSING_PPE:
        learns = reason in (DismissalReason.PPE_WORN, DismissalReason.PPE_NOT_REQUIRED)
        return "ppe" if not dismissed or learns else None
    return None


def count_reviews(repository: Repository) -> dict[str, tuple[int, int]]:
    """Count saved images and recordings per model, before unclear images are left out."""
    images: Counter[str] = Counter()
    runs: dict[str, set[str]] = {model: set() for model in MODEL_CLASSES}
    for event in _reviewed_events(repository):
        model = reviewed_model(event)
        if model is not None and event.evidence.training_frames:
            images[model] += len(event.evidence.training_frames)
            runs[model].add(event.run_id)
    return {model: (images[model], len(runs[model])) for model in MODEL_CLASSES}


def _read_detections(path: Path, frames: set[int]) -> dict[int, list[DetectionRecord]]:
    """Read only the wanted frames; a long recording has hundreds of thousands of rows."""
    found: dict[int, list[DetectionRecord]] = {index: [] for index in frames}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            match = re.search(r'"frame_index":\s*(\d+)', line)
            if match and int(match[1]) in found:
                record = DetectionRecord.model_validate_json(line)
                found[record.frame_index].append(record)
    return found


def _inside(root: Path, relative: str) -> Path | None:
    path = (root / relative).resolve()
    return path if path.is_relative_to(root.resolve()) and path.is_file() else None


def export_review_training(
    repository: Repository, out_dir: Path | None, *, gate: ExportGate | None = None
) -> ReviewTrainingResult:
    """Write one folder per model with images, YOLO labels, and a list of their origins.

    Without a folder the images are only counted. ``gate`` can leave more out, never let more in.
    """
    gate = gate or ExportGate()
    if out_dir is not None and out_dir.exists():
        raise ValueError(f"export folder already exists: {out_dir}")
    images: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    rows: list[dict[str, str | int]] = []
    by_run: dict[str, list[tuple[Event, TrainingFrame]]] = {}
    for event in _reviewed_events(repository):
        if event.review_status is ReviewStatus.DISMISSED and event.dismissal_reason is None:
            skipped["no reason was chosen"] += 1
        elif not event.evidence.training_frames:
            skipped["the event has no clean image"] += 1
        else:
            by_run.setdefault(event.run_id, []).extend(
                (event, frame) for frame in event.evidence.training_frames
            )
    try:
        for run_id, items in sorted(by_run.items()):
            run = repository.get_run(run_id)
            source = (
                _inside(run.output_dir, run.manifest.outputs.get("detections", "detections.jsonl"))
                if run is not None else None
            )
            if source is None:
                skipped["the run's detections were deleted"] += len(items)
                continue
            detections = _read_detections(source, {frame.frame_index for _, frame in items})
            for event, frame in items:
                try:
                    if (problem := gate.event(event, run)) is not None:
                        raise _Skip(problem)
                    path = _inside(run.output_dir, frame.path)
                    image = cv2.imread(str(path)) if path is not None else None
                    if image is None:
                        raise _Skip("the image was deleted")
                    size = (image.shape[1], image.shape[0])
                    sample = _sample(event, detections[frame.frame_index], size)
                    label = _label_lines(sample)
                    crop = sample.crop(image)
                    if (problem := gate.picture(sample.model, crop)) is not None:
                        raise _Skip(problem)
                except _Skip as reason:
                    skipped[str(reason)] += 1
                    continue
                if out_dir is None:
                    images[sample.model] += 1
                    continue
                name = f"{event.event_id}_{frame.frame_index:08d}"
                folder = out_dir / sample.model
                for part in ("images", "labels"):
                    (folder / part).mkdir(parents=True, exist_ok=True)
                target = folder / "images" / f"{name}.jpg"
                if not cv2.imwrite(
                    str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]
                ):
                    raise OSError(f"could not write training image: {target}")
                (folder / "labels" / f"{name}.txt").write_text(label, encoding="utf-8")
                images[sample.model] += 1
                rows.append({
                    "image": f"{sample.model}/images/{name}.jpg",
                    "labels": " ".join(box[0] for box in sample.boxes) or "none",
                    "review": event.review_status.value,
                    "reason": event.dismissal_reason or "",
                    "event_id": event.event_id,
                    "run_id": run_id,
                    "camera_id": event.camera_id,
                })
        if rows and out_dir is not None:
            with (out_dir / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (out_dir / "classes.json").write_text(
                json.dumps({model: MODEL_CLASSES[model] for model in images}, indent=2) + "\n",
                encoding="utf-8",
            )
    except BaseException:
        # The folder did not exist before this call, so a partial export is ours to remove.
        if out_dir is not None:
            shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return ReviewTrainingResult(out_dir if rows else None, dict(images), dict(skipped))
