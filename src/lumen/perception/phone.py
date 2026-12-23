"""Phone-only detection passes, coordinate mapping, and temporal confirmation.

Tiled and hand-ROI passes run after person tracking (and, for hand ROI, after pose association) on
the native frame. Every crop is created in memory, passed to a phone-only detector call, and
discarded; no crop is written to disk. Detections are mapped back to native pixels, merged with
non-maximum suppression, and only then considered for temporal confirmation.

Confirmation is keyed by temporary person track and wrist side. A raw phone detection keeps its
class name, bbox, and confidence; when it reaches the threshold, a ``PhoneConfirmation`` object is
attached alongside those raw values. Unconfirmed phones remain raw and are ignored by the
possible-phone-use rule.

When several people stand around one phone, ownership is remembered across frames so that small
wrist movements do not pass the phone back and forth between them.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np

from lumen.config import DetectorConfig, PhoneDetectionConfig
from lumen.perception.base import Detector, PerceptionError, PhoneDetector, inference_pass
from lumen.perception.filters import PERSON_CLASS
from lumen.perception.geometry import bbox_iou
from lumen.schemas import Detection, Keypoint, Keypoints, PhoneConfirmation

if TYPE_CHECKING:
    from lumen.events.runtime_coverage import RuleEvidence

ResolvedPhoneMode = Literal["full_frame", "tiled", "hand_roi", "person_upper"]
Region = tuple[int, int, int, int]
PhoneKey = tuple[int, str]

WRIST_KEYPOINT_NAMES = ("left_wrist", "right_wrist")


def resolve_phone_mode(
    mode: str,
    *,
    pose_available: bool,
) -> ResolvedPhoneMode:
    """Resolve ``auto`` to a concrete mode using run-level pose availability."""
    if mode == "auto":
        return "hand_roi" if pose_available else "tiled"
    if mode in ("full_frame", "tiled", "hand_roi", "person_upper"):
        return mode  # type: ignore[return-value]
    raise ValueError(f"unknown phone detection mode: {mode!r}")


def tile_regions(
    width: int,
    height: int,
    *,
    tile_size: int,
    overlap: float,
) -> list[Region]:
    """Return overlapping native-pixel tiles covering the whole frame.

    The final tile in each row/column is flush with the frame edge, so edge objects are not lost
    to a short remainder. A tile larger than the frame produces one full-frame region.
    """
    if width <= 0 or height <= 0:
        return []
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    tile_width = min(int(tile_size), width)
    tile_height = min(int(tile_size), height)
    step_x = max(1, int(round(tile_width * (1.0 - overlap))))
    step_y = max(1, int(round(tile_height * (1.0 - overlap))))

    def starts(total: int, tile: int, step: int) -> list[int]:
        if tile >= total:
            return [0]
        values = list(range(0, total - tile + 1, step))
        if values[-1] != total - tile:
            values.append(total - tile)
        return values

    return [
        (x, y, x + tile_width, y + tile_height)
        for y in starts(height, tile_height, step_y)
        for x in starts(width, tile_width, step_x)
    ]


def visible_wrists(
    keypoints: Keypoints | None,
    *,
    min_visibility: float,
) -> list[tuple[str, Keypoint]]:
    """Return visible left/right wrist keypoints in deterministic side order."""
    if keypoints is None:
        return []
    by_name = {point.name: point for point in keypoints.points}
    wrists: list[tuple[str, Keypoint]] = []
    for name in WRIST_KEYPOINT_NAMES:
        point = by_name.get(name)
        if (
            point is not None
            and point.x is not None
            and point.y is not None
            and point.visibility >= min_visibility
        ):
            wrists.append((name.removesuffix("_wrist"), point))
    return wrists


def hand_roi_region(
    person_bbox: tuple[float, float, float, float],
    wrist: Keypoint,
    *,
    roi_factor: float,
    frame_size: tuple[int, int],
    min_size_px: int = 0,
) -> Region | None:
    """Return the clipped square wrist crop for one person, or ``None`` when degenerate."""
    if wrist.x is None or wrist.y is None:
        return None
    person_height = person_bbox[3] - person_bbox[1]
    if person_height <= 0.0 or roi_factor <= 0.0:
        return None
    side = max(roi_factor * person_height, float(min_size_px))
    half = side / 2.0
    frame_width, frame_height = frame_size
    left = max(0, int(math.floor(wrist.x - half)))
    top = max(0, int(math.floor(wrist.y - half)))
    right = min(frame_width, int(math.ceil(wrist.x + half)))
    bottom = min(frame_height, int(math.ceil(wrist.y + half)))
    if right - left < 2 or bottom - top < 2:
        return None
    return (left, top, right, bottom)


def person_upper_region(
    person_bbox: tuple[float, float, float, float],
    *,
    height_fraction: float = 0.75,
    pad_x: float = 0.15,
    frame_size: tuple[int, int],
    min_size_px: int = 0,
) -> Region | None:
    """Return an upper-body crop covering head, torso, and hands in native pixels."""
    x1, y1, x2, y2 = person_bbox
    width = x2 - x1
    height = y2 - y1
    if width <= 0.0 or height <= 0.0 or height_fraction <= 0.0:
        return None
    frame_width, frame_height = frame_size
    if frame_width < 2 or frame_height < 2:
        return None
    crop_left = x1 - pad_x * width
    crop_right = x2 + pad_x * width
    crop_top = y1
    crop_bottom = y1 + height_fraction * height
    if min_size_px > 0:
        crop_w = crop_right - crop_left
        if crop_w < min_size_px:
            extra = (min_size_px - crop_w) / 2.0
            crop_left -= extra
            crop_right += extra
        crop_h = crop_bottom - crop_top
        if crop_h < min_size_px:
            extra = (min_size_px - crop_h) / 2.0
            crop_top -= extra
            crop_bottom += extra
    left = max(0, int(math.floor(crop_left)))
    top = max(0, int(math.floor(crop_top)))
    right = min(frame_width, int(math.ceil(crop_right)))
    bottom = min(frame_height, int(math.ceil(crop_bottom)))
    if right - left < 2 or bottom - top < 2:
        return None
    return (left, top, right, bottom)


def translate_detection(detection: Detection, region: Region) -> Detection | None:
    """Map one crop-local phone detection back to native full-frame pixels."""
    left, top, right, bottom = region
    x1 = min(max(detection.bbox[0] + left, float(left)), float(right))
    y1 = min(max(detection.bbox[1] + top, float(top)), float(bottom))
    x2 = min(max(detection.bbox[2] + left, float(left)), float(right))
    y2 = min(max(detection.bbox[3] + top, float(top)), float(bottom))
    if x2 <= x1 or y2 <= y1:
        return None
    return detection.model_copy(
        update={
            "bbox": (x1, y1, x2, y2),
            "track_id": None,
            "phone_confirmation": None,
        }
    )


@dataclass(frozen=True)
class _PhoneCandidate:
    detection: Detection
    person: Detection | None = None
    wrist: str | None = None
    distance_px: float | None = None
    normalized_distance: float | None = None


def nms_candidates(
    candidates: Sequence[_PhoneCandidate],
    *,
    iou_threshold: float,
) -> list[_PhoneCandidate]:
    """Greedy cross-tile/cross-wrist NMS. Exact-threshold IoU is kept."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    order = sorted(
        range(len(candidates)),
        key=lambda index: (
            -candidates[index].detection.confidence,
            candidates[index].detection.bbox[1],
            candidates[index].detection.bbox[0],
            candidates[index].detection.bbox[3],
            candidates[index].detection.bbox[2],
            candidates[index].detection.class_name,
        ),
    )
    kept: list[int] = []
    for index in order:
        box = candidates[index].detection.bbox
        if all(
            bbox_iou(box, candidates[other].detection.bbox) <= iou_threshold
            for other in kept
        ):
            kept.append(index)
    return [candidates[index] for index in kept]


def nms_detections(
    detections: Sequence[Detection],
    *,
    iou_threshold: float,
) -> list[Detection]:
    """Greedy NMS over raw detections, preserving the highest-confidence box."""
    candidates = [_PhoneCandidate(detection=detection) for detection in detections]
    return [candidate.detection for candidate in nms_candidates(candidates, iou_threshold=iou_threshold)]


def phone_size_plausible(
    phone_bbox: tuple[float, float, float, float],
    person_bbox: tuple[float, float, float, float],
    *,
    min_height_ratio: float,
    max_height_ratio: float,
) -> bool:
    """Return true when phone height / person height is inside the inclusive range."""
    phone_height = phone_bbox[3] - phone_bbox[1]
    person_height = person_bbox[3] - person_bbox[1]
    if phone_height <= 0.0 or person_height <= 0.0:
        return False
    ratio = phone_height / person_height
    return min_height_ratio <= ratio <= max_height_ratio


def _point_to_bbox_distance(
    point_x: float,
    point_y: float,
    bbox: tuple[float, float, float, float],
) -> float:
    dx = max(bbox[0] - point_x, 0.0, point_x - bbox[2])
    dy = max(bbox[1] - point_y, 0.0, point_y - bbox[3])
    return math.hypot(dx, dy)


def _regions_overlap(first: Region, second: Region) -> bool:
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def _nearest_person_wrist(
    phone_bbox: tuple[float, float, float, float],
    wrists: Sequence[tuple[str, Keypoint]],
    person_height: float,
) -> tuple[str, float, float] | None:
    best: tuple[str, float, float] | None = None
    for side, wrist in wrists:
        if wrist.x is None or wrist.y is None:  # pragma: no cover - guarded by visible_wrists
            continue
        distance = _point_to_bbox_distance(wrist.x, wrist.y, phone_bbox)
        normalized = distance / person_height
        if best is None or (normalized, distance, side) < (best[2], best[1], best[0]):
            best = (side, distance, normalized)
    return best


@dataclass(frozen=True)
class _Association:
    person: Detection
    wrist: str
    distance_px: float
    normalized_distance: float
    center_distance: float


def _upper_body_lookalike(
    box: tuple[float, float, float, float],
    persons: Sequence[Detection],
    poses: Mapping[int, Keypoints],
    min_visibility: float,
) -> bool:
    """Reject head-sized or tablet-sized boxes only with unambiguous body geometry."""
    x, y, right, bottom = box
    cx, cy = (x + right) / 2, (y + bottom) / 2
    owners = [
        person for person in persons
        if person.track_id is not None and person.bbox[0] <= cx <= person.bbox[2]
        and person.bbox[1] <= cy <= person.bbox[3]
    ]
    if len(owners) != 1:
        return False
    person = owners[0]
    left, top, end, foot = person.bbox
    width, height = end - left, foot - top
    w, h = right - x, bottom - y
    # Preserve possible calls at the ear when the same person's hand is near the box.
    if cy <= top + 0.20 * height and w >= 0.45 * width and h >= 0.20 * height:
        pose = poses.get(person.track_id)
        wrists = visible_wrists(pose, min_visibility=min_visibility) if pose else []
        nearest = _nearest_person_wrist(box, wrists, height)
        return nearest is None or nearest[2] > 0.10
    # A wide landscape screen on a standing person is a common tablet false positive.
    # Short / cropped bodies give an unreliable scale.
    return (
        height >= 1.8 * width and cy > top + 0.20 * height
        and w > h and w >= 0.25 * width and w >= 0.10 * height
    )


def wrist_associations(
    phone_bbox: tuple[float, float, float, float],
    persons: Sequence[Detection],
    keypoints_by_track: Mapping[int, Keypoints],
    *,
    min_visibility: float,
    max_distance_person_heights: float,
) -> list[_Association]:
    """Return every tracked person with a wrist near one phone box, nearest first.

    Wrists that touch the box all have distance zero, so ties are ordered by the distance from the
    wrist to the center of the phone, never by track number alone.
    """
    center_x = (phone_bbox[0] + phone_bbox[2]) / 2.0
    center_y = (phone_bbox[1] + phone_bbox[3]) / 2.0
    associations: list[_Association] = []
    for person in persons:
        if person.class_name != PERSON_CLASS or person.track_id is None:
            continue
        height = person.bbox[3] - person.bbox[1]
        if height <= 0.0:
            continue
        keypoints = keypoints_by_track.get(person.track_id)
        if keypoints is None:
            continue
        wrists = visible_wrists(keypoints, min_visibility=min_visibility)
        nearest = _nearest_person_wrist(phone_bbox, wrists, height)
        if nearest is None:
            continue
        side, distance, normalized = nearest
        if normalized > max_distance_person_heights:
            continue
        associations.append(
            _Association(
                person=person,
                wrist=side,
                distance_px=distance,
                normalized_distance=normalized,
                center_distance=min(
                    math.hypot(wrist.x - center_x, wrist.y - center_y) / height
                    for _, wrist in wrists
                    if wrist.x is not None and wrist.y is not None
                ),
            )
        )
    return sorted(
        associations,
        key=lambda item: (item.normalized_distance, item.center_distance, item.person.track_id),
    )


def nearest_wrist_association(
    phone_bbox: tuple[float, float, float, float],
    persons: Sequence[Detection],
    keypoints_by_track: Mapping[int, Keypoints],
    *,
    min_visibility: float,
    max_distance_person_heights: float,
) -> _Association | None:
    """Associate one phone box to the nearest visible wrist of a tracked person."""
    associations = wrist_associations(
        phone_bbox,
        persons,
        keypoints_by_track,
        min_visibility=min_visibility,
        max_distance_person_heights=max_distance_person_heights,
    )
    return associations[0] if associations else None


def phone_is_contested(
    phone_bbox: tuple[float, float, float, float],
    holder: _Association,
    options: Sequence[_Association],
    persons: Sequence[Detection],
) -> bool:
    """Say whether another person could be holding the phone.

    That is so when their wrist is within a hand's length or not much farther than the holder's, or
    when the phone lies inside their box while their own wrists are out of sight.
    """
    reach = max(PhoneOwnerTracker._IN_HAND_PERSON_HEIGHTS, 1.5 * holder.center_distance)
    center_x = (phone_bbox[0] + phone_bbox[2]) / 2.0
    center_y = (phone_bbox[1] + phone_bbox[3]) / 2.0
    near = {item.person.track_id: item.center_distance for item in options}
    for person in persons:
        if person.class_name != PERSON_CLASS or person.track_id in (None, holder.person.track_id):
            continue
        distance = near.get(person.track_id)
        if distance is not None:
            if distance <= reach:
                return True
        elif (
            person.bbox[0] <= center_x <= person.bbox[2]
            and person.bbox[1] <= center_y <= person.bbox[3]
        ):
            return True
    return False


@dataclass
class _OwnedPhone:
    center: tuple[float, float]
    owner: int
    last_seen: int
    challenger: int | None = None
    challenger_frames: int = 0


class PhoneOwnerTracker:
    """Remember who holds each phone while several people are within reach of it.

    A phone keeps its owner while it stays within a hand's length of that person's wrist, even when
    a neighbor's hand comes closer. Someone else takes over only when they are nearer and the phone
    has left the owner's hand for ``switch_frames`` consecutive sightings. ``memory_frames`` is the
    number of processed phone frames a phone may go undetected before its owner is forgotten; zero
    disables the memory.
    """

    _MAX_STEP_PERSON_HEIGHTS = 0.12
    # Hand length (about 0.11 of body height) plus half a phone.
    _IN_HAND_PERSON_HEIGHTS = 0.15

    def __init__(self, *, memory_frames: int, switch_frames: int) -> None:
        """Create an empty tracker for one camera run."""
        if memory_frames < 0 or switch_frames < 1:
            raise ValueError("memory_frames must be non-negative and switch_frames positive")
        self._memory_frames = memory_frames
        self._switch_frames = switch_frames
        self._frame = 0
        self._phones: list[_OwnedPhone] = []

    def assign(
        self,
        boxes: Sequence[tuple[float, float, float, float]],
        options: Sequence[Sequence[_Association]],
    ) -> list[_Association | None]:
        """Choose one owner per phone box from its nearest-first association options."""
        self._frame += 1
        self._phones = [
            phone
            for phone in self._phones
            if self._frame - phone.last_seen <= self._memory_frames + 1
        ]
        centers = [((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0) for box in boxes]
        pairs = []
        for index, choices in enumerate(options):
            if not choices:
                continue
            height = max(item.person.bbox[3] - item.person.bbox[1] for item in choices)
            for number, phone in enumerate(self._phones):
                step = math.dist(centers[index], phone.center) / height
                if step <= self._MAX_STEP_PERSON_HEIGHTS:
                    pairs.append((step, index, number))
        matched: dict[int, _OwnedPhone] = {}
        used: set[int] = set()
        for _, index, number in sorted(pairs):
            if index not in matched and number not in used:
                matched[index] = self._phones[number]
                used.add(number)

        chosen: list[_Association | None] = []
        for index, choices in enumerate(options):
            if not choices:
                chosen.append(None)
                continue
            phone = matched.get(index)
            if phone is None:
                selected = choices[0]
                if self._memory_frames:
                    self._phones.append(
                        _OwnedPhone(centers[index], selected.person.track_id or 0, self._frame)
                    )
            else:
                selected = self._keep_or_switch(phone, choices)
                phone.center = centers[index]
                phone.last_seen = self._frame
            chosen.append(selected)
        return chosen

    def _keep_or_switch(
        self, phone: _OwnedPhone, choices: Sequence[_Association]
    ) -> _Association | None:
        current = next((item for item in choices if item.person.track_id == phone.owner), None)
        closest = min(choices, key=lambda item: (item.center_distance, item.person.track_id))
        if current is not None and (
            closest is current or current.center_distance <= self._IN_HAND_PERSON_HEIGHTS
        ):
            phone.challenger = None
            phone.challenger_frames = 0
            return current
        if phone.challenger != closest.person.track_id:
            phone.challenger = closest.person.track_id
            phone.challenger_frames = 0
        phone.challenger_frames += 1
        if phone.challenger_frames < self._switch_frames:
            # While the owner's wrist is hidden, the phone belongs to nobody, not to a neighbor.
            return current
        phone.owner = closest.person.track_id or 0
        phone.challenger = None
        phone.challenger_frames = 0
        return closest


class PhoneConfirmationTracker:
    """Track a bounded hit/miss history per person track and wrist side."""

    def __init__(self, *, hits: int, window: int) -> None:
        """Create a tracker. ``hits`` must not exceed ``window``."""
        if hits < 1 or window < 1:
            raise ValueError("hits and window must be positive")
        if hits > window:
            raise ValueError("hits must not exceed window")
        self._hits = hits
        self._window = window
        self._history: dict[PhoneKey, deque[bool]] = {}

    def update(self, active_hits: Mapping[PhoneKey, bool]) -> dict[PhoneKey, int]:
        """Advance one processed phone frame and return confirmed keys with hit counts.

        Keys that are no longer active (track lost, wrist no longer visible, or pose missing) are
        dropped, which resets their history. Active keys always consume one slot, so a missed
        phone detection ages out earlier hits.
        """
        for key in list(self._history):
            if key not in active_hits:
                del self._history[key]

        confirmed: dict[PhoneKey, int] = {}
        for key in sorted(active_hits):
            history = self._history.setdefault(
                key, deque(maxlen=self._window)
            )
            history.append(bool(active_hits[key]))
            count = sum(history)
            if count >= self._hits:
                confirmed[key] = count
        return confirmed


class PhoneDetectionStage:
    """Run or confirm phone detections for one processed frame.

    ``full_frame`` leaves the existing main detector path intact and only attaches confirmation
    metadata. ``tiled`` and ``hand_roi`` keep main-path phones, add phone-only pass results after
    tracking/pose, merge duplicates with NMS, and apply ``every_n_frames`` cadence to the extra
    pass. Skipped frames keep their main-path phones unchanged and unconfirmed.
    """

    def __init__(
        self,
        *,
        config: PhoneDetectionConfig,
        detector: Detector,
        detector_config: DetectorConfig,
        phone_classes: Sequence[str],
        pose_available: bool,
        wrist_distance_person_heights: float,
        min_wrist_visibility: float,
        phone_detector: Detector | PhoneDetector | None = None,
        coverage: RuleEvidence | None = None,
    ) -> None:
        """Build the stage once per run."""
        if not phone_classes:
            raise ValueError("phone_classes must be non-empty")
        self._coverage = coverage
        self._global_pass_usable: bool | None = None
        self._config = config
        self._mode = resolve_phone_mode(config.mode, pose_available=pose_available)
        self._phone_classes = tuple(phone_classes)
        self._wrist_distance = wrist_distance_person_heights
        self._wrist_visibility = min_wrist_visibility
        self._processed_frames = 0
        self.filtered_lookalikes = 0
        self._pass_confidence = (
            detector_config.phone_confidence
            if detector_config.phone_confidence is not None
            else detector_config.confidence
        )
        self._tracker = PhoneConfirmationTracker(
            hits=config.confirmation_hits,
            window=config.confirmation_window,
        )
        self._owners = PhoneOwnerTracker(
            memory_frames=config.owner_memory_frames,
            switch_frames=config.confirmation_window,
        )
        self._has_dedicated_detector = phone_detector is not None
        backend_source = phone_detector if phone_detector is not None else detector
        self._backend_source = backend_source
        self._phone_backend = getattr(backend_source, "detect_phones", None)
        if (self._mode != "full_frame" or self._has_dedicated_detector) and not callable(
            self._phone_backend
        ):
            raise PerceptionError(
                f"phone detection mode {self._mode!r} requires a detector with detect_phones()"
            )

    @property
    def mode(self) -> ResolvedPhoneMode:
        """Concrete mode after resolving ``auto``."""
        return self._mode

    @property
    def phone_classes(self) -> tuple[str, ...]:
        """Phone class names recognized by this stage."""
        return self._phone_classes

    def process(
        self,
        *,
        frame: np.ndarray,
        detections: list[Detection],
        keypoints: list[Keypoints],
        frame_index: int,
        camera_id: str,
    ) -> tuple[list[Detection], float | None]:
        """Return detections with optional confirmation metadata and phone-pass milliseconds."""
        if self._coverage is not None:
            self._coverage.phone.clear()
            self._global_pass_usable = None
        if self._mode == "full_frame" and not self._has_dedicated_detector:
            if self._coverage is not None:
                receipt = inference_pass(self._backend_source)
                self._coverage.camera.count("phone_passes", int(receipt.executed))
                self._global_pass_usable = receipt.usable and receipt.executed
            return self._process_full_frame(detections, keypoints), None

        self._processed_frames += 1
        persons = [item for item in detections if item.class_name == PERSON_CLASS]
        main_phones = [
            item for item in detections if item.class_name in self._phone_classes
        ]
        base = [item for item in detections if item.class_name not in self._phone_classes]
        if (self._processed_frames - 1) % self._config.every_n_frames != 0:
            return detections, None

        started = perf_counter()
        if self._mode == "full_frame":
            height, width = frame.shape[:2]
            pass_candidates = [
                _PhoneCandidate(detection=detection)
                for detection in self._phone_pass(
                    frame,
                    (0, 0, width, height),
                    confidence=self._pass_confidence,
                    frame_index=frame_index,
                    camera_id=camera_id,
                )
            ]
        elif self._mode == "tiled":
            pass_candidates = self._tiled_candidates(
                frame,
                frame_index=frame_index,
                camera_id=camera_id,
            )
        elif self._mode == "person_upper":
            pass_candidates = self._person_upper_candidates(
                frame,
                persons,
                frame_index=frame_index,
                camera_id=camera_id,
            )
        else:
            pass_candidates = self._hand_roi_candidates(
                frame,
                persons,
                keypoints,
                frame_index=frame_index,
                camera_id=camera_id,
            )
        candidates = [
            *(_PhoneCandidate(detection=item) for item in main_phones),
            *pass_candidates,
        ]
        if self._mode == "person_upper" and self._config.filter_upper_body_lookalikes:
            poses = {k.track_id: k for k in keypoints if k.track_id is not None}
            before = len(candidates)
            candidates = [
                c for c in candidates
                if not _upper_body_lookalike(c.detection.bbox, persons, poses, self._wrist_visibility)
            ]
            self.filtered_lookalikes += before - len(candidates)
        candidates = nms_candidates(candidates, iou_threshold=self._config.nms_iou)
        processed = self._confirm(candidates, persons, keypoints)
        elapsed_ms = (perf_counter() - started) * 1000.0
        return [*base, *processed], elapsed_ms

    def _process_full_frame(
        self,
        detections: list[Detection],
        keypoints: list[Keypoints],
    ) -> list[Detection]:
        persons = [item for item in detections if item.class_name == PERSON_CLASS]
        phone_indices = [
            index
            for index, item in enumerate(detections)
            if item.class_name in self._phone_classes
        ]
        if not phone_indices:
            self._confirm([], persons, keypoints)
            return list(detections)
        candidates = [
            _PhoneCandidate(detection=detections[index]) for index in phone_indices
        ]
        processed = self._confirm(candidates, persons, keypoints)
        result = list(detections)
        for index, detection in zip(phone_indices, processed, strict=True):
            result[index] = detection
        return result

    def _tiled_candidates(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[_PhoneCandidate]:
        height, width = frame.shape[:2]
        candidates: list[_PhoneCandidate] = []
        for region in tile_regions(
            width,
            height,
            tile_size=self._config.tile_size,
            overlap=self._config.overlap,
        ):
            candidates.extend(
                _PhoneCandidate(detection=detection)
                for detection in self._phone_pass(
                    frame,
                    region,
                    confidence=self._pass_confidence,
                    frame_index=frame_index,
                    camera_id=camera_id,
                )
            )
        return candidates

    def _person_upper_candidates(
        self,
        frame: np.ndarray,
        persons: Sequence[Detection],
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[_PhoneCandidate]:
        frame_size = (frame.shape[1], frame.shape[0])
        candidates: list[_PhoneCandidate] = []
        for person in persons:
            if person.track_id is None:
                continue
            region = person_upper_region(
                person.bbox,
                height_fraction=self._config.upper_body_height_fraction,
                pad_x=self._config.upper_body_pad_x,
                frame_size=frame_size,
                min_size_px=self._config.min_roi_px,
            )
            if region is None:
                continue
            for detection in self._phone_pass(
                frame,
                region,
                confidence=self._config.hand_roi_confidence,
                coverage_track=person.track_id,
                frame_index=frame_index,
                camera_id=camera_id,
            ):
                candidates.append(_PhoneCandidate(detection=detection))
        return candidates

    def _hand_roi_candidates(
        self,
        frame: np.ndarray,
        persons: Sequence[Detection],
        keypoints: Sequence[Keypoints],
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[_PhoneCandidate]:
        frame_size = (frame.shape[1], frame.shape[0])
        keypoints_by_track = {
            pose.track_id: pose for pose in keypoints if pose.track_id is not None
        }
        candidates: list[_PhoneCandidate] = []
        for person in persons:
            if person.track_id is None:
                continue
            height = person.bbox[3] - person.bbox[1]
            if height <= 0.0:
                continue
            pose = keypoints_by_track.get(person.track_id)
            wrist_regions: list[tuple[str, Keypoint, Region]] = []
            unavailable_region = False
            for side, wrist in visible_wrists(
                pose, min_visibility=self._wrist_visibility
            ):
                region = hand_roi_region(
                    person.bbox,
                    wrist,
                    roi_factor=self._config.roi_factor,
                    frame_size=frame_size,
                    min_size_px=self._config.min_roi_px,
                )
                if region is not None:
                    wrist_regions.append((side, wrist, region))
                else:
                    unavailable_region = True
            if unavailable_region and self._coverage is not None:
                self._coverage.phone[person.track_id] = False
            if not wrist_regions:
                continue

            passes: list[tuple[Region, list[tuple[str, Keypoint]]]]
            if (
                self._config.merge_overlapping_rois
                and len(wrist_regions) == 2
                and _regions_overlap(wrist_regions[0][2], wrist_regions[1][2])
            ):
                first, second = wrist_regions[0][2], wrist_regions[1][2]
                merged: Region = (
                    min(first[0], second[0]),
                    min(first[1], second[1]),
                    max(first[2], second[2]),
                    max(first[3], second[3]),
                )
                passes = [(merged, [(s, w) for s, w, _ in wrist_regions])]
            else:
                passes = [(reg, [(s, w)]) for s, w, reg in wrist_regions]

            for region, pass_wrists in passes:
                for detection in self._phone_pass(
                    frame,
                    region,
                    confidence=self._config.hand_roi_confidence,
                    coverage_track=person.track_id,
                    frame_index=frame_index,
                    camera_id=camera_id,
                ):
                    nearest = _nearest_person_wrist(detection.bbox, pass_wrists, height)
                    if nearest is None:
                        continue
                    side, distance, normalized = nearest
                    if normalized > self._wrist_distance:
                        continue
                    candidates.append(
                        _PhoneCandidate(
                            detection=detection,
                            person=person,
                            wrist=side,
                            distance_px=distance,
                            normalized_distance=normalized,
                        )
                    )
        return candidates

    def _phone_pass(
        self,
        frame: np.ndarray,
        region: Region,
        *,
        confidence: float,
        frame_index: int,
        coverage_track: int | None = None,
        camera_id: str,
    ) -> list[Detection]:
        left, top, right, bottom = region
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            return []
        raw = self._phone_backend(  # type: ignore[misc]
            np.ascontiguousarray(crop),
            confidence=confidence,
            class_names=self._phone_classes,
            region=region,
            frame_index=frame_index,
            camera_id=camera_id,
        )
        detections: list[Detection] = []
        receipt = inference_pass(self._backend_source) if self._coverage is not None else None
        usable = receipt.usable and receipt.executed if receipt is not None else True
        for detection in raw:
            if detection.class_name not in self._phone_classes:
                continue
            if detection.confidence < confidence:
                continue
            translated = translate_detection(detection, region)
            if translated is not None:
                detections.append(translated)
            else:
                usable = False
        if self._coverage is not None and receipt is not None:
            self._coverage.camera.count("phone_passes", int(receipt.executed))
            if coverage_track is None:
                self._global_pass_usable = self._global_pass_usable is not False and usable
            else:
                previous = self._coverage.phone.get(coverage_track, True)
                self._coverage.phone[coverage_track] = previous and usable
        return detections

    def _confirm(
        self,
        candidates: Sequence[_PhoneCandidate],
        persons: Sequence[Detection],
        keypoints: Sequence[Keypoints],
    ) -> list[Detection]:
        keypoints_by_track = {
            pose.track_id: pose for pose in keypoints if pose.track_id is not None
        }
        active_keys = self._active_keys(persons, keypoints)
        if self._coverage is not None:
            target = self._coverage.camera
            target.count("usable_phone_detections", len(candidates))
            if self._global_pass_usable is not None:
                self._coverage.phone.update(
                    (person.track_id, self._global_pass_usable)
                    for person in persons if person.track_id is not None
                )
        enriched: list[_PhoneCandidate] = []
        best_by_key: dict[PhoneKey, _PhoneCandidate] = {}

        options = [
            [
                item
                for item in wrist_associations(
                    candidate.detection.bbox,
                    persons,
                    keypoints_by_track,
                    min_visibility=self._wrist_visibility,
                    max_distance_person_heights=self._wrist_distance,
                )
                if phone_size_plausible(
                    candidate.detection.bbox,
                    item.person.bbox,
                    min_height_ratio=self._config.min_phone_height_ratio,
                    max_height_ratio=self._config.max_phone_height_ratio,
                )
            ]
            for candidate in candidates
        ]
        owners = self._owners.assign([item.detection.bbox for item in candidates], options)

        contested: dict[int, bool] = {}
        for candidate, association, choices in zip(candidates, owners, options, strict=True):
            if association is None or association.person.track_id is None:
                enriched.append(replace(candidate, person=None, wrist=None))
                continue
            person = association.person
            key = (association.person.track_id, association.wrist)
            value = replace(
                candidate,
                person=person,
                wrist=association.wrist,
                distance_px=association.distance_px,
                normalized_distance=association.normalized_distance,
            )
            enriched.append(value)
            tracker_key = (person.track_id, "track") if self._config.confirm_per_track else key
            current = best_by_key.get(tracker_key)
            if current is None or self._candidate_rank(value) < self._candidate_rank(current):
                best_by_key[tracker_key] = value
                contested[association.person.track_id] = phone_is_contested(
                    candidate.detection.bbox, association, choices, persons
                )

        tracker_active_keys = (
            {(tid, "track") for tid, _ in active_keys}
            if self._config.confirm_per_track
            else active_keys
        )
        presence = {key: key in best_by_key for key in tracker_active_keys}
        confirmed = self._tracker.update(presence)
        if self._coverage is not None:
            target = self._coverage.camera
            target.count("associations", len(best_by_key))
            target.count("confirmation_samples", len(presence))
            target.count("confirmed_associations", len(confirmed))

        detections: list[Detection] = []
        for candidate in enriched:
            tracker_key: PhoneKey | None = None
            if (
                candidate.person is not None
                and candidate.person.track_id is not None
                and candidate.wrist is not None
            ):
                tracker_key = (
                    (candidate.person.track_id, "track")
                    if self._config.confirm_per_track
                    else (candidate.person.track_id, candidate.wrist)
                )
            if (
                tracker_key is not None
                and tracker_key in best_by_key
                and best_by_key[tracker_key] is candidate
                and tracker_key in confirmed
                and candidate.person is not None
                and candidate.person.track_id is not None
                and candidate.wrist is not None
            ):
                confirmation = PhoneConfirmation(
                    mode=self._mode,
                    person_track_id=candidate.person.track_id,
                    wrist=candidate.wrist,
                    hits=confirmed[tracker_key],
                    window=self._config.confirmation_window,
                    contested=contested.get(candidate.person.track_id, False),
                )
                detections.append(
                    candidate.detection.model_copy(
                        update={"phone_confirmation": confirmation}
                    )
                )
            else:
                detections.append(candidate.detection)
        return detections

    @staticmethod
    def _candidate_rank(candidate: _PhoneCandidate) -> tuple[float, float, float]:
        normalized = (
            candidate.normalized_distance
            if candidate.normalized_distance is not None
            else math.inf
        )
        distance = candidate.distance_px if candidate.distance_px is not None else math.inf
        return (-candidate.detection.confidence, normalized, distance)

    def _active_keys(
        self,
        persons: Sequence[Detection],
        keypoints: Sequence[Keypoints],
    ) -> set[PhoneKey]:
        keypoints_by_track = {
            pose.track_id: pose for pose in keypoints if pose.track_id is not None
        }
        active: set[PhoneKey] = set()
        for person in persons:
            if person.class_name != PERSON_CLASS or person.track_id is None:
                continue
            pose = keypoints_by_track.get(person.track_id)
            active.update(
                (person.track_id, side)
                for side, _ in visible_wrists(
                    pose, min_visibility=self._wrist_visibility
                )
            )
        return active


__all__ = [
    "PhoneConfirmationTracker",
    "PhoneDetectionStage",
    "PhoneOwnerTracker",
    "ResolvedPhoneMode",
    "hand_roi_region",
    "nearest_wrist_association",
    "nms_candidates",
    "nms_detections",
    "person_upper_region",
    "phone_size_plausible",
    "resolve_phone_mode",
    "tile_regions",
    "translate_detection",
    "visible_wrists",
    "wrist_associations",
]
