"""Person-crop PPE detection (helmet and safety vest).

Each tracked person crop is evaluated in memory and discarded immediately; no crop is ever saved to
disk. Detected PPE items (``helmet``, ``no_helmet``, ``vest``, ``no_vest``) are translated back into
native pixel coordinates and tagged with the owning person's ``track_id``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from lumen.config import PpeConfig
from lumen.perception.base import Detector, PhoneDetector, PpeCropEvidence, inference_pass
from lumen.perception.filters import PERSON_CLASS
from lumen.perception.phone import Region, translate_detection
from lumen.schemas import Detection

if TYPE_CHECKING:
    from lumen.events.runtime_coverage import RuleEvidence

PPE_HEAD_CLASSES: frozenset[str] = frozenset({"helmet", "no_helmet"})
PPE_TORSO_CLASSES: frozenset[str] = frozenset({"vest", "no_vest"})
PPE_CLASSES: frozenset[str] = PPE_HEAD_CLASSES | PPE_TORSO_CLASSES


def person_ppe_region(
    person_bbox: tuple[float, float, float, float],
    *,
    pad_x: float,
    pad_top: float,
    pad_bottom: float,
    frame_size: tuple[int, int],
) -> Region | None:
    """Return clipped native-pixel padding box around one tracked person."""
    x1, y1, x2, y2 = person_bbox
    person_w = x2 - x1
    person_h = y2 - y1
    if person_w <= 0.0 or person_h <= 0.0:
        return None
    frame_w, frame_h = frame_size
    left = max(0, int(math.floor(x1 - pad_x * person_w)))
    right = min(frame_w, int(math.ceil(x2 + pad_x * person_w)))
    top = max(0, int(math.floor(y1 - pad_top * person_h)))
    bottom = min(frame_h, int(math.ceil(y2 + pad_bottom * person_h)))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def _select_best_per_group(
    detections: Sequence[Detection],
    *,
    track_id: int,
) -> list[Detection]:
    """Keep at most one highest-confidence head detection and one torso detection per person."""
    best_head: Detection | None = None
    best_torso: Detection | None = None
    extras: list[Detection] = []
    for detection in detections:
        tagged = detection.model_copy(update={"track_id": track_id})
        if tagged.class_name in PPE_HEAD_CLASSES:
            if best_head is None or tagged.confidence > best_head.confidence:
                best_head = tagged
        elif tagged.class_name in PPE_TORSO_CLASSES:
            if best_torso is None or tagged.confidence > best_torso.confidence:
                best_torso = tagged
        else:
            extras.append(tagged)
    kept: list[Detection] = []
    if best_head is not None:
        kept.append(best_head)
    if best_torso is not None:
        kept.append(best_torso)
    kept.extend(extras)
    return kept


class PpeDetectionStage:
    """Run PPE inference inside tracked person crops and attach per-track PPE detections."""

    def __init__(
        self,
        *,
        config: PpeConfig,
        ppe_detector: Detector | PhoneDetector,
        coverage: RuleEvidence | None = None,
    ) -> None:
        self._config = config
        self._backend = ppe_detector
        self._classes = tuple(config.class_names)
        self._allowed = frozenset(self._classes)
        self._coverage = coverage

    def _record(
        self, track_id: int, status: str, invalid: frozenset[str] = frozenset(),
        selected: tuple[Detection, ...] = (),
    ) -> None:
        if self._coverage is not None:
            self._coverage.ppe[track_id] = PpeCropEvidence(status, invalid, selected)

    def _invoke_backend(
        self,
        crop: np.ndarray,
        *,
        region: Region,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        if isinstance(self._backend, PhoneDetector):
            return list(
                self._backend.detect_phones(
                    crop,
                    confidence=self._config.confidence,
                    class_names=self._classes,
                    region=region,
                    frame_index=frame_index,
                    camera_id=camera_id,
                )
            )
        return list(self._backend.detect(crop, frame_index=frame_index, camera_id=camera_id))

    def process(
        self,
        *,
        frame: np.ndarray,
        detections: Sequence[Detection],
        frame_index: int,
        camera_id: str,
    ) -> tuple[list[Detection], float]:
        """Run PPE inference on tracked persons when active on this frame."""
        started = perf_counter()
        base_detections = list(detections)
        if self._coverage is not None:
            self._coverage.ppe.clear()
        if not self._config.enabled or frame_index % self._config.every_n_frames != 0:
            return base_detections, 0.0

        frame_h, frame_w = frame.shape[:2]
        frame_size = (frame_w, frame_h)
        ppe_detections: list[Detection] = []
        for person in base_detections:
            if person.class_name != PERSON_CLASS or person.track_id is None:
                continue
            if (person.bbox[3] - person.bbox[1]) < self._config.min_person_height_px:
                self._record(person.track_id, "too_small")
                continue
            region = person_ppe_region(
                person.bbox,
                pad_x=self._config.pad_x,
                pad_top=self._config.pad_top,
                pad_bottom=self._config.pad_bottom,
                frame_size=frame_size,
            )
            if region is None:
                self._record(person.track_id, "crop_failed")
                continue
            left, top, right, bottom = region
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                self._record(person.track_id, "crop_failed")
                continue
            self._record(person.track_id, "inference_failed")
            raw = self._invoke_backend(
                np.ascontiguousarray(crop),
                region=region,
                frame_index=frame_index,
                camera_id=camera_id,
            )
            translated: list[Detection] = []
            invalid: set[str] = set()
            for detection in raw:
                if detection.class_name not in self._allowed:
                    continue
                if detection.confidence < self._config.confidence:
                    continue
                mapped = translate_detection(detection, region)
                if mapped is not None:
                    translated.append(mapped)
                else:
                    invalid.add(detection.class_name)
            selected = _select_best_per_group(translated, track_id=person.track_id)
            if self._coverage is not None:
                receipt = inference_pass(self._backend)
                status = (
                    "inference_skipped" if not receipt.executed
                    else "inferred" if receipt.usable else "unusable_output"
                )
                self._record(person.track_id, status, frozenset(invalid), tuple(selected))
            ppe_detections.extend(selected)

        elapsed_ms = (perf_counter() - started) * 1000.0
        return base_detections + ppe_detections, elapsed_ms
