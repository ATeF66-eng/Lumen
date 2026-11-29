"""ByteTrack adapter behind the Lumen tracker Protocol.

Only person detections are passed to ByteTrack. Cell phones and other classes keep their detector
identity and no track id, because Phase 1 does not model object tracks for them.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from lumen.config import TrackerConfig
from lumen.perception.base import PerceptionError
from lumen.schemas import Detection, ModelInfo

logger = logging.getLogger(__name__)


class _DetectionResults:
    """Minimal Results-like object accepted by Ultralytics ByteTrack."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        widths = self.xyxy[:, 2] - self.xyxy[:, 0]
        heights = self.xyxy[:, 3] - self.xyxy[:, 1]
        centers_x = self.xyxy[:, 0] + widths / 2.0
        centers_y = self.xyxy[:, 1] + heights / 2.0
        self.xywh = np.stack([centers_x, centers_y, widths, heights], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index: Any) -> _DetectionResults:
        return _DetectionResults(self.xyxy[index], self.conf[index], self.cls[index])

    @classmethod
    def from_detections(cls, detections: list[Detection]) -> _DetectionResults:
        """Build tracker input from person detections."""
        boxes = np.asarray([detection.bbox for detection in detections], dtype=np.float32)
        confidence = np.asarray(
            [detection.confidence for detection in detections], dtype=np.float32
        )
        classes = np.asarray(
            [0 if detection.class_id is None else detection.class_id for detection in detections],
            dtype=np.float32,
        )
        return cls(boxes, confidence, classes)

    @classmethod
    def empty(cls) -> _DetectionResults:
        """Empty input used to age lost tracks on frames without people."""
        return cls(np.empty((0, 4)), np.empty((0,)), np.empty((0,)))


def _clamp_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = bbox
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class ByteTrackTracker:
    """Adapter around Ultralytics' built-in ByteTrack implementation."""

    def __init__(self, config: TrackerConfig) -> None:
        """Load tracker settings from the configured YAML."""
        if config.backend != "bytetrack":
            raise PerceptionError(
                f"tracker backend {config.backend!r} is not implemented; use bytetrack or fake"
            )
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.utils import YAML, IterableSimpleNamespace
            from ultralytics.utils.checks import check_yaml
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise PerceptionError(
                "the bytetrack backend requires ultralytics; install the project dependencies"
            ) from exc

        try:
            tracker_path = check_yaml(config.tracker_yaml)
            args = IterableSimpleNamespace(**YAML.load(tracker_path))
            self._tracker = BYTETracker(args)
        except Exception as exc:
            raise PerceptionError(
                f"could not load tracker configuration {config.tracker_yaml!r}: {exc}"
            ) from exc

        self._model_info = ModelInfo(
            name="bytetrack",
            version=None,
            backend="ultralytics",
            device=None,
        )

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the tracking algorithm. ByteTrack has no weight version to report."""
        return self._model_info

    def update(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
    ) -> list[Detection]:
        """Assign ByteTrack ids to person detections and preserve other classes."""
        persons = [detection for detection in detections if detection.class_name == "person"]
        others = [detection for detection in detections if detection.class_name != "person"]
        tracker_input = (
            _DetectionResults.from_detections(persons) if persons else _DetectionResults.empty()
        )
        try:
            output = self._tracker.update(tracker_input, frame)
        except Exception as exc:
            raise PerceptionError(f"ByteTrack update failed: {exc}") from exc
        if len(output) == 0:
            return others

        height, width = frame.shape[:2] if frame is not None else (0, 0)
        tracked: list[Detection] = []
        for row in output:
            if len(row) < 8:
                continue
            index = int(row[7])
            if index < 0 or index >= len(persons):
                continue
            base = persons[index]
            bbox = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if width > 0 and height > 0:
                bbox = _clamp_bbox(bbox, width, height) or base.bbox
            elif bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                bbox = base.bbox
            tracked.append(
                base.model_copy(
                    update={
                        "bbox": bbox,
                        "track_id": int(row[4]),
                    }
                )
            )
        return tracked + others

    def reset(self) -> None:
        """Clear all ByteTrack state and restart ids."""
        self._tracker.reset()
