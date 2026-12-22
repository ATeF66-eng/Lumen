"""Ultralytics YOLO pose backend and association to tracked person boxes.

Pose models detect people independently of the object detector. Their boxes are associated to the
detector's tracked person boxes by greedy IoU, so keypoints carry the same temporary track id as
the detection they describe.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lumen.config import PoseConfig
from lumen.perception.base import InferencePass, PerceptionError
from lumen.perception.detector import (
    apply_precision_args,
    model_content_version,
    model_path,
    resolve_device,
    resolve_half,
    supports_quantize_arg,
)
from lumen.perception.geometry import bbox_iou
from lumen.schemas import (
    COCO_KEYPOINT_NAMES,
    Detection,
    Keypoint,
    Keypoints,
    ModelInfo,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoseObservation:
    """One pose-model result before association to a tracked person."""

    bbox: tuple[float, float, float, float]
    points: tuple[Keypoint, ...]


def associate_poses(
    detections: Sequence[Detection],
    poses: Sequence[PoseObservation],
    *,
    model: ModelInfo,
    min_iou: float = 0.3,
) -> list[Keypoints]:
    """Greedily match pose boxes to tracked person detections by IoU.

    Only person detections with a temporary track id participate. Each detection and each pose
    match at most once; unmatched poses are ignored because they have no track identity.
    """
    if not 0.0 <= min_iou <= 1.0:
        raise ValueError("min_iou must be in [0, 1]")
    tracked = [
        detection
        for detection in detections
        if detection.class_name == "person" and detection.track_id is not None
    ]
    candidates: list[tuple[float, int, int]] = []
    for detection_index, detection in enumerate(tracked):
        for pose_index, pose in enumerate(poses):
            score = bbox_iou(detection.bbox, pose.bbox)
            if score >= min_iou:
                candidates.append((score, detection_index, pose_index))
    candidates.sort(reverse=True)

    matched_detections: set[int] = set()
    matched_poses: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, detection_index, pose_index in candidates:
        if detection_index in matched_detections or pose_index in matched_poses:
            continue
        matched_detections.add(detection_index)
        matched_poses.add(pose_index)
        matches.append((detection_index, pose_index))
    matches.sort()

    associated: list[Keypoints] = []
    for detection_index, pose_index in matches:
        track_id = tracked[detection_index].track_id
        if track_id is None:  # pragma: no cover - filtered above
            continue
        associated.append(
            Keypoints(
                track_id=track_id,
                points=list(poses[pose_index].points),
                model=model,
            )
        )
    return associated


class YoloPoseEstimator:
    """Ultralytics YOLO pose estimator associated to tracked person boxes."""

    def __init__(self, config: PoseConfig) -> None:
        """Load the configured pose checkpoint lazily through Ultralytics."""
        self._device = resolve_device(config.device)
        self._half = resolve_half(config.half, self._device)
        self._use_quantize = supports_quantize_arg()
        self._confidence = config.confidence
        self._imgsz: int | tuple[int, int] = config.imgsz
        self._match_iou = config.match_iou
        self._warned_missing_confidence = False

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise PerceptionError(
                "the yolo pose backend requires ultralytics; install the project dependencies"
            ) from exc

        try:
            self._model = YOLO(config.model)
        except Exception as exc:
            raise PerceptionError(f"could not load pose model {config.model!r}: {exc}") from exc
        self._runtime: Any = self._model

        path = model_path(self._model, config.model)
        self._checkpoint = path
        self._model_info = ModelInfo(
            name=path.name if path is not None else Path(config.model).name,
            version=model_content_version(path),
            backend="ultralytics",
            device=self._device,
        )
        logger.info(
            "pose model loaded",
            extra={
                "context": {
                    "model": self._model_info.name,
                    "version": self._model_info.version,
                    "device": self._device,
                    "half": self._half,
                }
            },
        )

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the loaded pose checkpoint."""
        return self._model_info

    @property
    def checkpoint(self) -> Path | None:
        """Local weight file, when Ultralytics loaded one."""
        return self._checkpoint

    @property
    def device(self) -> str:
        """Resolved inference device."""
        return self._device

    @property
    def uses_cuda(self) -> bool:
        """Whether half-precision CUDA inference is active, as TensorRT engines require."""
        return self._half and self._device.startswith("cuda")

    def bind_engine(self, engine: Any, shape: tuple[int, int]) -> None:
        """Run inference through a compiled engine; class and keypoint metadata stay unchanged."""
        self._runtime = engine
        self._imgsz = shape
        self._model_info = self._model_info.model_copy(
            update={"device": f"{self._device} (TensorRT FP16)"}
        )

    @property
    def keypoint_visibilities(self) -> dict[str, float]:
        """Advertise COCO keypoints when the loaded pose head provides confidence."""
        model_config = getattr(getattr(self._model, "model", None), "yaml", None) or {}
        shape = model_config.get("kpt_shape") or ()
        if getattr(self._model, "task", None) == "pose" and tuple(shape) == (len(COCO_KEYPOINT_NAMES), 3):
            return dict.fromkeys(COCO_KEYPOINT_NAMES, 1.0)
        return {}

    def estimate(
        self,
        frame: np.ndarray,
        *,
        detections: list[Detection],
        frame_index: int,
        camera_id: str,
    ) -> list[Keypoints]:
        """Run pose inference on one native frame and associate results to tracked persons."""
        del frame_index, camera_id
        self.last_inference_pass = InferencePass(False, False)
        if not any(
            detection.class_name == "person" and detection.track_id is not None
            for detection in detections
        ):
            return []

        predict_args: dict[str, object] = {
            "source": frame,
            "conf": self._confidence,
            "imgsz": self._imgsz,
            "device": self._device,
            "verbose": False,
        }
        apply_precision_args(
            predict_args,
            half=self._half,
            use_quantize=self._use_quantize,
        )
        self.last_inference_pass = InferencePass(True, False)
        results = self._runtime.predict(**predict_args)
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)
        if boxes is None or keypoints is None or len(boxes) == 0 or len(keypoints) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        kxy = keypoints.xy.detach().cpu().numpy()
        confidence = keypoints.conf
        if confidence is None:
            if not self._warned_missing_confidence:
                logger.warning(
                    "pose model did not report keypoint confidence; visibility will be 0"
                )
                self._warned_missing_confidence = True
            kconf = np.zeros(kxy.shape[:2], dtype=float)
        else:
            self.last_inference_pass = InferencePass(True, True)
            kconf = confidence.detach().cpu().numpy()

        poses: list[PoseObservation] = []
        for index in range(min(len(xyxy), len(kxy), len(kconf))):
            x1, y1, x2, y2 = (float(value) for value in xyxy[index])
            if x2 <= x1 or y2 <= y1:
                continue
            points = [
                _keypoint(
                    name,
                    float(kxy[index, point_index, 0]),
                    float(kxy[index, point_index, 1]),
                    float(kconf[index, point_index]),
                )
                for point_index, name in enumerate(COCO_KEYPOINT_NAMES)
            ]
            poses.append(PoseObservation(bbox=(x1, y1, x2, y2), points=tuple(points)))

        return associate_poses(
            detections,
            poses,
            model=self._model_info,
            min_iou=self._match_iou,
        )


def _keypoint(name: str, x: float, y: float, confidence: float) -> Keypoint:
    """Build one keypoint, turning non-finite or zero-confidence values into explicit nulls."""
    if (
        not math.isfinite(x)
        or not math.isfinite(y)
        or not math.isfinite(confidence)
        or confidence <= 0.0
    ):
        return Keypoint(name=name, x=None, y=None, visibility=0.0)
    return Keypoint(
        name=name,
        x=x,
        y=y,
        visibility=min(1.0, max(0.0, confidence)),
    )


__all__ = ["PoseObservation", "YoloPoseEstimator", "associate_poses"]
