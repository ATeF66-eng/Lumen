"""Ultralytics YOLO detector backend.

The backend is imported lazily so tests and fake runs never load torch or require model weights.
Detections are returned in the pixel space of the input frame; the pipeline maps them back to the
native video resolution before storage.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lumen.config import DetectorConfig, HalfPrecision
from lumen.perception.base import InferencePass, PerceptionError
from lumen.perception.filters import minimum_detection_confidence
from lumen.schemas import Detection, ModelInfo

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` to a real device and fail clearly when CUDA was requested but is absent."""
    if requested == "auto":
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    if requested.startswith("cuda"):
        try:
            import torch
        except ImportError as exc:
            raise PerceptionError(
                "CUDA was requested but torch is not installed; use device: cpu or install CUDA torch"
            ) from exc
        if not torch.cuda.is_available():
            raise PerceptionError(
                "CUDA was requested but torch reports no available CUDA device; "
                "use device: auto or device: cpu"
            )
    return requested


def resolve_half(requested: HalfPrecision, device: str) -> bool:
    """Resolve tri-state half precision for a resolved device.

    ``auto`` enables half precision only on CUDA. CPU and MPS always stay full precision unless
    the caller explicitly asks for half, which fails with a clear error instead of silently
    running in an unsupported mode.
    """
    on_cuda = device.startswith("cuda")
    if requested == "auto":
        return on_cuda
    if requested and not on_cuda:
        raise PerceptionError(
            "half precision requires a CUDA device; set half: auto or half: false"
        )
    return bool(requested)


def model_path(model: Any, configured: str) -> Path | None:
    candidate = getattr(model, "ckpt_path", None)
    if candidate is not None:
        path = Path(str(candidate)).expanduser()
        if path.is_file():
            return path.resolve()
    configured_path = Path(configured).expanduser()
    if configured_path.is_file():
        return configured_path.resolve()
    return None


def model_content_version(path: Path | None) -> str | None:
    """Return a deterministic content identity for a local weight file.

    Ultralytics checkpoints do not expose a semantic model version. A content hash is honest and
    reproducible; when the weight file is unavailable the version stays ``None``.
    """
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()[:12]}"


def supports_quantize_arg() -> bool:
    """Return true when the installed Ultralytics release uses ``quantize`` instead of ``half``."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except ImportError:
        return False
    return "quantize" in DEFAULT_CFG_DICT


def apply_precision_args(
    predict_args: dict[str, Any],
    *,
    half: bool,
    use_quantize: bool,
) -> None:
    """Populate half-precision arguments without triggering Ultralytics ``half`` deprecation."""
    if half:
        if use_quantize:
            predict_args["quantize"] = 16
        else:
            predict_args["half"] = True


def _class_map(names: Any) -> dict[str, int]:
    if isinstance(names, dict):
        return {str(name): int(index) for index, name in names.items()}
    if isinstance(names, (list, tuple)):
        return {str(name): index for index, name in enumerate(names)}
    return {}


class YoloDetector:
    """Ultralytics YOLO detector for person and cell-phone classes."""

    def __init__(
        self,
        config: DetectorConfig,
        *,
        require_all_classes: bool = True,
        allowed_missing_classes: frozenset[str] = frozenset(),
    ) -> None:
        """Load the configured checkpoint lazily through Ultralytics."""
        self._device = resolve_device(config.device)
        self._half = resolve_half(config.half, self._device)
        self._use_quantize = supports_quantize_arg()
        # Run at the lowest class threshold so a lower person/phone override can recover boxes;
        # the pipeline then applies the exact per-class threshold before tracking.
        self._confidence = minimum_detection_confidence(config)
        self._iou = config.iou
        self._imgsz: int | tuple[int, int] = config.imgsz
        self._max_det = config.max_det
        self.last_inference_pass = InferencePass(False, False)
        self._classes = list(config.classes)

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise PerceptionError(
                "the yolo detector backend requires ultralytics; install the project dependencies"
            ) from exc

        try:
            self._model = YOLO(config.model)
        except Exception as exc:
            raise PerceptionError(f"could not load detector model {config.model!r}: {exc}") from exc
        self._runtime: Any = self._model

        names = _class_map(self._model.names)
        # Classification checkpoints expose labels but cannot produce detection boxes.
        if getattr(self._model, "task", "detect") not in {"detect", "pose", "segment"}:
            names = {}
        if require_all_classes:
            missing = [
                name for name in self._classes if name not in names and name not in allowed_missing_classes
            ]
            if missing:
                available = ", ".join(sorted(names)) or "none"
                raise PerceptionError(
                    f"detector model {config.model!r} does not expose configured classes "
                    f"{missing}; available classes: {available}"
                )
        self._classes = [name for name in self._classes if name in names]
        self._class_ids = [names[name] for name in self._classes]
        self._name_to_class_id = {name: names[name] for name in self._classes}
        self._id_to_name = {index: name for name, index in names.items()}
        path = model_path(self._model, config.model)
        self._checkpoint = path
        self._model_info = ModelInfo(
            name=path.name if path is not None else Path(config.model).name,
            version=model_content_version(path),
            backend="ultralytics",
            device=self._device,
        )
        logger.info(
            "detector loaded",
            extra={
                "context": {
                    "model": self._model_info.name,
                    "version": self._model_info.version,
                    "device": self._device,
                    "half": self._half,
                    "classes": self._classes,
                }
            },
        )

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the loaded YOLO checkpoint."""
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
    def classes(self) -> tuple[str, ...]:
        """Configured class names matched in this checkpoint."""
        return tuple(self._classes)

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        """Run YOLO inference on one frame and return detections in input-frame pixels."""
        del frame_index, camera_id
        return self._predict(
            frame,
            confidence=self._confidence,
            class_ids=self._class_ids,
            imgsz=self._imgsz,
            max_det=self._max_det,
        )

    def detect_phones(
        self,
        frame: np.ndarray,
        *,
        confidence: float,
        class_names: Sequence[str],
        region: tuple[int, int, int, int] | None,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        """Run a phone-only pass on a tile or wrist crop and return crop-local boxes."""
        del region, frame_index, camera_id
        class_ids = [
            self._name_to_class_id[name]
            for name in class_names
            if name in self._name_to_class_id
        ]
        if not class_ids:
            self.last_inference_pass = InferencePass(False, False)
            return []
        return self._predict(
            frame,
            confidence=confidence,
            class_ids=sorted(set(class_ids)),
            imgsz=self._imgsz,
            max_det=self._max_det,
        )

    def _predict(
        self,
        frame: np.ndarray,
        *,
        confidence: float,
        class_ids: Sequence[int],
        imgsz: int | tuple[int, int],
        max_det: int,
    ) -> list[Detection]:
        self.last_inference_pass = InferencePass(False, False)
        if not class_ids:
            return []
        predict_args: dict[str, Any] = {
            "source": frame,
            "conf": confidence,
            "iou": self._iou,
            "imgsz": imgsz,
            "device": self._device,
            "max_det": max_det,
            "classes": list(class_ids),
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
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return []
        self.last_inference_pass = InferencePass(True, True)
        if len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidence_values = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        detections: list[Detection] = []
        for index in range(len(classes)):
            x1, y1, x2, y2 = (float(value) for value in xyxy[index])
            if x2 <= x1 or y2 <= y1:
                self.last_inference_pass = InferencePass(True, False)
                continue
            class_id = int(classes[index])
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=self._id_to_name.get(class_id, str(class_id)),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(confidence_values[index]),
                    track_id=None,
                    model=self._model_info,
                )
            )
        return detections
