"""Optional TensorRT engines for fixed-size live inference.

An engine is only used with the exact checkpoint it was exported from: its file name carries the
checkpoint's content hash and input shape. Engines are specific to the installed GPU and TensorRT
version, so any load failure leaves the original PyTorch model in place.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from lumen.perception.detector import YoloDetector
from lumen.perception.pose import YoloPoseEstimator

logger = logging.getLogger(__name__)

InputShape = tuple[int, int]


def engine_path(backend: YoloDetector | YoloPoseEstimator, shape: InputShape) -> Path | None:
    """Return where the engine for this loaded checkpoint and ``(height, width)`` belongs."""
    checkpoint, version = backend.checkpoint, backend.model_info.version
    if checkpoint is None or version is None:
        return None
    digest = version.removeprefix("sha256:")
    name = f"{checkpoint.stem}-{digest}-{shape[0]}x{shape[1]}-fp16.engine"
    return checkpoint.parent / "engines" / name


def use_engine(backend: YoloDetector | YoloPoseEstimator, shape: InputShape) -> bool:
    """Switch a loaded backend to its engine. Return false when PyTorch stays in use."""
    path = engine_path(backend, shape)
    if path is None or not path.is_file() or not backend.uses_cuda:
        return False
    try:
        from ultralytics import YOLO

        task = "pose" if isinstance(backend, YoloPoseEstimator) else "detect"
        engine = YOLO(path, task=task)
        # Load now, so an engine built for another GPU or TensorRT version fails here.
        engine.predict(
            np.zeros((*shape, 3), np.uint8), imgsz=shape, device=backend.device, verbose=False
        )
    except Exception:
        logger.warning("TensorRT engine %s is unusable; using PyTorch", path.name, exc_info=True)
        return False
    backend.bind_engine(engine, shape)
    return True


def build_engine(backend: YoloDetector | YoloPoseEstimator, shape: InputShape) -> Path:
    """Export the backend's checkpoint to a half-precision TensorRT engine."""
    path = engine_path(backend, shape)
    if path is None or backend.checkpoint is None:
        raise ValueError("a local checkpoint file is required")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        # Ultralytics writes its intermediate files beside the source checkpoint.
        source = Path(folder) / backend.checkpoint.name
        shutil.copyfile(backend.checkpoint, source)
        arguments: dict[str, Any] = {"format": "engine", "imgsz": shape, "simplify": False}
        exported = Path(
            YOLO(source).export(**arguments, quantize=16, batch=1, device=0, verbose=False)
        )
        exported.replace(path)
    return path
