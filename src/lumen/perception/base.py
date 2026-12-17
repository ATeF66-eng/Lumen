"""Small perception interfaces shared by real and deterministic backends.

The domain layer depends on these Protocols, not on Ultralytics. A detector returns boxes in the
coordinate space of the frame it receives; the pipeline maps them back to native pixels before
tracking and storage. A tracker only assigns temporary per-camera track ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from lumen.schemas import Detection, Keypoints, ModelInfo


class PerceptionError(RuntimeError):
    """Raised when a perception backend cannot be configured or run."""


@dataclass(frozen=True)
class InferencePass:
    """Evidence from a backend that can distinguish empty results from unavailable output."""

    executed: bool
    usable: bool


@dataclass(frozen=True)
class PpeCropEvidence:
    status: str
    invalid_classes: frozenset[str] = frozenset()
    detections: tuple[Detection, ...] = ()


def inference_pass(backend: object) -> InferencePass:
    """Read backend evidence or use the adapter contract for a successful list return."""
    result = getattr(backend, "last_inference_pass", None)
    return result if isinstance(result, InferencePass) else InferencePass(True, True)


@runtime_checkable
class Detector(Protocol):
    """Object detector boundary."""

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the loaded detector, including a real device when known."""
        ...

    def detect(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        camera_id: str,
    ) -> list[Detection]:
        """Detect objects in ``frame`` and return boxes in that frame's pixel space."""
        ...


@runtime_checkable
class PhoneDetector(Protocol):
    """Optional phone-only detection boundary used by tiled and hand-ROI passes.

    Returns boxes in the pixel space of ``frame``. ``region`` is the rectangle of the native
    full frame that ``frame`` represents; real backends may ignore it, while deterministic fakes
    use it to map scripted native-frame targets into the crop.
    """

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
        """Detect only the requested phone classes in ``frame``."""
        ...


@runtime_checkable
class Tracker(Protocol):
    """Multi-object tracker boundary. Track ids are temporary and per-camera."""

    @property
    def model_info(self) -> ModelInfo | None:
        """Identity of the tracking algorithm, or ``None`` when it has no model identity."""
        ...

    def update(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
        video_time_s: float | None = None,
    ) -> list[Detection]:
        """Assign track ids and return detections, preserving non-tracked classes.

        ``video_time_s`` is the source video time of the frame. Trackers that do not need time may
        ignore it; motion-only stitching uses it to enforce a wall-clock gap.
        """
        ...

    def reset(self) -> None:
        """Drop all track state so a new run starts with fresh ids."""
        ...


@runtime_checkable
class PoseEstimator(Protocol):
    """Pose boundary. Keypoints are associated to temporary per-camera track ids."""

    @property
    def model_info(self) -> ModelInfo:
        """Identity of the loaded pose model."""
        ...

    def estimate(
        self,
        frame: np.ndarray,
        *,
        detections: list[Detection],
        frame_index: int,
        camera_id: str,
    ) -> list[Keypoints]:
        """Return COCO-17 keypoints for tracked person detections in ``frame``.

        Implementations may run pose inference on the full frame and associate results to the
        supplied person boxes. Detections without a usable pose are omitted; keypoints that are
        not visible stay null with visibility 0.
        """
        ...
