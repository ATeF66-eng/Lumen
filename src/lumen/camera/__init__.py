"""Camera diagnostics, global-motion estimation, and optional frame preprocessing."""

from lumen.camera.check import CameraCheckResult, check_video
from lumen.camera.motion import (
    MotionEstimate,
    MotionMonitor,
    MotionSummary,
    estimate_motion,
)
from lumen.camera.preprocess import Preprocessor

__all__ = [
    "CameraCheckResult",
    "MotionEstimate",
    "MotionMonitor",
    "MotionSummary",
    "Preprocessor",
    "check_video",
    "estimate_motion",
]
