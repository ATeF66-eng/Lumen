"""Offline synthetic demo."""

from lumen.demo.scenario import DemoError, DemoResult, run_demo
from lumen.demo.synthetic import (
    DEMO_CAMERA_ID,
    DEMO_DURATION_S,
    DEMO_FPS,
    DEMO_HEIGHT,
    DEMO_START_TIME,
    DEMO_WIDTH,
    DEMO_ZONE_POLYGON,
    build_detection_script,
    render_source_video,
)

__all__ = [
    "DEMO_CAMERA_ID",
    "DEMO_DURATION_S",
    "DEMO_FPS",
    "DEMO_HEIGHT",
    "DEMO_START_TIME",
    "DEMO_WIDTH",
    "DEMO_ZONE_POLYGON",
    "DemoError",
    "DemoResult",
    "build_detection_script",
    "render_source_video",
    "run_demo",
]
