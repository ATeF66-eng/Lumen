"""Offline synthetic demo and multi-camera Demo Mode seeding."""

from lumen.demo.scenario import DemoError, DemoResult, run_demo
from lumen.demo.seed import (
    DEFAULT_DEMO_MANIFEST,
    DemoCameraSpec,
    DemoManifest,
    DemoSeedCameraResult,
    DemoSeedSession,
    load_demo_manifest,
    seed_demo_manifest,
)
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
    "DEFAULT_DEMO_MANIFEST",
    "DEMO_CAMERA_ID",
    "DEMO_DURATION_S",
    "DEMO_FPS",
    "DEMO_HEIGHT",
    "DEMO_START_TIME",
    "DEMO_WIDTH",
    "DEMO_ZONE_POLYGON",
    "DemoCameraSpec",
    "DemoError",
    "DemoManifest",
    "DemoResult",
    "DemoSeedCameraResult",
    "DemoSeedSession",
    "build_detection_script",
    "load_demo_manifest",
    "render_source_video",
    "run_demo",
    "seed_demo_manifest",
]
