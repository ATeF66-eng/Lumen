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
from lumen.demo.templates import (
    SEVERITY_BY_EVENT_TYPE,
    LanguageCode,
    RenderedAlertMessage,
    format_alert_message,
    severity_for_event,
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
    "SEVERITY_BY_EVENT_TYPE",
    "DemoCameraSpec",
    "DemoError",
    "DemoManifest",
    "DemoResult",
    "DemoSeedCameraResult",
    "DemoSeedSession",
    "LanguageCode",
    "RenderedAlertMessage",
    "build_detection_script",
    "format_alert_message",
    "load_demo_manifest",
    "render_source_video",
    "run_demo",
    "seed_demo_manifest",
    "severity_for_event",
]
