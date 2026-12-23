"""Configuration shared by the Windows live and uploaded-video dashboard pipelines."""

from __future__ import annotations

import os
from pathlib import Path

from lumen.config import ConfigError, LoadedConfig, with_config

WINDOWS_SAFETY_CONFIG = "final_config.yaml"


def at_source_fps(loaded: LoadedConfig, source_fps: float) -> LoadedConfig:
    """Keep frame-count settings equal in seconds when a video is slower than the config rate."""
    config = loaded.config.model_copy(deep=True)
    if not 0 < source_fps < config.ingestion.target_fps:
        return loaded
    scale = source_fps / config.ingestion.target_fps
    config.ingestion.target_fps = source_fps
    if config.perception.tracker.tracker_yaml == "bytetrack_15fps.yaml" and source_fps < 10:
        config.perception.tracker.tracker_yaml = "bytetrack.yaml"
    perception, events = config.perception, config.events
    for owner, stage, names in (
        (perception, "phone_detection", ("confirmation_window", "owner_memory_frames")),
        (perception, "features", ("min_frames",)),
        (events, "zone_entry", ("debounce_frames", "hysteresis_frames")),
        (events, "restricted_zone_entry", ("debounce_frames", "hysteresis_frames")),
        (events, "possible_phone_use", ("debounce_gap_frames", "hysteresis_frames")),
        (events, "possible_missing_ppe", ("debounce_gap_frames", "hysteresis_frames")),
    ):
        part = getattr(owner, stage)
        scaled = {
            name: max(1, round(frames * scale))
            for name in names
            if (frames := getattr(part, name)) is not None
        }
        if stage == "phone_detection":
            # Keep a simple majority: 8 of 15 becomes 3 of 5.
            scaled["confirmation_hits"] = scaled["confirmation_window"] // 2 + 1
        setattr(owner, stage, part.model_copy(update=scaled))
    return with_config(loaded, config)


def head_blur_toggle_allowed() -> bool:
    """Respect the deployment's explicit head-blur lock."""
    raw = os.environ.get("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def find_local_checkpoint(model: str, roots: tuple[Path, ...]) -> Path | None:
    for root in roots:
        checkpoint = (root / model).resolve()
        if checkpoint.is_file():
            return checkpoint
    return None


def resolve_local_checkpoints(loaded: LoadedConfig, roots: tuple[Path, ...]) -> LoadedConfig:
    """Bind configured model stages to staged weights before the dashboard runs inference."""
    config = loaded.config.model_copy(deep=True)
    perception = config.perception
    stages = (
        ("person", perception.detector, True),
        ("pose", perception.pose, perception.pose.enabled),
        ("phone", perception.phone_detection, True),
        ("PPE", perception.ppe, perception.ppe.enabled),
        ("person check", perception.person_check, perception.person_check.enabled),
    )
    for name, stage, enabled in stages:
        if not enabled or not stage.model:
            continue
        checkpoint = find_local_checkpoint(stage.model, roots)
        if checkpoint is None:
            raise ConfigError(
                f"Missing {name} checkpoint {stage.model}. "
                "Stage it in the checkout or set LUMEN_USB_MODEL_ROOT to its model directory."
            )
        stage.model = str(checkpoint)
    return with_config(loaded, config)
