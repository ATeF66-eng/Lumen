"""Configuration shared by the Windows live and uploaded-video dashboard pipelines."""

from __future__ import annotations

import os
from pathlib import Path

from lumen.config import ConfigError, LoadedConfig, with_config

WINDOWS_SAFETY_CONFIG = "windows_usb.yaml"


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
