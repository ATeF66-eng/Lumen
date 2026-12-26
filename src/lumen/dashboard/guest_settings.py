"""The visitor-camera choices an administrator can change while Lumen runs.

``LUMEN_GUEST_*`` settings give the starting values. A choice saved in Settings & Access replaces its
starting value, survives a restart, and applies at once.
"""

from __future__ import annotations

import os
from pathlib import Path
from time import sleep
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lumen.config import Settings

Quality = Literal["auto", "low", "medium", "high"]
InferenceMode = Literal["isolated", "shared"]


class GuestChoices(BaseModel):
    """What applies now."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    enabled: bool = True
    session_seconds: int = Field(default=600, ge=30, le=7200)
    queue_enabled: bool = True
    queue_max_size: int = Field(default=20, ge=1, le=200)
    reservation_seconds: int = Field(default=30, ge=10, le=300)
    cooldown_seconds: int = Field(default=60, ge=0, le=3600)
    default_quality: Quality = "auto"
    during_live: bool = False
    inference_mode: InferenceMode = "isolated"


def starting_choices(settings: Settings) -> GuestChoices:
    """The values from the environment."""
    return GuestChoices(
        session_seconds=settings.guest_session_seconds,
        queue_enabled=settings.guest_queue_enabled,
        queue_max_size=settings.guest_queue_max_size,
        reservation_seconds=settings.guest_reservation_seconds,
        cooldown_seconds=settings.guest_cooldown_seconds,
        default_quality=settings.guest_default_quality,
        during_live=settings.guest_during_live,
        inference_mode=settings.guest_inference_mode,
    )


def _path(settings: Settings) -> Path:
    return settings.effective_output_dir / "guests" / "settings.json"


def load_choices(settings: Settings) -> GuestChoices:
    """Read the saved choices. A damaged file turns visitors off instead of guessing."""
    starting = starting_choices(settings)
    path = _path(settings)
    for _ in range(5):
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return starting
        except PermissionError:
            # Windows refuses for a moment while the file is being replaced.
            sleep(0.02)
            continue
        except (OSError, UnicodeDecodeError):
            break
        try:
            saved = GuestChoices.model_validate_json(text)
        except ValidationError:
            break
        return starting.model_copy(update=saved.model_dump(include=saved.model_fields_set))
    return starting.model_copy(update={"enabled": False})


def save_choices(settings: Settings, choices: GuestChoices) -> None:
    """Keep only what differs from the environment, so later changes there still count."""
    starting = starting_choices(settings).model_dump()
    changed = {key for key, value in choices.model_dump().items() if value != starting[key]}
    path = _path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(choices.model_dump_json(indent=2, include=changed) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05)
