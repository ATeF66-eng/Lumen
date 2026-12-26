"""What one account likes: the order of its overview, how far it got in the tour. No data of the site, only names and numbers.

One small file for each account, ``<output>/preferences/<hash>.json``. A damaged file or one of a newer Lumen counts as empty.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from typing import Any, Literal
from uuid import uuid4

from pydantic import ConfigDict, Field, ValidationError

from lumen.auth.context import AuthContext
from lumen.config import Settings, get_settings
from lumen.schemas import LumenModel

logger = logging.getLogger(__name__)
VERSION = 1
_LARGEST = 64 * 1024
_lock = Lock()


class CardChoice(LumenModel):
    """A card of the overview and whether it is shown."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str = Field(min_length=1, max_length=40, pattern=r"^[a-z_]+$")
    shown: bool = True


class Preferences(LumenModel):
    """Everything that is remembered for one account."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    version: int = VERSION
    #: ``None`` until somebody saves an own order.
    overview: tuple[CardChoice, ...] | None = Field(default=None, max_length=40)
    #: The name of the step to go on with. Names stay right when steps are added.
    tour_step: str | None = Field(default=None, max_length=40)
    #: ``None`` until somebody chooses. Then it is English.
    language: Literal["en", "ar"] | None = None
    #: Whether the tour was finished or refused. Then it is not offered again.
    tour_done: bool = False


def can_remember(context: AuthContext) -> bool:
    """Whether there is a personal account to remember something for."""
    return context.user_id is not None and not get_settings().is_public_demo


def _path(context: AuthContext, settings: Settings) -> Path:
    assert context.user_id is not None
    name = hashlib.sha256(context.user_id.encode("utf-8")).hexdigest()[:32]
    return settings.effective_output_dir / "preferences" / f"{name}.json"


def load(context: AuthContext, settings: Settings | None = None) -> Preferences:
    """Read what is remembered. Without a personal account, or with an unreadable file, that is nothing."""
    if not can_remember(context):
        return Preferences()
    path = _path(context, settings or get_settings())
    try:
        if path.stat().st_size > _LARGEST:
            return Preferences()
        body = json.loads(path.read_text(encoding="utf-8"))
        # An older Lumen must not misread a newer file.
        if not isinstance(body, dict) or body.get("version") != VERSION:
            return Preferences()
        return Preferences.model_validate(body)
    except FileNotFoundError:
        return Preferences()
    except (OSError, ValueError, ValidationError) as exc:
        logger.warning("preferences could not be read: %s", type(exc).__name__)
        return Preferences()


def save(context: AuthContext, changes: Mapping[str, Any], settings: Settings | None = None) -> Preferences:
    """Change some of it and keep the rest, also when another tab changed something else meanwhile."""
    if not can_remember(context):
        raise PermissionError("Sign in with a personal account to save this.")
    resolved = settings or get_settings()
    path = _path(context, resolved)
    with _lock:
        new = Preferences.model_validate({**load(context, resolved).model_dump(), **changes})
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{uuid4().hex}.tmp")
        try:
            temporary.write_text(new.model_dump_json(), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return new


__all__ = ["CardChoice", "Preferences", "can_remember", "load", "save"]
