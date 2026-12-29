"""What the pictures of a camera meant when rules were tried on them: its approved position, and its zones.

Rules that were tried with one scene are not used with another one. The size of the picture says nothing about that: a camera can
be turned, or a zone drawn again, without changing it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ConfigDict

from lumen.camera.history import CameraHealthReader, HealthHistory, history_path
from lumen.config import Settings
from lumen.context.zones import ZoneError, read_zones_file
from lumen.schemas import LumenModel, ZonesFile

if TYPE_CHECKING:
    from lumen.camera.geometry import GeometryRevision

logger = logging.getLogger(__name__)

#: Why rules do not belong to the scene of now, and what to do about it.
SCENE_PROBLEMS = {
    "position_changed": "The camera position was approved again after these rules were tried. Try them on a recording made since "
                        "then, and ask for the release again.",
    "zones_changed": "The zones were changed after these rules were tried. Make a draft with the zones of now, and try it again.",
    "camera_moved": "The camera moved after these rules were tried. Approve its position on Draw Zones, and try the rules again.",
    "position_unreadable": "The approved positions of this camera cannot be read, so nobody knows whether these rules still fit it.",
}


def zones_digest(zones: ZonesFile | None) -> str:
    """Name what the zones of a camera are: their shapes, their kind, and which are on.

    Names, notes, the order, and the version of the file change nothing in a picture. No file and an empty one are the same.
    """
    if zones is None or not zones.zones:
        return ""
    body = [zones.camera_id, list(zones.resolution), sorted((
        [zone.id, zone.kind.value, zone.enabled, zone.emit_entry, [[float(x), float(y)] for x, y in zone.polygon]]
        for zone in zones.zones), key=lambda item: item[0])]
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode("utf-8")).hexdigest()


def position_key(history: Sequence[GeometryRevision], item: GeometryRevision) -> str:
    """Name a position. Going back to an earlier one gives its name again, because it is the same position."""
    while item.restores is not None:
        item = history[item.restores - 1]
    return item.digest


class Scene(LumenModel):
    """The scene somebody tried rules with."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    at: datetime
    #: The approved position of that moment. ``None``: nobody had approved one.
    position: str | None = None
    revision: int | None = None
    #: The file the zones came from, as the configuration names it, and what they were.
    zones_file: str | None = None
    zones: str = ""


@dataclass(frozen=True)
class SceneProblem:
    code: str

    @property
    def text(self) -> str:
        return SCENE_PROBLEMS[self.code]


def _positions(settings: Settings, camera_id: str) -> list[GeometryRevision]:
    # Positions are stored with the tools of the releases, which name a scene themselves.
    from lumen.camera.geometry import geometry_log

    log = geometry_log(settings)
    log.recover(camera_id)
    return log.history(camera_id)


def scene_at(
    settings: Settings, camera_id: str, moment: datetime, *, zones: ZonesFile | None, zones_file: str | Path | None = None,
) -> Scene:
    """Return the scene of a moment. Raises ``ValueError`` when the approved positions cannot be read."""
    history = _positions(settings, camera_id)
    position = next((item for item in reversed(history) if item.created_at <= moment), None)
    return Scene(
        at=moment, position=position_key(history, position) if position else None, revision=position.revision if position else None,
        zones_file=None if zones_file is None else str(zones_file).replace("\\", "/"), zones=zones_digest(zones))


def moved_after(settings: Settings, camera_id: str, moment: datetime) -> bool:
    """Whether camera health saw the camera move after a moment, and nobody saw it come back.

    A new start of the camera takes the present view as its reference. So a move is remembered from the session that saw it.
    """
    return CameraHealthReader([HealthHistory(history_path(settings))], None).moved_after(camera_id, moment)


def position_problem(
    settings: Settings, camera_id: str, scene: Scene, *, recording: bool = False,
) -> SceneProblem | None:
    """Say why the camera does not look at the scene any more, whatever happened to the zones."""
    try:
        history = _positions(settings, camera_id)
    except ValueError as exc:
        logger.warning("%s", exc)
        return SceneProblem("position_unreadable")
    since = scene.at
    if history:
        # Older footage may be tried again at the first position. A trial receipt or
        # release made before that approval can never establish the new position.
        expected = scene.position
        if recording and expected is None:
            expected = position_key(history, history[0])
        if position_key(history, history[-1]) != expected:
            return SceneProblem("position_changed")
        if scene.position is not None:
            # Whoever went back to this position later confirmed that the camera is there again.
            since = max(since, history[-1].created_at)
    elif scene.position is not None:
        return SceneProblem("position_unreadable")
    return SceneProblem("camera_moved") if moved_after(settings, camera_id, since) else None


def _saved(path: Path) -> ZonesFile | None:
    try:
        return read_zones_file(path)
    except ZoneError:
        return None


def zones_problem(camera_id: str, scene: Scene, configs: Path) -> SceneProblem | None:
    """Say whether the saved zones are not the ones of the scene any more. ``configs`` is the folder of the configuration."""
    if not scene.zones:
        return None
    if scene.zones_file is not None:
        found = [_saved(configs / scene.zones_file)]
    else:
        # Releases of older versions of Lumen do not name their file. Then any file of this camera may be it.
        found = [_saved(path) for path in sorted((configs / "zones").glob("*.yaml"))]
    same = any(item is not None and item.camera_id == camera_id and zones_digest(item) == scene.zones for item in found)
    return None if same else SceneProblem("zones_changed")


def scene_problems(settings: Settings, camera_id: str, scene: Scene, configs: Path) -> list[SceneProblem]:
    """Say everything that is not as it was when the rules were tried. An empty list means that they still belong here."""
    return [item for item in (position_problem(settings, camera_id, scene), zones_problem(camera_id, scene, configs)) if item]


__all__ = [
    "SCENE_PROBLEMS", "Scene", "SceneProblem", "moved_after", "position_key", "position_problem", "scene_at", "scene_problems",
    "zones_digest", "zones_problem",
]
