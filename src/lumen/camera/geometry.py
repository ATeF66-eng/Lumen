"""Approved positions of cameras: which picture size, which zones, and, if proven, which meters belong together.

Each approval is a new revision in a file of its own that is never changed. Going back is a new revision too. No picture is kept.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, ValidationError, model_validator

from lumen.camera.floor import FloorPlane
from lumen.config import Settings
from lumen.rule_builder.release import write_once
from lumen.schemas import LumenModel, ZonesFile

logger = logging.getLogger(__name__)
Need = Literal["none", "resolution_changed", "moved", "zones_changed"]


class Evidence(LumenModel):
    """What was measured and confirmed when a position was approved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["live_frame", "recording"]
    brightness: float
    sharpness: float
    #: Left, top, right, and bottom of the real picture, without black bars.
    picture: tuple[int, int, int, int]
    upright: bool
    stands_still: bool
    zones_fit: bool


class GeometryRevision(LumenModel):
    """One approved position of one camera."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_id: str = Field(min_length=1)
    revision: int = Field(ge=1)
    resolution: tuple[int, int]
    #: The zones as they were, so older results can be explained and a mistake can be undone.
    zones: ZonesFile | None = None
    #: ``None``: there are only pixels. Nothing may be said in meters.
    floor: FloorPlane | None = None
    evidence: Evidence
    created_at: datetime
    created_by: str
    note: str = Field(default="", max_length=300)
    #: The revision this one brought back.
    restores: int | None = None

    @model_validator(mode="after")
    def _belongs_together(self) -> GeometryRevision:
        if not (self.evidence.upright and self.evidence.stands_still and self.evidence.zones_fit):
            raise ValueError("a position is only approved when everything was confirmed")
        if self.zones is not None and (
                self.zones.camera_id != self.camera_id or tuple(self.zones.resolution) != tuple(self.resolution)):
            raise ValueError("the zones belong to another camera or picture size")
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class GeometryConflict(ValueError):
    """Somebody else approved a position in the meantime."""


def zones_digest(zones: ZonesFile | None) -> str:
    """Name the shapes of a zones file. Two files with the same shapes have the same name."""
    return "" if zones is None else hashlib.sha256(zones.model_dump_json().encode("utf-8")).hexdigest()


class GeometryLog:
    """The revisions of all cameras. It does not know who may see or approve them."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def _camera(self, camera_id: str) -> Path:
        # A camera name can hold characters a folder cannot.
        return self._folder / hashlib.sha256(camera_id.encode("utf-8")).hexdigest()[:32]

    def history(self, camera_id: str) -> list[GeometryRevision]:
        """Return all revisions, oldest first. After a damaged one nobody knows what is approved, so it raises."""
        folder, found = self._camera(camera_id), []
        for path in sorted(folder.glob("[0-9]*.json")) if folder.is_dir() else ():
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
                item = GeometryRevision.model_validate(body["revision"])
            except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
                raise ValueError(f"revision {path.stem} of this camera position cannot be read") from exc
            if item.digest != body["digest"] or item.camera_id != camera_id or item.revision != len(found) + 1 or int(path.stem) != item.revision:
                raise ValueError(f"revision {path.stem} of this camera position was changed or is missing")
            found.append(item)
        return found

    def add(self, item: GeometryRevision) -> None:
        """Write the next revision, completely or not at all. Of two people at once, one has to look again."""
        if item.revision != len(self.history(item.camera_id)) + 1:
            raise GeometryConflict("Somebody approved another position in the meantime. Look at it first.")
        try:
            write_once(self._camera(item.camera_id) / f"{item.revision:06d}.json", {
                "digest": item.digest, "revision": item.model_dump(mode="json")})
        except FileExistsError:
            raise GeometryConflict("Somebody approved another position in the meantime. Look at it first.") from None


def geometry_log(settings: Settings) -> GeometryLog:
    """Where the approved positions of this installation are."""
    return GeometryLog(settings.effective_output_dir / "geometry")


def geometry_at(settings: Settings, camera_id: str, moment: datetime | None = None) -> GeometryRevision | None:
    """Return the position approved at a moment, or the newest one. For a run, use its own time: it keeps its geometry.

    ``None`` means that nobody approved one, or that it cannot be read. Then there are no meters, and zones are only pixels.
    """
    try:
        history = geometry_log(settings).history(camera_id)
    except ValueError as exc:
        logger.warning("%s", exc)
        return None
    return next((item for item in reversed(history) if moment is None or item.created_at <= moment), None)


def needs_review(
    revision: GeometryRevision, *, resolution: tuple[int, int] | None = None, zones: ZonesFile | None = None,
    zones_known: bool = False, moved: bool = False,
) -> Need:
    """Say why an approved position is not to be trusted any more. It is never approved again by itself."""
    if resolution is not None and tuple(resolution) != tuple(revision.resolution):
        return "resolution_changed"
    if moved:
        return "moved"
    if zones_known and zones_digest(zones) != zones_digest(revision.zones):
        return "zones_changed"
    return "none"


__all__ = [
    "Evidence", "GeometryConflict", "GeometryLog", "GeometryRevision", "Need", "geometry_at", "geometry_log", "needs_review", "zones_digest",
]
