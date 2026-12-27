"""Approved positions of cameras: which picture size, which zones, and, if proven, which meters belong together.

Each approval is a new revision in a file of its own that is never changed. Going back is a new revision too. No picture is kept.

Going back changes two files: the zones of the camera and the list of revisions. What it is about to do is written down first, so a
process that ends in between leaves something that the next one can undo.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep
from typing import IO, Any, Literal

from pydantic import ConfigDict, Field, ValidationError, model_validator

from lumen.camera.floor import FloorPlane
from lumen.camera.scene import zones_digest
from lumen.config import Settings
from lumen.context.zones import ZoneError, read_zones_file, write_whole
from lumen.rule_builder.release import write_once
from lumen.schemas import LumenModel, ZonesFile

logger = logging.getLogger(__name__)
#: How long one editor waits for another one.
LOCK_WAIT_S = 10.0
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


def _try_lock(path: Path) -> IO[bytes] | None:
    """Lock a file for this handle. The system lets go of it when the process ends, however that happens."""
    try:
        handle = path.open("a+b")
    except PermissionError:
        # On Windows the file is being removed in this moment.
        return None
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Whoever had the lock before may have removed the file, and somebody else may already use a new one.
        if path.exists() and os.path.samestat(os.fstat(handle.fileno()), path.stat()):
            return handle
    except OSError:
        pass
    handle.close()
    return None


#: What a change of two files is about to do.
_PLAN = "plan.json"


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
        with self._alone(item.camera_id):
            self._settle(item.camera_id)
            self._append(item)

    def add_with_zones(self, item: GeometryRevision, zones_path: Path, change: Callable[[], object]) -> None:
        """Write the next revision together with the zones file. ``change`` makes that file hold the zones of the revision.

        Either both are new afterwards, or both are as before. What was in the zones file is kept beside the revisions.
        """
        with self._alone(item.camera_id):
            self._settle(item.camera_id)
            self._expect(item)
            before = zones_path.read_bytes() if zones_path.is_file() else None
            plan = self._camera(item.camera_id) / _PLAN
            write_whole(plan, json.dumps({
                "revision": item.revision, "digest": item.digest, "zones": zones_digest(item.zones),
                "path": str(zones_path.resolve()), "before": None if before is None else base64.b64encode(before).decode("ascii"),
            }).encode("utf-8"))
            try:
                change()
                self._append(item)
            except BaseException:
                self._settle(item.camera_id)
                raise
            if before is not None:
                with contextlib.suppress(OSError):
                    write_whole(plan.with_name(f"zones-before-{item.revision:06d}.yaml"), before)
            self._settle(item.camera_id)

    def recover(self, camera_id: str) -> None:
        """Finish or undo a change that was broken off, for example by a power cut. Usually there is nothing to do."""
        if not (self._camera(camera_id) / _PLAN).exists():
            return
        try:
            with self._alone(camera_id, wait_s=1.0):
                self._settle(camera_id)
        except (GeometryConflict, OSError, ValueError) as exc:
            # Somebody works on it now, or the disk still refuses. The zones then differ from the approved ones, which is noticed.
            logger.warning("a broken-off change of a camera position is still there: %s", type(exc).__name__)

    # ---------- One after the other ----------

    @contextlib.contextmanager
    def _alone(self, camera_id: str, wait_s: float = LOCK_WAIT_S) -> Iterator[None]:
        path = self._camera(camera_id) / "lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        until = monotonic() + wait_s
        while (handle := _try_lock(path)) is None:
            if monotonic() > until:
                raise GeometryConflict("Somebody else is changing this camera position right now. Try again.")
            sleep(0.02)
        try:
            yield
        finally:
            if os.name != "nt":
                path.unlink(missing_ok=True)
            handle.close()
            if os.name == "nt":
                # Refused while somebody else waits with the file open. The last one removes it.
                with contextlib.suppress(OSError):
                    path.unlink()

    def _settle(self, camera_id: str) -> None:
        """Make the zones file fit to the revisions again after a change that did not end. Call it with the lock."""
        plan = self._camera(camera_id) / _PLAN
        try:
            found: dict[str, Any] = json.loads(plan.read_text(encoding="utf-8"))
            path, before = Path(found["path"]), found["before"]
            old = None if before is None else base64.b64decode(before)
        except FileNotFoundError:
            return
        except (ValueError, KeyError, TypeError):
            # It is written as a whole, so this is no crash. Without it nobody can tell what to undo.
            logger.error("the plan of a camera position change cannot be read")
            plan.unlink(missing_ok=True)
            return
        done = any(item.revision == found["revision"] and item.digest == found["digest"] for item in self.history(camera_id))
        if not done and self._zones_now(path) == found["zones"] and (path.read_bytes() if path.is_file() else None) != old:
            # Only what the broken-off change wrote is undone, never something that somebody saved after it.
            if old is None:
                path.unlink()
            else:
                write_whole(path, old)
            logger.warning("a camera position change was broken off and undone")
        plan.unlink(missing_ok=True)

    @staticmethod
    def _zones_now(path: Path) -> str | None:
        try:
            return zones_digest(read_zones_file(path)) if path.is_file() else ""
        except ZoneError:
            return None

    def _expect(self, item: GeometryRevision) -> None:
        if item.revision != len(self.history(item.camera_id)) + 1:
            raise GeometryConflict("Somebody approved another position in the meantime. Look at it first.")

    def _append(self, item: GeometryRevision) -> None:
        self._expect(item)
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
