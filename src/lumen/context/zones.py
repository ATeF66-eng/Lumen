"""Zone geometry, validation, and YAML persistence.

Zones are static polygons in native video pixels. Containment is tested with the person bbox
bottom-center foot point. Boundary points count as inside so a person standing exactly on a zone
edge does not flicker between states.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from time import sleep
from uuid import uuid4

import yaml
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from lumen.schemas import Zone, ZonesFile


class ZoneError(ValueError):
    """Raised when zone geometry is invalid or cannot be used."""


def zone_polygon(zone: Zone) -> Polygon:
    """Build and validate a shapely polygon for one zone."""
    polygon = Polygon(zone.polygon)
    if not polygon.is_valid:
        raise ZoneError(f"zone {zone.id!r} polygon is invalid (self-intersecting or degenerate)")
    if polygon.area <= 0.0:
        raise ZoneError(f"zone {zone.id!r} polygon has zero area")
    return polygon


def validate_zones_file(zones: ZonesFile) -> None:
    """Validate every zone polygon in a zones file."""
    for zone in zones.zones:
        zone_polygon(zone)


def foot_point(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return the bottom-center foot point ``((x1 + x2) / 2, y2)`` of a bounding box."""
    x1, _, x2, y2 = bbox
    return (float(x1) + float(x2)) / 2.0, float(y2)


class ZoneIndex:
    """Prepared polygons for fast foot-point containment checks."""

    def __init__(self, zones: ZonesFile) -> None:
        """Build an index from enabled zones. Disabled zones are not matched."""
        self._entries: list[tuple[Zone, object]] = []
        for zone in zones.zones:
            if not zone.enabled:
                continue
            self._entries.append((zone, prep(zone_polygon(zone))))

    @property
    def zones(self) -> list[Zone]:
        """Enabled zones in configuration order."""
        return [zone for zone, _ in self._entries]

    def select(self, zone_ids: set[str]) -> ZoneIndex:
        """Restrict this validated index to the resolved targets of a rule."""
        selected = ZoneIndex.__new__(ZoneIndex)
        selected._entries = [entry for entry in self._entries if entry[0].id in zone_ids]
        return selected

    def containing(self, x: float, y: float) -> list[Zone]:
        """Return every enabled zone whose polygon covers the point (boundary inclusive)."""
        point = Point(float(x), float(y))
        return [zone for zone, prepared in self._entries if prepared.covers(point)]


def read_zones_file(path: Path) -> ZonesFile:
    """Read and validate a zones YAML file outside the main config loader."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except OSError as exc:
        raise ZoneError(f"cannot read zones file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ZoneError(f"invalid YAML in zones file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ZoneError(f"zones file root must be a mapping: {path}")
    try:
        zones = ZonesFile.model_validate(payload)
    except Exception as exc:
        raise ZoneError(f"invalid zones file {path}: {exc}") from exc
    validate_zones_file(zones)
    return zones


def write_zones_file(path: Path, zones: ZonesFile) -> Path:
    """Write a zones file deterministically as YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = zones.model_dump(mode="json")
    write_whole(path, yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).encode("utf-8"))
    return path


def write_whole(path: Path, content: bytes) -> None:
    """Replace a file completely or not at all, so nobody ever reads half of it."""
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            # After a power cut the content must be there before the name points to it.
            os.fsync(handle.fileno())
        if path.exists():
            shutil.copymode(path, temporary)
        for attempt in range(20):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                # On Windows a file cannot be replaced in the moment somebody reads it.
                if attempt == 19:
                    raise
                sleep(0.05)
    finally:
        temporary.unlink(missing_ok=True)
