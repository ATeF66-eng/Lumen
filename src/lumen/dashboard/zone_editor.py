"""Pure helpers for interactive browser zone drawing and YAML persistence."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lumen.context.zones import ZoneError, validate_zones_file
from lumen.dashboard.upload_runner import (
    default_uploads_dir,
    find_repo_root,
    sanitize_upload_filename,
)
from lumen.ingestion.usb_camera import CameraDevice
from lumen.ingestion.video import VideoReader
from lumen.schemas import Zone, ZoneKind, ZonesFile

_KIND_BGR_COLORS: dict[ZoneKind, tuple[int, int, int]] = {
    ZoneKind.WORK_AREA: (0, 200, 80),
    ZoneKind.RESTRICTED: (0, 0, 235),
    ZoneKind.WALKWAY: (230, 130, 50),
    ZoneKind.STATION: (0, 175, 255),
    ZoneKind.OTHER: (140, 120, 100),
}

_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@dataclass(frozen=True)
class CameraSnapshot:
    """Keep the same snapshot type when Streamlit re-executes a drawing page."""

    device: CameraDevice
    user_id: str | None
    capture_id: str
    image: tuple[str, int, int]


def extract_first_frame_png_b64(video_path: Path) -> tuple[str, int, int]:
    """Read frame 0 from ``video_path`` and return ``(png_base64, width, height)``."""
    with VideoReader(video_path) as reader:
        sample = next(reader.iter_sampled(target_fps=reader.metadata.fps, max_inference_width=0, max_frames=1))
        return encode_zone_frame(sample.original)


def encode_zone_frame(frame: np.ndarray) -> tuple[str, int, int]:
    """Encode a camera frame at full resolution for the polygon canvas."""
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("Could not encode the calibration frame.")
    height, width = frame.shape[:2]
    return base64.b64encode(encoded.tobytes()).decode("ascii"), width, height


def next_zone_id_and_name(existing: Sequence[Zone], kind: ZoneKind) -> tuple[str, str]:
    """Generate the next unused ``id`` and display name for a zone of ``kind``."""
    used_ids = {zone.id for zone in existing}
    prefix = "restricted" if kind is ZoneKind.RESTRICTED else "zone"
    label_prefix = "Restricted" if kind is ZoneKind.RESTRICTED else "Zone"
    index = 1
    while f"{prefix}_{index}" in used_ids:
        index += 1
    return f"{prefix}_{index}", f"{label_prefix} {index}"


def safe_zone_output_path(
    camera_id: str,
    *,
    out_dir: Path | None = None,
    filename: str | None = None,
) -> Path:
    """Resolve a traversal-free destination YAML path under ``configs/zones``."""
    root = find_repo_root()
    zones_dir = (out_dir or (root / "configs" / "zones")).resolve()
    if filename:
        safe_stem = sanitize_upload_filename(Path(filename).stem).rsplit(".", 1)[0] or "camera"
    else:
        safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in camera_id.strip()) or "camera"
    target = (zones_dir / f"{safe_stem}.yaml").resolve()
    if not target.is_relative_to(zones_dir):
        raise ZoneError(f"unsafe zones output path: {target}")
    return target


def zones_to_serializable(zones: Sequence[Zone]) -> list[dict[str, Any]]:
    """Serialize ``Zone`` objects into compact dictionaries for canvas JS exchange."""
    return [
        {
            "id": zone.id,
            "name": zone.name,
            "kind": zone.kind.value,
            "emit_entry": zone.emit_entry,
            "enabled": zone.enabled,
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in zone.polygon],
            "notes": zone.notes,
        }
        for zone in zones
    ]


def build_zones_file_from_raw(
    *,
    camera_id: str,
    resolution: tuple[int, int],
    raw_zones: Sequence[dict[str, Any]],
) -> ZonesFile:
    """Validate drawn polygon dicts into a strict :class:`ZonesFile` with Shapely geometry checks."""
    clean_cam = camera_id.strip()
    if not clean_cam:
        raise ZoneError("camera_id must not be empty")
    zones_list: list[Zone] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_zones, start=1):
        zone_id = str(item.get("id") or f"zone_{idx}").strip()
        if zone_id in seen_ids:
            zone_id = f"{zone_id}_{idx}"
        seen_ids.add(zone_id)
        zone_name = str(item.get("name") or zone_id).strip()
        kind = ZoneKind(str(item.get("kind") or ZoneKind.WORK_AREA.value))
        polygon = [(float(pt[0]), float(pt[1])) for pt in item.get("polygon", [])]
        zone = Zone(
            id=zone_id,
            name=zone_name,
            camera_id=clean_cam,
            resolution=resolution,
            polygon=polygon,
            kind=kind,
            emit_entry=bool(item.get("emit_entry", kind is not ZoneKind.RESTRICTED)),
            enabled=bool(item.get("enabled", True)),
            notes=item.get("notes"),
        )
        zones_list.append(zone)

    try:
        zones_file = ZonesFile(
            camera_id=clean_cam,
            resolution=resolution,
            zones=zones_list,
        )
    except Exception as exc:
        raise ZoneError(f"invalid zones specification: {exc}") from exc
    validate_zones_file(zones_file)
    return zones_file


def render_zones_preview_rgb(video_path: Path, zones: Sequence[Zone]) -> np.ndarray:
    """Render saved polygons over frame 0 and return an RGB array for ``st.image``."""
    with VideoReader(video_path) as reader:
        sample = next(reader.iter_sampled(target_fps=reader.metadata.fps, max_inference_width=0, max_frames=1))
        bgr = sample.original.copy()
    return _draw_zone_geometry(bgr, zones, scale=1)


def render_zone_geometry_rgb(zones_file: ZonesFile) -> np.ndarray:
    """Preview saved geometry on a neutral frame without exposing camera footage."""
    width, height = zones_file.resolution
    scale = min(1, 800 / max(width, height))
    frame = np.full(
        (max(1, round(height * scale)), max(1, round(width * scale)), 3), 240, dtype=np.uint8,
    )
    return _draw_zone_geometry(frame, zones_file.zones, scale=scale)


def _draw_zone_geometry(bgr: np.ndarray, zones: Sequence[Zone], *, scale: float) -> np.ndarray:
    overlay = bgr.copy()
    polygons = [
        np.array([[round(x * scale), round(y * scale)] for x, y in zone.polygon], dtype=np.int32)
        for zone in zones
    ]
    for zone, pts in zip(zones, polygons, strict=True):
        color = _KIND_BGR_COLORS.get(zone.kind, (0, 200, 80))
        if len(pts) >= 3:
            cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.25, bgr, 0.75, 0.0, bgr)

    for zone, pts in zip(zones, polygons, strict=True):
        color = _KIND_BGR_COLORS.get(zone.kind, (0, 200, 80))
        if len(pts) >= 2:
            cv2.polylines(bgr, [pts], isClosed=True, color=color, thickness=3)
            label_x, label_y = int(pts[0][0]) + 6, max(24, int(pts[0][1]) - 8)
            cv2.putText(
                bgr,
                f"{zone.id} [{zone.kind.value}]",
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def discover_source_videos(repo_root: Path | None = None, *, limit: int = 40) -> list[Path]:
    """List uploaded and local video clips available for frame extraction."""
    root = repo_root or find_repo_root()
    candidates: list[Path] = []
    search_dirs = (
        # Where this page and Upload & Run store what somebody uploads.
        default_uploads_dir(),
        root / "outputs" / "uploads",
        root / "data" / "workers",
        root / "data" / "workingzone",
        root / "data" / "raw",
    )
    seen: set[Path] = set()
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in _VIDEO_EXTENSIONS:
                resolved = path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(resolved)
                    if len(candidates) >= limit:
                        return candidates
    return candidates
