"""Interactive zone authoring with OpenCV.

Left-click adds polygon points, right-click or Enter finishes a polygon, ``s`` saves the zones
YAML, ``u`` undoes the last point/zone, ``r`` resets, and ``q``/Esc cancels without writing.
Polygons are validated with shapely before they are accepted.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from lumen.config import get_settings
from lumen.context.zones import ZoneError, read_zones_file, write_zones_file, zone_polygon
from lumen.ingestion.video import VideoReader
from lumen.schemas import Zone, ZoneKind, ZonesFile

_WINDOW_TITLE = "Lumen zones"
_DEFAULT_MAX_DISPLAY = (1280, 720)
_KIND_CYCLE: tuple[ZoneKind, ...] = (
    ZoneKind.WORK_AREA,
    ZoneKind.RESTRICTED,
    ZoneKind.WALKWAY,
    ZoneKind.STATION,
    ZoneKind.OTHER,
)


def _screen_budget() -> tuple[int, int]:
    """Return a conservative display budget (width, height) that fits inside the desktop."""
    if os.name != "nt":
        return _DEFAULT_MAX_DISPLAY
    try:
        user32 = ctypes.windll.user32
        screen_w = int(user32.GetSystemMetrics(0))
        screen_h = int(user32.GetSystemMetrics(1))
    except Exception:
        return _DEFAULT_MAX_DISPLAY
    if screen_w <= 0 or screen_h <= 0:
        return _DEFAULT_MAX_DISPLAY
    return (
        max(640, min(1600, int(screen_w * 0.85))),
        max(360, min(900, int(screen_h * 0.80))),
    )


def _fit_display_size(
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int]:
    """Scale ``(width, height)`` down proportionally to fit inside ``(max_width, max_height)``."""
    scale = min(1.0, max_width / float(width), max_height / float(height))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _to_native_point(
    x: int,
    y: int,
    *,
    display_size: tuple[int, int],
    native_size: tuple[int, int],
) -> tuple[float, float]:
    """Map a click from scaled display coordinates back into clamped native video pixels."""
    display_w, display_h = display_size
    native_w, native_h = native_size
    native_x = min(float(native_w), max(0.0, round(float(x) * native_w / display_w, 1)))
    native_y = min(float(native_h), max(0.0, round(float(y) * native_h / display_h, 1)))
    return native_x, native_y


def _to_display_points(
    points: list[tuple[float, float]],
    *,
    display_size: tuple[int, int],
    native_size: tuple[int, int],
) -> np.ndarray:
    """Map native video coordinates to integer display coordinates for OpenCV rendering."""
    display_w, display_h = display_size
    native_w, native_h = native_size
    scale_x = display_w / float(native_w)
    scale_y = display_h / float(native_h)
    return np.array(
        [[int(round(px * scale_x)), int(round(py * scale_y))] for px, py in points],
        dtype=np.int32,
    )


@dataclass
class _Draft:
    points: list[tuple[float, float]] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)
    current_kind: ZoneKind = ZoneKind.WORK_AREA
    message: str = "Left-click to add points; right-click or Enter to finish a zone."
    show_help: bool = True


def _next_zone_identity(existing: list[Zone], kind: ZoneKind) -> tuple[str, str]:
    used_ids = {zone.id for zone in existing}
    prefix = "restricted" if kind is ZoneKind.RESTRICTED else "zone"
    label_prefix = "Restricted" if kind is ZoneKind.RESTRICTED else "Zone"
    number = 1
    while f"{prefix}_{number}" in used_ids:
        number += 1
    return f"{prefix}_{number}", f"{label_prefix} {number}"


def _cycle_kind(kind: ZoneKind) -> ZoneKind:
    idx = _KIND_CYCLE.index(kind)
    return _KIND_CYCLE[(idx + 1) % len(_KIND_CYCLE)]


def draw_zones_interactive(
    *,
    video_path: Path,
    camera_id: str,
    out_path: Path,
    initial_kind: ZoneKind = ZoneKind.WORK_AREA,
    append: bool = False,
) -> ZonesFile | None:
    """Open the first video frame and let the user draw zones.

    Returns the saved :class:`ZonesFile`, or ``None`` when the user cancels. Raises
    :class:`ZoneError` when the video or OpenCV window cannot be used.
    """
    if get_settings().is_public_demo:
        raise ZoneError(
            "Zone drawing is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local zone authoring."
        )
    if not get_settings().recorded_calibration_allowed:
        raise ZoneError("Recorded calibration is disabled pending owner approval.")
    video_path = Path(video_path)
    out_path = Path(out_path)
    try:
        with VideoReader(video_path) as reader:
            width = reader.metadata.width
            height = reader.metadata.height
            try:
                sample = next(
                    reader.iter_sampled(
                        target_fps=reader.metadata.fps,
                        max_inference_width=0,
                        max_frames=1,
                    )
                )
            except StopIteration as exc:
                raise ZoneError("video contains no decodable frames") from exc
            base = sample.original.copy()
    except ZoneError:
        raise
    except Exception as exc:
        raise ZoneError(f"cannot open video {video_path}: {exc}") from exc

    max_w, max_h = _screen_budget()
    display_w, display_h = _fit_display_size(width, height, max_w, max_h)
    display_base = (
        cv2.resize(base, (display_w, display_h), interpolation=cv2.INTER_AREA)
        if (display_w, display_h) != (width, height)
        else base
    )

    draft = _Draft(current_kind=initial_kind)
    if append and out_path.exists():
        existing = read_zones_file(out_path)
        if existing.camera_id != camera_id:
            raise ZoneError(
                f"existing zones file {out_path} belongs to camera {existing.camera_id!r}, "
                f"expected {camera_id!r}"
            )
        if tuple(existing.resolution) != (width, height):
            raise ZoneError(
                f"existing zones resolution {tuple(existing.resolution)} does not match "
                f"video {(width, height)}"
            )
        draft.zones.extend(existing.zones)
        draft.message = f"Loaded {len(existing.zones)} existing zone(s). Next kind: {initial_kind.value}."
    window = f"{_WINDOW_TITLE} - {camera_id}"

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            draft.points.append(
                _to_native_point(
                    x,
                    y,
                    display_size=(display_w, display_h),
                    native_size=(width, height),
                )
            )
            draft.message = f"{len(draft.points)} point(s); right-click or Enter to finish."
        elif event == cv2.EVENT_RBUTTONDOWN:
            _finish_polygon(draft, camera_id, width, height)

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, display_w, display_h)
        cv2.setMouseCallback(window, on_mouse)
        while True:
            cv2.imshow(
                window,
                _render_canvas(display_base, draft, camera_id, native_size=(width, height)),
            )
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                return None
            if key == ord("u"):
                if draft.points:
                    draft.points.pop()
                elif draft.zones:
                    draft.zones.pop()
                draft.message = "Undo."
            elif key == ord("r"):
                draft.points.clear()
                draft.zones.clear()
                draft.message = "Reset."
            elif key == ord("h"):
                draft.show_help = not draft.show_help
            elif key == ord("k"):
                draft.current_kind = _cycle_kind(draft.current_kind)
                draft.message = f"Next zone kind: {draft.current_kind.value}"
            elif key in (10, 13, ord("n")):
                if draft.points:
                    _finish_polygon(draft, camera_id, width, height)
                else:
                    draft.message = "Click at least three points before finishing a zone."
            elif key == ord("s"):
                if draft.points and not _finish_polygon(draft, camera_id, width, height):
                    continue
                if not draft.zones:
                    draft.message = "No zones to save. Draw at least one polygon."
                    continue
                zones = ZonesFile(
                    camera_id=camera_id,
                    resolution=(width, height),
                    zones=list(draft.zones),
                )
                write_zones_file(out_path, zones)
                return zones
    except cv2.error as exc:
        raise ZoneError(
            "OpenCV could not open a drawing window. Run this command on a desktop session "
            "with a display, or write the zones YAML manually."
        ) from exc
    finally:
        with contextlib.suppress(cv2.error):
            cv2.destroyWindow(window)


def _finish_polygon(
    draft: _Draft,
    camera_id: str,
    width: int,
    height: int,
) -> bool:
    if len(draft.points) < 3:
        draft.message = "A zone needs at least three points."
        return False
    zone_id, zone_name = _next_zone_identity(draft.zones, draft.current_kind)
    zone = Zone(
        id=zone_id,
        name=zone_name,
        camera_id=camera_id,
        resolution=(width, height),
        polygon=list(draft.points),
        kind=draft.current_kind,
    )
    try:
        zone_polygon(zone)
    except ZoneError as exc:
        draft.message = f"Invalid polygon: {exc}"
        return False
    draft.zones.append(zone)
    draft.points.clear()
    draft.message = f"Added {zone.id} ({zone.kind.value}). Press s to save, or draw another zone."
    return True


def _render_canvas(
    base: np.ndarray,
    draft: _Draft,
    camera_id: str,
    *,
    native_size: tuple[int, int] | None = None,
) -> np.ndarray:
    canvas = base.copy()
    height, width = canvas.shape[:2]
    native_w, native_h = native_size if native_size is not None else (width, height)
    scale = max(0.45, min(1.0, width / 1280.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))

    for index, zone in enumerate(draft.zones, start=1):
        points = _to_display_points(
            zone.polygon,
            display_size=(width, height),
            native_size=(native_w, native_h),
        )
        overlay = canvas.copy()
        is_restricted = zone.kind is ZoneKind.RESTRICTED
        fill_color = (20, 30, 170) if is_restricted else (40, 110, 40)
        line_color = (0, 0, 255) if is_restricted else (0, 220, 0)
        text_color = (220, 220, 255) if is_restricted else (220, 255, 220)
        cv2.fillPoly(overlay, [points], fill_color)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, canvas)
        cv2.polylines(canvas, [points], True, line_color, thickness)
        x, y = int(points[0][0]), int(points[0][1])
        cv2.putText(
            canvas,
            f"{index}: {zone.id} [{zone.kind.value}]",
            (x + 4, max(18, y - 6)),
            font,
            scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    if draft.points:
        points = _to_display_points(
            draft.points,
            display_size=(width, height),
            native_size=(native_w, native_h),
        )
        if len(points) >= 2:
            cv2.polylines(canvas, [points], False, (0, 200, 255), thickness)
        for point in points:
            cv2.circle(canvas, (int(point[0]), int(point[1])), max(3, int(4 * scale)), (0, 200, 255), -1)

    banner_height = int(86 * scale) if draft.show_help else int(34 * scale)
    cv2.rectangle(canvas, (0, 0), (width, banner_height), (18, 18, 20), cv2.FILLED)
    lines = [
        (
            f"Camera: {camera_id}  resolution: {native_w}x{native_h}  "
            f"zones: {len(draft.zones)}  next kind: {draft.current_kind.value}"
        ),
    ]
    if draft.show_help:
        lines.append(
            "Left-click point | right-click/Enter finish zone | k cycle kind | s save"
        )
        lines.append("u undo | r reset | h toggle help | q/Esc cancel")
    y = int(20 * scale)
    for line in lines:
        cv2.putText(
            canvas,
            line,
            (10, y),
            font,
            scale * 0.8,
            (235, 235, 235),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
        y += int(22 * scale)

    message_height = int(30 * scale)
    cv2.rectangle(
        canvas,
        (0, height - message_height),
        (width, height),
        (18, 18, 20),
        cv2.FILLED,
    )
    cv2.putText(
        canvas,
        draft.message,
        (10, height - int(9 * scale)),
        font,
        scale * 0.75,
        (235, 235, 235),
        max(1, thickness - 1),
        cv2.LINE_AA,
    )
    return canvas
