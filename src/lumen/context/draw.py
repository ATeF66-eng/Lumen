"""Interactive zone authoring with OpenCV.

Left-click adds polygon points, right-click or Enter finishes a polygon, ``s`` saves the zones
YAML, ``u`` undoes the last point/zone, ``r`` resets, and ``q``/Esc cancels without writing.
Polygons are validated with shapely before they are accepted.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from lumen.context.zones import ZoneError, write_zones_file, zone_polygon
from lumen.ingestion.video import VideoReader
from lumen.schemas import Zone, ZoneKind, ZonesFile

_WINDOW_TITLE = "Lumen zones"


@dataclass
class _Draft:
    points: list[tuple[float, float]] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)
    message: str = "Left-click to add points; right-click or Enter to finish a zone."
    show_help: bool = True


def draw_zones_interactive(
    *,
    video_path: Path,
    camera_id: str,
    out_path: Path,
) -> ZonesFile | None:
    """Open the first video frame and let the user draw zones.

    Returns the saved :class:`ZonesFile`, or ``None`` when the user cancels. Raises
    :class:`ZoneError` when the video or OpenCV window cannot be used.
    """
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

    draft = _Draft()
    window = f"{_WINDOW_TITLE} - {camera_id}"

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            draft.points.append((float(x), float(y)))
            draft.message = f"{len(draft.points)} point(s); right-click or Enter to finish."
        elif event == cv2.EVENT_RBUTTONDOWN:
            _finish_polygon(draft, camera_id, width, height)

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, on_mouse)
        while True:
            cv2.imshow(window, _render_canvas(base, draft, camera_id))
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
    number = len(draft.zones) + 1
    zone = Zone(
        id=f"zone_{number}",
        name=f"Zone {number}",
        camera_id=camera_id,
        resolution=(width, height),
        polygon=list(draft.points),
        kind=ZoneKind.WORK_AREA,
    )
    try:
        zone_polygon(zone)
    except ZoneError as exc:
        draft.message = f"Invalid polygon: {exc}"
        return False
    draft.zones.append(zone)
    draft.points.clear()
    draft.message = f"Added {zone.id}. Press s to save, or draw another zone."
    return True


def _render_canvas(base: np.ndarray, draft: _Draft, camera_id: str) -> np.ndarray:
    canvas = base.copy()
    height, width = canvas.shape[:2]
    scale = max(0.45, min(1.0, width / 1280.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))

    for index, zone in enumerate(draft.zones, start=1):
        points = np.array(zone.polygon, dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [points], (40, 110, 40))
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0.0, canvas)
        cv2.polylines(canvas, [points], True, (0, 220, 0), thickness)
        x, y = int(points[0][0]), int(points[0][1])
        cv2.putText(
            canvas,
            f"{index}: {zone.id}",
            (x + 4, max(18, y - 6)),
            font,
            scale,
            (220, 255, 220),
            thickness,
            cv2.LINE_AA,
        )

    if draft.points:
        points = np.array(draft.points, dtype=np.int32)
        if len(points) >= 2:
            cv2.polylines(canvas, [points], False, (0, 200, 255), thickness)
        for point in points:
            cv2.circle(canvas, (int(point[0]), int(point[1])), max(3, int(4 * scale)), (0, 200, 255), -1)

    banner_height = int(86 * scale) if draft.show_help else int(34 * scale)
    cv2.rectangle(canvas, (0, 0), (width, banner_height), (18, 18, 20), cv2.FILLED)
    lines = [
        f"Camera: {camera_id}  resolution: {width}x{height}  zones: {len(draft.zones)}",
    ]
    if draft.show_help:
        lines.append("Left-click point | right-click/Enter finish zone | s save | u undo | r reset")
        lines.append("h toggle help | q/Esc cancel")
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
