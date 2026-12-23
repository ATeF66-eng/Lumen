"""Annotated H.264 output with head blur applied before boxes are drawn."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from lumen.config import HeadBlurConfig
from lumen.context.zones import ZoneIndex, foot_point
from lumen.evidence.blur import blur_heads, clip_bbox
from lumen.evidence.writer import AnnotationWriter
from lumen.schemas import Detection, EventType, FrameResult, Keypoints, ZoneKind

_PERSON_COLOR = (0, 200, 0)
_OUTSIDE_ZONE_COLOR = (0, 0, 220)
_RESTRICTED_IDLE_COLOR = (0, 140, 255)
_RESTRICTED_ALERT_COLOR = (0, 0, 255)
_PHONE_COLOR = (0, 165, 255)
_PPE_PRESENT_COLOR = (0, 200, 120)
_PPE_MISSING_COLOR = (0, 0, 220)
_OTHER_COLOR = (255, 200, 0)
_ALERT_COLOR = (0, 0, 220)
_LABEL_COLOR = (45, 45, 45)
_OUTSIDE_PERSON_COLOR = (190, 190, 190)
_ALERT_LABELS = {
    EventType.POSSIBLE_PHONE_USE: "PHONE USE",
    EventType.POSSIBLE_MISSING_PPE: "MISSING PPE",
    EventType.RESTRICTED_ZONE_ENTRY: "RESTRICTED AREA",
    EventType.INACTIVITY_CANDIDATE: "INACTIVE",
}
_ZONE_FILL_ALPHA = 0.08
_PPE_POSITIVE_CLASSES = frozenset({"helmet", "vest"})
_PPE_NEGATIVE_CLASSES = frozenset({"no_helmet", "no_vest"})
_PPE_ALL_CLASSES = _PPE_POSITIVE_CLASSES | _PPE_NEGATIVE_CLASSES
_PHONE_CLASSES = frozenset({"cell phone", "phone"})

__all__ = ["AnnotationWriter", "annotate_frame", "blur_heads"]


def _label(detection: Detection, ppe_tag: str = "", *, compact: bool = False) -> str:
    class_name = "phone" if detection.class_name == "cell phone" else detection.class_name
    if detection.class_name in _PPE_ALL_CLASSES:
        return class_name if compact else f"{class_name} {detection.confidence:.2f}"
    if compact and detection.class_name == "person" and detection.track_id is not None:
        return f"#{detection.track_id} {ppe_tag}".strip() if ppe_tag else f"#{detection.track_id}"
    base = (
        f"{class_name} {detection.confidence:.2f}"
        if detection.track_id is None
        else f"#{detection.track_id} {class_name} {detection.confidence:.2f}"
    )
    return f"{base} [{ppe_tag}]" if ppe_tag else base


def _ppe_tags_by_track(
    detections: list[Detection], *, missing_only: bool = False,
) -> dict[int, str]:
    """Summarize observed helmet and vest status per tracked person."""
    per_track: dict[int, dict[str, Detection]] = {}
    for det in detections:
        if det.track_id is None or det.class_name not in _PPE_ALL_CLASSES:
            continue
        track_map = per_track.setdefault(det.track_id, {})
        prev = track_map.get(det.class_name)
        if prev is None or det.confidence > prev.confidence:
            track_map[det.class_name] = det
    tags: dict[int, str] = {}
    for tid, by_cls in per_track.items():
        parts: list[str] = []
        for short, item in (("H", "helmet"), ("V", "vest")):
            pos = by_cls.get(item)
            neg = by_cls.get(f"no_{item}")
            if neg is not None and (pos is None or neg.confidence >= pos.confidence):
                parts.append(f"No {item}" if missing_only else f"{short}:NO")
            elif not missing_only and pos is not None:
                parts.append(f"{short}:OK")
        if parts:
            tags[tid] = (" | " if missing_only else " ").join(parts)
    return tags


def _contrast_text_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return high-contrast BGR text color for a filled label background."""
    blue, green, red = color
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return (15, 15, 15) if luminance >= 110.0 else (245, 245, 245)


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - text_height - baseline - 4)
    cv2.rectangle(
        frame,
        (x, top),
        (x + text_width + 6, top + text_height + baseline + 4),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        text,
        (x + 3, top + text_height + 2),
        font,
        scale,
        _contrast_text_color(color),
        thickness,
        cv2.LINE_AA,
    )


def _draw_person_label(
    frame: np.ndarray,
    texts: list[str],
    x: int,
    y: int,
    scale: float,
    placed: list[tuple[int, int, int, int]],
    *,
    alert: bool = False,
) -> None:
    """Draw the first of ``texts`` that fits beside the box, clear of labels already ``placed``.

    In a crowd a label that cannot stay near its box is left out, except for alerts.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    for number, text in enumerate(texts):
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        left = max(0, min(x, frame.shape[1] - width - 8))
        step = height + baseline + 6
        top = y - step - 1 if y > step else y + 2
        last_resort = alert and number == len(texts) - 1
        for offset in (0, -step, step, -2 * step, 2 * step, None):
            if offset is None and not last_resort:
                continue
            row = top + (offset or 0)
            area = (left, row, left + width + 8, row + step)
            fits = row >= 0 and area[3] <= frame.shape[0] and not any(
                area[0] < other[2] and area[2] > other[0]
                and area[1] < other[3] and area[3] > other[1]
                for other in placed
            )
            if not fits and offset is not None:
                continue
            placed.append(area)
            color = _ALERT_COLOR if alert else _LABEL_COLOR
            cv2.rectangle(frame, area[:2], area[2:], color, cv2.FILLED)
            cv2.putText(
                frame, text, (left + 4, row + height + 3), font, scale,
                (245, 245, 245), thickness, cv2.LINE_AA,
            )
            return


def _person_count(frame: FrameResult) -> int:
    """Count person detections in the frame, matching the benchmark's per-frame count."""
    return sum(1 for detection in frame.detections if detection.class_name == "person")


def _hud_lines(frame: FrameResult, *, compact: bool = False) -> list[str]:
    """Return deterministic HUD text, including the per-frame person count."""
    if compact:
        time_part = (
            frame.timestamp.strftime("%H:%M:%SZ")
            if frame.timestamp is not None
            else f"{frame.video_time_s:.1f}s"
        )
        return [f"{frame.camera_id} | {time_part} | People: {_person_count(frame)}"]
    timestamp = (
        frame.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "Z"
        if frame.timestamp is not None
        else "wall-clock unavailable"
    )
    return [
        f"{frame.camera_id}  t={frame.video_time_s:.3f}s",
        timestamp,
        f"People in frame: {_person_count(frame)}",
    ]


def _draw_hud(
    frame: FrameResult,
    rendered: np.ndarray,
    *,
    compact: bool = False,
    phone_candidates: int = 0,
    alerts: int = 0,
) -> tuple[int, int, int, int]:
    """Draw the status box and return the area it covers."""
    width = rendered.shape[1]
    base_scale = 0.42 if compact else 0.45
    scale = max(base_scale, min(0.85 if compact else 1.0, width / 1280.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 1.8)))
    lines = _hud_lines(frame, compact=compact)
    if alerts:
        lines[-1] += f" | Alerts: {alerts}"
    if phone_candidates:
        lines.append(f"Phone candidates: {phone_candidates}")
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    box_width = max(size[0] for size in sizes) + 12
    box_height = sum(size[1] for size in sizes) + 12 + 8 * (len(sizes) - 1)
    cv2.rectangle(rendered, (6, 6), (6 + box_width, 6 + box_height), (20, 20, 20), cv2.FILLED)
    y = 6 + sizes[0][1] + 6
    for line, size in zip(lines, sizes, strict=True):
        cv2.putText(
            rendered,
            line,
            (12, y),
            font,
            scale,
            (235, 235, 235),
            thickness,
            cv2.LINE_AA,
        )
        y += size[1] + 8
    return 6, 6, 6 + box_width, 6 + box_height


def _draw_zones(
    rendered: np.ndarray,
    zones: ZoneIndex,
    occupied_zone_ids: set[str],
    scale: float,
) -> None:
    """Draw configured zone polygons: green when occupied by a person foot point, red when empty."""
    height, width = rendered.shape[:2]
    thickness = max(1, int(round(scale * 1.5)))
    overlay = rendered.copy()
    polygons: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    for zone in zones.zones:
        occupied = zone.id in occupied_zone_ids
        if zone.kind is ZoneKind.RESTRICTED:
            color = _RESTRICTED_ALERT_COLOR if occupied else _RESTRICTED_IDLE_COLOR
            label = f"{zone.name or zone.id} [RESTRICTED]"
        else:
            color = _PERSON_COLOR if occupied else _OUTSIDE_ZONE_COLOR
            label = zone.name or zone.id
        points = np.array(
            [
                [
                    int(round(min(max(x, 0.0), float(width - 1)))),
                    int(round(min(max(y, 0.0), float(height - 1)))),
                ]
                for x, y in zone.polygon
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [points], color)
        polygons.append((points, color, label))

    if polygons:
        cv2.addWeighted(overlay, _ZONE_FILL_ALPHA, rendered, 1.0 - _ZONE_FILL_ALPHA, 0.0, rendered)
        for points, color, label in polygons:
            cv2.polylines(rendered, [points], True, color, thickness)
            label_x = int(points[:, 0].min())
            label_y = max(20, int(points[:, 1].min()))
            _draw_label(rendered, label, label_x, label_y, color, scale)


_POSE_LINKS = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


def _draw_pose(frame: np.ndarray, poses: list[Keypoints]) -> None:
    for pose in poses:
        visible = {
            index: (round(point.x), round(point.y))
            for index, point in enumerate(pose.points)
            if index >= 5 and point.x is not None and point.y is not None
            and point.visibility >= 0.5
            and 0 <= point.x < frame.shape[1] and 0 <= point.y < frame.shape[0]
        }
        for left, right in _POSE_LINKS:
            if left in visible and right in visible:
                cv2.line(frame, visible[left], visible[right], (255, 225, 55), 2, cv2.LINE_AA)
        for point in visible.values():
            cv2.circle(frame, point, 3, (255, 225, 55), cv2.FILLED, cv2.LINE_AA)


def annotate_frame(
    frame: np.ndarray,
    frame_result: FrameResult,
    head_blur: HeadBlurConfig,
    *,
    apply_blur: bool | None = None,
    zones: ZoneIndex | None = None,
    draw_unconfirmed_phones: bool = True,
    draw_ppe_boxes: bool = True,
    draw_pose_keypoints: bool = False,
    compact_overlay: bool = False,
    person_only_overlay: bool = False,
    alerts: Mapping[int, frozenset[EventType]] | None = None,
    show_workers: bool = False,
) -> np.ndarray:
    """Render boxes, ids, confidence, zones, and time onto a native frame.

    ``apply_blur`` overrides the config's annotated-video switch. Evidence clips pass their own
    ``apply_to_evidence`` setting through this argument. When ``zones`` has enabled polygons, each
    zone and person box renders green while a person foot point is inside a zone and red otherwise.
    Person-only overlays attach missing PPE and confirmed phones to each person's label and outline
    confirmed phones. People with an open event in ``alerts`` turn red with a filled label.
    When enabled, unconfirmed phones appear as a frame-wide count. ``show_workers`` replaces the
    temporary track number with the worker ID, or ``Unknown``.
    """
    should_blur = head_blur.apply_to_annotated_video if apply_blur is None else apply_blur
    rendered = (
        blur_heads(frame, frame_result.detections, head_blur, frame_result.keypoints)
        if should_blur
        else frame.copy()
    )
    height, width = rendered.shape[:2]
    scale = max(0.4, min(0.85 if compact_overlay else 1.0, width / 1280.0))

    has_zones = zones is not None and bool(zones.zones)
    occupied_zone_ids: set[str] = set()
    person_in_zone: dict[int, bool] = {}
    person_in_restricted: dict[int, bool] = {}
    if has_zones and zones is not None:
        for index, detection in enumerate(frame_result.detections):
            if detection.class_name != "person":
                continue
            foot_x, foot_y = foot_point(detection.bbox)
            hits = zones.containing(foot_x, foot_y)
            person_in_zone[index] = bool(hits)
            person_in_restricted[index] = any(zone.kind is ZoneKind.RESTRICTED for zone in hits)
            for zone in hits:
                occupied_zone_ids.add(zone.id)
        _draw_zones(rendered, zones, occupied_zone_ids, scale)

    if draw_pose_keypoints and not person_only_overlay:
        _draw_pose(rendered, frame_result.keypoints)
    ppe_tags = _ppe_tags_by_track(frame_result.detections, missing_only=person_only_overlay)
    phone_tracks = {
        det.phone_confirmation.person_track_id
        for det in frame_result.detections
        if det.class_name in _PHONE_CLASSES and det.phone_confirmation is not None
    } if person_only_overlay else set()
    label_scale = scale * 0.85 if compact_overlay else scale
    person_labels: list[tuple[bool, list[str], int, int]] = []
    for index, detection in enumerate(frame_result.detections):
        if person_only_overlay and detection.class_name != "person":
            if detection.class_name in _PHONE_CLASSES and detection.phone_confirmation is not None:
                phone_box = clip_bbox(detection.bbox, width, height)
                if phone_box is not None:
                    cv2.rectangle(
                        rendered, phone_box[:2], phone_box[2:], _PHONE_COLOR,
                        max(2, int(round(scale * 2))),
                    )
            continue
        box = clip_bbox(detection.bbox, width, height)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        ppe_tag = ""
        if detection.class_name == "person":
            if person_in_restricted.get(index, False):
                color = _RESTRICTED_ALERT_COLOR
            elif has_zones:
                color = _PERSON_COLOR if person_in_zone.get(index, False) else _OUTSIDE_ZONE_COLOR
            else:
                color = _PERSON_COLOR
            if detection.track_id is not None:
                ppe_tag = ppe_tags.get(detection.track_id, "")
        elif detection.class_name in _PHONE_CLASSES:
            if not draw_unconfirmed_phones and detection.phone_confirmation is None:
                continue
            color = _PHONE_COLOR
        elif detection.class_name in _PPE_POSITIVE_CLASSES:
            if not draw_ppe_boxes:
                continue
            color = _PPE_PRESENT_COLOR
        elif detection.class_name in _PPE_NEGATIVE_CLASSES:
            if not draw_ppe_boxes:
                continue
            color = _PPE_MISSING_COLOR
        else:
            color = _OTHER_COLOR
        if person_only_overlay:
            track_id = detection.track_id
            open_types = (alerts or {}).get(track_id, frozenset()) if track_id is not None else ()
            alert_names = [name for kind, name in _ALERT_LABELS.items() if kind in open_types]
            if alert_names:
                color = _ALERT_COLOR
            elif has_zones and color == _OUTSIDE_ZONE_COLOR:
                # Red is reserved for alerts in this view.
                color = _OUTSIDE_PERSON_COLOR
            if show_workers:
                name = label = detection.worker_id or "Unknown"
            else:
                name = label = f"#{track_id}" if track_id is not None else "Person"
            if alert_names:
                label += " " + " + ".join(alert_names)
            else:
                if ppe_tag:
                    label += f" | {ppe_tag}"
                if track_id in phone_tracks:
                    label += " | Phone"
            line = max(1, int(round(scale * (3 if alert_names else 2))))
            cv2.rectangle(rendered, (x1, y1), (x2, y2), color, line)
            person_labels.append(
                (bool(alert_names), [label] if alert_names else [label, name], x1, y1)
            )
            continue
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, max(1, int(round(scale * 2))))
        _draw_label(
            rendered,
            (f"{detection.worker_id} " if detection.worker_id else "")
            + _label(detection, ppe_tag, compact=compact_overlay),
            x1,
            y1,
            color,
            label_scale,
        )
    phone_candidates = 0
    if person_only_overlay and draw_unconfirmed_phones:
        phone_candidates = sum(
            det.class_name in _PHONE_CLASSES and det.phone_confirmation is None
            for det in frame_result.detections
        )
    hud = _draw_hud(
        frame_result, rendered, compact=compact_overlay, phone_candidates=phone_candidates,
        alerts=sum(alert for alert, *_ in person_labels),
    )
    # Alerts take their place first, and every label keeps clear of the status box.
    placed = [hud]
    for alert, labels, x, y in sorted(person_labels, key=lambda item: not item[0]):
        _draw_person_label(rendered, labels, x, y, scale, placed, alert=alert)
    return rendered
