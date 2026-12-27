"""Approve the position of a camera step by step, on the picture that is already open on Draw Zones."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.camera.floor import FloorPlane, FloorPoint, FloorProblem, fit_floor, picture_area
from lumen.camera.geometry import (
    Evidence,
    GeometryConflict,
    GeometryRevision,
    geometry_log,
    needs_review,
)
from lumen.camera.quality import BRIGHT_BRIGHTNESS, DARK_BRIGHTNESS, LOW_BLUR_VARIANCE, measure_gray
from lumen.camera.scene import zones_digest
from lumen.config import Settings, get_settings
from lumen.context.zones import ZoneError, read_zones_file, write_zones_file
from lumen.dashboard.auth import (
    enforce_dashboard_auth,
    get_dashboard_auth_service,
    require_backend_permission,
)
from lumen.dashboard.camera_health import authorized_health_reader
from lumen.dashboard.components import data_table, panel
from lumen.dashboard.i18n import t
from lumen.rule_builder.release import ReleaseConflict, ReleaseLog, release_folder
from lumen.schemas import ZonesFile, utcnow

_KEY = "camera_geometry_"
_NEEDS = {
    "resolution_changed": "The picture has another size than the approved one, so zones and meters do not fit.",
    "moved": "The camera moved since watching began. Check the zones and approve the position again.",
    "zones_changed": "The zones were changed after the approval.",
}


class CameraGeometry:
    """The approved positions one account may see and change."""

    def __init__(self, context: AuthContext, settings: Settings) -> None:
        self._context, self._settings, self._log = context, settings, geometry_log(settings)

    def _allowed(self, camera_id: str) -> None:
        if not self._context.can_access_camera(camera_id):
            raise AuthorizationError(Permission.ZONES_WRITE, "You may not see this camera.")

    def history(self, camera_id: str) -> list[GeometryRevision]:
        self._allowed(camera_id)
        self._log.recover(camera_id)
        return self._log.history(camera_id)

    def moved(self, camera_id: str) -> bool:
        """Whether camera health saw the running camera move."""
        self._allowed(camera_id)
        try:
            warnings = authorized_health_reader(self._context, self._settings).geometry_warnings()
        except PermissionError:
            return False
        return any(item.camera_id == camera_id and item.live and item.status == "moved" for item in warnings)

    def _not_moved(self, camera_id: str) -> None:
        if self.moved(camera_id):
            raise ValueError("The camera is reported as moved. Stop live detection, start it again, and take a new picture.")

    def approve(
        self, camera_id: str, expected: int, resolution: tuple[int, int], evidence: Evidence, *, zones: ZonesFile | None,
        floor: Sequence[FloorPoint] = (), note: str = "",
    ) -> GeometryRevision:
        """Save the next position. ``expected`` is the revision the person looked at. An invalid one changes nothing."""
        self._context.require(Permission.ZONES_WRITE)
        self._allowed(camera_id)
        self._not_moved(camera_id)
        # Everything is checked here again, whatever the page showed.
        item = GeometryRevision(
            camera_id=camera_id, revision=expected + 1, resolution=resolution, zones=zones,
            floor=fit_floor(floor, resolution) if floor else None, evidence=evidence, created_at=utcnow(),
            created_by=self._context.actor_label, note=note.strip())
        self._log.add(item)
        return item

    def go_back(self, camera_id: str, expected: int, to: int, zones_path: Path | None) -> GeometryRevision:
        """Approve an earlier position again, with its zones. Results of the time in between keep theirs.

        If the zones cannot be written, the approved position stays as it was. A position without zones takes the file away.
        """
        self._context.require(Permission.ZONES_WRITE)
        history = self.history(camera_id)
        self._not_moved(camera_id)
        old = next((item for item in history if item.revision == to), None)
        if old is None or to == len(history):
            raise ValueError("There is no such earlier position.")
        item = old.model_copy(update={
            "revision": expected + 1, "created_at": utcnow(), "created_by": self._context.actor_label, "restores": to, "note": ""})
        if zones_path is None:
            self._log.add(item)
        else:
            self._log.add_with_zones(item, zones_path, lambda: (
                zones_path.unlink(missing_ok=True) if old.zones is None else write_zones_file(zones_path, old.zones)))
        return item


def differences(old: GeometryRevision | None, resolution: tuple[int, int], zones: ZonesFile | None, floor: FloorPlane | None) -> list[str]:
    """Say in words what an approval would change."""
    if old is None:
        return ["This is the first approved position of this camera."]
    found = []
    if tuple(old.resolution) != tuple(resolution):
        found.append(f"Picture size: {old.resolution[0]} × {old.resolution[1]} → {resolution[0]} × {resolution[1]}")
    before = {zone.id: zone for zone in old.zones.zones} if old.zones else {}
    after = {zone.id: zone for zone in zones.zones} if zones else {}
    for text, ids in (("New zones", after.keys() - before.keys()), ("Removed zones", before.keys() - after.keys()), (
            "Changed zones", {name for name in before.keys() & after.keys() if before[name] != after[name]})):
        if ids:
            found.append(f"{text}: {', '.join(sorted(ids))}")
    if (old.floor is None) != (floor is None):
        found.append("Meters: new" if floor else "Meters: removed. Only pixels are left.")
    elif old.floor and floor and old.floor.points != floor.points:
        found.append(f"Meters: measured again, check error {old.floor.check_error_m:.2f} m → {floor.check_error_m:.2f} m")
    return found or ["Nothing changes."]


def _apply(action: str, camera_id: str, change, done: str) -> None:
    """Do one change with the account as it is now, record it, and show the result after the page is drawn again."""
    context = enforce_dashboard_auth()
    try:
        require_backend_permission(context, Permission.ZONES_WRITE)
        change(CameraGeometry(context, get_settings()))
    except (PermissionError, ValueError, OSError) as exc:
        # A failed save leaves the approved position as it was.
        st.error(f"Not saved: {exc}")
        return
    service = get_dashboard_auth_service() if context.is_authenticated else None
    if service is not None and not service.read_only:
        service.record_audit_event(
            actor=context, action=action, outcome="success", target_type="camera_geometry", target_id=camera_id, fail_closed=False)
    st.session_state[f"{_KEY}flash"] = done
    st.rerun()


def _floor_points(rows: list[dict[str, Any]]) -> tuple[FloorPoint, ...]:
    """Read the table. Rows without all four numbers are not finished and do not count."""
    names = ("x", "y", "floor_x", "floor_y")
    return tuple(FloorPoint(**{name: float(row[name]) for name in names}, check=bool(row.get("check"))) for row in rows
                 if all(row.get(name) is not None and not pd.isna(row.get(name)) for name in names))


def _corners_of(drawn: list[dict[str, Any]], zone_id: str) -> list[dict[str, Any]]:
    zone = next((item for item in drawn if item.get("id") == zone_id), None)
    points = zone.get("polygon", []) if zone else []
    # The last two are for checking, because at least two are needed and nobody should forget them.
    return [{"x": float(x), "y": float(y), "floor_x": None, "floor_y": None, "check": len(points) >= 6 and index >= len(points) - 2}
            for index, (x, y) in enumerate(points)]


def _draw_floor(image: np.ndarray, points: Sequence[FloorPoint], plane: FloorPlane | None) -> np.ndarray:
    drawn = image.copy()
    if plane is not None:
        cv2.polylines(drawn, [np.array(plane.area, np.int32)], True, (87, 200, 255), 2)
    for number, item in enumerate(points, 1):
        place = (round(item.x), round(item.y))
        cv2.drawMarker(drawn, place, (87, 200, 255) if item.check else (255, 156, 94), cv2.MARKER_TILTED_CROSS if item.check else cv2.MARKER_CROSS, 22, 3)
        cv2.putText(drawn, str(number), (place[0] + 10, place[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)


def _render_floor(image: np.ndarray, drawn: list[dict[str, Any]], old: GeometryRevision | None, key: str) -> tuple[tuple[FloorPoint, ...], FloorPlane | None, bool]:
    """Ask for measured points. Returns the points, the plane they prove, and whether the choice is complete."""
    resolution = (image.shape[1], image.shape[0])
    kept = old.floor if old and tuple(old.resolution) == resolution else None
    wanted = st.toggle("Also measure in meters", value=kept is not None, key=f"{key}meters", help=(
        "Optional. Without it, everything stays in pixels, and zones work the same."))
    if not wanted:
        return (), None, True
    st.markdown(
        "Measure at least six points on the **same flat floor** with a tape, for example floor marks or tile corners. Four fix the "
        "plane, and two check it. Draw a shape on the canvas above with its corners on these points, then take its corners.")
    ids = [str(item.get("id")) for item in drawn if len(item.get("polygon", [])) >= 4]
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    shape = left.selectbox("Shape with the points", ids, key=f"{key}shape", index=None, placeholder="Choose a drawn shape")
    if right.button("Take its corners", key=f"{key}take", disabled=shape is None, width="stretch"):
        st.session_state[f"{key}rows"] = _corners_of(drawn, shape or "")
        st.session_state[f"{key}count"] = st.session_state.get(f"{key}count", 0) + 1
        st.rerun()
    start = st.session_state.get(f"{key}rows")
    if start is None:
        start = [item.model_dump() for item in kept.points] if kept else []
    names = {"x": "Picture x", "y": "Picture y", "floor_x": "Floor x, meters", "floor_y": "Floor y, meters", "check": "Only check"}
    table = st.data_editor(
        pd.DataFrame(start, columns=list(names)).astype({**dict.fromkeys(list(names)[:4], "float64"), "check": "bool"}),
        column_config={name: st.column_config.CheckboxColumn(label, default=False) if name == "check" else st.column_config.NumberColumn(
            label, format="%.2f") for name, label in names.items()},
        num_rows="dynamic", hide_index=True, key=f"{key}table_{st.session_state.get(f'{key}count', 0)}", width="stretch")
    points: tuple[FloorPoint, ...] = ()
    plane = None
    try:
        points = _floor_points(table.to_dict("records"))
        plane = fit_floor(points, resolution)
    except FloorProblem as problem:
        st.warning(f"No meters yet. {problem}")
    except ValueError:
        st.warning("No meters yet. One of the numbers is not possible.")
    if points:
        st.image(_draw_floor(image, points, plane), caption="Crosses fix the plane, tilted crosses check it. Meters exist only inside the line.")
    if plane is not None:
        data_table(pd.DataFrame([{
            "Point": number, "Used for": "Checking" if item.check else "Fitting", "Off by": f"{error:.2f} m",
        } for number, (item, error) in enumerate(zip(plane.points, plane.errors_m, strict=True), 1)]), key=f"{key}errors", alt="How far each point is off")
        st.caption(
            f"The checking points are at most {plane.check_error_m:.2f} m off. This holds for feet on this flat floor inside the line, while "
            "the camera stays as it is. It says nothing about heights, stairs, or places outside.")
    return points, plane, plane is not None


def render_camera_geometry(
    context: AuthContext, camera_id: str, frame_b64: str, zones_path: Path, drawn: list[dict[str, Any]], *, source: Literal["live_frame", "recording"],
) -> None:
    """Show the steps for one picture. The picture stays in memory and is not saved."""
    settings = get_settings()
    if settings.is_public_demo or not context.can(Permission.ZONES_WRITE):
        return
    with panel("4. Approve the camera position", eyebrow="Geometry", key="camera_geometry_panel", description=(
            "Says that this picture size, this position, and these zones belong together. Later changes are then noticed.")):
        if flash := st.session_state.pop(f"{_KEY}flash", None):
            st.success(flash)
        geometry = CameraGeometry(context, settings)
        try:
            history = geometry.history(camera_id)
        except PermissionError as problem:
            st.info(str(problem))
            return
        except ValueError as problem:
            st.error(f"The approved positions cannot be used: {problem}.")
            return
        old = history[-1] if history else None
        try:
            image = cv2.imdecode(np.frombuffer(base64.b64decode(frame_b64), np.uint8), cv2.IMREAD_COLOR)
        except (ValueError, cv2.error):
            image = None
        if image is None:
            st.caption("This picture cannot be checked. Take another one.")
            return
        resolution = (image.shape[1], image.shape[0])
        zones, problem = _saved_zones(zones_path, camera_id, resolution)
        moved = geometry.moved(camera_id)
        if old is None:
            st.caption("No position of this camera was approved yet.")
        else:
            need = needs_review(old, resolution=resolution, zones=zones, zones_known=problem is None, moved=moved)
            text = f"Position {old.revision} was approved on {old.created_at:%Y-%m-%d %H:%M} UTC by {old.created_by}."
            st.caption(f"{text} It has {'meters' if old.floor else 'pixels only'}.")
            if need != "none":
                st.warning(f"Needs a new look: {_NEEDS[need]}")
        _render_steps(geometry, camera_id, image, zones, problem, zones_path, drawn, old, moved, source)
        if len(history) > 1:
            _render_history(camera_id, history, zones_path)


def _uses_released_rules(camera_id: str) -> bool:
    """Whether an approval ends a release. Whoever approves should know it before, not from the camera."""
    settings = get_settings()
    try:
        entry = ReleaseLog(release_folder(settings)).active(camera_id) if settings.rule_releases else None
    except (ReleaseConflict, OSError):
        return False
    return entry is not None and entry.rules is not None


def _saved_zones(path: Path, camera_id: str, resolution: tuple[int, int]) -> tuple[ZonesFile | None, str | None]:
    """Read the saved zones of this camera, or say why they cannot be part of an approval."""
    if not path.is_file():
        return None, None
    try:
        zones = read_zones_file(path)
    except ZoneError:
        return None, "The saved zones cannot be read."
    if zones.camera_id != camera_id:
        return None, "The saved zones belong to another camera."
    if tuple(zones.resolution) != resolution:
        width, height = zones.resolution
        # Even with the same shape of the picture nobody knows whether it was cut or scaled, so nothing is converted.
        same = abs(width / height - resolution[0] / resolution[1]) < 0.01
        return None, f"The saved zones are for {width} × {height}" + (". " if same else ", a picture of another shape. ") + "Draw them again on this one."
    return zones, None


def _render_steps(
    geometry: CameraGeometry, camera_id: str, image: np.ndarray, zones: ZonesFile | None, problem: str | None, zones_path: Path,
    drawn: list[dict[str, Any]], old: GeometryRevision | None, moved: bool, source: Literal["live_frame", "recording"],
) -> None:
    resolution = (image.shape[1], image.shape[0])
    # Confirmations belong to exactly this picture and these zones. Anything else has to be looked at again.
    fingerprint = f"{hash((camera_id, image.tobytes(), zones_digest(zones))) & 0xFFFFFFFF:08x}"
    key = f"{_KEY}{fingerprint}_"
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quality, area = measure_gray(gray), picture_area(gray)
    st.markdown(f"**Camera and picture** · {camera_id} · {resolution[0]} × {resolution[1]}")
    notes = []
    if quality.brightness < DARK_BRIGHTNESS:
        notes.append("It is dark.")
    if quality.brightness > BRIGHT_BRIGHTNESS:
        notes.append("It is too bright.")
    if quality.laplacian_variance < LOW_BLUR_VARIANCE:
        notes.append("It is not sharp.")
    if area != (0, 0, *resolution):
        notes.append(f"It has black bars. The real picture is {area[2] - area[0]} × {area[3] - area[1]}.")
    if notes:
        st.warning(" ".join([*notes, "A better picture makes the next steps safer."]))
    outside = [zone.id for zone in zones.zones if any(
        not (area[0] <= x <= area[2] and area[1] <= y <= area[3]) for x, y in zone.polygon)] if zones else []
    if problem:
        st.warning(problem)
    elif zones is None:
        st.caption("There are no saved zones for this camera. A position can be approved without them.")
    if outside:
        st.warning(f"These zones reach into the black bars: {', '.join(outside)}.")
    names = ", ".join(zone.name for zone in zones.zones) if zones else ""
    upright = st.checkbox("Up is up: people stand upright, and nothing is mirrored", key=f"{key}upright")
    still = st.checkbox("The camera is mounted firmly and stays like this", key=f"{key}still")
    fit = st.checkbox(
        f"The saved zones are where they belong: {names}" if names else "The saved zones do not fit this picture" if problem
        else "It is right that this camera has no zones", key=f"{key}fit",
        disabled=problem is not None or bool(outside))
    points, plane, complete = _render_floor(image, drawn, old, key)
    if moved:
        st.warning("Camera health says that this camera moved. Stop live detection, start it again, and take a new picture first.")
    st.markdown("**What changes**")
    for text in differences(old, resolution, zones, plane):
        st.markdown(f"- {text}")
    if _uses_released_rules(camera_id):
        st.markdown("- The released rules of this camera are not used any more from its next start. Try them again, and release them.")
    note = st.text_input("Note", key=f"{key}note", max_chars=300, placeholder="Moved to the new pole")
    ready = upright and still and fit and complete and problem is None and not outside and not moved
    if st.button("Approve this position", type="primary", key=f"{_KEY}approve", disabled=not ready):
        evidence = Evidence(
            source=source, brightness=round(quality.brightness, 1), sharpness=round(quality.laplacian_variance, 1), picture=area,
            upright=upright, stands_still=still, zones_fit=fit)

        def approve(mine: CameraGeometry) -> None:
            # The zones on the disk now, not the ones from when the page was drawn.
            now, trouble = _saved_zones(zones_path, camera_id, resolution)
            if trouble or zones_digest(now) != zones_digest(zones):
                raise GeometryConflict("The zones were changed in the meantime. Look at them first.")
            mine.approve(camera_id, old.revision if old else 0, resolution, evidence, zones=now, floor=points, note=note)

        _apply("camera_geometry.approved", camera_id, approve, "The position is approved.")


def _render_history(camera_id: str, history: list[GeometryRevision], zones_path: Path) -> None:
    with st.expander("Earlier positions"):
        data_table(pd.DataFrame([{
            "Position": item.revision, "Approved": f"{item.created_at:%Y-%m-%d %H:%M} UTC", "By": item.created_by,
            "Picture": f"{item.resolution[0]} × {item.resolution[1]}", "Zones": len(item.zones.zones) if item.zones else 0,
            "Meters": f"±{item.floor.check_error_m:.2f} m" if item.floor else "–",
            "Note": t(f"Went back to {item.restores}") if item.restores else item.note,
        } for item in reversed(history)]), key=f"{_KEY}history", wrap=True, alt="Approved positions of this camera")
        newest = history[-1]
        to = st.selectbox("Go back to", [item.revision for item in history[-2::-1]], key=f"{_KEY}back_to", format_func=lambda item: t(f"Position {item}"))
        old = history[to - 1]
        for text in differences(newest, old.resolution, old.zones, old.floor):
            st.markdown(f"- {text}")
        sure = st.checkbox("The camera is back in that position, and its zones may replace the saved ones", key=f"{_KEY}sure_{to}")
        if st.button("Go back", key=f"{_KEY}go_back", disabled=not sure):
            _apply("camera_geometry.restored", camera_id, lambda mine: mine.go_back(camera_id, newest.revision, to, zones_path),
                   f"Went back to position {to}.")


__all__ = ["CameraGeometry", "differences", "render_camera_geometry"]
