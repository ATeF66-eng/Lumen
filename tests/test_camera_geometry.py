"""Approved camera positions: meters only where they are proven, and nothing old is ever changed."""

from __future__ import annotations

import base64
import threading
from datetime import timedelta

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthorizationError
from lumen.auth.rbac import Permission, Role
from lumen.camera.floor import FloorPoint, FloorProblem, fit_floor, picture_area
from lumen.camera.geometry import (
    Evidence,
    GeometryConflict,
    GeometryRevision,
    geometry_at,
    geometry_log,
    needs_review,
)
from lumen.config import get_settings
from lumen.context.zones import read_zones_file, write_zones_file
from lumen.dashboard import camera_geometry
from lumen.dashboard.camera_geometry import CameraGeometry, differences
from lumen.schemas import Zone, ZonesFile
from tests.test_reports import DAY, account

SIZE = (1920, 1080)
#: A camera that looks at a floor from above and from the side. Rows: picture x, picture y, and the common divisor.
TRUE = np.linalg.inv(np.array([[150.0, -20.0, 400.0], [5.0, 20.0, 950.0], [0.0, 0.08, 1.0]]))
GOOD = Evidence(source="recording", brightness=100, sharpness=300, picture=(0, 0, *SIZE), upright=True, stands_still=True, zones_fit=True)


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_ENABLED": "0", "LUMEN_REQUIRE_DASHBOARD_AUTH": "0"}.items():
        monkeypatch.setenv(name, value)
    for name in ("LUMEN_AUTH_SECRET", "LUMEN_DASHBOARD_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def seen(floor_x: float, floor_y: float) -> tuple[float, float]:
    """Return where a true place on the floor is in the picture."""
    x, y, scale = np.linalg.inv(TRUE) @ (floor_x, floor_y, 1.0)
    return x / scale, y / scale


def point(floor_x: float, floor_y: float, check=False, off=(0.0, 0.0)) -> FloorPoint:
    x, y = seen(floor_x, floor_y)
    return FloorPoint(x=x + off[0], y=y + off[1], floor_x=floor_x, floor_y=floor_y, check=check)


def measured(**changes) -> list[FloorPoint]:
    return [point(0, 0), point(8, 0), point(8, 10), point(0, 10), point(4, 5, True), point(2, 7, True)]


# ---------- Meters ----------


def test_known_places_come_back_exactly() -> None:
    plane = fit_floor(measured(), SIZE)
    assert plane.check_error_m < 1e-6
    for place in ((1, 1), (7, 9), (4, 2.5)):
        assert plane.meters(*seen(*place)) == pytest.approx(place, abs=1e-6)
    assert plane.distance_m(seen(1, 1), seen(4, 5)) == pytest.approx(5, abs=1e-6)


def test_there_is_no_answer_outside_of_the_points() -> None:
    plane = fit_floor(measured(), SIZE)
    assert plane.meters(*seen(9, 5)) is None and plane.meters(5, 5) is None
    assert plane.distance_m(seen(1, 1), (5, 5)) is None


def test_small_mistakes_of_the_hand_are_shown_and_accepted() -> None:
    chance = np.random.default_rng(3)
    points = [point(x, y, check, tuple(chance.normal(0, 1.0, 2))) for x, y, check in [
        (0, 0, 0), (8, 0, 0), (8, 10, 0), (0, 10, 0), (4, 0, 0), (0, 5, 0), (4, 5, 1), (6, 8, 1)]]
    plane = fit_floor(points, SIZE)
    assert 0 < plane.check_error_m < 0.3 and len(plane.errors_m) == 8


def swapped() -> list[FloorPoint]:
    """The meters of two neighbors are mixed up."""
    points = measured()
    one, two = points[1], points[2]
    points[1] = one.model_copy(update={"floor_x": two.floor_x, "floor_y": two.floor_y})
    points[2] = two.model_copy(update={"floor_x": one.floor_x, "floor_y": one.floor_y})
    return points


@pytest.mark.parametrize(("points", "code"), [
    ([], "too_few"), (measured()[:4], "too_few"), (measured()[:5], "too_few"), ([item.model_copy(update={"check": False}) for item in measured()], "too_few"),
    ([point(x, 0) for x in (0, 2, 5, 8)] + [point(1, 0, True), point(3, 0, True)], "in_a_line"),
    # Three on a line and one beside it do not fix a plane either.
    ([point(0, 0), point(4, 0), point(8, 0), point(4, 6), point(3, 2, True), point(5, 2, True)], "in_a_line"),
    ([*measured()[:5], measured()[0].model_copy(update={"check": True})], "double"),
    ([point(x / 50, y / 50, check) for x, y, check in [(0, 0, 0), (8, 0, 0), (8, 10, 0), (0, 10, 0), (4, 5, 1), (2, 7, 1)]], "too_close"),
    ([*measured()[:5], measured()[5].model_copy(update={"floor_x": 4.0})], "not_exact"),
    ([*measured()[:5], measured()[5].model_copy(update={"x": 5000.0})], "outside"),
])
def test_points_that_prove_nothing_give_no_meters(points, code) -> None:
    with pytest.raises(FloorProblem) as problem:
        fit_floor(points, SIZE)
    assert problem.value.code == code


def test_mixed_up_points_are_noticed() -> None:
    with pytest.raises(FloorProblem) as problem:
        fit_floor(swapped(), SIZE)
    assert problem.value.code in {"order", "not_exact"}


def test_every_mix_up_of_the_corners_is_noticed() -> None:
    from itertools import permutations

    points, wrong = measured(), 0
    for order in permutations(range(4)):
        if order == (0, 1, 2, 3):
            continue
        mixed = [points[index].model_copy(update={"floor_x": points[other].floor_x, "floor_y": points[other].floor_y})
                 for index, other in enumerate(order)] + points[4:]
        with pytest.raises(FloorProblem):
            fit_floor(mixed, SIZE)
        wrong += 1
    assert wrong == 23


def test_black_bars_are_not_part_of_the_picture() -> None:
    gray = np.random.default_rng(1).integers(30, 200, (1080, 1920), np.uint8)
    assert picture_area(gray) == (0, 0, 1920, 1080)
    gray[:, :240] = gray[:, 1680:] = 16
    assert picture_area(gray) == (240, 0, 1680, 1080)
    gray[:140] = gray[940:] = 0
    assert picture_area(gray) == (240, 140, 1680, 940)
    assert picture_area(np.zeros((10, 20), np.uint8)) == (0, 0, 20, 10)


# ---------- Positions ----------


def zones(camera="cam01", size=SIZE, shift=0.0, **more) -> ZonesFile:
    shape = [(100 + shift, 100), (600 + shift, 100), (600 + shift, 500), (100 + shift, 500)]
    return ZonesFile(camera_id=camera, resolution=size, zones=[
        Zone(id="weld", name="Welding", camera_id=camera, resolution=size, polygon=shape, **more)])


def mine(role=Role.ENGINEER, *cameras) -> CameraGeometry:
    return CameraGeometry(account(role, *cameras, extra=[Permission.ZONES_WRITE] if role is Role.REVIEWER else ()), get_settings())


def test_each_approval_is_kept_and_old_ones_never_change() -> None:
    first = mine().approve("cam01", 0, SIZE, GOOD, zones=zones(), floor=measured())
    path = next((get_settings().effective_output_dir / "geometry").rglob("000001.json"))
    before = path.read_bytes()
    second = mine().approve("cam01", 1, SIZE, GOOD, zones=zones(shift=50))
    assert path.read_bytes() == before and [item.revision for item in mine().history("cam01")] == [1, 2]
    assert mine().history("cam01")[0] == first and second.floor is None
    # A run keeps the position of its own time.
    settings = get_settings()
    assert geometry_at(settings, "cam01") == second and geometry_at(settings, "cam01", first.created_at) == first
    assert geometry_at(settings, "cam01", first.created_at - timedelta(seconds=1)) is None and geometry_at(settings, "cam02") is None
    assert geometry_at(settings, "cam01", first.created_at).floor.meters(*seen(1, 1)) == pytest.approx((1, 1), abs=1e-6)


def test_an_invalid_approval_leaves_the_last_one() -> None:
    first = mine().approve("cam01", 0, SIZE, GOOD, zones=zones(), floor=measured())
    for attempt in (
            lambda: mine().approve("cam01", 1, SIZE, GOOD, zones=zones(), floor=swapped()),
            lambda: mine().approve("cam01", 1, SIZE, GOOD, zones=zones("cam02")),
            lambda: mine().approve("cam01", 1, (1280, 720), GOOD, zones=zones()),
            lambda: mine().approve("cam01", 1, SIZE, GOOD.model_copy(update={"zones_fit": False}), zones=zones()),
            lambda: mine().approve("cam01", 1, SIZE, GOOD.model_copy(update={"stands_still": False}), zones=None)):
        with pytest.raises(ValueError):
            attempt()
    assert mine().history("cam01") == [first]


def test_two_editors_at_once() -> None:
    barrier, results = threading.Barrier(6), []

    def approve() -> None:
        editor = mine()
        barrier.wait()
        try:
            results.append(editor.approve("cam01", 0, SIZE, GOOD, zones=zones()))
        except (GeometryConflict, OSError) as problem:
            results.append(problem)

    threads = [threading.Thread(target=approve) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert sum(isinstance(item, GeometryRevision) for item in results) == 1 and len(mine().history("cam01")) == 1
    with pytest.raises(GeometryConflict):
        mine().approve("cam01", 0, SIZE, GOOD, zones=None)


def test_going_back_brings_the_zones_too(tmp_path) -> None:
    path = tmp_path / "zones.yaml"
    mine().approve("cam01", 0, SIZE, GOOD, zones=zones(), floor=measured())
    mine().approve("cam01", 1, SIZE, GOOD, zones=zones(shift=50))
    write_zones_file(path, zones(shift=50))
    third = mine().go_back("cam01", 2, 1, path)
    assert (third.revision, third.restores) == (3, 1) and third.floor is not None and read_zones_file(path) == zones()
    for wrong in (3, 9):
        with pytest.raises(ValueError):
            mine().go_back("cam01", 3, wrong, path)
    # Somebody who looked at an older state cannot go back over it, and the zones stay.
    with pytest.raises(GeometryConflict):
        mine().go_back("cam01", 2, 2, path)
    assert read_zones_file(path) == zones()


def test_what_makes_a_new_look_necessary() -> None:
    item = mine().approve("cam01", 0, SIZE, GOOD, zones=zones())
    assert needs_review(item, resolution=SIZE, zones=zones(), zones_known=True) == "none"
    # The same shape in another size is not the same picture.
    assert needs_review(item, resolution=(1280, 720)) == "resolution_changed"
    assert needs_review(item, resolution=SIZE, moved=True) == "moved"
    assert needs_review(item, zones=zones(shift=1), zones_known=True) == needs_review(item, zones=None, zones_known=True) == "zones_changed"


def test_a_moved_camera_cannot_be_approved(monkeypatch) -> None:
    monkeypatch.setattr(CameraGeometry, "moved", lambda self, camera_id: True)
    with pytest.raises(ValueError, match="moved"):
        mine().approve("cam01", 0, SIZE, GOOD, zones=None)
    assert mine().history("cam01") == []


def test_only_for_the_own_cameras_and_with_the_right() -> None:
    with pytest.raises(AuthorizationError):
        mine(Role.VIEWER).approve("cam01", 0, SIZE, GOOD, zones=None)
    limited = mine(Role.REVIEWER, "cam02")
    for attempt in (lambda: limited.history("cam01"), lambda: limited.approve("cam01", 0, SIZE, GOOD, zones=None)):
        with pytest.raises(AuthorizationError):
            attempt()


def test_a_changed_file_is_not_trusted() -> None:
    mine().approve("cam01", 0, SIZE, GOOD, zones=zones())
    path = next((get_settings().effective_output_dir / "geometry").rglob("*.json"))
    path.write_text(path.read_text(encoding="utf-8").replace("600.0", "601.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        geometry_log(get_settings()).history("cam01")
    assert geometry_at(get_settings(), "cam01") is None


def test_no_picture_is_written() -> None:
    mine().approve("cam01", 0, SIZE, GOOD, zones=zones(), floor=measured())
    files = [path for path in get_settings().effective_output_dir.rglob("*") if path.is_file()]
    assert [path.suffix for path in files] == [".json"] and files[0].stat().st_size < 8000


def test_differences_in_words() -> None:
    old = mine().approve("cam01", 0, SIZE, GOOD, zones=zones())
    assert differences(None, SIZE, None, None) == ["This is the first approved position of this camera."]
    assert differences(old, SIZE, zones(), None) == ["Nothing changes."]
    plane = fit_floor(measured(), SIZE)
    text = " ".join(differences(old, (1280, 720), zones(size=(1280, 720), shift=9), plane))
    assert "1920 × 1080 → 1280 × 720" in text and "Changed zones: weld" in text and "Meters: new" in text
    assert differences(old, SIZE, None, None) == ["Removed zones: weld"]


# ---------- On the page ----------


def picture(size=SIZE) -> str:
    image = np.random.default_rng(5).integers(40, 210, (size[1], size[0], 3), np.uint8)
    return base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


SCRIPT = """
import base64, json
from pathlib import Path
import streamlit as st
from lumen.dashboard.auth import enforce_dashboard_auth
from lumen.dashboard.camera_geometry import render_camera_geometry
data = json.loads(Path(st.session_state["file"]).read_text())
render_camera_geometry(enforce_dashboard_auth(), "cam01", data["frame"], Path(data["zones"]), data["drawn"], source="recording")
"""


@pytest.fixture
def wizard(tmp_path):
    import json

    file, path = tmp_path / "page.json", tmp_path / "zones.yaml"

    def show(size=SIZE, saved=None, drawn=()) -> AppTest:
        if saved is not None:
            write_zones_file(path, saved)
        file.write_text(json.dumps({"frame": picture(size), "zones": str(path), "drawn": list(drawn)}), encoding="utf-8")
        at = AppTest.from_string(SCRIPT, default_timeout=60)
        at.session_state["file"] = str(file)
        at.run()
        assert not at.exception, at.exception
        return at

    show.path = path
    return show


def text(at: AppTest) -> str:
    return " ".join(item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success) for item in group)


def confirm(at: AppTest) -> AppTest:
    for name in ("upright", "still", "fit"):
        next(box for box in at.checkbox if box.key.endswith(f"_{name}")).check().run()
    return at


def test_step_by_step_on_the_page(wizard) -> None:
    at = wizard(saved=zones())
    assert "No position of this camera was approved yet" in text(at) and at.button(key="camera_geometry_approve").disabled
    confirm(at)
    at.button(key="camera_geometry_approve").click().run()
    assert not at.exception, at.exception
    assert "The position is approved" in text(at) and "Position 1 was approved" in text(at) and "Nothing changes" in text(at)
    # Another picture has to be confirmed again. Nothing is approved by itself.
    assert all(not box.value for box in wizard().checkbox)


def test_a_resized_camera_asks_for_a_new_look(wizard) -> None:
    confirm(wizard(saved=zones())).button(key="camera_geometry_approve").click().run()
    at = wizard(size=(1280, 720))
    assert "another size than the approved one" in text(at) and "Draw them again on this one" in text(at)
    assert at.button(key="camera_geometry_approve").disabled
    assert len(mine().history("cam01")) == 1


def test_zones_changed_by_somebody_else_meanwhile(wizard) -> None:
    at = confirm(wizard(saved=zones()))
    write_zones_file(wizard.path, zones(shift=5))
    at.button(key="camera_geometry_approve").click().run()
    assert not at.exception and mine().history("cam01") == []


def test_meters_need_a_complete_table(wizard, monkeypatch) -> None:
    at = confirm(wizard(saved=zones(), drawn=[{"id": "floor", "polygon": [list(seen(x, y)) for x, y in ((0, 0), (8, 0), (8, 10), (0, 10), (4, 5), (2, 7))]}]))
    next(item for item in at.toggle if item.key.endswith("_meters")).set_value(True).run()
    assert "No meters yet" in text(at) and at.button(key="camera_geometry_approve").disabled
    corners = camera_geometry._corners_of([{"id": "floor", "polygon": [[index, index] for index in range(6)]}], "floor")
    assert [row["check"] for row in corners] == [False] * 4 + [True] * 2
    assert camera_geometry._floor_points([{**corners[0], "floor_x": 1.0}]) == ()


def test_runs_and_maps_of_before_keep_what_they_had(tmp_path, repository) -> None:
    from tests.test_reports import R, add

    add(repository, tmp_path, "run", DAY, reviews=(R.PENDING,))
    before = repository.get_run("run").manifest
    mine().approve("cam01", 0, SIZE, GOOD, zones=zones())
    assert repository.get_run("run").manifest == before and geometry_at(get_settings(), "cam01", before.timestamp_anchor) is None
