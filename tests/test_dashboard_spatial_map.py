"""The spatial map on Analytics & Reports: drawing, filters, comparison, rights, and files."""

from __future__ import annotations

import base64
import csv
import io
import re
from datetime import timedelta
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthorizationError
from lumen.auth.rbac import Role
from lumen.auth.service import AuthenticationError, AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import spatial_map
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.runtime import _open_repository
from lumen.dashboard.spatial_map import Period, Selection, SpatialSource, build_views, export
from lumen.dashboard.spatial_render import (
    MapView,
    legend_html,
    map_csv,
    map_html,
    map_png,
    number,
    ramp,
)
from lumen.schemas import CameraMotionStats, EventType, ReviewStatus, RunRuleCoverage
from lumen.spatial import SpatialMode, SpatialResult, ZoneShape
from lumen.spatial.aggregate import Grid
from tests.helpers import UTC_START
from tests.test_spatial import BENCH, Site, coverage, event, standing, zones_file

PAGE = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages/analytics_reports.py"
PASSWORD = "A long password for tests only"
PHONE, PPE = EventType.POSSIBLE_PHONE_USE, EventType.POSSIBLE_MISSING_PPE
MODE = SpatialMode


class Office(Site):
    """Recordings and the accounts that may see them."""

    def __init__(self, repository, folder: Path) -> None:
        super().__init__(repository, folder)
        self.service = AuthService(repository.database, get_settings())
        self.service.bootstrap_admin(username="admin", password=PASSWORD)

    def account(self, name: str, role: Role, cameras=None) -> str:
        user = self.service.create_user(username=name, password=PASSWORD, role=role)
        if cameras is not None:
            self.grant(user.user_id, cameras)
        self.last = user.user_id
        return self.token(name)

    def grant(self, user_id: str, cameras) -> None:
        self.service.set_camera_grants(user_id, cameras, actor=_cli_actor())

    def token(self, name="admin") -> str:
        return self.service.authenticate_password(identifier=name, password=PASSWORD).token

    def context(self, token: str):
        return self.service.validate_session_token(token)

    def source(self, token=None, memo=None) -> SpatialSource:
        return SpatialSource(self.context(token or self.token()), self.repository, memo)


@pytest.fixture
def office(repository, tmp_path, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(tmp_path / "outputs"), "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_AUTH_SECRET": "spatial-map-signing-value-0001-abcdefgh",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        clear_auth_context_cache()
        _open_repository.clear()
        get_settings.cache_clear()

    fresh()
    folder = tmp_path / "runs"
    folder.mkdir()
    yield Office(repository, folder)
    fresh()


def choose(layer=MODE.DWELL, run="run-1", *, camera="cam01", kind=PHONE, first=(0, 10), second=None, columns=16):
    return Selection(camera, layer, kind, columns, 2, Period(run, *first), second and Period(*second))


def show(token: str, change=None) -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    if change:
        change(at)
        at.run()
    assert not at.exception, at.exception
    return at


def maps_of(at: AppTest) -> list[str]:
    return [item.value for item in at.html if "role=\"img\"" in item.value and "Highest cell" in item.value]


def text(at: AppTest) -> str:
    parts = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error) for item in group]
    parts += [item.value for item in at.html if "<style" not in item.value and "role=\"img\"" not in item.value]
    parts += [item.value.to_string() for group in (at.table, at.dataframe) for item in group]
    return " ".join(parts)


def pick(at: AppTest, key: str):
    return next(
        item for group in (at.selectbox, at.slider, at.toggle, at.number_input) for item in group
        if item.key == key)


# ---------- Drawing ----------


def result(width: int, height: int, cells, *, unit="person_seconds", mode=MODE.DWELL) -> SpatialResult:
    return SpatialResult.model_validate({
        "mode": mode, "unit": unit, "available": True, "camera_id": "cam01", "run_ids": ("run-1",),
        "occupancy_threshold": 2, "gap_cap_s": 1, "cells": cells, "total": 5,
        "grid": {"columns": len(cells[0]), "rows": len(cells), "width": width, "height": height},
        "coverage": {"observed_s": 1800, "person_s": 5, "missing_s": 0, "pictures": 9},
    })


@pytest.mark.parametrize("width, height", [(1920, 1080), (1080, 1920), (640, 640), (333, 777)])
def test_a_place_is_drawn_in_the_cell_that_counted_it(width, height) -> None:
    grid = Grid.fit(width, height, 16)
    x, y = width * 0.71, height * 0.33
    row, column = grid.cell(grid.place(x, y))
    cells = [[0.0] * grid.columns for _ in range(grid.rows)]
    cells[row][column] = 5.0
    view = MapView("Time spent", "now", result(width, height, cells))
    page = map_html(view, scale_max=5, dark=False)
    # The drawing area always has the shape of the picture, so any screen only scales it.
    assert f"aspect-ratio:{width} / {height};" in page
    assert f"columns:repeat({grid.columns},minmax(0,1fr))" in page and f"rows:repeat({grid.rows},minmax(0,1fr))" in page
    drawn = re.findall(r'<div title="([^"]+)" style="([^"]*)"', page)
    assert len(drawn) == grid.columns * grid.rows
    assert [index for index, (_, style) in enumerate(drawn) if style] == [row * grid.columns + column]
    assert drawn[row * grid.columns + column][0] == f"Row {row + 1}, column {column + 1}: 5 person-seconds"
    # The picture for download agrees.
    image = Image.open(io.BytesIO(map_png([view], scale_max=5))).convert("RGB")
    shrink = min(900 / width, 700 / height)
    red, green, blue = image.getpixel((round(40 + x * shrink), round(100 + y * shrink)))
    assert f"#{red:02x}{green:02x}{blue:02x}" == ramp(1, False)


@pytest.mark.parametrize("dark", [False, True])
def test_the_scale_rises_evenly_and_unknown_is_not_zero(dark) -> None:
    def light(color: str) -> float:
        parts = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in parts]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    steps = [light(ramp(share / 20, dark)) for share in range(21)]
    assert steps == sorted(steps, reverse=not dark) and len(set(steps)) == 21
    view = MapView("Rate", "now", result(400, 100, [[None, 0.0, 1.0, 2.0]]))
    unknown, zero, *_ = re.findall(r'<div title="([^"]+)" style="([^"]*)"', map_html(view, scale_max=2, dark=dark))
    assert unknown[0] == "Row 1, column 1: Not enough observed time" and "repeating-linear-gradient" in unknown[1]
    assert zero == ("Row 1, column 2: 0 person-seconds", "")
    legend = legend_html(view, scale_max=2, dark=dark)
    assert "Not enough observed time" in legend and "person-seconds" in legend
    certain = MapView("Rate", "now", result(400, 100, [[0.0, 0.0, 1.0, 2.0]]))
    assert "Not enough observed time" not in legend_html(certain, scale_max=2, dark=dark)


def test_names_cannot_break_out_of_the_page_or_a_spreadsheet() -> None:
    shape = ZoneShape(zone_id="z", name="=HYPERLINK(1)<script>", polygon=((0, 0), (10, 0), (10, 10)))
    plain = SpatialResult.model_validate({
        **result(100, 100, [[1.0]]).model_dump(), "zones": [{"zone_id": "z", "name": shape.name, "value": 1.0}],
    })
    view = MapView("A <b> title", "now", plain, (shape,))
    assert "<b>" not in map_html(view, scale_max=1, dark=False)
    rows = list(csv.DictReader(io.StringIO(map_csv([view], {}).decode("utf-8-sig"))))
    assert [row["zone"] for row in rows if row["part"] == "zone"] == ["'=HYPERLINK(1)<script>"]
    assert {row["zone"] for row in rows if row["part"] == "cell"} == {""}


def test_numbers_are_short_and_never_pretend() -> None:
    assert [number(value) for value in (None, 0, 0.04, 3, 3.14159, 1234.5)] == [
        "–", "0", "< 0.1", "3", "3.1", "1,234"]


# ---------- What is offered ----------


def test_the_panel_shows_the_numbers_of_the_service(office) -> None:
    office.run(pictures=standing(10, (1, 20, 100), (2, 25, 110)), rule_coverage=coverage())
    at = show(office.token())
    page = text(at)
    assert len(maps_of(at)) == 1
    assert "Total 20 person-seconds in 10 s of observed time" in page
    assert "2026-05-01 08:00:00 UTC to 2026-05-01 08:00:10 UTC" in page
    assert "Lumen has no reliable source for near misses yet." in page
    assert MODE.NEAR_MISSES not in pick(at, "spatial_layer").options
    assert "Near misses" not in pick(at, "spatial_layer").options
    assert "People were seen for less than 1 hour in total" in page


def test_a_rule_that_never_ran_is_not_zero_observations(office) -> None:
    both = coverage().model_dump()
    both["outcome"] = "complete_with_skips"
    off = {
        "rule_id": PPE.value, "rule_version": "1.0", "intent": "optional", "readiness": "skipped",
        "evaluation": "not_started", "reason_codes": ["missing_backend"], "targets": [],
    }
    both["rules"].append(off)
    office.run(rule_coverage=RunRuleCoverage.model_validate(both))
    at = show(office.token())
    assert "Possible missing PPE" not in pick(at, "spatial_event").options
    assert "**Possible missing PPE.** This rule was not active in the recording." in text(at)
    assert "Confirmed observations" in pick(at, "spatial_layer").options


@pytest.mark.parametrize("changes, words", [
    ({"pictures": "none"}, "no stored positions of people"),
    ({"camera_motion": CameraMotionStats(
        expected_static=True, threshold_px=8, frames_analyzed=9, frames_with_motion=9, median_motion_px=20,
        p95_motion_px=30, max_motion_px=40, exceeded=True)}, "The camera moved"),
    ({"pictures": [(0.0, [])]}, "Nothing was observed"),
])
def test_a_recording_without_a_map_says_why(office, changes, words) -> None:
    office.run(**changes)
    at = show(office.token())
    assert words in text(at)
    assert not maps_of(at)
    assert not [item for item in at.get("download_button") if "spatial" in str(item.proto.id)]


def test_a_choice_that_is_gone_is_replaced_on_the_page_too(office) -> None:
    office.run("watched", rule_coverage=coverage())
    office.run("unwatched", start=UTC_START + timedelta(days=1))
    at = show(office.token())
    assert pick(at, "spatial_event").value is EventType.ZONE_ENTRY
    pick(at, "spatial_run").set_value("watched")
    at.run()
    box = pick(at, "spatial_event")
    # Without "set_value" the browser would keep showing the old entry.
    assert (box.value, box.options, box.proto.set_value) == (PHONE, ["Possible phone use"], True)


def test_filters_change_the_map(office) -> None:
    office.run(pictures=standing(10, (1, 20, 100)) + standing(10, (1, 300, 100), start=10.2))
    office.run("other", standing(10, (1, 20, 100), (2, 100, 100)), camera="cam02")

    def part(at):
        pick(at, "spatial_period_run-1").set_value((0.0, pick(at, "spatial_period_run-1").max / 4))

    whole, quarter = show(office.token()), show(office.token(), part)
    assert "Total 20.2 person-seconds" in text(whole)
    assert "Total 5" in text(quarter)
    assert maps_of(whole) != maps_of(quarter)

    def camera(at):
        pick(at, "spatial_camera").set_value("cam02")

    assert "Total 20 person-seconds" in text(show(office.token(), camera))
    fine = show(office.token(), lambda at: pick(at, "spatial_columns").set_value(48))
    assert maps_of(fine)[0].count("<div title=") == 48 * 36
    confirmed = show(office.token(), lambda at: pick(at, "spatial_layer").set_value(MODE.CONFIRMED_EVENTS))
    assert "0 can also mean that nobody looked" in text(confirmed)
    crowd = show(office.token(), lambda at: pick(at, "spatial_layer").set_value(MODE.CONGESTION))
    assert "There is no total." in text(crowd)


# ---------- Reviews and caching ----------


def test_a_dismissed_review_leaves_the_map(office) -> None:
    office.run(events=[event("a", 1), event("b", 2)], rule_coverage=coverage())
    memo: dict = {}
    source = office.source(memo=memo)
    chosen = choose(MODE.CONFIRMED_EVENTS)
    assert build_views(source, chosen)[0].result.total == 2
    assert build_views(source, chosen)[0].result.total == 2
    assert len(memo) == 1
    office.repository.review_event("a", ReviewStatus.DISMISSED, note="wrong")
    assert build_views(source, chosen)[0].result.total == 1
    assert b",total,,,,1.0,observations," in export(
        "csv", chosen, office.repository, office.context(office.token()), office.token())


def test_changed_positions_and_other_accounts_never_get_an_old_map(office, monkeypatch) -> None:
    office.run()
    memo: dict = {}
    assert build_views(office.source(memo=memo), choose())[0].result.total == 10
    viewer = office.account("reviewer", Role.REVIEWER, ["cam01"])
    assert build_views(office.source(viewer, memo), choose())[0].result.total == 10
    assert len(memo) == 2
    office.grant(office.last, ["cam02"])
    with pytest.raises(ValueError, match="no longer available to you"):
        build_views(office.source(viewer, memo), choose())
    path = office.folder / "run-1/frames.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:26]), encoding="utf-8")
    assert build_views(office.source(memo=memo), choose())[0].result.total == 5
    path.unlink()
    with pytest.raises(ValueError, match="no stored positions"):
        build_views(office.source(memo=memo), choose())
    for columns in (16, 24, 32, 48, 64, 17, 18, 19):
        office.source(memo=memo).maps(choose(columns=columns), Period("run-1", 0, 5))
    assert len(memo) <= 6


# ---------- Comparison ----------


def test_two_parts_of_a_recording_share_scale_and_time_base(office) -> None:
    pictures = standing(10, (1, 20, 100)) + standing(20, (1, 20, 100), (2, 22, 100), start=10.2)
    office.run(pictures=pictures)
    first, second = build_views(office.source(), choose(first=(0, 10), second=("run-1", 10.2, 30.2)))
    # Twice the time and twice the people: per hour only the people differ.
    assert (first.highest, second.highest) == pytest.approx((3600, 7200))
    assert (first.result.total, second.result.total) == pytest.approx((10, 40))
    assert first.unit == "person-seconds per observed hour"
    with pytest.raises(ValueError, match="overlap"):
        build_views(office.source(), choose(first=(0, 10), second=("run-1", 5, 20)))

    def compare(at):
        pick(at, "spatial_compare").set_value(True)
        at.run()
        # It starts with the two halves, which never overlap.
        assert len(maps_of(at)) == 2
        end = pick(at, "spatial_period_run-1").max
        pick(at, "spatial_period_run-1").set_value((0.0, end * 0.3))
        pick(at, "spatial_second_run-1").set_value((end * 0.4, end))

    at = show(office.token(), compare)
    assert len(maps_of(at)) == 2
    assert "Both maps use the same scale. Values are divided by the observed time" in text(at)


def test_recordings_with_an_unproven_view_are_not_compared(office, monkeypatch) -> None:
    office.run("a", live=True)
    office.run("b", live=True, start=UTC_START + timedelta(seconds=60))
    office.run("wide", live=True, start=UTC_START + timedelta(seconds=120), source_width=640, source_height=480)
    chosen = choose(run="a", second=("b", 0, 10))
    with pytest.raises(ValueError, match="Nothing proves that the camera pointed at the same place"):
        build_views(office.source(), chosen)
    with pytest.raises(ValueError, match="different settings"):
        build_views(office.source(), choose(run="a", second=("wide", 0, 10)))
    from tests.test_spatial import health

    monkeypatch.setattr(spatial_map, "authorized_health_reader", lambda _: health(("s", "steady", 0, 90)))
    assert len(build_views(office.source(), chosen)) == 2
    monkeypatch.setattr(spatial_map, "authorized_health_reader", lambda _: health(("s", "moved", 0, 90)))
    with pytest.raises(ValueError):
        build_views(office.source(), chosen)


# ---------- Rights ----------


def test_a_reviewer_finds_only_the_granted_camera(office) -> None:
    office.run("mine")
    office.run("theirs", standing(10, (1, 20, 100), (2, 20, 100)), camera="secret-cam")
    token = office.account("rita", Role.REVIEWER, ["cam01"])
    at = show(token)
    assert pick(at, "spatial_camera").options == ["cam01"]
    assert "secret-cam" not in text(at) + str([item.options for item in at.selectbox])
    # A camera chosen before the access changed is forgotten.
    office.grant(office.last, ["secret-cam"])
    clear_auth_context_cache()
    at.run()
    assert not at.exception
    assert pick(at, "spatial_camera").options == ["secret-cam"]
    assert "Total 20 person-seconds" in text(at)


def test_a_download_checks_the_rights_and_the_data_of_the_moment(office) -> None:
    office.run()
    token = office.account("rita", Role.REVIEWER, ["cam01"])
    context, chosen = office.context(token), choose()
    assert export("png", chosen, office.repository, context, token).startswith(b"\x89PNG")
    office.grant(office.last, ["cam02"])
    with pytest.raises(ValueError, match="no longer available"):
        export("csv", chosen, office.repository, context, token)
    office.grant(office.last, ["cam01"])
    (office.folder / "run-1/frames.jsonl").unlink()
    with pytest.raises(ValueError, match="no stored positions"):
        export("csv", chosen, office.repository, context, token)
    with pytest.raises((AuthenticationError, AuthorizationError)):
        export("csv", chosen, office.repository, context, "not-a-session")
    with pytest.raises(AuthorizationError):
        export("csv", chosen, office.repository, context, None)
    guest = office.account("gus", Role.GUEST)
    with pytest.raises(AuthorizationError):
        export("csv", chosen, office.repository, context, guest)


def test_files_hold_totals_and_no_names(office) -> None:
    office.run("run-secret-7", events=[event("event-secret-8", 1)], rule_coverage=coverage())
    context = office.context(office.token())
    chosen = choose(run="run-secret-7", first=(0, 5), second=("run-secret-7", 5, 10))
    table = export("csv", chosen, office.repository, context, office.token()).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(table)))
    assert {row["period"] for row in rows} == {
        "2026-05-01 08:00:00 UTC to 2026-05-01 08:00:05 UTC", "2026-05-01 08:00:05 UTC to 2026-05-01 08:00:10 UTC"}
    totals = [(float(row["value"]), row["unit"]) for row in rows if row["part"] == "total"]
    assert totals == [(5, "person-seconds"), (5, "person-seconds")]
    assert sum(row["part"] == "cell" for row in rows) == 2 * 16 * 12
    for word in ("secret", "cam01", "track", "admin", str(office.folder), "frames"):
        assert word not in table
    image = Image.open(io.BytesIO(export("png", chosen, office.repository, context, office.token())))
    assert image.width > 1000 and not image.info


def test_zones_are_outlined_and_can_be_chosen(office, config_payload) -> None:
    folder = office.folder / "zoned"
    folder.mkdir()
    config_hash = office.zones("zoned", config_payload, zones_file(BENCH))
    kept = {name: (folder / name).read_text(encoding="utf-8") for name in ("config.yaml", "zones.yaml")}
    for name in kept:
        (folder / name).unlink()
    folder.rmdir()
    office.run("zoned", standing(10, (1, 20, 100), (2, 300, 100)), config_hash=config_hash,
               outputs={"frames": "frames.jsonl", "config": "config.yaml"})
    for name, words in kept.items():
        (folder / name).write_text(words, encoding="utf-8")
    at = show(office.token(), lambda at: pick(at, "spatial_zone").set_value("bench"))
    assert "In Bench: **10** person-seconds" in text(at)
    drawing = re.search(r'svg\+xml;base64,([^"]+)"', maps_of(at)[0]).group(1)
    assert 'points="0.0,0.0 160.0,0.0 160.0,240.0 0.0,240.0"' in base64.b64decode(drawing).decode()
    assert "opacity:0.25" in maps_of(at)[0] and "opacity:1.00" in maps_of(at)[0]
    # The zones were drawn again after the recording.
    (folder / "zones.yaml").write_text(kept["zones.yaml"].replace("160.0", "150.0"), encoding="utf-8")
    at = show(office.token())
    assert "<img" not in maps_of(at)[0]
    assert "Zones are not shown" in text(at)
