"""Scenarios are simulated and say so, always give the same answer, and never touch data of a site."""

from __future__ import annotations

import base64
import builtins
import re
import socket
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.registry import DEMO_PAGES, PAGE_PERMISSIONS, validate_demo_pages
from lumen.demo import guided
from lumen.demo.guided import FPS, NOTICE, SCENARIOS, result_of, scene_svg, timeline_svg

PAGE = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages/demo_scenarios.py"
BY_ID = {item.id: item for item in SCENARIOS}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path, database_url):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_ENABLED": "0", "LUMEN_REQUIRE_DASHBOARD_AUTH": "0"}.items():
        monkeypatch.setenv(name, value)
    for name in ("LUMEN_AUTH_SECRET", "LUMEN_DASHBOARD_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    guided._calculated.cache_clear()
    yield
    get_settings.cache_clear()


def result(name: str):
    found, problem = result_of(BY_ID[name])
    assert problem is None
    return found


# ---------- What is calculated ----------


def test_the_helmet_opens_after_two_seconds() -> None:
    (found,) = result("helmet").found
    assert (found.start, found.opened) == (8.0, pytest.approx(10.0, abs=1 / FPS)) and found.end == pytest.approx(16, abs=1)


def test_the_tool_gives_nothing_and_the_phone_one() -> None:
    (found,) = result("phone").found
    assert found.start == 16.0 and found.opened == pytest.approx(19, abs=1 / FPS)
    assert ("Observations while holding the tool", "0") in result("phone").numbers


def test_the_two_drafts_differ() -> None:
    found = result("drafts").found
    assert [item.by for item in found].count("1 second") == 3 and [item.by for item in found].count("5 seconds") == 1
    assert next(item for item in found if item.by == "5 seconds").start == 20.0


def test_the_turned_camera_is_measured() -> None:
    numbers = dict(result("camera").numbers)
    assert numbers["Moved before"] == "0 pixels" and re.match(r"4[0-4] pixels, 7% of the width", numbers["Moved after 10 s"])


def test_the_map_adds_up_to_the_time_of_two_people() -> None:
    made = result("map")
    seconds = made.moments[-1].at
    assert sum(map(sum, made.heat)) == pytest.approx(2 * seconds, rel=0.01)
    highest = max((value, row, column) for row, values in enumerate(made.heat) for column, value in enumerate(values))
    # It is the place of the one who waits, not of the one who walks past.
    assert highest[0] > 20 and highest[2] == int((400 + 0.15 * 190) / 640 * 16)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda item: item.id)
def test_the_text_agrees_with_the_result(scenario) -> None:
    found = result(scenario.id)
    words = {"helmet": "One observation", "phone": "one observation for the phone", "camera": "7% of its width",
             "drafts": "Three observations with 1 second, and one with 5 seconds", "map": "one person stood"}
    assert words[scenario.id] in scenario.expected and scenario.steps and scenario.explanation and found.numbers


def test_the_same_every_time() -> None:
    first = {item.id: result(item.id) for item in SCENARIOS}
    guided._calculated.cache_clear()
    assert {item.id: result(item.id) for item in SCENARIOS} == first


def test_every_picture_says_simulated_and_nothing_private() -> None:
    for scenario in SCENARIOS:
        made = result(scenario.id)
        for moment in made.moments[::20]:
            picture = scene_svg(scenario, made, moment)
            assert ">SIMULATED<" in picture and "Simulated scene" in picture
        text = picture + timeline_svg(made, 0) + repr(made.numbers) + scenario.explanation
        assert not re.search(r"[A-Z]:[\\/]|/home/|outputs/|\.db|\.pt\b|http", text)


def test_nothing_is_read_written_or_called(monkeypatch) -> None:
    from lumen.events.rules import missing_ppe, phone_use  # noqa: F401
    from lumen.spatial import aggregate  # noqa: F401

    result("helmet")
    guided._calculated.cache_clear()

    def forbidden(*args, **_kwargs):
        raise AssertionError(f"touched {args[:1]}")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("lumen.storage.Repository.from_url", forbidden)
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    made = [result_of(item) for item in SCENARIOS]
    monkeypatch.undo()
    assert all(problem is None for _, problem in made)


def test_a_missing_part_switches_off_only_its_scenario(monkeypatch) -> None:
    real = builtins.__import__

    def without_maps(name, *args, **kwargs):
        if name.startswith("lumen.spatial"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_maps)
    found, problem = result_of(BY_ID["map"])
    others = [result_of(item)[1] for item in SCENARIOS if item.id != "map"]
    monkeypatch.undo()
    assert found is None and "not installed" in problem and others == [None] * 4


# ---------- The page ----------


def show() -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    shown = " ".join(item.proto.body for item in at.get("html"))
    # The drawings are pictures, because the browser gets no others.
    assert "<svg" not in shown
    drawn = " ".join(base64.b64decode(data).decode() for data in re.findall(r"svg\+xml;base64,([^\"]+)", shown))
    return " ".join([*(item.value for group in (at.markdown, at.caption, at.info, at.warning) for item in group), shown, drawn])


def choose(at: AppTest, name: str) -> AppTest:
    at.pills(key="demo_scenarios_which").set_value(name).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("name", list(BY_ID))
def test_each_scenario_on_the_page(name, tmp_path) -> None:
    at = choose(show(), name)
    said = text(at)
    assert NOTICE in said and "SIMULATED" in said and all(value in said for _, value in result(name).numbers)
    # Not one file was written.
    assert not [path for path in (tmp_path / "out").rglob("*") if path.is_file()]


def test_start_again_and_leave() -> None:
    at = choose(show(), "helmet")
    at.slider(key="demo_scenarios_time_helmet").set_value(12.0).run()
    assert "An observation is open." in text(at)
    at.button(key="demo_scenarios_restart").click().run()
    assert at.slider(key="demo_scenarios_time_helmet").value == 0.0 and "No observation is open." in text(at)
    at.button(key="demo_scenarios_leave").click().run()
    assert not at.exception and not at.slider and "Choose one" in text(at)


def test_the_page_stays_inside_the_demo_boundary() -> None:
    assert validate_demo_pages(DEMO_PAGES) == () and PAGE_PERMISSIONS["demo-scenarios"] is Permission.RUNS_READ
    source = PAGE.read_text(encoding="utf-8") + Path(guided.__file__).read_text(encoding="utf-8")
    assert "load_repository" not in source and "requests" not in source and "httpx" not in source and ".write_text" not in source
