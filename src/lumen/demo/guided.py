"""Guided scenarios for the demo. Everything in them is made up, and every result is calculated from the made-up signals.

No picture, recording, model, database, or file takes part. The signals go through the same rules, view check, and map that run
in Lumen, so a scenario shows how they behave. It says nothing about how often they are right at a real site.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from html import escape
from typing import Any

FPS = 5.0
WIDTH, HEIGHT = 640, 360
NOTICE = "SIMULATED: made-up signals, not a recording and not live. Results show how Lumen works, not how accurate it is."


@dataclass(frozen=True)
class Person:
    """A drawn person. ``helmet`` and ``holds`` are what the made-up models report."""

    left: float
    top: float = 90.0
    height: float = 200.0
    helmet: bool = True
    #: "phone", "tool", or nothing.
    holds: str | None = None

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.left, self.top, self.left + 0.3 * self.height, self.top + self.height

    @property
    def hand(self) -> tuple[float, float]:
        return self.left + 0.3 * self.height, self.top + 0.45 * self.height


@dataclass(frozen=True)
class Moment:
    """One picture of a scenario, as signals."""

    at: float
    people: tuple[Person, ...] = ()
    #: How far the camera has turned away from its first position, in pixels.
    turned: float = 0.0


@dataclass(frozen=True)
class Found:
    """An observation that a real rule made from the signals."""

    start: float
    opened: float
    end: float
    by: str = ""


@dataclass(frozen=True)
class Result:
    """A scenario after its signals were calculated."""

    moments: tuple[Moment, ...]
    found: tuple[Found, ...] = ()
    #: What was calculated: name and value with its unit.
    numbers: tuple[tuple[str, str], ...] = ()
    #: Person-seconds in each cell of a coarse grid, for the map.
    heat: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class Scenario:
    """What somebody reads and tries out."""

    id: str
    title: str
    objective: str
    steps: tuple[str, ...]
    expected: str
    explanation: str
    make: Callable[[], Result] = field(repr=False)


def _run_rule(rule: Any, moments: tuple[Moment, ...], by: str = "") -> tuple[Found, ...]:
    """Send the signals through a real rule and the real life cycle of an observation."""
    from lumen.events.lifecycle import EventEngine
    from lumen.ingestion.camera import TimestampAnchor, TimestampMapper
    from lumen.schemas import (
        COCO_KEYPOINT_NAMES,
        Detection,
        FrameResult,
        Keypoint,
        Keypoints,
        ModelInfo,
        PhoneConfirmation,
        TimestampSource,
    )

    model = ModelInfo(name="simulated", backend="fake")
    engine = EventEngine(run_id="simulated", camera_id="simulated", timestamp_mapper=TimestampMapper(
        TimestampAnchor(None, TimestampSource.VIDEO_RELATIVE)))
    opened: dict[str, float] = {}
    closed = []
    for index, moment in enumerate(moments):
        boxes, poses = [], []
        for track, person in enumerate(moment.people):
            left, top, right, bottom = person.box
            boxes.append(Detection(class_name="person", bbox=person.box, confidence=0.9, track_id=track, model=model))
            head = (left, top, right, top + 0.15 * (bottom - top))
            boxes.append(Detection(
                class_name="helmet" if person.helmet else "no_helmet", bbox=head, confidence=0.9, track_id=track, model=model))
            x, y = person.hand
            poses.append(Keypoints(track_id=track, model=model, points=[
                Keypoint(name=name, x=x, y=y, visibility=0.9) if name == "right_wrist" else Keypoint(name=name)
                for name in COCO_KEYPOINT_NAMES]))
            if person.holds == "phone":
                # The made-up phone model saw it again and again at the same hand. That is what confirms a phone.
                boxes.append(Detection(
                    class_name="cell phone", bbox=(x - 6, y - 12, x + 6, y + 12), confidence=0.8, track_id=None, model=model,
                    phone_confirmation=PhoneConfirmation(mode="hand_roi", person_track_id=track, wrist="right", hits=3, window=5)))
            # For a tool the made-up model reports nothing, or something that is never confirmed.
        frame = FrameResult(
            run_id="simulated", camera_id="simulated", frame_index=index, video_time_s=moment.at,
            timestamp_source=TimestampSource.VIDEO_RELATIVE, detections=boxes, keypoints=poses)
        update = engine.update(rule.observe(frame), moment.at)
        opened.update({item.event_id: moment.at for item in update.opened})
        closed += update.closed
    closed += engine.finalize()
    return tuple(Found(item.start_video_time_s, opened[item.event_id], item.end_video_time_s, by) for item in closed)


def _film(seconds: float, picture: Callable[[float], Moment]) -> tuple[Moment, ...]:
    return tuple(picture(index / FPS) for index in range(round(seconds * FPS)))


def _seconds(value: float) -> str:
    return f"{value:.1f} s"


# ---------- The scenarios ----------


def _helmet_rule(persistence_s: float) -> Any:
    from lumen.config import MissingPpeConfig
    from lumen.events.rules.missing_ppe import MissingPpeRule

    return MissingPpeRule(MissingPpeConfig(enabled=True, required_items=["helmet"], persistence_s=persistence_s, cooldown_s=5), fps=FPS)


def _helmet() -> Result:
    moments = _film(24, lambda at: Moment(at, (Person(120 + 8 * at, helmet=not 8 <= at < 16),)))
    found = _run_rule(_helmet_rule(2.0), moments)
    return Result(moments, found, (
        ("Without a helmet", _seconds(sum(not item.people[0].helmet for item in moments) / FPS)),
        ("Observations", str(len(found))), ("Opened after", _seconds(found[0].opened - found[0].start))))


def _phone() -> Result:
    from lumen.config import PhoneUseConfig
    from lumen.events.rules.phone_use import PhoneUseRule

    def picture(at: float) -> Moment:
        return Moment(at, (Person(260, holds="tool" if 4 <= at < 12 else "phone" if 16 <= at < 24 else None),))

    moments = _film(28, picture)
    found = _run_rule(PhoneUseRule(PhoneUseConfig(persistence_s=3.0), fps=FPS), moments)
    in_tool = sum(item.start < 14 for item in found)
    return Result(moments, found, (
        ("Observations while holding the tool", str(in_tool)), ("Observations while holding the phone", str(len(found) - in_tool)),
        ("Opened after", _seconds(found[0].opened - found[0].start))))


def _view(turned: float) -> Any:
    """Draw the made-up hall as gray values, seen by a camera that turned a little."""
    import cv2
    import numpy as np

    chance = np.random.default_rng(12)
    hall = np.full((HEIGHT, WIDTH + 200), 90, np.uint8)
    for _ in range(90):
        x, y = int(chance.integers(0, WIDTH + 160)), int(chance.integers(0, HEIGHT - 30))
        cv2.rectangle(hall, (x, y), (x + int(chance.integers(12, 60)), y + int(chance.integers(10, 50))), int(chance.integers(30, 220)), -1)
    return hall[:, 100 + round(turned):100 + round(turned) + WIDTH]


def _camera() -> Result:
    from lumen.camera.viewpoint import view_offset

    moments = _film(20, lambda at: Moment(at, (Person(300),), turned=0.0 if at < 10 else 42.0))
    first = _view(0)
    before, after = view_offset(first, _view(moments[0].turned)), view_offset(first, _view(moments[-1].turned))
    if before is None or after is None:
        raise RuntimeError("the made-up views could not be compared")
    share = after.corner / WIDTH
    return Result(moments, numbers=(
        ("Moved before", f"{before.corner:.0f} pixels"), ("Moved after 10 s", f"{after.corner:.0f} pixels, {share:.0%} of the width"),
        ("Limit for a warning", "1% of the width")))


def _drafts() -> Result:
    # Short looks under the visor, and one long time without a helmet.
    bare = ((4.0, 6.0), (12.0, 14.6), (20.0, 28.0))
    moments = _film(34, lambda at: Moment(at, (Person(260, helmet=not any(first <= at < last for first, last in bare)),)))
    quick, patient = _run_rule(_helmet_rule(1.0), moments, "1 second"), _run_rule(_helmet_rule(5.0), moments, "5 seconds")
    return Result(moments, (*quick, *patient), (
        ("Times without a helmet", str(len(bare))), ("Draft with 1 second", f"{len(quick)} observations"),
        ("Draft with 5 seconds", f"{len(patient)} observation{'s' * (len(patient) != 1)}")))


def _map() -> Result:
    from lumen.spatial.aggregate import Grid, SpatialAccumulator, TimeFilter

    def picture(at: float) -> Moment:
        # One person walks past, and one waits at the press most of the time.
        return Moment(at, (Person(40 + 12 * at, top=60, height=150), Person(400 if at < 24 else 400 + 10 * (at - 24), top=130, height=190)))

    moments = _film(36, picture)
    collect = SpatialAccumulator(Grid.fit(WIDTH, HEIGHT, 16), None, 2)
    collect.begin("simulated", TimeFilter(), 1.0)
    for moment in moments:
        collect.add(moment.at, [(track, person.box) for track, person in enumerate(moment.people)])
    collect.end(moments[-1].at)
    total, highest = float(collect.dwell.sum()), float(collect.dwell.max())
    return Result(moments, heat=tuple(tuple(round(float(value), 3) for value in row) for row in collect.dwell), numbers=(
        ("Person-time", _seconds(total)), ("Longest in one cell", _seconds(highest)), ("Share of that cell", f"{highest / total:.0%}")))


SCENARIOS = (
    Scenario(
        "helmet", "A possible missing helmet", "See when Lumen makes an observation, and what is left for a person to decide.",
        ("Move the time to second 8. The helmet is gone.", "Go on slowly until the observation opens.", "Go on to second 16, when the helmet is back."),
        "One observation. It begins when the helmet is gone and opens 2 seconds later.",
        "A single picture is not enough, because models make mistakes. The rule waits until it saw the same for 2 seconds. In Lumen "
        "somebody would now look at the evidence and confirm or dismiss it.", _helmet),
    Scenario(
        "phone", "A phone or a tool", "See why something in a hand is not always an observation.",
        ("Move the time to second 6. The person holds a tool.", "Move it to second 18. Now it is a phone."),
        "Nothing for the tool, and one observation for the phone.",
        "The rule needs a phone that was seen several times at the same hand, for 3 seconds. In this scenario the made-up model never "
        "takes the tool for a phone. A real model sometimes does. Such observations are dismissed in the review, and that teaches it.", _phone),
    Scenario(
        "camera", "A camera that was turned", "See how Lumen notices that zones may be in the wrong place.",
        ("Move the time over second 10 and watch the zone.", "Compare the numbers before and after."),
        "The picture moves by about 7% of its width, and the limit is 1%.",
        "The zone stays at the same pixels, but the floor below it is another one. Lumen compares the view with the one it knew and warns. It "
        "never moves zones by itself: a person has to look and approve the position again.", _camera),
    Scenario(
        "drafts", "Two drafts of a rule", "See what a waiting time of 1 or 5 seconds changes.",
        ("Look at the two rows of observations below the picture.", "Find the times that only the first draft reports."),
        "Three observations with 1 second, and one with 5 seconds.",
        "A short time finds more and disturbs more. A long one misses short moments. Neither is right for everybody, so Lumen lets you try "
        "drafts on your own recordings before anybody uses them.", _drafts),
    Scenario(
        "map", "Where people spend time", "Read a map without drawing wrong conclusions.",
        ("Look at the brightest cell of the map.", "Move the time and find out who made it."),
        "The brightest cell is where one person stood for a long time, not where most people came by.",
        "The map adds up time. One person who waits counts more than one who walks past. It shows places, not people, and says nothing about "
        "who worked well.", _map),
)


@lru_cache(maxsize=len(SCENARIOS))
def _calculated(scenario_id: str) -> Result:
    return next(item for item in SCENARIOS if item.id == scenario_id).make()


def result_of(scenario: Scenario) -> tuple[Result | None, str | None]:
    """Return the calculated scenario, or why this Lumen cannot show it."""
    try:
        return _calculated(scenario.id), None
    except ImportError:
        return None, "The part of Lumen that this scenario shows is not installed here."
    except Exception:
        # A scenario is an extra. It must never take the page with it.
        return None, "This scenario could not be calculated here."


# ---------- Drawing ----------


def as_picture(svg: str) -> str:
    """Return a drawing as a picture for the page. Streamlit removes drawings that are written directly into it."""
    about = re.search(r'aria-label="([^"]*)"', svg)
    data = base64.b64encode(svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" ', 1).encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{about[1] if about else ""}" style="width:100%;border-radius:16px">'


def scene_svg(scenario: Scenario, result: Result, moment: Moment) -> str:
    """Draw one picture from its signals. The word SIMULATED is part of it, so a screenshot keeps it."""
    open_now = [item for item in result.found if item.opened <= moment.at <= item.end]
    parts = [f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#16233f"/>']
    for x in range(-100, WIDTH + 200, 80):
        parts.append(f'<line x1="{x - moment.turned:.0f}" y1="190" x2="{(x - 320) * 1.9 + 320 - moment.turned:.0f}" y2="{HEIGHT}" stroke="#2b3d66"/>')
    parts.append(f'<rect x="{470 - moment.turned:.0f}" y="120" width="90" height="120" rx="6" fill="#334a7d"/>'
                 f'<text x="{515 - moment.turned:.0f}" y="185" fill="#cfe0ff" font-size="16" text-anchor="middle">Press</text>')
    if scenario.id == "camera":
        parts.append('<polygon points="450,235 590,235 615,320 440,320" fill="#ffc857" fill-opacity=".18" stroke="#ffc857" stroke-width="3"/>'
                     '<text x="452" y="342" fill="#ffc857" font-size="15">Zone “Press”</text>')
    if result.heat:
        rows, columns, highest = len(result.heat), len(result.heat[0]), max(map(max, result.heat))
        for row, values in enumerate(result.heat):
            for column, value in enumerate(values):
                if value > 0:
                    parts.append(
                        f'<rect x="{column * WIDTH / columns:.1f}" y="{row * HEIGHT / rows:.1f}" width="{WIDTH / columns:.1f}" '
                        f'height="{HEIGHT / rows:.1f}" fill="#ffc857" fill-opacity="{0.12 + 0.7 * value / highest:.2f}"/>')
    for person in moment.people:
        left, top, right, bottom = person.box
        middle, unit = (left + right) / 2, person.height / 10
        color = "#ffa894" if open_now else "#8fe3d0"
        parts.append(
            f'<g stroke="#e3eafb" stroke-width="5" stroke-linecap="round" fill="none"><circle cx="{middle:.0f}" cy="{top + unit:.0f}" r="{unit * .7:.0f}"/>'
            f'<path d="M{middle:.0f} {top + 1.8 * unit:.0f} V{top + 6 * unit:.0f} M{middle:.0f} {top + 6 * unit:.0f} L{left + unit * .5:.0f} {bottom:.0f} '
            f'M{middle:.0f} {top + 6 * unit:.0f} L{right - unit * .5:.0f} {bottom:.0f} M{middle:.0f} {top + 2.6 * unit:.0f} L{person.hand[0]:.0f} {person.hand[1]:.0f}"/></g>')
        if person.helmet:
            parts.append(f'<path d="M{middle - unit:.0f} {top + unit * .8:.0f} a{unit:.0f} {unit:.0f} 0 0 1 {2 * unit:.0f} 0 z" fill="#ffc857"/>')
        if person.holds:
            x, y = person.hand
            parts.append(f'<rect x="{x - 6:.0f}" y="{y - 12:.0f}" width="12" height="24" rx="3" fill="#5e9cff"/>' if person.holds == "phone" else
                         f'<rect x="{x - 4:.0f}" y="{y - 26:.0f}" width="8" height="42" fill="#9dabcb"/>')
        parts.append(f'<rect x="{left:.0f}" y="{top:.0f}" width="{right - left:.0f}" height="{bottom - top:.0f}" fill="none" stroke="{color}" stroke-width="3"/>')
    if open_now:
        parts.append('<text x="16" y="340" fill="#ffb5a4" font-size="18" font-weight="700">Observation is open</text>')
    parts.append(f'<text x="16" y="32" fill="#ffffff" font-size="20" font-weight="700">SIMULATED</text>'
                 f'<text x="{WIDTH - 16}" y="32" fill="#ffffff" font-size="20" text-anchor="end">{moment.at:.1f} s</text>')
    about = f"Simulated scene at {moment.at:.1f} seconds. " + ("An observation is open." if open_now else "No observation is open.")
    return (f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{escape(about, quote=True)}" style="width:100%;border-radius:16px">'
            f'{"".join(parts)}</svg>')


def timeline_svg(result: Result, at: float) -> str:
    """Draw when observations began, opened, and ended, one row for each setting."""
    length = result.moments[-1].at
    rows = list(dict.fromkeys(item.by for item in result.found)) or [""]
    width, step = 640, 34
    height = step * len(rows) + 26

    def x(second: float) -> float:
        return 8 + (width - 16) * second / length

    parts = []
    for index, name in enumerate(rows):
        y = 6 + index * step
        parts.append(f'<rect x="8" y="{y}" width="{width - 16}" height="22" rx="6" fill="#8aa0cf" fill-opacity=".22"/>')
        for item in result.found:
            if item.by == name:
                parts.append(f'<rect x="{x(item.start):.1f}" y="{y}" width="{max(2, x(item.end) - x(item.start)):.1f}" height="22" rx="4" fill="#ffc857" fill-opacity=".45"/>'
                             f'<rect x="{x(item.opened):.1f}" y="{y}" width="{max(2, x(item.end) - x(item.opened)):.1f}" height="22" rx="4" fill="#c4682c"/>')
        if name:
            parts.append(f'<text x="14" y="{y + 16}" fill="#7f8fb5" font-size="13" font-weight="700">{escape(name)}</text>')
    parts.append(f'<line x1="{x(at):.1f}" y1="0" x2="{x(at):.1f}" y2="{height - 20}" stroke="#3f7fe6" stroke-width="3"/>'
                 f'<text x="8" y="{height - 4}" fill="#7f8fb5" font-size="13">0 s</text>'
                 f'<text x="{width - 8}" y="{height - 4}" fill="#7f8fb5" font-size="13" text-anchor="end">{length:.0f} s</text>')
    said = "; ".join(f"{item.by + ': ' if item.by else ''}began at {item.start:.1f}, opened at {item.opened:.1f}, ended at {item.end:.1f} seconds"
                     for item in result.found) or "no observations"
    return (f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(f"Simulated observations: {said}", quote=True)}" style="width:100%">'
            f'{"".join(parts)}</svg>')


__all__ = ["NOTICE", "SCENARIOS", "Found", "Moment", "Person", "Result", "Scenario", "as_picture", "result_of", "scene_svg", "timeline_svg"]
