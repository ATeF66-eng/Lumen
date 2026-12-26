"""Draw spatial maps as HTML, CSV, and PNG. Pure functions: no session, no files, and no pictures of the place.

One cell of :mod:`lumen.spatial` is one rectangle in the native pixels of the camera. The drawing area always has
the shape of the picture, so a place lands in the same cell on every screen.
"""

from __future__ import annotations

import base64
import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape

from PIL import Image, ImageDraw, ImageFont

from lumen.dashboard.theme import DARK_COLORS, LIGHT_COLORS
from lumen.spatial import SpatialMode, SpatialResult, ZoneShape

UNIT_WORDS = {
    "person_seconds": "person-seconds", "track_entries": "entries", "seconds": "seconds", "events": "observations",
    "events_per_100_person_hours": "per 100 person-hours", "observed_seconds": "observed seconds",
    "person_hours": "person-hours",
}
#: One blue, from little to much. In the dark theme much is light.
_RAMPS = {False: ((205, 223, 255), (63, 127, 230), (20, 37, 77)), True: ((36, 58, 106), (94, 156, 255), (222, 234, 255))}
#: Neither on the ramp nor like zero, and hatched as well.
_UNKNOWN_FILL = {False: "#dedfe3", True: "#3a3b40"}
_UNKNOWN = "Not enough observed time"


@dataclass(frozen=True)
class MapView:
    """One map and how to read it. ``per_hour`` divides by the observed time, to compare unequal periods."""

    title: str
    period: str
    result: SpatialResult
    outlines: tuple[ZoneShape, ...] = ()
    per_hour: bool = False

    @property
    def unit(self) -> str:
        words = UNIT_WORDS[self.result.unit]
        return f"{words} per observed hour" if self.per_hour else words

    def show(self, value: float | None) -> float | None:
        """Turn a stored value into the shown one."""
        coverage = self.result.coverage
        if value is None or not self.per_hour:
            return value
        return None if coverage is None or not coverage.observed_s else value * 3600 / coverage.observed_s

    @property
    def cells(self) -> tuple[tuple[float | None, ...], ...]:
        return tuple(tuple(self.show(value) for value in row) for row in self.result.cells or ())

    @property
    def highest(self) -> float:
        return max((value for row in self.cells for value in row if value is not None), default=0.0)


def number(value: float | None) -> str:
    """Write a value without false precision."""
    if value is None:
        return "–"
    if value and abs(value) < 0.1:
        return "< 0.1" if value > 0 else "> -0.1"
    return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:,.1f}"


def ramp(share: float, dark: bool) -> str:
    """Return the color for a share of the highest value."""
    low, middle, high = _RAMPS[dark]
    share = min(1.0, max(0.0, share))
    first, last, part = (low, middle, share * 2) if share <= 0.5 else (middle, high, share * 2 - 1)
    return "#" + "".join(f"{round(a + (b - a) * part):02x}" for a, b in zip(first, last, strict=True))


def _center_in(shape: ZoneShape, x: float, y: float) -> bool:
    inside, points = False, shape.polygon
    for (ax, ay), (bx, by) in zip(points, (*points[1:], points[0]), strict=True):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def _outlines(view: MapView, colors: Mapping[str, str]) -> str:
    """Return the zones as an image. Streamlit removes drawings that are written into the page itself."""
    grid = view.result.grid
    assert grid is not None
    line, size = max(grid.width, grid.height) / 400, max(grid.width, grid.height) / 24
    parts = []
    for index, shape in enumerate(view.outlines, start=1):
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in shape.polygon)
        left, top = min(shape.polygon, key=sum)
        left, top = min(left + size * 0.4, grid.width - size), min(top + size * 1.1, grid.height - size * 0.3)
        parts.append(
            f'<polygon points="{points}" fill="none" stroke="{colors["surface"]}" stroke-width="{line * 3.5:.2f}"/>'
            f'<polygon points="{points}" fill="none" stroke="{colors["amber_ink"]}" stroke-width="{line * 1.6:.2f}"/>'
            f'<text x="{left:.1f}" y="{top:.1f}" font-family="sans-serif" font-size="{size:.1f}" font-weight="800" '
            f'fill="{colors["amber_ink"]}" stroke="{colors["surface"]}" stroke-width="{size / 5:.1f}" '
            f'paint-order="stroke">{index}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {grid.width} {grid.height}" '
        f'preserveAspectRatio="none">{"".join(parts)}</svg>'
    )


def map_html(view: MapView, *, scale_max: float, dark: bool, opacity: float = 1.0, focus: str | None = None) -> str:
    """Return the map. ``focus`` keeps one zone strong and fades the cells whose middle is outside it."""
    grid = view.result.grid
    assert grid is not None
    colors = DARK_COLORS if dark else LIGHT_COLORS
    focused = next((shape for shape in view.outlines if shape.zone_id == focus), None)
    parts = []
    for row, values in enumerate(view.cells):
        for column, value in enumerate(values):
            text = f"Row {row + 1}, column {column + 1}: " + (
                _UNKNOWN if value is None else f"{number(value)} {view.unit}")
            middle = (column + 0.5) * grid.width / grid.columns, (row + 0.5) * grid.height / grid.rows
            strength = opacity * (0.25 if focused is not None and not _center_in(focused, *middle) else 1)
            style = ""
            if value is None:
                style = f"background:{_hatch(colors, dark)}"
            elif value and scale_max:
                style = f"background:{ramp(value / scale_max, dark)};opacity:{strength:.2f}"
            parts.append(f'<div title="{escape(text, quote=True)}" style="{style}"></div>')
    if view.outlines:
        drawing = base64.b64encode(_outlines(view, colors).encode()).decode("ascii")
        parts.append(
            '<img alt="" style="position:absolute;inset:0;width:100%;height:100%;max-width:none;pointer-events:none" '
            f'src="data:image/svg+xml;base64,{drawing}">')
    label = escape(f"{view.title}, {view.period}. Highest cell {number(view.highest)} {view.unit}.", quote=True)
    return (
        f'<div role="img" aria-label="{label}" style="position:relative;direction:ltr;display:grid;width:100%;'
        f"max-width:calc(70vh * {grid.width / grid.height:.4f});aspect-ratio:{grid.width} / {grid.height};"
        f"grid-template-columns:repeat({grid.columns},minmax(0,1fr));"
        f"grid-template-rows:repeat({grid.rows},minmax(0,1fr));background:{colors['surface']};"
        f'outline:1px solid {colors["muted"]};overflow:hidden">{"".join(parts)}</div>'
    )


def _hatch(colors: Mapping[str, str], dark: bool) -> str:
    return f"repeating-linear-gradient(135deg,{colors['muted']} 0 1px,{_UNKNOWN_FILL[dark]} 1px 6px)"


def legend_html(view: MapView, *, scale_max: float, dark: bool, opacity: float = 1.0) -> str:
    """Return the scale, with zero and unknown apart from it."""
    colors = DARK_COLORS if dark else LIGHT_COLORS
    stops = ", ".join(ramp(step / 8, dark) for step in range(9))
    box = f"display:inline-block;width:1.1em;height:1.1em;vertical-align:-0.2em;border:1px solid {colors['muted']};"
    has_unknown = any(value is None for row in view.cells for value in row)
    scale = (
        f'<span style="white-space:nowrap">more than 0 <span style="display:inline-block;width:8em;height:1.1em;'
        f"vertical-align:-0.2em;border:1px solid {colors['muted']};background:linear-gradient(90deg, {stops});"
        f'opacity:{opacity:.2f}"></span> {number(scale_max)}</span>' if scale_max else ""
    )
    unknown = (
        f'<span style="white-space:nowrap"><span style="{box}background:{_hatch(colors, dark)}"></span> '
        f"{_UNKNOWN}</span>" if has_unknown else ""
    )
    return (
        f'<div style="display:flex;flex-wrap:wrap;gap:0.3em 1.4em;font-size:0.9rem;color:{colors["ink"]}">'
        f"<strong>{escape(view.unit)}</strong>"
        f'<span style="white-space:nowrap"><span style="{box}background:{colors["surface"]}"></span> 0</span>'
        f"{scale}{unknown}</div>"
    )


# ---------- Files ----------


def _plain(text: str) -> str:
    """Keep a name from being read as a formula by a spreadsheet."""
    return f"'{text}" if text.lstrip().startswith(("=", "+", "-", "@")) or text[:1].isspace() else text


def map_csv(views: Sequence[MapView], reasons: Mapping[str, str]) -> bytes:
    """Return totals, zones, cells, and what was left out. It names no camera, recording, person, or path."""
    target = io.StringIO(newline="")
    writer = csv.writer(target)
    writer.writerow(("map", "period", "part", "zone", "row", "column", "value", "unit", "note"))

    def add(part, value, unit, *, zone="", row="", column="", note="") -> None:
        shown = "" if value is None else round(value, 3)
        writer.writerow((_plain(view.title), _plain(view.period), part, _plain(zone), row, column, shown, unit, note))

    for view in views:
        result, unknown = view.result, "not enough observed time"
        if result.synthetic:
            add("notice", None, "", note="Illustrative data, not a real place")
        add("total", result.total, UNIT_WORDS[result.unit],
            note="" if result.total is not None else "no total, crowded cells overlap in time")
        for name, quantity in (("numerator", result.numerator), ("denominator", result.denominator)):
            if quantity is not None:
                add(name, quantity.value, UNIT_WORDS[quantity.unit])
        if result.coverage is not None:
            add("observed time", result.coverage.observed_s, "seconds")
            add("time of people", result.coverage.person_s, "person-seconds")
            add("missing time", result.coverage.missing_s, "seconds")
            add("pictures", result.coverage.pictures, "pictures")
        if result.mode is SpatialMode.CONGESTION:
            add("crowded from", result.occupancy_threshold, "people at the same time")
        for item in result.exclusions:
            add("left out", item.amount, item.unit, note=reasons.get(item.reason, item.reason.replace("_", " ")))
        for zone in result.zones:
            value = view.show(zone.value)
            add("zone", value, view.unit, zone=zone.name, note=unknown if value is None else "")
        for row, values in enumerate(view.cells, start=1):
            for column, value in enumerate(values, start=1):
                add("cell", value, view.unit, row=row, column=column, note=unknown if value is None else "")
    # The mark at the start lets spreadsheets read Arabic zone names.
    return target.getvalue().encode("utf-8-sig")


def _latin(text: str) -> bool:
    return all(character.isprintable() and ord(character) < 0x250 for character in text)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size)


def map_png(views: Sequence[MapView], *, scale_max: float) -> bytes:
    """Return the maps side by side in the light theme, with units, periods, totals, and a legend."""
    colors, ink, margin = LIGHT_COLORS, LIGHT_COLORS["ink"], 40
    sizes = []
    for view in views:
        assert view.result.grid is not None
        shrink = min(900 / view.result.grid.width, 700 / view.result.grid.height)
        sizes.append((round(view.result.grid.width * shrink), round(view.result.grid.height * shrink), shrink))
    column = max(560, *(size[0] for size in sizes))
    zones = max(len(view.outlines) for view in views)
    height = 130 + max(size[1] for size in sizes) + 160 + 26 * ((zones + 1) // 2)
    image = Image.new("RGB", (margin + len(views) * (column + margin), height), colors["surface"])
    draw = ImageDraw.Draw(image)

    def text(x: float, y: float, words: str, size: int = 18, fill: str = ink) -> None:
        while size > 11 and draw.textlength(words, font=_font(size)) > column:
            size -= 1
        draw.text((x, y), words, font=_font(size), fill=fill)

    for index, (view, (width, tall, shrink)) in enumerate(zip(views, sizes, strict=True)):
        x0, y0, result = margin + index * (column + margin), 100, view.result
        grid = result.grid
        text(x0, 24, view.title, 26)
        text(x0, 62, view.period, 18, colors["muted"])
        for row, values in enumerate(view.cells):
            for col, value in enumerate(values):
                box = (
                    x0 + round(col * width / grid.columns), y0 + round(row * tall / grid.rows),
                    x0 + round((col + 1) * width / grid.columns) - 1, y0 + round((row + 1) * tall / grid.rows) - 1,
                )
                if value is None:
                    middle = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
                    draw.rectangle(box, fill=_UNKNOWN_FILL[False])
                    draw.line((box[0], box[3], box[2], box[1]), fill=colors["muted"])
                    draw.line((box[0], middle[1], middle[0], box[1]), fill=colors["muted"])
                    draw.line((middle[0], box[3], box[2], middle[1]), fill=colors["muted"])
                elif value and scale_max:
                    draw.rectangle(box, fill=ramp(value / scale_max, False))
        for order, shape in enumerate(view.outlines, start=1):
            points = [(x0 + x * shrink, y0 + y * shrink) for x, y in shape.polygon]
            draw.line([*points, points[0]], fill=colors["surface"], width=7, joint="curve")
            draw.line([*points, points[0]], fill=colors["amber_ink"], width=3, joint="curve")
            left, top = min(points, key=sum)
            draw.text(
                (min(left + 8, x0 + width - 24), min(top + 6, y0 + tall - 30)), str(order), font=_font(24),
                fill=colors["amber_ink"], stroke_width=3, stroke_fill=colors["surface"],
            )
        draw.rectangle((x0, y0, x0 + width - 1, y0 + tall - 1), outline=colors["muted"])
        y = y0 + tall + 16
        text(x0, y, f"0 is white. Up to {number(scale_max)} {view.unit}:")
        for step in range(200):
            draw.line((x0 + step, y + 28, x0 + step, y + 44), fill=ramp(step / 199, False))
        draw.rectangle((x0, y + 28, x0 + 199, y + 44), outline=colors["muted"])
        if any(value is None for values in view.cells for value in values):
            text(x0 + 215, y + 27, f"Hatched: {_UNKNOWN.lower()}", 15)
        text(x0, y + 56, summary(view), 16)
        text(x0, y + 80, exposure(view), 16)
        for order, shape in enumerate(view.outlines, start=1):
            name = shape.name if _latin(shape.name) else "see the table"
            if len(name) > 30:
                name = f"{name[:29]}..."
            text(x0 + ((order - 1) % 2) * column // 2, y + 106 + 26 * ((order - 1) // 2), f"{order}  {name}", 15)
        text(x0, height - 32, "Illustrative data, not a real place." if result.synthetic else
             "Detections are observations to review, not proof.", 14, colors["muted"])
    target = io.BytesIO()
    image.save(target, "PNG", optimize=True)
    return target.getvalue()


def duration(seconds: float) -> str:
    """Write a length of time."""
    if seconds < 90:
        return f"{seconds:,.0f} s" if seconds >= 10 or seconds == int(seconds) else f"{seconds:.1f} s"
    if seconds < 5400:
        return f"{seconds / 60:,.1f} min"
    return f"{seconds / 3600:,.1f} h"


def summary(view: MapView) -> str:
    """Name the total with what it was counted over."""
    result = view.result
    if result.mode is SpatialMode.EVENT_RATE and result.numerator and result.denominator:
        return (
            f"{number(result.total)} per 100 person-hours: {number(result.numerator.value)} confirmed observations "
            f"in {number(result.denominator.value)} person-hours"
        )
    assert result.coverage is not None
    over = f"in {duration(result.coverage.observed_s)} of observed time"
    if result.total is None:
        return f"At least {result.occupancy_threshold} people in one cell, {over}. There is no total."
    return f"Total {number(result.total)} {UNIT_WORDS[result.unit]} {over}"


def exposure(view: MapView) -> str:
    """Name the observed time, the time of people, and what is missing."""
    coverage = view.result.coverage
    assert coverage is not None
    return (
        f"Observed {duration(coverage.observed_s)}, time of all people {duration(coverage.person_s)}, "
        f"not observed {duration(coverage.missing_s)}, {coverage.pictures:,} pictures"
    )
