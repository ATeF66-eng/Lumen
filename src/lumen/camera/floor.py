"""From pixels to meters on one flat floor, and only as far as measured points prove it.

A picture alone holds no meters. Somebody has to measure points on the floor and mark the same points in the picture. Some of
them fit the plane, and others, kept out of the fit, check it. Between the points it is a measurement; outside of them, on
stairs, and for anything above the floor it is not, so there is no answer there. This is a plane, not a 3D map of the site.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import cv2
import numpy as np
from pydantic import ConfigDict, Field

from lumen.schemas import LumenModel

FEWEST_FIT, FEWEST_CHECK, MOST_POINTS = 4, 2, 40
#: The points must cover at least this part of the picture. A small patch says little about the rest.
SMALLEST_AREA = 0.02
#: A check point may be this far off: in meters, and as a part of the measured floor.
LARGEST_ERROR_M, LARGEST_ERROR_SHARE = 0.5, 0.05


class FloorPoint(LumenModel):
    """One point on the floor: where it is in the picture, and where it is in meters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    floor_x: float = Field(allow_inf_nan=False, ge=-10_000, le=10_000)
    floor_y: float = Field(allow_inf_nan=False, ge=-10_000, le=10_000)
    #: Kept out of the fit, to see how good it is.
    check: bool = False


class FloorPlane(LumenModel):
    """A checked plane. ``errors_m`` holds how far each point is off, in the order of ``points``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    points: tuple[FloorPoint, ...]
    matrix: tuple[tuple[float, float, float], ...]
    errors_m: tuple[float, ...]
    #: The worst of the points that did not take part in the fit.
    check_error_m: float
    #: Corners of the area between the points, in pixels. There is no answer outside.
    area: tuple[tuple[float, float], ...]

    def meters(self, x: float, y: float) -> tuple[float, float] | None:
        """Return the place on the floor, or ``None`` where nothing was measured."""
        area = np.array(self.area, np.float32).reshape(-1, 1, 2)
        if cv2.pointPolygonTest(area, (float(x), float(y)), False) < 0:
            return None
        found = _apply(np.array(self.matrix), np.array([[x, y]], float))[0]
        return float(found[0]), float(found[1])

    def distance_m(self, first: tuple[float, float], second: tuple[float, float]) -> float | None:
        """Return the distance between two pixels on the floor in meters."""
        one, two = self.meters(*first), self.meters(*second)
        return None if one is None or two is None else float(np.hypot(one[0] - two[0], one[1] - two[1]))


class FloorProblem(ValueError):
    """Why there are no meters. ``code`` names it, and the text says what to do."""

    def __init__(self, code: str, text: str) -> None:
        self.code = code
        super().__init__(text)


def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    lifted = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return lifted[:, :2] / lifted[:, 2:]


def _fit(pixels: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """Solve for the plane that fits all points best. Both sides are scaled first, which keeps it exact."""
    def scaled(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        middle = points.mean(axis=0)
        size = np.sqrt(2) / np.linalg.norm(points - middle, axis=1).mean()
        return (points - middle) * size, np.array([[size, 0, -size * middle[0]], [0, size, -size * middle[1]], [0, 0, 1]])

    (near, from_pixels), (far, from_floor) = scaled(pixels), scaled(floor)
    rows = []
    for (x, y), (u, v) in zip(near, far, strict=True):
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    _, strength, basis = np.linalg.svd(np.array(rows))
    if strength[7] < 1e-6 * strength[0]:
        raise FloorProblem("in_a_line", "The points do not fix a plane. Choose points that are not on one line.")
    matrix = np.linalg.inv(from_floor) @ basis[-1].reshape(3, 3) @ from_pixels
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-15:
        raise FloorProblem("in_a_line", "The points do not fix a plane. Choose points that are not on one line.")
    return matrix / matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else matrix


def _spread(points: np.ndarray, what: str) -> None:
    """Refuse points of which all, or all but one, lie on a line."""
    size = max(np.ptp(points, axis=0).max(), 1e-9)
    corners = 0
    for one, two, three in combinations(points, 3):
        (a, b), (c, d) = two - one, three - one
        corners += abs(a * d - b * c) > 1e-3 * size * size
    if not corners:
        raise FloorProblem("in_a_line", f"The points are on one line {what}. Choose some to the side of it.")


def fit_floor(points: Sequence[FloorPoint], resolution: tuple[int, int]) -> FloorPlane:
    """Fit a plane and prove it with the points that were kept out. Raises :class:`FloorProblem` if there is no proof."""
    fit, check = [item for item in points if not item.check], [item for item in points if item.check]
    if len(fit) < FEWEST_FIT or len(check) < FEWEST_CHECK or len(points) > MOST_POINTS:
        raise FloorProblem(
            "too_few", f"Meters need at least {FEWEST_FIT} points and {FEWEST_CHECK} more to check them, and at most {MOST_POINTS}.")
    width, height = resolution
    if any(not (0 <= item.x <= width and 0 <= item.y <= height) for item in points):
        raise FloorProblem("outside", "A point is outside of the picture.")
    places = np.array([[item.x, item.y] for item in points], float)
    floors = np.array([[item.floor_x, item.floor_y] for item in points], float)
    for side in (places, floors):
        if len({tuple(np.round(item, 6)) for item in side}) < len(points):
            raise FloorProblem("double", "Two points are at the same place.")
    used = np.array([not item.check for item in points])
    _spread(places[used], "in the picture")
    _spread(floors[used], "on the floor")
    # At least four of them must be corners, or three points on a line plus one would pass.
    if not any(_corners(places[used][list(group)]) and _corners(floors[used][list(group)])
               for group in combinations(range(int(used.sum())), 4)):
        raise FloorProblem("in_a_line", "Too many of the points are on one line. Four of them should form a shape with four corners.")
    hull = cv2.convexHull(places.astype(np.float32)).reshape(-1, 2)
    if cv2.contourArea(hull) < SMALLEST_AREA * width * height:
        raise FloorProblem("too_close", "The points are too close together in the picture. Spread them over the floor you need.")
    matrix = _fit(places[used], floors[used])
    # On a floor seen by a camera every point is in front of it. Mixed-up points break that.
    side = np.column_stack([places, np.ones(len(points))]) @ matrix[2]
    corners = np.column_stack([hull, np.ones(len(hull))]) @ matrix[2]
    if not (np.all(side > 0) or np.all(side < 0)) or np.sign(corners).min() != np.sign(corners).max():
        raise FloorProblem("order", "The points do not fit together. Check whether some meters belong to another point.")
    errors = np.linalg.norm(_apply(matrix, places) - floors, axis=1)
    worst = float(errors[~used].max())
    span = float(np.linalg.norm(np.ptp(floors, axis=0)))
    allowed = min(LARGEST_ERROR_M, LARGEST_ERROR_SHARE * span)
    if worst > allowed or float(errors.max()) > allowed:
        raise FloorProblem(
            "not_exact", f"A point is {max(worst, float(errors.max())):.2f} m off, and {allowed:.2f} m is the limit. Check the numbers and "
            "whether all points are on the same flat floor.")
    return FloorPlane(
        points=tuple(points), matrix=tuple(tuple(float(value) for value in row) for row in matrix),
        errors_m=tuple(round(float(value), 4) for value in errors), check_error_m=round(worst, 4),
        area=tuple((float(x), float(y)) for x, y in hull))


def _corners(four: np.ndarray) -> bool:
    """Whether no three of four points are close to one line."""
    size = max(np.ptp(four, axis=0).max(), 1e-9)
    for one, two, three in combinations(four, 3):
        (a, b), (c, d) = two - one, three - one
        if abs(a * d - b * c) <= 1e-3 * size * size:
            return False
    return True


def picture_area(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Return left, top, right, and bottom of the real picture, without the black bars some players and recorders add."""
    height, width = gray.shape[:2]
    left, top, right, bottom = 0, 0, width, height
    # Bars on two sides can have different blacks, so look again inside of what is left after the first look.
    for _ in range(2):
        inside = gray[top:bottom, left:right]
        # A bar is black and even everywhere. A dark scene is not.
        rows = np.flatnonzero((inside.max(axis=1) > 24) | (inside.std(axis=1) > 3))
        if not len(rows):
            return 0, 0, width, height
        top, bottom = top + int(rows[0]), top + int(rows[-1]) + 1
        inside = gray[top:bottom, left:right]
        columns = np.flatnonzero((inside.max(axis=0) > 24) | (inside.std(axis=0) > 3))
        if not len(columns):
            return 0, 0, width, height
        left, right = left + int(columns[0]), left + int(columns[-1]) + 1
    return left, top, right, bottom


__all__ = [
    "FEWEST_CHECK", "FEWEST_FIT", "LARGEST_ERROR_M", "LARGEST_ERROR_SHARE", "MOST_POINTS", "FloorPlane", "FloorPoint", "FloorProblem",
    "fit_floor", "picture_area",
]
