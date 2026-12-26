"""Shared definitions of brightness, contrast, and sharpness for one picture.

``lumen camera check`` and the running health monitor use the same formulas and limits, so a number
means the same in both.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LOW_BLUR_VARIANCE = 100.0
DARK_BRIGHTNESS = 50.0
BRIGHT_BRIGHTNESS = 205.0
LOW_CONTRAST = 20.0


@dataclass(frozen=True)
class PictureQuality:
    """Measurements of one grayscale picture. Brightness and contrast use levels from 0 to 255."""

    brightness: float
    contrast: float
    laplacian_variance: float


def measure_gray(gray: np.ndarray) -> PictureQuality:
    """Measure a grayscale picture. Sharpness depends on the resolution it is measured at."""
    return PictureQuality(
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    )


def cell_contrast(gray: np.ndarray, rows: int = 6, columns: int = 8) -> np.ndarray:
    """Return the contrast of each cell of a grid, to see where detail is missing."""
    height, width = gray.shape[:2]
    return np.array([
        gray[
            height * row // rows:height * (row + 1) // rows,
            width * column // columns:width * (column + 1) // columns,
        ].std()
        for row in range(rows) for column in range(columns)
    ])
