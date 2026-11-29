"""Evidence keyframe JPEGs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_keyframe(path: Path, image: np.ndarray, *, quality: int = 90) -> Path:
    """Write one BGR keyframe as JPEG and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(
        str(path),
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise OSError(f"could not write keyframe: {path}")
    return path
