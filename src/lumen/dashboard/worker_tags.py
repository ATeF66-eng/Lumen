"""Printable A4 sheets for worker tags."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from lumen.perception.worker_id import tag_dictionary

_DPI = 200
_PAGE_MM = (210, 297)
_TAG_MM = 170
_SIDES = ("FRONT", "BACK")


def _px(millimetres: float) -> int:
    return round(millimetres / 25.4 * _DPI)


def tag_sheet_page(worker_id: str, tag_code: int, side: str) -> np.ndarray:
    """Draw one grayscale page with a 17 cm code and its worker ID. Names are never printed."""
    width, height = (_px(value) for value in _PAGE_MM)
    page = np.full((height, width), 255, np.uint8)
    size = _px(_TAG_MM)
    left, top = (width - size) // 2, _px(30)
    page[top : top + size, left : left + size] = cv2.aruco.generateImageMarker(
        tag_dictionary(), tag_code, size
    )
    lines = (
        (worker_id, 5.0, 12, _px(238)),
        (f"{side} | tag {tag_code} | print at 100% on matte paper", 1.1, 2, _px(258)),
        ("Keep the white border. Wear one on the chest and one on the back.", 1.1, 2, _px(268)),
    )
    for text, scale, thickness, baseline in lines:
        text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
        cv2.putText(
            page, text, ((width - text_width) // 2, baseline), cv2.FONT_HERSHEY_SIMPLEX, scale, 0,
            thickness, cv2.LINE_AA,
        )
    return page


def tag_sheet_pdf(worker_id: str, tag_code: int) -> bytes:
    """Return a two-page PDF: one tag for the chest and the same tag for the back."""
    pages = [Image.fromarray(tag_sheet_page(worker_id, tag_code, side)) for side in _SIDES]
    output = BytesIO()
    pages[0].save(output, "PDF", save_all=True, append_images=pages[1:], resolution=_DPI)
    return output.getvalue()
