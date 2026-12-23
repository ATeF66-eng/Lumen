"""Small animated drawings for empty and waiting moments.

They are decoration: they show no data, and screen readers skip them, so the text next to one must
always say everything on its own. Streamlit removes drawings placed directly in a page, so each one
is an image that brings its own motion along.
"""

from __future__ import annotations

import base64
from functools import cache
from html import escape
from pathlib import Path
from typing import Literal, get_args

import streamlit as st

__all__ = ["illustration", "illustration_html"]

Name = Literal["worker", "clear", "training", "assistant", "search", "quiet", "nocamera", "video"]
State = Literal["waiting", "thinking", "answered"]

_FOLDER = Path(__file__).resolve().parent / "assets" / "illustrations"


@cache
def _drawing(name: str, state: str) -> str:
    drawing = (_FOLDER / f"{name}.svg").read_text(encoding="utf-8")
    motion = (_FOLDER / "motion.css").read_text(encoding="utf-8")
    start, rest = drawing.split(">", 1)
    return f'{start} data-state="{state}"><style>{motion}</style>{rest}'


def illustration_html(name: Name, *, state: State = "waiting", small: bool = False, play: str = "") -> str:
    """Return one drawing.

    ``state`` changes what the assistant does. Browsers play the same image only once, so a new ``play``
    value starts the motion again.
    """
    if name not in get_args(Name):
        raise ValueError(f"Unknown illustration {name!r}.")
    if state not in get_args(State):
        raise ValueError(f"Unknown illustration state {state!r}.")
    size = " lumen-art--small" if small else ""
    source = f"{_drawing(name, state)}<!--{escape(play).replace('-', '')}-->" if play else _drawing(name, state)
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    return f'<img class="lumen-art{size}" alt="" src="data:image/svg+xml;base64,{encoded}">'


def illustration(name: Name) -> None:
    """Show one drawing."""
    st.html(illustration_html(name))
