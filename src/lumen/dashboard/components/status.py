"""Semantic status indicators.

A status indicator always renders a readable text label. Color is a secondary
cue only, so the component is meaningful without color perception.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import streamlit as st

from lumen.dashboard.theme import STATUS_TONES, StatusTone, status_color

__all__ = ["badge_color_for_tone", "status_indicator", "status_row"]

#: Streamlit badge palette slot per Lumen semantic tone. The slots are mapped
#: to approved Brand Kit tokens in ``.streamlit/config.toml``.
BadgeColor = Literal["red", "orange", "yellow", "blue", "green", "violet", "gray"]

_BADGE_COLORS: dict[StatusTone, BadgeColor] = {
    "neutral": "gray",
    "info": "blue",
    "accent": "blue",
    "success": "green",
    "warning": "yellow",
    "critical": "red",
    "foundation": "gray",
}

#: Default icon per tone. Purely supplementary to the text label.
_TONE_ICONS: dict[StatusTone, str | None] = {
    "neutral": None,
    "info": ":material/info:",
    "accent": ":material/insights:",
    "success": ":material/check_circle:",
    "warning": ":material/warning:",
    "critical": ":material/error:",
    "foundation": ":material/construction:",
}


def _require_tone(tone: str) -> StatusTone:
    """Validate ``tone`` and return it narrowed to ``StatusTone``.

    Raises:
        ValueError: if the tone is not one of the approved semantic tones.
    """

    if tone not in STATUS_TONES:
        raise ValueError(
            f"Unknown status tone {tone!r}. Expected one of: {', '.join(sorted(STATUS_TONES))}."
        )
    return tone  # type: ignore[return-value]


def badge_color_for_tone(tone: str) -> BadgeColor:
    """Return the Streamlit badge color slot for a Lumen semantic tone."""

    return _BADGE_COLORS[_require_tone(tone)]


def status_indicator(
    label: str,
    *,
    tone: str = "neutral",
    detail: str | None = None,
    help_text: str | None = None,
    icon: str | None = None,
) -> None:
    """Render a labeled semantic status indicator.

    Args:
        label: Human-readable status text, for example ``"Database: ok"``.
            Required: the component never relies on color alone.
        tone: One of the approved Lumen semantic tones.
        detail: Optional supporting text rendered beneath the label.
        help_text: Optional tooltip explaining the status.
        icon: Optional Material icon override (``":material/name:"``).

    Raises:
        ValueError: if ``label`` is blank or ``tone`` is not an approved tone.
    """

    if not label or not label.strip():
        raise ValueError("status_indicator() requires a non-empty label")

    resolved_tone = _require_tone(tone)
    status_color(resolved_tone)  # ensures the tone is backed by an approved token
    resolved_icon = icon if icon is not None else _TONE_ICONS[resolved_tone]

    st.badge(
        label,
        icon=resolved_icon,
        color=_BADGE_COLORS[resolved_tone],
        help=help_text,
    )
    if detail:
        st.caption(detail)


def status_row(
    items: Iterable[tuple[str, str]],
    *,
    gap: Literal["small", "medium", "large"] | None = "small",
    wrap: bool = True,
) -> None:
    """Render several status indicators in a responsive horizontal row.

    Args:
        items: ``(label, tone)`` pairs. Detail text is omitted here; use
            :func:`status_indicator` for indicators that need supporting text.
        gap: Gap size between indicators.
        wrap: Whether indicators wrap onto multiple lines.
    """

    prepared = list(items)
    if not prepared:
        return

    with st.container(horizontal=True, horizontal_alignment="left", gap=gap, wrap=wrap):
        for label, tone in prepared:
            status_indicator(label, tone=tone)
