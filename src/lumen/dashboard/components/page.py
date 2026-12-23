"""Shared page chrome for Lumen dashboard pages.

Every page starts with a consistent header: an optional category eyebrow,
a title, a one-sentence purpose, and an optional explicit status label.
Presentation only: no page component computes, infers, or fabricates an
operational value.
"""

from __future__ import annotations

from html import escape

import streamlit as st

from lumen.dashboard.components.emptystate import empty_state
from lumen.dashboard.components.panels import panel
from lumen.dashboard.components.status import status_indicator
from lumen.dashboard.styling import render_brand_logo_html, render_scene_html
from lumen.dashboard.theme import STATUS_TONES

__all__ = [
    "PAGE_UNAVAILABLE_LABEL",
    "render_page_header",
    "render_standard_section",
]

#: Standard label when an operational page has no connected data source.
PAGE_UNAVAILABLE_LABEL: str = "Unavailable - no data source connected"


def render_page_header(
    title: str,
    purpose: str,
    *,
    eyebrow: str | None = None,
    status_label: str | None = None,
    status_tone: str = "neutral",
    notice: str | None = None,
    show_logo: bool = False,
    logo_alt_text: str = "Lumen",
    scene: str = "worker",
) -> None:
    """Render the standard header for a dashboard page.

    Args:
        title: Operator-facing page heading. Escaped before reaching HTML.
        purpose: One-sentence description of what the page shows.
        eyebrow: Optional short category label above the title.
        status_label: Optional status text rendered with :func:`status_indicator`.
        status_tone: Approved Lumen tone for ``status_label``.
        notice: Optional compact caption rendered below the status indicator.
        show_logo: Whether to show the compact Lumen brand logo next to the title.
        logo_alt_text: Alt text for the brand logo when ``show_logo`` is enabled.
        scene: Decorative 3D scene beside the title.

    Raises:
        ValueError: if ``title`` or ``purpose`` is blank, or ``status_tone``
            is not an approved tone.
    """

    clean_title = title.strip()
    clean_purpose = purpose.strip()
    if not clean_title:
        raise ValueError("render_page_header() requires a non-empty title")
    if not clean_purpose:
        raise ValueError("render_page_header() requires a non-empty purpose")
    if status_tone not in STATUS_TONES:
        raise ValueError(
            f"Unknown status tone {status_tone!r}. "
            f"Expected one of: {', '.join(sorted(STATUS_TONES))}."
        )

    eyebrow_html = (
        f'<p class="kai-page-header__eyebrow">{escape(eyebrow.strip())}</p>'
        if eyebrow and eyebrow.strip()
        else ""
    )
    logo_html = render_brand_logo_html(logo_alt_text) if show_logo else ""
    title_html = f'<h1 class="kai-page-header__title">{escape(clean_title)}</h1>'
    title_row_html = (
        f'<div class="kai-page-header__title-row">{logo_html}{title_html}</div>'
        if logo_html
        else title_html
    )
    st.html(
        '<div class="kai-page-header">'
        f"{render_scene_html(scene)}"
        f"{eyebrow_html}"
        f"{title_row_html}"
        f'<p class="kai-page-header__purpose">{escape(clean_purpose)}</p>'
        "</div>"
    )
    if status_label is not None:
        status_indicator(status_label, tone=status_tone)
    if notice and notice.strip():
        st.caption(notice.strip())


def render_standard_section(
    title: str,
    description: str,
    *,
    empty_title: str,
    empty_message: str,
    empty_tone: str = "neutral",
    eyebrow: str | None = None,
    key: str | None = None,
) -> None:
    """Render a titled panel whose body is a labeled empty state.

    Args:
        title: Panel heading.
        description: One sentence describing what the region will contain.
        empty_title: Short reason why the region is empty.
        empty_message: Which missing source would populate the region, and what
            an operator will see once it exists.
        empty_tone: Approved Lumen tone for the empty state.
        eyebrow: Optional short category label above the panel heading.
        key: Optional stable Streamlit key for the panel container.
    """

    with panel(title, eyebrow=eyebrow, description=description, key=key):
        empty_state(empty_title, empty_message, tone=empty_tone)
