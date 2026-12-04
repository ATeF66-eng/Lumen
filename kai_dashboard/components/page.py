"""Shared page chrome for the eight KAI dashboard pages.

Every operational page starts with the same header: a title, a one-sentence
purpose, and an explicit status label. A page with no data source reports that
no source is connected; a page rendering labeled Mock Data reports that instead.
Every region that will later hold live data is described with a labeled empty
state that names the missing source instead of showing a number.

Presentation only: no page computes, infers, or fabricates an operational
value. Values come from a repository, and Mock Data is labeled as such.
"""

from __future__ import annotations

from html import escape

import streamlit as st

from kai_dashboard.components.emptystate import empty_state
from kai_dashboard.components.panels import panel
from kai_dashboard.components.status import status_indicator
from kai_dashboard.config.pages import DEFAULT_PAGE_SLUG, PageDefinition
from kai_dashboard.config.settings import get_settings
from kai_dashboard.utils.styling import render_brand_logo_html

__all__ = [
    "PAGE_UNAVAILABLE_LABEL",
    "render_page_header",
    "render_standard_section",
]

#: Exact label used while no upstream source exists for a page.
PAGE_UNAVAILABLE_LABEL: str = "Unavailable - no data source connected"


def render_page_header(
    page: PageDefinition,
    *,
    status_label: str = PAGE_UNAVAILABLE_LABEL,
    status_tone: str = "warning",
) -> None:
    """Render the standard header for ``page``.

    Args:
        page: Page definition from the registered registry. All text is escaped
            before it reaches HTML.
        status_label: Header status text. Defaults to the unavailable label
            used by a page with no data source; a page that renders labeled
            Mock Data passes its own status text.
        status_tone: Approved KAI tone for the status label.

    Raises:
        ValueError: if the page has no title or purpose to show.
    """

    title = page.title.strip()
    purpose = page.purpose.strip()
    if not title:
        raise ValueError("render_page_header() requires a page title")
    if not purpose:
        raise ValueError(f"page {page.slug!r} requires a purpose")

    settings = get_settings()
    logo_html = (
        ""
        if page.slug == DEFAULT_PAGE_SLUG
        else render_brand_logo_html(settings)
    )
    title_html = f'<h1 class="kai-page-header__title">{escape(title)}</h1>'
    title_row_html = (
        f'<div class="kai-page-header__title-row">{logo_html}{title_html}</div>'
        if logo_html
        else title_html
    )
    st.html(
        '<div class="kai-page-header">'
        f'<p class="kai-page-header__eyebrow">{escape(page.group)}</p>'
        f"{title_row_html}"
        f'<p class="kai-page-header__purpose">{escape(purpose)}</p>'
        "</div>"
    )
    status_indicator(status_label, tone=status_tone)

    # One compact line, shown on every page: no live source is connected.
    st.caption(settings.preview_notice)


def render_standard_section(
    title: str,
    description: str,
    *,
    empty_title: str,
    empty_message: str,
) -> None:
    """Render a titled panel whose body is a labeled empty state.

    Args:
        title: Panel heading.
        description: One sentence describing what the region will contain.
        empty_title: Short reason why the region is empty.
        empty_message: Which missing source would populate the region, and what
            an operator will see once it exists.
    """

    with panel(title, description=description) as body:
        with body:
            empty_state(empty_title, empty_message)
