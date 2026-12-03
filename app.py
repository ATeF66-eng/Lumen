"""KAI Human Intelligence Engine — application entry point (M1.3).

Callable-based navigation over the eight registered dashboard pages. Every page
shares one shell (styles, brand header, foundation notice, footer); the Overview
page additionally keeps the design-token, milestone-scope, and component
showcase review surfaces.

No camera ingestion, detection, event engine, backend service, or stored data
exists yet. Overview and Events & Review render the deterministic Mock Data layer
and label it as such; every other operational region is an explicit empty state
naming the missing source.

Run with::

    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import streamlit as st

from kai_dashboard.components.showcase import render_component_showcase
from kai_dashboard.config.pages import DEFAULT_PAGE_SLUG, PAGES, PageDefinition
from kai_dashboard.config.settings import Settings, get_settings, validate_settings
from kai_dashboard.pages import RENDERERS
from kai_dashboard.utils.styling import (
    inject_global_styles,
    render_brand_header_html,
    render_footer_html,
    render_scope_html,
    render_token_grid_html,
)

__all__ = ["build_navigation", "main", "render_page"]


@contextmanager
def _shell(page: PageDefinition, settings: Settings) -> Iterator[None]:
    """Apply the shared chrome around one page's body.

    Styles, the brand hero, and the footer live here. The large brand hero is
    shown on the Overview route only, so every other page starts with its own
    page title. The foundation notice is one compact line rendered by
    :func:`kai_dashboard.components.page.render_page_header`.
    """

    inject_global_styles()
    if page.slug == DEFAULT_PAGE_SLUG:
        st.html(render_brand_header_html(settings))

    yield

    st.html(render_footer_html(settings))


def _render_foundation_sections(settings: Settings) -> None:
    """Compose the two foundation panels with native Streamlit layout."""

    tokens_column, scope_column = st.columns([1.1, 1], gap="large")

    with tokens_column:
        st.subheader("Design tokens")
        st.caption(
            "Approved Lumen Brand Kit palette. The Streamlit theme and every page "
            "read from this single source of truth."
        )
        st.html(render_token_grid_html())

    with scope_column:
        st.subheader("Milestone scope")
        st.caption(
            "Only the items marked as included exist in this repository today. "
            "Deferred items are planned, not implemented."
        )
        st.html(render_scope_html(settings))


def render_page(page: PageDefinition, settings: Settings) -> None:
    """Render ``page`` inside the shared shell.

    The foundation review surfaces (design tokens, milestone scope, component
    showcase) belong to the default page only, so they cannot be mistaken for
    an operational view on any other route.
    """

    with _shell(page, settings):
        RENDERERS[page.slug]()

        if page.slug == DEFAULT_PAGE_SLUG:
            _render_foundation_sections(settings)
            render_component_showcase()


def _page_callable(page: PageDefinition, settings: Settings) -> Callable[[], None]:
    """Return a zero-argument callable rendering ``page``."""

    def _render() -> None:
        render_page(page, settings)

    _render.__name__ = "page_" + page.slug.replace("-", "_")
    _render.__doc__ = f"Render the {page.title} page."
    return _render


def build_navigation(settings: Settings) -> list[st.Page]:
    """Return the registered pages as Streamlit navigation entries.

    Every page uses its registry slug as ``url_path``. The default page is
    served at the app root, as Streamlit requires.
    """

    return [
        st.Page(
            _page_callable(page, settings),
            title=page.title,
            icon=page.icon,
            url_path=page.slug,
            default=page.slug == DEFAULT_PAGE_SLUG,
        )
        for page in PAGES
    ]


def main() -> None:
    """Configure the app, then run the registered page navigation."""

    settings = get_settings()

    st.set_page_config(
        page_title=settings.product_name,
        page_icon=settings.page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    problems = validate_settings(settings)
    if problems:
        st.error(
            "The application configuration is incomplete: " + "; ".join(problems),
            icon=":material/error:",
        )
        st.stop()

    navigation = st.navigation(build_navigation(settings))
    navigation.run()


if __name__ == "__main__":
    main()
