"""Lumen Streamlit multipage dashboard entry point.

Configures the eight-page KAI/Lumen navigation shell over Lumen's shared
repository and run artifacts (D-007). No KAI mock datasets are used; missing
backend capabilities render explicit unavailable or empty states.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from lumen import __version__
from lumen.dashboard.components import status_indicator
from lumen.dashboard.registry import (
    DEFAULT_PAGE_SLUG,
    DEMO_PAGES,
    PAGES,
    TOOL_PAGES,
    PageDefinition,
    validate_demo_pages,
    validate_pages,
)
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.styling import (
    inject_global_styles,
    render_brand_header_html,
    render_footer_html,
)

__all__ = ["build_navigation", "main"]

_DASHBOARD_DIR = Path(__file__).resolve().parent
_APP_PAGES_DIR = _DASHBOARD_DIR / "app_pages"
_ICON_LOGO_PATH = _DASHBOARD_DIR / "assets" / "logo" / "logo-07.png"


def _to_st_page(page: PageDefinition) -> st.Page:
    return st.Page(
        str(_APP_PAGES_DIR / f"{page.module_name}.py"),
        title=page.title,
        icon=page.icon,
        url_path=page.slug,
        default=page.slug == DEFAULT_PAGE_SLUG,
        help=page.purpose,
    )


def build_navigation() -> dict[str, list[st.Page]]:
    """Return core, upload/process, and Demo Mode pages grouped for ``st.navigation``."""
    return {
        "Core Operations": [_to_st_page(page) for page in PAGES],
        "Upload & Process": [_to_st_page(page) for page in TOOL_PAGES],
        "Demo Mode (Replay)": [_to_st_page(page) for page in DEMO_PAGES],
    }


def _render_brand_chrome() -> None:
    """Render the Lumen Brand Kit hero header on the Overview landing route."""
    st.html(
        render_brand_header_html(
            app_name="Lumen",
            product_name="Lumen Human Intelligence Engine",
            title="Industrial operations, reviewed by people",
            subtitle=(
                "Human-aware industrial perception with reviewable evidence. "
                "Operators inspect candidate observations and record explicit review decisions."
            ),
            status_label="Local review",
            version_label=f"v{__version__}",
        )
    )


def _render_footer() -> None:
    """Render the governance notice and Brand Kit footer."""
    st.caption(
        "Candidate observations only. No face recognition, cross-camera identity, audio, or "
        "per-person productivity metric is stored or displayed."
    )
    st.html(
        render_footer_html(
            identity=f"Lumen · v{__version__}",
            context_label="Mode",
            context_value="Local review",
        )
    )


def main() -> None:
    """Configure page settings, validate page registry, and run navigation."""
    st.set_page_config(
        page_title="Lumen",
        page_icon=str(_ICON_LOGO_PATH) if _ICON_LOGO_PATH.is_file() else "L",
        layout="wide",
        initial_sidebar_state="auto",
    )

    problems = [
        *validate_pages(PAGES),
        *validate_demo_pages((*TOOL_PAGES, *DEMO_PAGES)),
    ]
    if problems:
        st.error(
            "The dashboard page registry is invalid: " + "; ".join(problems),
            icon=":material/error:",
        )
        st.stop()

    inject_global_styles()

    current_page = st.navigation(
        build_navigation(),
        position="sidebar",
        expanded=True,
    )

    repository = load_repository()
    with st.sidebar:
        st.divider()
        st.caption("Repository status")
        status_indicator(
            "Database: ok",
            tone="success",
            detail="Connected to local Lumen repository.",
        )
        runs = repository.list_runs(limit=200)
        st.caption(f"Persisted runs: {len(runs)}")

    if current_page.url_path == "":
        _render_brand_chrome()

    current_page.run()
    _render_footer()


if __name__ == "__main__":
    main()
