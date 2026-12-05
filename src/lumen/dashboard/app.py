"""Lumen Streamlit multipage dashboard entry point.

Configures the eight-page KAI/Lumen navigation shell over Lumen's shared
repository and run artifacts (D-007). No KAI mock datasets are used; missing
backend capabilities render explicit unavailable or empty states.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_SRC_ROOT = Path(__file__).resolve().parents[2]
if _SRC_ROOT.name == "src" and (_SRC_ROOT / "lumen").is_dir():
    _src_root_str = str(_SRC_ROOT)
    if _src_root_str not in sys.path:
        sys.path.insert(0, _src_root_str)

from lumen import __version__  # noqa: E402
from lumen.config import get_settings  # noqa: E402
from lumen.dashboard.components import status_indicator  # noqa: E402
from lumen.dashboard.registry import (  # noqa: E402
    DEFAULT_PAGE_SLUG,
    DEMO_PAGES,
    PAGES,
    TOOL_PAGES,
    PageDefinition,
    validate_demo_pages,
    validate_pages,
)
from lumen.dashboard.runtime import load_repository  # noqa: E402
from lumen.dashboard.styling import (  # noqa: E402
    inject_global_styles,
    render_brand_header_html,
    render_footer_html,
)
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL  # noqa: E402

__all__ = ["build_navigation", "main"]

_DASHBOARD_DIR = Path(__file__).resolve().parent
_APP_PAGES_DIR = _DASHBOARD_DIR / "app_pages"
_ICON_LOGO_PATH = _DASHBOARD_DIR / "assets" / "logo" / "logo-07.png"


def _to_st_page(
    page: PageDefinition,
    *,
    visibility: str = "visible",
) -> st.Page:
    return st.Page(
        str(_APP_PAGES_DIR / f"{page.module_name}.py"),
        title=page.title,
        icon=page.icon,
        url_path=page.slug,
        default=page.slug == DEFAULT_PAGE_SLUG,
        visibility=visibility,  # type: ignore[arg-type]
        help=page.purpose,
    )


def build_navigation(*, public_demo: bool | None = None) -> dict[str, list[st.Page]]:
    """Return the registered page groups, omitting write-capable pages in public mode."""
    if public_demo is None:
        public_demo = get_settings().is_public_demo
    core_pages = [_to_st_page(page) for page in PAGES]
    if public_demo:
        # Keep the direct route registered so a bookmarked URL receives the
        # explanatory read-only page while the write-capable nav group stays hidden.
        core_pages.extend(
            _to_st_page(page, visibility="hidden") for page in TOOL_PAGES
        )
    groups: dict[str, list[st.Page]] = {"Core Operations": core_pages}
    if not public_demo:
        groups["Upload & Process"] = [_to_st_page(page) for page in TOOL_PAGES]
    groups["Demo Mode (Replay)"] = [_to_st_page(page) for page in DEMO_PAGES]
    return groups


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


def _render_public_demo_banner() -> None:
    """Render the persistent public-demo disclosure on every route."""
    st.warning(PUBLIC_DEMO_LABEL, icon=":material/public:")
    st.caption(PUBLIC_DEMO_FOOTNOTE)


def _render_footer() -> None:
    """Render the governance notice and Brand Kit footer."""
    public_demo = get_settings().is_public_demo
    st.caption(
        "Candidate observations only. No face recognition, cross-camera identity, audio, or "
        "per-person productivity metric is stored or displayed."
    )
    st.html(
        render_footer_html(
            identity=f"Lumen · v{__version__}",
            context_label="Mode",
            context_value="Public synthetic demo" if public_demo else "Local review",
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
    settings = get_settings()
    public_demo = settings.is_public_demo
    if public_demo:
        _render_public_demo_banner()

    current_page = st.navigation(
        build_navigation(public_demo=public_demo),
        position="sidebar",
        expanded=True,
    )

    repository = load_repository()
    with st.sidebar:
        st.divider()
        if public_demo:
            st.caption(PUBLIC_DEMO_LABEL)
        st.caption("Repository status")
        status_indicator(
            "Database: ok",
            tone="success",
            detail=(
                "Connected to the isolated read-only synthetic demo repository."
                if public_demo
                else "Connected to local Lumen repository."
            ),
        )
        runs = repository.list_runs(limit=200)
        st.caption(f"Persisted runs: {len(runs)}")

    if current_page.url_path == "":
        _render_brand_chrome()

    current_page.run()
    _render_footer()


if __name__ == "__main__":
    main()
