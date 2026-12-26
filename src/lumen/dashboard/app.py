"""Lumen Streamlit multipage dashboard entry point.

Configures the core, upload/process, and Demo Mode navigation groups over
Lumen's shared repository and run artifacts (D-007). No KAI mock datasets are
used; missing backend capabilities render explicit unavailable or empty states.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st
from pydantic import ValidationError
from streamlit.delta_generator import DeltaGenerator

_SRC_ROOT = Path(__file__).resolve().parents[2]
if _SRC_ROOT.name == "src" and (_SRC_ROOT / "lumen").is_dir():
    _src_root_str = str(_SRC_ROOT)
    if _src_root_str not in sys.path:
        sys.path.insert(0, _src_root_str)

from lumen import __version__  # noqa: E402
from lumen.auth.context import AuthContext  # noqa: E402
from lumen.auth.rbac import Permission  # noqa: E402
from lumen.config import ConfigError, get_settings  # noqa: E402
from lumen.dashboard.app_install import arabic_font, render_app_install, render_install_help  # noqa: E402
from lumen.dashboard.auth import (  # noqa: E402
    dashboard_password_matches,
    enforce_dashboard_auth,
    logout_dashboard_session,
    reset_auth_context_for_rerun,
)
from lumen.dashboard.components import status_indicator  # noqa: E402
from lumen.dashboard.i18n import install, render_direction, set_language  # noqa: E402
from lumen.dashboard.i18n.choice import chosen_language, render_language_choice  # noqa: E402
from lumen.dashboard.palette import render_palette  # noqa: E402
from lumen.dashboard.registry import (  # noqa: E402
    DEFAULT_PAGE_SLUG,
    DEMO_PAGES,
    GUEST_PAGE,
    PAGES,
    TOOL_PAGES,
    PageDefinition,
    permission_for_page,
    validate_demo_pages,
    validate_pages,
)
from lumen.dashboard.runtime import load_repository  # noqa: E402
from lumen.dashboard.styling import (  # noqa: E402
    inject_effects,
    inject_global_styles,
    render_footer_html,
)
from lumen.dashboard.tour import render_tour, render_tour_start  # noqa: E402
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL  # noqa: E402

__all__ = ["build_navigation", "dashboard_password_matches", "main"]

_DASHBOARD_DIR = Path(__file__).resolve().parent
_APP_PAGES_DIR = _DASHBOARD_DIR / "app_pages"
_ICON_LOGO_PATH = _DASHBOARD_DIR / "assets" / "logo" / "logo-07.png"
logger = logging.getLogger(__name__)
install()


def _to_st_page(
    page: PageDefinition,
    *,
    visibility: str = "visible",
    default: bool | None = None,
) -> st.Page:
    return st.Page(
        str(_APP_PAGES_DIR / f"{page.module_name}.py"),
        title=page.title,
        icon=page.icon,
        url_path=page.slug,
        default=page.slug == DEFAULT_PAGE_SLUG if default is None else default,
        visibility=visibility,  # type: ignore[arg-type]
        help=page.purpose,
    )


def build_navigation(
    *,
    public_demo: bool | None = None,
    auth_context: AuthContext | None = None,
) -> dict[str, list[st.Page]]:
    """Return the registered page groups, hiding unauthorized or public-disabled routes."""
    if public_demo is None:
        public_demo = get_settings().is_public_demo
    if not public_demo and is_guest(auth_context):
        # Nothing else is even registered, so the address of a site page opens the trial instead.
        return {GUEST_PAGE.group: [_to_st_page(GUEST_PAGE, default=True)]}
    if not public_demo and auth_context is not None and auth_context.camera_scope is not None:
        slugs = {"live-monitoring", "events-review"} | (
            {"scheduled-reports"} if get_settings().report_schedules else set())
        return {"Camera & review": [
            _to_st_page(page, default=page.slug == "live-monitoring")
            for page in (*PAGES, *TOOL_PAGES) if page.slug in slugs
        ]}
    core_pages = [_to_st_page(page) for page in PAGES]
    allowed_tool_pages: list[st.Page] = []
    if public_demo:
        # Keep the direct route registered so a bookmarked URL receives the
        # explanatory read-only page while the write-capable nav group stays hidden.
        core_pages.extend(
            _to_st_page(page, visibility="hidden") for page in TOOL_PAGES
        )
    else:
        for page in TOOL_PAGES:
            if auth_context is None or auth_context.can(permission_for_page(page.slug)):
                allowed_tool_pages.append(_to_st_page(page))
            else:
                # Keep direct URLs registered so unauthorized direct navigation hits
                # the page's server-side RBAC check and renders 403 Access Denied.
                core_pages.append(_to_st_page(page, visibility="hidden"))
    groups: dict[str, list[st.Page]] = {"Core Operations": core_pages}
    if not public_demo and allowed_tool_pages:
        groups["Upload & Process"] = allowed_tool_pages
    groups["Demo Mode (Replay)"] = [_to_st_page(page) for page in DEMO_PAGES]
    if (
        not public_demo and auth_context is not None and auth_context.is_authenticated
        and auth_context.can(Permission.LIVE_OWN_CAMERA)
    ):
        groups[GUEST_PAGE.group] = [_to_st_page(GUEST_PAGE)]
    return groups


def is_guest(context: AuthContext | None) -> bool:
    """Whether someone may use the product trial but may not read anything about the site."""
    return context is not None and context.can(Permission.LIVE_OWN_CAMERA) and not (
        context.can(Permission.RUNS_READ) or context.can(Permission.EVENTS_READ)
    )


def _register_login_navigation() -> None:
    """Resolve the requested page for this WebSocket without running its script."""
    pages = [_to_st_page(page) for page in (*PAGES, *TOOL_PAGES, *DEMO_PAGES, GUEST_PAGE)]
    st.navigation(pages, position="hidden")


def _render_public_demo_banner() -> None:
    """Render the persistent public-demo disclosure on every route."""
    st.warning(PUBLIC_DEMO_LABEL, icon=":material/public:")
    st.caption(PUBLIC_DEMO_FOOTNOTE)


def _render_footer() -> None:
    """Render the governance notice and Brand Kit footer."""
    public_demo = get_settings().is_public_demo
    st.caption(
        "Candidate observations only. Workers are recognized only by a printed tag. No face "
        "recognition, audio, or per-person productivity metric is stored or displayed."
    )
    st.html(
        render_footer_html(
            identity=f"Lumen · v{__version__}",
            context_label="Mode",
            context_value="Public synthetic demo" if public_demo else "Local review",
        )
    )


def _quiet(name: str) -> DeltaGenerator:
    """Return a place for scripts and styles that takes no room on the page."""
    st.html(f"<style>.st-key-lumen_quiet_{name} {{ position: absolute; }}</style>")
    return st.container(key=f"lumen_quiet_{name}")


def _run_guest_page(auth_ctx: AuthContext) -> None:
    """Run the product trial by itself: no sidebar, no repository, and nothing about the site."""
    current_page = st.navigation(build_navigation(auth_context=auth_ctx), position="hidden")
    st.html("<style>[data-testid='stSidebar'], [data-testid='stExpandSidebarButton'] {display: none}</style>")
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        render_install_help()
        render_language_choice(auth_ctx)
        st.caption(f"Guest session · **{auth_ctx.display_name}**", width="content")
        if st.button("Sign out", key="lumen_dashboard_sign_out"):
            logout_dashboard_session()
            st.rerun()
    current_page.run()
    st.html(render_footer_html(
        identity=f"Lumen · v{__version__}", context_label="Mode", context_value="Product trial",
    ))


def main() -> None:
    """Configure page settings, validate page registry, and run navigation."""
    st.set_page_config(
        page_title="Lumen",
        page_icon=str(_ICON_LOGO_PATH) if _ICON_LOGO_PATH.is_file() else "L",
        layout="wide",
        initial_sidebar_state="auto",
    )

    inject_global_styles()
    inject_effects()
    with _quiet("install"):
        render_app_install()
    try:
        settings = get_settings()
    except (ValidationError, ConfigError):
        logger.exception("invalid dashboard configuration")
        st.error(
            "Lumen configuration is invalid. Set LUMEN_DEMO_MODE to 'normal' or "
            "'public' (or unset it for public mode), and set "
            "LUMEN_REQUIRE_DASHBOARD_AUTH to '0' or '1' if configured.",
            icon=":material/error:",
        )
        st.stop()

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

    reset_auth_context_for_rerun()
    auth_ctx = enforce_dashboard_auth(settings, on_login_required=_register_login_navigation)

    public_demo = settings.is_public_demo
    if not public_demo:
        set_language(chosen_language(auth_ctx))
        with _quiet("direction"):
            render_direction(arabic_font())
    if not public_demo and is_guest(auth_ctx):
        _run_guest_page(auth_ctx)
        return
    if public_demo:
        _render_public_demo_banner()

    groups = build_navigation(public_demo=public_demo, auth_context=auth_ctx)
    current_page = st.navigation(groups, position="sidebar", expanded=True)
    if not public_demo:
        titles = {page.title for pages in groups.values() for page in pages if page.visibility == "visible"}
        menu = [page for page in (*PAGES, *TOOL_PAGES, *DEMO_PAGES, GUEST_PAGE) if page.title in titles]
        render_palette(auth_ctx, menu)
        render_tour(auth_ctx, menu, next((page.slug for page in menu if page.title == current_page.title), ""))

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
        if not public_demo:
            render_tour_start(auth_ctx, menu)
            render_language_choice(auth_ctx)
        render_install_help()
        if auth_ctx.is_authenticated:
            st.divider()
            st.caption(
                f"Signed in as **{auth_ctx.display_name}** (`{auth_ctx.role.value}`)"
            )
            if st.button("Sign out", key="lumen_dashboard_sign_out"):
                logout_dashboard_session()
                st.rerun()

    current_page.run()
    _render_footer()


if __name__ == "__main__":
    main()
