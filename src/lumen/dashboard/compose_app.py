"""Streamlit launcher for the root-mounted, authenticated container dashboard."""

from functools import lru_cache
from pathlib import Path

import streamlit as st
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse
from starlette.routing import Route
from streamlit.file_util import get_static_dir

from lumen.dashboard.app_install import app_install_routes
from lumen.dashboard.camera_wall_media import enable_wall_media_route
from lumen.dashboard.evidence_media import RetiredEvidenceVideoMiddleware, evidence_media_routes
from lumen.dashboard.guest_camera import enable_guest_camera_route
from lumen.dashboard.live_media import enable_live_media_route
from lumen.dashboard.registry import (
    DEFAULT_PAGE_SLUG,
    DEMO_PAGES,
    GUEST_PAGE,
    PAGES,
    TOOL_PAGES,
)
from lumen.dashboard.usb_media import enable_usb_media_route

_PAGE_PATHS = tuple(
    f"/{page.slug}" for page in (*PAGES, *TOOL_PAGES, *DEMO_PAGES, GUEST_PAGE)
    if page.slug != DEFAULT_PAGE_SLUG
)


@lru_cache(maxsize=1)
def _page_shell() -> str:
    index = (Path(get_static_dir()) / "index.html").read_text(encoding="utf-8")
    # Without a host preamble, Streamlit 1.68 first uses the current page
    # pathname as its backend base. Supply the browser's same-origin root.
    preamble = "<script>window.__streamlit = {BACKEND_BASE_URL: location.origin};</script>"
    return index.replace("<head>", f"<head>{preamble}", 1)


async def _serve_page_shell(request: Request) -> HTMLResponse:
    return HTMLResponse(_page_shell(), headers={"Cache-Control": "no-cache"})


async def _redirect_bootstrap_probe(request: Request) -> RedirectResponse:
    endpoint = request.url.path.rsplit("/", 1)[-1]
    return RedirectResponse(f"/_stcore/{endpoint}", status_code=307)


app = st.App(
    Path(__file__).with_name("app.py"),
    middleware=[Middleware(RetiredEvidenceVideoMiddleware)],
    routes=[
        *app_install_routes(),
        *evidence_media_routes(),
        enable_wall_media_route(),
        enable_live_media_route(),
        enable_usb_media_route(),
        enable_guest_camera_route(),
        *(Route(path, _serve_page_shell) for path in _PAGE_PATHS),
        *(
            Route(f"{path}/_stcore/{endpoint}", _redirect_bootstrap_probe)
            for path in _PAGE_PATHS
            for endpoint in ("health", "host-config")
        ),
    ],
)
