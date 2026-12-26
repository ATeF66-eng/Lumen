"""Let people install Lumen on a phone or computer, and say clearly when there is no connection.

The service worker keeps only public files of this folder: one neutral page for "no connection" and the icons. Everything else,
above all the dashboard, its data, and all pictures, always comes from the server and is never kept.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import streamlit as st
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from lumen.config import get_settings
from lumen.dashboard.registry import DEMO_PAGES, GUEST_PAGE, PAGES, TOOL_PAGES
from lumen.dashboard.theme import DARK_COLORS, LIGHT_COLORS

_FOLDER = Path(__file__).parent / "assets" / "app"
_PREFIX = "/_lumen/app"
_ICONS = ("icon-192.png", "icon-512.png", "icon-maskable-512.png", "apple-touch-icon.png")
#: The font of the reports. It has Arabic letters, which the font of the dashboard does not have.
_FONT = Path(__file__).parents[1] / "reporting" / "fonts" / "Cairo-Regular.ttf"
_PUBLIC = {"X-Content-Type-Options": "nosniff"}
_enabled = False


@lru_cache(maxsize=1)
def version() -> str:
    """Return a name that changes with any of the public files, so a new Lumen never uses old ones."""
    digest = hashlib.sha256()
    for path in sorted(_FOLDER.iterdir()):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:12]


def _asset(name: str) -> str:
    return f"{_PREFIX}/{version()}/{name}"


def manifest() -> dict[str, object]:
    """Describe the installed app. It opens the start page, where everybody has to sign in as always."""
    return {
        "id": "/", "name": "Lumen", "short_name": "Lumen", "start_url": "/", "scope": "/", "display": "standalone",
        "description": "Review safety observations from your own cameras.", "lang": "en",
        "background_color": DARK_COLORS["background"], "theme_color": DARK_COLORS["background"],
        "icons": [
            {"src": _asset("icon-192.png"), "sizes": "192x192", "type": "image/png", "purpose": "any"},
            {"src": _asset("icon-512.png"), "sizes": "512x512", "type": "image/png", "purpose": "any"},
            {"src": _asset("icon-maskable-512.png"), "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        ],
    }


def service_worker(active: bool) -> str:
    """Return the worker with its short list of files, or one that removes itself and everything it kept."""
    pages = ["/", *(f"/{page.slug}" for page in (*PAGES, *TOOL_PAGES, *DEMO_PAGES, GUEST_PAGE))]
    config = {
        "active": active, "cache": f"lumen-app-{version()}", "offline": _asset("offline.html"),
        "files": [_asset(name) for name in ("offline.html", "icon-192.png")], "pages": pages}
    return f"const CONFIG = {json.dumps(config)};\n{(_FOLDER / 'worker.js').read_text(encoding='utf-8')}"


def _serve(request: Request) -> Response:
    settings = get_settings()
    name = request.path_params.get("name", "")
    if name == "worker.js":
        # Browsers ask for this file again by themselves. That is how a switched-off worker gets removed everywhere.
        return Response(service_worker(settings.app_install), media_type="text/javascript", headers={
            **_PUBLIC, "Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})
    if not settings.app_install:
        return Response(status_code=404, headers=_PUBLIC)
    if name == "manifest.webmanifest":
        return Response(json.dumps(manifest()), media_type="application/manifest+json", headers={**_PUBLIC, "Cache-Control": "no-cache"})
    if request.path_params.get("version") == version() and name in {*_ICONS, "offline.html"}:
        kind = "text/html; charset=utf-8" if name.endswith(".html") else "image/png"
        return Response((_FOLDER / name).read_bytes(), media_type=kind, headers={
            **_PUBLIC, "Cache-Control": "public, max-age=31536000, immutable"})
    return Response(status_code=404, headers=_PUBLIC)


def _serve_font(_request: Request) -> Response:
    return Response(_FONT.read_bytes(), media_type="font/ttf", headers={**_PUBLIC, "Cache-Control": "public, max-age=31536000, immutable"})


def arabic_font() -> str | None:
    """Return the address of the font for Arabic, or ``None`` where the launcher does not serve it."""
    return f"{_PREFIX}/font/{_font_version()}.ttf" if _enabled else None


@lru_cache(maxsize=1)
def _font_version() -> str:
    return hashlib.sha256(_FONT.read_bytes()).hexdigest()[:12]


def app_install_routes() -> list[Route]:
    """Serve the public files. Only the full launcher does this, so a plain ``streamlit run`` has no installed app."""
    global _enabled
    _enabled = True
    return [
        Route(f"{_PREFIX}/font/{_font_version()}.ttf", _serve_font, methods=["GET"]),
        Route(f"{_PREFIX}/{{name}}", _serve, methods=["GET"]),
        Route(f"{_PREFIX}/{{version}}/{{name}}", _serve, methods=["GET"]),
    ]


def render_app_install() -> None:
    """Add the manifest, the worker, and the notice for a lost connection to the page. It works before signing in, too."""
    if not _enabled:
        return
    config = json.dumps({
        "active": get_settings().app_install, "worker": f"{_PREFIX}/worker.js", "manifest": f"{_PREFIX}/manifest.webmanifest",
        "touch": _asset("apple-touch-icon.png"), "light": LIGHT_COLORS["background"], "dark": DARK_COLORS["background"]})
    script = (_FOLDER / "install.js").read_text(encoding="utf-8")
    st.html(f"<script>window.lumenInstallConfig = {config};\n{script}</script>", unsafe_allow_javascript=True)


def render_install_help() -> None:
    """Draw the place for the install button in the sidebar. The script shows it only where installing is possible."""
    if _enabled and get_settings().app_install:
        st.html(
            '<div data-lumen-install hidden><button type="button" style="min-height:40px;padding:0 16px;cursor:pointer;'
            'border:1px solid var(--lumen-line);border-radius:20px;background:var(--lumen-surface);color:var(--lumen-ink)">'
            "Install Lumen</button><p hidden></p></div>")


__all__ = ["app_install_routes", "arabic_font", "manifest", "render_app_install", "render_install_help", "service_worker", "version"]
