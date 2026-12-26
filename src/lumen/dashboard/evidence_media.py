"""Serve private dashboard evidence through a session-checked same-origin route."""

from __future__ import annotations

import hmac
import html
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic

import streamlit as st
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from lumen.auth.rbac import Permission
from lumen.auth.tokens import hash_token
from lumen.config import get_settings
from lumen.dashboard.auth import current_dashboard_session_token
from lumen.dashboard.camera_wall_media import (
    PRIVATE_MEDIA_HEADERS,
    PrivateMediaResponse,
    media_cookie,
    media_session_status,
    read_media_proof,
)

_PREFIX = "/_lumen/evidence"
_COOKIE = "lumen_evidence"
_PROOF_KEY = secrets.token_bytes(32)
_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}
_lock = Lock()
_enabled = False


@dataclass(frozen=True)
class _Asset:
    path: Path
    media_type: str
    permission: Permission
    camera_id: str | None = None


@dataclass
class _Grant:
    session_token: str
    expires_at: float
    assets: dict[str, _Asset] = field(default_factory=dict)


_grants: dict[str, _Grant] = {}


def _issue_asset(asset: _Asset, session_token: str) -> tuple[str, str, str] | None:
    if not _enabled or not asset.path.is_absolute() or ".." in asset.path.parts:
        return None
    proof = hmac.digest(_PROOF_KEY, session_token.encode(), "sha256").hex()
    grant_id = hash_token(proof)
    asset_id = hmac.digest(
        _PROOF_KEY,
        b"\0".join((
            grant_id.encode(), asset.permission.encode(), (asset.camera_id or "").encode(),
            os.fsencode(asset.path),
        )),
        "sha256",
    ).hex()
    now = monotonic()
    with _lock:
        grant = _grants.pop(grant_id, None)
        if grant is None or grant.expires_at <= now:
            if len(_grants) >= 1024:
                _grants.pop(next(iter(_grants)))
            grant = _Grant(session_token, now + get_settings().session_ttl_seconds)
        _grants[grant_id] = grant
        grant.assets.pop(asset_id, None)
        if len(grant.assets) >= 512:
            grant.assets.pop(next(iter(grant.assets)))
        grant.assets[asset_id] = asset
    exchange = f"{_PREFIX}/{grant_id}"
    return exchange, f"{exchange}/{asset_id}", proof


def _serve_evidence(request: Request) -> Response:
    if get_settings().is_public_demo:
        return Response(status_code=404, headers=PRIVATE_MEDIA_HEADERS)
    proof = read_media_proof(request, _COOKIE)
    if proof is None:
        return Response(status_code=401, headers=PRIVATE_MEDIA_HEADERS)
    grant_id = request.path_params["grant_id"]
    with _lock:
        grant = _grants.get(grant_id)
        if grant is None or grant.expires_at <= monotonic():
            _grants.pop(grant_id, None)
            return Response(status_code=401, headers=PRIVATE_MEDIA_HEADERS)
        asset = grant.assets.get(request.path_params.get("asset_id", ""))
        permissions = {item.permission for item in grant.assets.values()}

    def authorize() -> int:
        if asset is not None:
            return media_session_status(
                grant.session_token, asset.permission, camera_id=asset.camera_id
            )
        # The cookie only proves who is asking. It needs the permission of at least one asset, and
        # each asset then checks its own permission and camera.
        return min(
            (media_session_status(grant.session_token, item, check_camera=False)
             for item in permissions), default=403,
        )

    status = authorize()
    if status != 204:
        return Response(status_code=status, headers=PRIVATE_MEDIA_HEADERS)
    if request.method == "POST":
        return media_cookie(request, _COOKIE, proof)
    if asset is None:
        return Response(status_code=404, headers=PRIVATE_MEDIA_HEADERS)
    return PrivateMediaResponse(asset.path, asset.media_type, authorize)


class RetiredEvidenceVideoMiddleware:
    """Block the old private video URLs before Streamlit's built-in media handler."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"].removeprefix(scope.get("root_path", ""))
            if (
                path.startswith("/media/")
                and path.endswith(".mp4")
                and not get_settings().is_public_demo
            ):
                await Response(status_code=401, headers=PRIVATE_MEDIA_HEADERS)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def evidence_media_routes() -> list[Route]:
    """Install the evidence session exchange and authenticated asset handler."""
    global _enabled
    if get_settings().is_public_demo:
        return []
    _enabled = True
    return [
        Route(f"{_PREFIX}/{{grant_id}}", _serve_evidence, methods=["POST"]),
        Route(f"{_PREFIX}/{{grant_id}}/{{asset_id}}", _serve_evidence, methods=["GET", "HEAD"]),
    ]


def issue_evidence(path: Path, *, permission: Permission, camera_id: str | None) -> tuple[str, str, str] | None:
    """Return the exchange address, the address, and the proof of one private file for this session."""
    media_type, session_token = _MEDIA_TYPES.get(path.suffix.lower()), current_dashboard_session_token()
    if media_type is None or not session_token or get_settings().is_public_demo:
        return None
    return _issue_asset(_Asset(path, media_type, permission, camera_id), session_token)


def render_evidence_media(
    path: Path, *, alt: str, permission: Permission = Permission.EVENTS_READ,
    camera_id: str | None = None,
) -> None:
    """Render a validated run artifact without publishing private bytes to Streamlit media."""
    settings = get_settings()
    media_type = _MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        return
    is_video = media_type.startswith("video/")
    if settings.is_public_demo:
        media_root = settings.public_demo_paths.output_dir.resolve()
        if path.resolve().is_relative_to(media_root):
            if is_video:
                st.video(str(path), alt=alt)
            else:
                st.image(str(path), alt=alt)
        return

    session_token = current_dashboard_session_token()
    grant = (
        _issue_asset(_Asset(path, media_type, permission, camera_id), session_token)
        if session_token else None
    )
    if grant is None:
        st.caption("Sign in with a Lumen account to view this evidence.")
        return
    exchange, url, proof = grant
    label = html.escape(alt, quote=True)
    element = (
        f'<video controls playsinline preload="metadata" aria-label="{label}" style="width:100%"></video>'
        if is_video
        else f'<img alt="{label}" style="max-width:100%">'
    )
    # Only server-generated hex values enter the script. Escape user-facing text separately.
    st.html(
        f"""
        <div data-evidence="{url}">{element}<p role="status" hidden></p></div>
        <script>
        (() => {{
            const item = document.querySelector('[data-evidence="{url}"]:not([data-loaded])');
            if (!item) return;
            item.dataset.loaded = "true";
            fetch("{exchange}", {{
                method: "POST", credentials: "same-origin",
                headers: {{ Authorization: "Bearer {proof}" }}
            }}).then(response => {{
                if (response.status !== 204) throw new Error();
                item.firstElementChild.src = "{url}";
            }}).catch(() => {{
                const status = item.querySelector('[role="status"]');
                status.textContent = "Evidence playback is unavailable.";
                status.hidden = false;
            }});
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )
