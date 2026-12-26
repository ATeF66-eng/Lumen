"""Stream the local camera to authorized browsers without rerunning the Streamlit page."""

from __future__ import annotations

import base64
import hmac
import secrets
from collections.abc import AsyncIterator
from dataclasses import dataclass
from html import escape
from pathlib import Path
from threading import Lock
from time import monotonic

import anyio
import streamlit as st
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

from lumen.auth.rbac import Permission
from lumen.auth.tokens import hash_token
from lumen.config import get_settings
from lumen.dashboard.camera_wall_media import media_cookie, media_session_status, read_media_proof
from lumen.dashboard.usb_session import CameraSession
from lumen.live_stream import BOUNDARY, CONTENT_TYPE, MEDIA_HEADERS

_PREFIX = "/_lumen/usb-camera"
_COOKIE = "lumen_usb_camera"
_PROOF_KEY = secrets.token_bytes(32)
_AUTH_INTERVAL_SECONDS = 10
_PLAYER = Path(__file__).parent / "assets" / "live-camera.js"
_lock = Lock()
_enabled = False
_slots = anyio.Semaphore(8)


@dataclass(frozen=True)
class _Grant:
    session_token: str
    expires_at: float
    camera: CameraSession


_grants: dict[str, _Grant] = {}


def issue_usb_media(session_token: str, camera: CameraSession) -> tuple[str, str] | None:
    """Return a stable URL and separate proof for one signed-in dashboard session."""
    settings = get_settings()
    if not _enabled or settings.is_public_demo or not settings.dashboard_usb_camera:
        return None
    proof = hmac.digest(_PROOF_KEY, session_token.encode(), "sha256").hex()
    grant_id = hash_token(proof)
    with _lock:
        _grants.pop(grant_id, None)
        if len(_grants) >= 256:
            _grants.pop(next(iter(_grants)))
        _grants[grant_id] = _Grant(
            session_token, monotonic() + settings.session_ttl_seconds, camera
        )
    return f"{_PREFIX}/{grant_id}", proof


def render_live_player(grant: tuple[str, str]) -> None:
    """Mount the shared MJPEG player for an authorized stream."""
    path, proof = map(escape, grant)
    script = _PLAYER.read_text(encoding="utf-8")
    st.html(
        f'<div id="lumen-live-camera" data-path="{path}" data-proof="{proof}">'
        '<p role="status">Connecting to live camera…</p>'
        '<p data-offline hidden>Live camera delivery is currently unavailable.</p>'
        '<canvas hidden aria-label="Live camera with Lumen detections" role="img" '
        'style="width:100%;max-height:600px;object-fit:contain;border-radius:12px"></canvas>'
        f"</div><script>{script}</script>",
        unsafe_allow_javascript=True,
    )


def _authorization(grant: _Grant) -> int:
    if grant.expires_at <= monotonic():
        return 401
    return media_session_status(
        grant.session_token, Permission.LIVE_WATCH, camera_id=grant.camera.preview.camera_id
    )


async def _stream(grant: _Grant) -> AsyncIterator[bytes]:
    frames = grant.camera.frames
    cursor = 0
    check_at = monotonic() + _AUTH_INTERVAL_SECONDS
    # A new run has its own buffer, so a stream never crosses to a different camera.
    while not frames.closed:
        if monotonic() >= check_at:
            if await anyio.to_thread.run_sync(_authorization, grant) != 204:
                return
            check_at = monotonic() + _AUTH_INTERVAL_SECONDS
        item = await anyio.to_thread.run_sync(frames.wait, cursor, 0.25, abandon_on_cancel=True)
        if item is None:
            continue
        cursor, encoded = item
        jpeg = base64.b64decode(encoded)
        yield (
            f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
            f"Content-Length: {len(jpeg)}\r\n\r\n"
        ).encode() + jpeg + b"\r\n"


class _CameraResponse(StreamingResponse):
    async def __call__(self, scope, receive, send) -> None:
        try:
            _slots.acquire_nowait()
        except anyio.WouldBlock:
            await Response(status_code=503, headers=MEDIA_HEADERS)(scope, receive, send)
            return
        try:
            await super().__call__(scope, receive, send)
        finally:
            _slots.release()


async def serve_usb_media(request: Request) -> Response:
    """Exchange the proof for an HTTP-only cookie, or stream the active camera."""
    settings = get_settings()
    if settings.is_public_demo or not settings.dashboard_usb_camera:
        return Response(status_code=404, headers=MEDIA_HEADERS)
    proof = read_media_proof(request, _COOKIE)
    if proof is None:
        return Response(status_code=401, headers=MEDIA_HEADERS)
    with _lock:
        grant = _grants.get(request.path_params["grant_id"])
    status = 401 if grant is None else await anyio.to_thread.run_sync(_authorization, grant)
    if grant is None or status != 204:
        return Response(status_code=status, headers=MEDIA_HEADERS)
    if request.method == "POST":
        return media_cookie(request, _COOKIE, proof)
    if request.method == "HEAD":
        return Response(status_code=204, headers=MEDIA_HEADERS)
    return _CameraResponse(_stream(grant), media_type=CONTENT_TYPE, headers=MEDIA_HEADERS)


def enable_usb_media_route() -> Route:
    """Mount the local camera stream in the dashboard's Streamlit app."""
    global _enabled
    _enabled = True
    return Route(f"{_PREFIX}/{{grant_id}}", serve_usb_media, methods=["GET", "POST"])
