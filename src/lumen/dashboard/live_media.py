"""Proxy only the configured live worker through the authenticated Dashboard origin."""

from __future__ import annotations

import hmac
import secrets
from dataclasses import dataclass
from threading import Lock
from time import monotonic

import anyio
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

from lumen.auth.rbac import Permission
from lumen.auth.tokens import hash_token
from lumen.config import get_settings
from lumen.dashboard.camera_wall_media import media_cookie, media_session_status, read_media_proof
from lumen.live_stream import CONTENT_TYPE, MEDIA_HEADERS

_PREFIX = "/_lumen/live"
_COOKIE = "lumen_live_stream"
_PROOF_KEY = secrets.token_bytes(32)
_lock = Lock()
_enabled = False
_slots = anyio.Semaphore(8)


@dataclass(frozen=True)
class Grant:
    session_token: str
    expires_at: float
    camera_id: str | None


_grants: dict[str, Grant] = {}


#: What somebody can do about a stop. The worker sends only these short codes. See docs/LIVE_DELIVERY.md.
DELIVERY_HINTS = {
    "not_reachable": "The server cannot be reached. Check the network and the address.",
    "server_busy": "The server is busy or has a problem. It is tried again by itself.",
    "credential_refused": "The server refuses the worker's API key. Create a new key and restart the worker.",
    "ingestion_off": "Live ingestion is off at the server, or the address is wrong.",
    "destination_changed": "The server address changed. Older recordings are not sent to the new one.",
    "queue_full": "The queue is full. New observations are not kept until older ones are delivered.",
    "disk_full": "The camera computer has almost no free disk space. New observations are not kept.",
    "damaged": "A queued recording cannot be read. See the worker's log.",
}


def live_delivery_health() -> str | None:
    """Read the configured worker's delivery status over its private authenticated route."""
    settings = get_settings()
    token = settings.live_stream_upstream_token
    if live_media_configuration_issue() or token is None:
        return None
    import httpx2 as httpx

    try:
        upstream = httpx.URL(settings.live_stream_upstream_url)
        if upstream.scheme not in {"http", "https"} or not upstream.host or upstream.userinfo:
            return None
        route = upstream.copy_with(path="/delivery", query=None, fragment=None)
        with httpx.Client(timeout=1.0, trust_env=False) as client:
            response = client.get(route, headers={
                "Authorization": f"Bearer {token.get_secret_value()}",
            })
        response.raise_for_status()
        data = response.json()
        count = data.get("pending")
        state = data.get("delivery")
        if state in {"ready", "retrying", "disabled"} and type(count) is int and count >= 0:
            parts = [f"Alert delivery {state} · {count} queued"]
            if hint := DELIVERY_HINTS.get(data.get("reason")):
                parts.append(hint)
            for name, text in (("set_aside", "set aside"), ("expired", "expired"), ("not_queued", "not queued")):
                if type(data.get(name)) is int and data[name] > 0:
                    parts.append(f"{data[name]} {text}")
            return " · ".join(parts)
    except (httpx.HTTPError, ValueError, AttributeError):
        return "Alert delivery status unavailable"
    return None


def live_media_configuration_issue() -> str | None:
    """Describe a configuration problem without disclosing connection details."""
    settings = get_settings()
    if settings.is_public_demo or not settings.dashboard_live_stream_enabled:
        return "Live AI Camera is disabled in this environment."
    missing = []
    if not settings.live_stream_upstream_url:
        missing.append("worker address")
    if not settings.live_stream_upstream_token or not settings.live_stream_upstream_token.get_secret_value():
        missing.append("worker credential")
    if missing:
        return f"Live AI Camera needs the configured {' and '.join(missing)}."
    return None


def issue_live_media(session_token: str) -> tuple[str, str] | None:
    settings = get_settings()
    if not _enabled or live_media_configuration_issue():
        return None
    proof = hmac.digest(_PROOF_KEY, session_token.encode(), "sha256").hex()
    grant_id = hash_token(proof)
    with _lock:
        _grants.pop(grant_id, None)
        if len(_grants) >= 256:
            _grants.pop(next(iter(_grants)))
        _grants[grant_id] = Grant(
            session_token, monotonic() + settings.session_ttl_seconds, settings.live_stream_camera_id,
        )
    return f"{_PREFIX}/{grant_id}", proof


def _authorization(grant: Grant | None) -> int:
    if grant is None or grant.expires_at <= monotonic():
        return 401
    return media_session_status(
        grant.session_token, permission=Permission.LIVE_WATCH, camera_id=grant.camera_id
    )


async def serve_live_media(request: Request) -> Response:
    settings = get_settings()
    token = settings.live_stream_upstream_token
    if live_media_configuration_issue() or token is None:
        return Response(status_code=404, headers=MEDIA_HEADERS)
    proof = read_media_proof(request, _COOKIE)
    if proof is None:
        return Response(status_code=401, headers=MEDIA_HEADERS)
    with _lock:
        grant = _grants.get(request.path_params["grant_id"])
    status = await anyio.to_thread.run_sync(_authorization, grant)
    if status != 204:
        return Response(status_code=status, headers=MEDIA_HEADERS)
    assert grant is not None
    if request.method == "POST":
        return media_cookie(request, _COOKIE, proof)

    if request.method == "HEAD":
        return Response(status_code=204, headers=MEDIA_HEADERS)

    import httpx2 as httpx

    try:
        url = httpx.URL(settings.live_stream_upstream_url)
    except httpx.InvalidURL:
        return Response(status_code=503, headers=MEDIA_HEADERS)
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo:
        return Response(status_code=503, headers=MEDIA_HEADERS)
    try:
        _slots.acquire_nowait()
    except anyio.WouldBlock:
        return Response(status_code=503, headers=MEDIA_HEADERS)

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(5.0, connect=2.0), trust_env=False,
        headers={"Authorization": f"Bearer {token.get_secret_value()}"},
    )
    async def open_upstream() -> httpx.Response:
        response = await client.send(client.build_request("GET", url), stream=True)
        if response.status_code == 200 and response.headers.get("content-type") == CONTENT_TYPE:
            return response
        with anyio.CancelScope(shield=True):
            await response.aclose()
        raise httpx.RemoteProtocolError("unexpected live stream response")

    try:
        upstream = await open_upstream()
    except BaseException as exc:
        try:
            with anyio.CancelScope(shield=True):
                await client.aclose()
        finally:
            _slots.release()
        if isinstance(exc, httpx.HTTPError):
            return Response(status_code=502, headers=MEDIA_HEADERS)
        raise

    async def stream():
        # A browser can retain its last MJPEG image when a response ends and never
        # emit an error. Reconnect the upstream while keeping the browser stream open.
        active: httpx.Response | None = upstream
        check_at = monotonic() + 10
        while True:
            if active is not None:
                try:
                    async for chunk in active.aiter_raw():
                        if monotonic() >= check_at:
                            if await anyio.to_thread.run_sync(_authorization, grant) != 204:
                                return
                            check_at = monotonic() + 10
                        yield chunk
                except httpx.HTTPError:
                    pass
                finally:
                    with anyio.CancelScope(shield=True):
                        await active.aclose()
            if await anyio.to_thread.run_sync(_authorization, grant) != 204:
                return
            await anyio.sleep(0.5)
            try:
                active = await open_upstream()
            except httpx.HTTPError:
                active = None

    chunks = stream()

    class ProxyResponse(StreamingResponse):
        async def __call__(self, scope, receive, send) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                try:
                    with anyio.CancelScope(shield=True):
                        await chunks.aclose()
                        await upstream.aclose()
                        await client.aclose()
                finally:
                    _slots.release()

    return ProxyResponse(chunks, media_type=CONTENT_TYPE, headers=MEDIA_HEADERS)


def enable_live_media_route() -> Route:
    global _enabled
    _enabled = True
    return Route(f"{_PREFIX}/{{grant_id}}", serve_live_media, methods=["GET", "POST"])
