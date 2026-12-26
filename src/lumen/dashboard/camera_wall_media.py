"""Serve only Camera Wall run video through the dashboard's authenticated origin."""

from __future__ import annotations

import hmac
import os
import re
import secrets
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import monotonic

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from lumen.auth.rbac import Permission
from lumen.auth.service import AuthConfigError, AuthenticationError
from lumen.auth.tokens import hash_token
from lumen.config import get_settings
from lumen.dashboard.auth import get_dashboard_auth_service
from lumen.dashboard.runtime import load_repository
from lumen.storage.repository import StoredRun

_PREFIX = "/_lumen/camera-wall"
_COOKIE = "lumen_camera_wall"
PRIVATE_MEDIA_HEADERS = {
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}
_MAX_GRANTS = 4096
#: A long download is checked again this often, so it ends soon after access is taken away.
RECHECK_SECONDS = 10.0
_PROOF_KEY = secrets.token_bytes(32)


@dataclass(frozen=True, slots=True)
class _Grant:
    run_id: str
    path: Path
    session_token: str
    expires_at: float


_grants: dict[str, _Grant] = {}
_lock = Lock()
_route_enabled = False


def _video_path(run: StoredRun, allowed_root: Path) -> Path | None:
    relative = run.manifest.outputs.get("annotated_video")
    if not relative or relative.startswith("/") or any(c in relative for c in ("\x00", "\\", ":")):
        return None
    filename = Path(relative)
    if filename.is_absolute() or ".." in filename.parts or filename.suffix.lower() != ".mp4":
        return None
    try:
        root = run.output_dir
        allowed_root = allowed_root.resolve()
        if ".." not in root.parts and root != allowed_root and root.is_relative_to(allowed_root):
            return root / filename
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def issue_wall_media(run: StoredRun, session_token: str) -> tuple[str, str] | None:
    """Return a URL and a separate proof for one tile rendered in a verified session."""
    if not _route_enabled:
        return None
    settings = get_settings()
    path = _video_path(run, settings.output_dir)
    if settings.is_public_demo or path is None:
        return None
    run_id = run.manifest.run_id
    # Keep the same path and cookie across reruns of the same authenticated tile.
    message = b"\0".join((session_token.encode(), run_id.encode(), os.fsencode(path)))
    proof = hmac.digest(_PROOF_KEY, message, "sha256").hex()
    grant_id = hash_token(proof)
    grant = _Grant(run_id, path, session_token, monotonic() + settings.session_ttl_seconds)
    with _lock:
        _grants.pop(grant_id, None)
        if len(_grants) >= _MAX_GRANTS:
            _grants.pop(next(iter(_grants)))
        _grants[grant_id] = grant
    return f"{_PREFIX}/{grant_id}", proof


def _open_media_file(path: Path) -> tuple[int, os.stat_result]:
    """Pin the file without following links, including links swapped in during a request."""
    if os.name == "nt":
        return _open_windows_media(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
    finally:
        os.close(directory)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            raise FileNotFoundError(path)
        return fd, info
    except BaseException:
        os.close(fd)
        raise


def _open_windows_media(path: Path) -> tuple[int, os.stat_result]:
    """Check the resolved Windows handle and serve bytes from that same handle."""
    import msvcrt

    from lumen.storage.windows_paths import handle_matches_path

    fd = os.open(path, os.O_RDONLY | os.O_BINARY)
    try:
        info = os.fstat(fd)
        if (not handle_matches_path(msvcrt.get_osfhandle(fd), path)
                or not stat.S_ISREG(info.st_mode) or info.st_size == 0):
            raise FileNotFoundError(path)
        return fd, info
    except BaseException:
        os.close(fd)
        raise


def _windows_media_response(fd: int, size: int, scope: Scope, media_type: str) -> Response:
    request = Request(scope)
    headers = {**PRIVATE_MEDIA_HEADERS, "Accept-Ranges": "bytes"}
    range_header = request.headers.get("range")
    first, stop, status = 0, size, 200
    if range_header and not request.headers.get("if-range"):
        match = re.fullmatch(r"bytes=(\d{0,19})-(\d{0,19})", range_header)
        if match is None or not (match[1] or match[2]):
            return Response(status_code=400, headers=headers)
        if match[1]:
            first = int(match[1])
            stop = min(size, int(match[2]) + 1) if match[2] else size
        else:
            first = max(0, size - int(match[2]))
        if first >= stop:
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
        status = 206
        headers["Content-Range"] = f"bytes {first}-{stop - 1}/{size}"
    headers["Content-Length"] = str(stop - first)
    if request.method == "HEAD":
        return Response(status_code=status, headers=headers, media_type=media_type)

    def blocks():
        os.lseek(fd, first, os.SEEK_SET)
        remaining = stop - first
        while remaining and (data := os.read(fd, min(remaining, 65536))):
            yield data
            remaining -= len(data)

    return StreamingResponse(blocks(), status_code=status, headers=headers, media_type=media_type)


class PrivateMediaResponse(Response):
    """Send one private file, and stop part-way when ``authorize`` no longer returns 204."""

    def __init__(self, path: Path, media_type: str, authorize: Callable[[], int]) -> None:
        super().__init__()
        self.path = path
        self.media_type = media_type
        self.authorize = authorize

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            fd, info = await run_in_threadpool(_open_media_file, self.path)
        except OSError:
            await Response(status_code=404, headers=PRIVATE_MEDIA_HEADERS)(scope, receive, send)
            return
        check_at = monotonic() + RECHECK_SECONDS
        ended = False

        async def send_checked(message: Message) -> None:
            nonlocal check_at, ended
            if message["type"] == "http.response.body" and monotonic() >= check_at:
                if await run_in_threadpool(self.authorize) != 204:
                    ended = True
                    raise PermissionError("media access ended")
                check_at = monotonic() + RECHECK_SECONDS
            await send(message)

        try:
            if os.name == "nt":
                response = _windows_media_response(fd, info.st_size, scope, self.media_type)
            else:
                response = FileResponse(
                    f"/proc/self/fd/{fd}", stat_result=info,
                    media_type=self.media_type, headers=PRIVATE_MEDIA_HEADERS,
                )
            await response(scope, receive, send_checked)
        except BaseException:
            # Returning early makes the server close the connection without the rest of the file.
            if not ended:
                raise
        finally:
            os.close(fd)


def read_media_proof(request: Request, cookie: str) -> str | None:
    """Read the separate proof and compare it to the public grant ID."""
    if request.method == "POST":
        scheme, _, proof = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer":
            return None
    else:
        proof = request.cookies.get(cookie, "")
    if len(proof) != 64 or not secrets.compare_digest(
        hash_token(proof).encode(), request.path_params["grant_id"].encode()
    ):
        return None
    return proof


def media_session_status(
    session_token: str, permission: Permission | None = Permission.RUNS_READ,
    *, camera_id: str | None = None, check_camera: bool = True,
) -> int:
    """Check the current session and permission, including after a grant was issued."""
    auth = get_dashboard_auth_service(get_settings())
    if auth is None:
        return 401
    try:
        context = auth.validate_session_token(session_token)
    except (AuthenticationError, AuthConfigError):
        return 401
    if permission is not None and not context.can(permission):
        return 403
    return 204 if not check_camera or context.can_access_camera(camera_id) else 403


def media_cookie(request: Request, name: str, proof: str) -> Response:
    response = Response(status_code=204, headers=PRIVATE_MEDIA_HEADERS)
    response.set_cookie(
        name, proof, path=request.url.path, secure=True, httponly=True, samesite="strict"
    )
    return response


def serve_wall_media(request: Request) -> Response:
    """Exchange a tile proof for an HTTP-only cookie, or deliver the authorized video."""
    settings = get_settings()
    if settings.is_public_demo:
        return Response(status_code=404, headers=PRIVATE_MEDIA_HEADERS)

    grant_id = request.path_params["grant_id"]
    proof = read_media_proof(request, _COOKIE)
    if proof is None:
        return Response(status_code=401, headers=PRIVATE_MEDIA_HEADERS)

    with _lock:
        grant = _grants.get(grant_id)
        if grant is not None and grant.expires_at <= monotonic():
            del _grants[grant_id]
            grant = None
    if grant is None:
        return Response(status_code=401, headers=PRIVATE_MEDIA_HEADERS)
    run = load_repository().get_run(grant.run_id)
    camera_id = run.manifest.camera_id if run else None

    def authorize() -> int:
        return media_session_status(grant.session_token, camera_id=camera_id)

    status = authorize()
    if status != 204:
        return Response(status_code=status, headers=PRIVATE_MEDIA_HEADERS)
    if run is None or _video_path(run, settings.output_dir) != grant.path:
        return Response(status_code=404, headers=PRIVATE_MEDIA_HEADERS)
    if request.method == "POST":
        return media_cookie(request, _COOKIE, proof)
    return PrivateMediaResponse(grant.path, "video/mp4", authorize)


def enable_wall_media_route() -> Route:
    """Mount the media route in the normal dashboard's Streamlit app."""
    global _route_enabled
    _route_enabled = True
    return Route(f"{_PREFIX}/{{grant_id}}", serve_wall_media, methods=["GET", "POST"])
