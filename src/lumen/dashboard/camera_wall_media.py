"""Serve only Camera Wall run video through the dashboard's authenticated origin."""

from __future__ import annotations

import hmac
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import monotonic

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from lumen.auth.rbac import Permission
from lumen.auth.service import AuthConfigError, AuthenticationError
from lumen.auth.tokens import hash_token
from lumen.config import get_settings
from lumen.dashboard.auth import get_dashboard_auth_service
from lumen.dashboard.runtime import load_repository
from lumen.storage.repository import StoredRun
from lumen.storage.secure_files import (
    PRIVATE_MEDIA_HEADERS,
    PrivateMediaResponse,
)

_PREFIX = "/_lumen/camera-wall"
_COOKIE = "lumen_camera_wall"
_MAX_GRANTS = 4096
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
    if settings.is_public_demo or settings.privacy_locked or path is None or settings.is_raw_upload_path(path):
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
    if settings.is_public_demo or settings.privacy_locked:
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
    status = media_session_status(
        grant.session_token, camera_id=run.manifest.camera_id if run else None,
    )
    if status != 204:
        return Response(status_code=status, headers=PRIVATE_MEDIA_HEADERS)
    if (
        run is None or _video_path(run, settings.output_dir) != grant.path
        or settings.is_raw_upload_path(grant.path)
    ):
        return Response(status_code=404, headers=PRIVATE_MEDIA_HEADERS)
    if request.method == "POST":
        return media_cookie(request, _COOKIE, proof)
    return PrivateMediaResponse(grant.path, "video/mp4")


def enable_wall_media_route() -> Route:
    """Mount the media route in the normal dashboard's Streamlit app."""
    global _route_enabled
    _route_enabled = True
    return Route(f"{_PREFIX}/{{grant_id}}", serve_wall_media, methods=["GET", "POST"])
