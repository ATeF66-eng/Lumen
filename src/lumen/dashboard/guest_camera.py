"""The visitor camera's web address: turns, the waiting line, and the exchange of pictures.

Signed-in people run detection on the camera of their own device. The browser sends small pictures and
gets them back with the detections drawn in. Only that browser receives them, and nothing is stored.

Every request is a POST with a proof bound to the signed-in session. The browser limits itself, but
nothing here relies on that. :mod:`guest_sessions` decides who may start, :mod:`guest_runtime` runs
detection in other processes, and pictures are never decoded in this process.
"""

from __future__ import annotations

import atexit
import hmac
import json
import logging
import secrets
from collections import Counter, deque
from dataclasses import dataclass, field
from html import escape
from math import ceil
from pathlib import Path
from statistics import median
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any

import anyio
import streamlit as st
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.auth.tokens import hash_token
from lumen.config import get_settings
from lumen.dashboard import inference_resources as resources
from lumen.dashboard.camera_wall_media import (
    PRIVATE_MEDIA_HEADERS,
    media_session_status,
    read_media_proof,
)
from lumen.dashboard.guest_protocol import JPEG_QUALITY, jpeg_size
from lumen.dashboard.guest_runtime import GuestCamera, GuestRuntime, TurnMetrics
from lumen.dashboard.guest_sessions import Blocked, GuestDesk, Phase, RateLimits, Turn, View
from lumen.dashboard.guest_settings import GuestChoices, load_choices, save_choices
from lumen.dashboard.model_training import running_job

logger = logging.getLogger(__name__)
_PREFIX = "/_lumen/guest-camera"
_PROOF_KEY = secrets.token_bytes(32)
_ASSETS = Path(__file__).parent / "assets"
#: Access is checked again this often. A signed-out visitor loses detection within this time.
_AUTH_INTERVAL_SECONDS = 10.0
_BODY_SECONDS = 10.0
_RESULT_WAIT_SECONDS = 0.3
#: Process starts per minute for everybody together.
_STARTS_PER_MINUTE = 10
_enabled = False
_lock = Lock()
# Visitors wait in their own threads, so they never use up the ones the dashboard needs.
_threads = anyio.CapacityLimiter(24)


class StartRefused(RuntimeError):
    """Detection cannot start at this moment. The text is for administrators."""

    def __init__(self, message: str, retry_after: float = 5.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class _Grant:
    session_token: str
    #: The account. Two tabs or devices of one account share one place.
    user: str
    expires_at: float
    checked_at: float = field(default=float("-inf"))


class GuestService:
    """Everything visitors share in this dashboard process."""

    def __init__(self) -> None:
        settings = get_settings()
        self._choices: GuestChoices | None = None
        self.runtime = GuestRuntime(
            places=max(1, settings.guest_cameras),
            shared_idle_seconds=settings.guest_shared_idle_seconds,
        )
        self.desk = GuestDesk(
            capacity=lambda: get_settings().guest_cameras,
            choices=self.choices,
            blocked=self._blocked,
            room=self._room,
            queue_timeout=lambda: get_settings().guest_queue_timeout_seconds,
            idle_seconds=lambda: get_settings().guest_idle_seconds,
        )
        self.limits = RateLimits()
        self.in_flight: Counter[str] = Counter()
        self.recent: deque[TurnMetrics] = deque(maxlen=50)
        self.memory_problem = ""
        self._room_checked = (float("-inf"), True)
        self._closed = Event()

    def choices(self) -> GuestChoices:
        if self._choices is None:
            self._choices = load_choices(get_settings())
        return self._choices

    def change(self, choices: GuestChoices) -> None:
        """Save an administrator's choices and use them now. Running turns keep their end."""
        save_choices(get_settings(), choices)
        self._choices = choices
        self.runtime.retry_shared()
        self.desk.tick()

    def _blocked(self) -> Blocked | None:
        if running_job() is not None:
            return Blocked.TRAINING
        if not self.choices().during_live and resources.live_running():
            return Blocked.LIVE
        return None

    def _room(self) -> bool:
        if self.choices().inference_mode == "shared" and self.runtime.shared_loaded:
            return True
        checked, answer = self._room_checked
        if monotonic() - checked > 3:
            settings = get_settings()
            self.memory_problem = resources.missing_memory(
                settings.guest_min_free_memory_mb, settings.guest_min_free_gpu_mb
            ) or ""
            answer = not self.memory_problem
            self._room_checked = monotonic(), answer
        return answer

    def begin(self, user: str) -> Turn | None:
        """Start detection for someone with a reservation."""
        # With the gate held, neither training nor live monitoring can start in between.
        with resources.gate:
            return self.desk.begin(user, self._start)

    def _start(self) -> GuestCamera:
        wait = self.limits.take("", "process", _STARTS_PER_MINUTE / 60, _STARTS_PER_MINUTE)
        if wait:
            raise StartRefused("Too many detection starts in a short time.", wait)
        try:
            camera = self.runtime.start(self.choices().inference_mode)
        except OSError as exc:
            raise StartRefused("The detection process could not be started.") from exc
        self.recent.append(camera.metrics)
        return camera

    def watch(self) -> None:
        """Apply time limits even when no browser asks for anything."""
        while not self._closed.wait(1.0):
            try:
                if not self.desk.idle or self.runtime.processes:
                    self.desk.tick()
                    self.runtime.tick(
                        keep_shared=self.choices().inference_mode == "shared"
                        and self.desk.blocked in {None, Blocked.MEMORY}
                    )
            except Exception:
                logger.exception("visitor camera check failed")

    def close(self) -> None:
        self._closed.set()
        self.desk.end_all("stopped")
        self.runtime.close()


_service: GuestService | None = None
_grants: dict[str, _Grant] = {}


def guest_service() -> GuestService:
    """Return the one service of this process."""
    global _service
    with _lock:
        if _service is None:
            _service = GuestService()
            Thread(target=_service.watch, name="lumen-guest-watch", daemon=True).start()
            atexit.register(_service.close)
        return _service


def guest_camera_available() -> bool:
    """Whether this installation offers the visitor camera at all."""
    settings = get_settings()
    return (
        _enabled and not settings.is_public_demo and settings.dashboard_usb_camera
        and settings.guest_cameras > 0
    )


def issue_guest_camera(account: AuthContext, session_token: str) -> tuple[str, str] | None:
    """Return an address and a separate proof for one signed-in dashboard session."""
    if not guest_camera_available() or not account.can(Permission.LIVE_OWN_CAMERA):
        return None
    proof = hmac.digest(_PROOF_KEY, session_token.encode(), "sha256").hex()
    grant_id = hash_token(proof)
    user = account.user_id or f"session:{grant_id}"
    with _lock:
        previous = _grants.pop(grant_id, None)
        if len(_grants) >= 256:
            _grants.pop(next(iter(_grants)))
        _grants[grant_id] = _Grant(
            session_token, user, monotonic() + get_settings().session_ttl_seconds,
            previous.checked_at if previous else float("-inf"),
        )
    return f"{_PREFIX}/{grant_id}", proof


def _authorize(grant: _Grant) -> int:
    now = monotonic()
    if grant.expires_at <= now:
        return 401
    if now - grant.checked_at < _AUTH_INTERVAL_SECONDS:
        return 204
    status = media_session_status(
        grant.session_token, Permission.LIVE_OWN_CAMERA, check_camera=False
    )
    if status == 204:
        grant.checked_at = now
    return status


def _answer(status: int, body: dict[str, Any] | None = None, retry_after: float = 0) -> Response:
    headers = dict(PRIVATE_MEDIA_HEADERS)
    if retry_after:
        headers["Retry-After"] = str(max(1, ceil(retry_after)))
    if body is None:
        return Response(status_code=status, headers=headers)
    return JSONResponse(body, status, headers=headers)


def _describe(service: GuestService, view: View) -> dict[str, Any]:
    settings, choices = get_settings(), service.choices()
    return {
        "phase": view.phase, "seconds": round(view.seconds, 1), "position": view.position,
        "waiting": view.waiting, "blocked": view.blocked, "reason": view.reason,
        "estimate": None if view.estimate_seconds is None else round(view.estimate_seconds),
        "turn": view.turn_id, "frame": view.last_frame, "soon": view.soon, "poll": settings.guest_queue_heartbeat_seconds,
        "quality": choices.default_quality, "requests": settings.guest_max_requests,
        "length": choices.session_seconds,
    }


def _state(service: GuestService, turn: Turn) -> dict[str, Any]:
    camera = turn.camera
    assert isinstance(camera, GuestCamera)
    return {
        "status": camera.status, "events": camera.events,
        "seconds": round(service.desk.seconds_left(turn), 1),
    }


async def _run(work, *args):
    return await anyio.to_thread.run_sync(work, *args, limiter=_threads)


async def _read(request: Request, limit: int) -> bytes | int:
    """Read the body up to ``limit``. Return an HTTP status when it is not acceptable."""
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "image/jpeg":
        return 415
    declared = request.headers.get("content-length", "")
    if declared.isascii() and declared.isdigit() and int(declared) > limit:
        return 413
    data = bytearray()
    try:
        with anyio.fail_after(_BODY_SECONDS):
            async for part in request.stream():
                data += part
                if len(data) > limit:
                    return 413
    except TimeoutError:
        return 408
    except ClientDisconnect:
        return 400
    return bytes(data)


def _check_picture(data: bytes) -> int:
    """Check what can be checked without opening the picture. Return 0 when it is fine."""
    settings = get_settings()
    if not data:
        return 400
    if not data.startswith(b"\xff\xd8"):
        return 415
    size = jpeg_size(data)
    if size is None or min(size) < 32:
        return 400
    if max(size) > settings.guest_max_side or size[0] * size[1] > settings.guest_max_pixels:
        return 413
    return 0


def _number(text: str | None) -> int | None:
    return int(text) if text and text.isascii() and text.isdigit() and len(text) < 12 else None


async def _picture(request: Request, service: GuestService, user: str, turn_id: str) -> Response:
    settings = get_settings()
    turn = await _run(service.desk.turn, user, turn_id)
    if turn is None or not turn.camera.running:
        await _run(service.desk.tick)
        return _answer(410, {"reason": await _run(service.desk.end_reason, user, turn_id)})
    camera = turn.camera
    assert isinstance(camera, GuestCamera)
    if service.in_flight[user] >= settings.guest_max_requests:
        camera.metrics.rejected += 1
        return _answer(429, retry_after=1)
    service.in_flight[user] += 1
    try:
        if service.limits.take(user, "picture", settings.guest_max_fps, settings.guest_max_fps / 2):
            camera.metrics.rejected += 1
            return _answer(429, retry_after=1)
        data = await _read(request, settings.guest_max_picture_bytes)
        received = monotonic()
        problem = data if isinstance(data, int) else _check_picture(data)
        frame = _number(request.headers.get("x-lumen-frame"))
        quality = request.headers.get("x-lumen-quality", "medium")
        if not problem and (frame is None or quality not in JPEG_QUALITY):
            problem = 400
        if problem:
            camera.metrics.rejected += 1
            return _answer(problem)
        await _run(camera.submit, data, frame, quality)
        result = await _run(camera.take, _RESULT_WAIT_SECONDS)
    finally:
        service.in_flight[user] -= 1
        if service.in_flight[user] <= 0:
            del service.in_flight[user]
    # How long the answer waited here, so the browser can tell a slow network from a busy computer.
    state = _state(service, turn) | {"held": round(1000 * (monotonic() - received))}
    if result is not None:
        state |= {
            "frame": result.frame, "objects": result.objects, "fps": result.fps,
            "ms": result.milliseconds, "classes": result.classes,
        }
    headers = {**PRIVATE_MEDIA_HEADERS, "X-Lumen-State": json.dumps(state)}
    if result is None:
        return Response(status_code=204, headers=headers)
    return Response(result.jpeg, headers=headers, media_type="image/jpeg")


async def _begin(service: GuestService, user: str) -> Response:
    limit = get_settings().guest_starts_per_minute
    if wait := service.limits.take(user, "begin", limit / 60, limit):
        return _answer(429, {"reason": "too_many"}, wait)
    try:
        turn = await _run(service.begin, user)
    except StartRefused as exc:
        logger.warning("Visitor detection did not start: %s", exc)
        return _answer(503, {"reason": "unavailable"}, exc.retry_after)
    view = await _run(service.desk.view, user, turn.id if turn else "")
    return _answer(200 if turn else 409, _describe(service, view))


async def _ask(service: GuestService, user: str, turn_id: str, action: str) -> Response:
    """Join the line, or ask how it goes."""
    starts = get_settings().guest_starts_per_minute
    # Asking for a turn needs more tries than starting, because people also change their mind.
    rate, burst = (2 * starts / 60, 2 * starts) if action == "request" else (1.0, 5.0)
    if wait := service.limits.take(user, action, rate, burst):
        return _answer(429, {"reason": "too_many"}, wait)
    view = await _run(getattr(service.desk, "request" if action == "request" else "view"), user, turn_id)
    body = _describe(service, view)
    if view.phase is Phase.REFUSED:
        return _answer(503, body, 30)
    return _answer(409 if view.phase is Phase.ELSEWHERE else 200, body)


async def serve_guest_camera(request: Request) -> Response:
    """Handle one visitor request. Every request carries the proof and is checked again."""
    if not guest_camera_available():
        return _answer(404)
    if request.headers.get("sec-fetch-site", "same-origin") not in {"same-origin", "none"}:
        return _answer(403)
    proof = read_media_proof(request, "")
    with _lock:
        grant = _grants.get(request.path_params["grant_id"])
    if proof is None or grant is None:
        return _answer(401)
    service, user = guest_service(), grant.user
    turn_id = request.headers.get("x-lumen-turn", "")[:64]
    action = request.query_params.get("do", "")
    status = await _run(_authorize, grant)
    if status != 204:
        with _lock:
            _grants.pop(request.path_params["grant_id"], None)
            others = any(item.user == user for item in _grants.values())
        # A second session of the same account keeps the turn; this one no longer reaches it.
        if not others:
            await _run(service.desk.drop, user, "signed_out")
        return _answer(status)
    if action == "picture":
        return await _picture(request, service, user, turn_id)
    if action in {"request", "status"}:
        return await _ask(service, user, turn_id, action)
    if action == "begin":
        return await _begin(service, user)
    if action == "takeover":
        limit = get_settings().guest_starts_per_minute
        if wait := service.limits.take(user, "begin", limit / 60, limit):
            return _answer(429, {"reason": "too_many"}, wait)
        turn = await _run(service.desk.take_over, user)
        view = await _run(service.desk.view, user, turn.id if turn else "")
        return _answer(200, _describe(service, view))
    if action == "leave":
        await _run(service.desk.leave, user)
        return _answer(204)
    if action == "stop":
        await _run(service.desk.stop, user, turn_id)
        return _answer(204)
    return _answer(400)


def enable_guest_camera_route() -> Route:
    """Mount the visitor camera in the dashboard's Streamlit app."""
    global _enabled
    _enabled = True
    return Route(f"{_PREFIX}/{{grant_id}}", serve_guest_camera, methods=["POST"])


def guest_report() -> dict[str, Any]:
    """Numbers for administrators. Holds no picture, detection, event, or account."""
    service = guest_service()
    service.desk.tick()
    loads = [item.first_result_seconds for item in service.recent if item.first_result_seconds]
    times = [item.median_milliseconds for item in service.recent if item.median_milliseconds]
    totals = {
        name: sum(getattr(item, name) for item in service.recent)
        for name in ("received", "dropped", "rejected", "processed", "sent", "bytes_in", "bytes_out")
    }
    runtime = service.runtime
    return {
        **service.desk.counts(),
        "capacity": get_settings().guest_cameras,
        "blocked": service.desk.blocked,
        "paused": service.desk.paused,
        "turns": [
            {
                "started": turn.started, "seconds_left": service.desk.seconds_left(turn),
                "fps": turn.camera.metrics.fps, "status": turn.camera.status,
            }
            for turn in service.desk.turns() if isinstance(turn.camera, GuestCamera)
        ],
        "mode": runtime.mode(service.choices().inference_mode),
        "models": runtime.model_status,
        "shared_loaded": runtime.shared_loaded,
        "load_seconds": runtime.load_seconds,
        "stop_seconds": runtime.stop_seconds,
        "first_result_seconds": median(loads) if loads else None,
        "median_milliseconds": median(times) if times else None,
        "recent_turns": len(service.recent),
        "totals": totals,
        "failures": dict(runtime.failures),
        "last_failure": runtime.last_failure,
        "last_problem": runtime.last_problem,
        "memory_problem": service.memory_problem,
    }


def render_guest_camera(account: AuthContext, session_token: str) -> bool:
    """Show the player. It keeps running while the page around it reruns."""
    grant = issue_guest_camera(account, session_token)
    if grant is None:
        return False
    path, proof = map(escape, grant)
    script = "\n".join(
        (_ASSETS / name).read_text(encoding="utf-8") for name in ("guest-quality.js", "guest-camera.js")
    )
    st.html(
        f'<div id="lumen-guest-camera" data-path="{path}" data-proof="{proof}"></div>'
        f"<script>{script}</script>",
        unsafe_allow_javascript=True,
    )
    return True
