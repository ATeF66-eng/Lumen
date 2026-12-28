"""Opt-in API for authenticated camera workers and their finalized evidence."""

from __future__ import annotations

import base64
import binascii
import json
import re
import subprocess
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, TypeVar

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.exc import SQLAlchemyError

from lumen.api.auth import require_permission
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.schemas import Event, ReviewStatus, RunManifest, RunStatus, TimestampSource
from lumen.storage import DuplicateRunError, StorageError

MAX_LIVE_BODY = 32 * 1024 * 1024
MAX_MANIFEST_BODY = 2 * 1024 * 1024
_RUN_ID = re.compile(r"live_[0-9a-f]{32}")
_SOURCE = "live://camera/"
router = APIRouter(prefix="/live")
_upload_slots = anyio.Semaphore(2)
_T = TypeVar("_T")
Writer = Annotated[
    AuthContext, Depends(require_permission(
        Permission.RUNS_WRITE, require_authenticated=True, allow_live_worker=True,
    ))
]


class EvidenceUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event: Event
    files: dict[str, str]


def _worker(request: Request, actor: AuthContext) -> tuple[str, str]:
    cameras = request.app.state.settings.live_worker_camera_keys or {}
    key_id = actor.api_key_id
    if (actor.auth_method != "api_key" or key_id is None or key_id not in cameras
            or actor.permissions != {Permission.RUNS_WRITE}):
        raise HTTPException(403, "a dedicated camera-scoped API key is required")
    return key_id, cameras[key_id]


def _root(request: Request, run_id: str) -> Path:
    settings = request.app.state.settings
    if not settings.live_ingestion_enabled or settings.privacy_locked:
        raise HTTPException(404)
    if not _RUN_ID.fullmatch(run_id):
        raise HTTPException(422, "invalid live run ID")
    root = request.app.state.settings.output_dir.resolve()
    target = root / run_id
    if target.is_symlink():
        raise HTTPException(409, "live output directory is unavailable")
    return target


async def _body(request: Request, limit: int) -> bytearray:
    payload = bytearray()
    try:
        with anyio.fail_after(30):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > limit:
                    raise HTTPException(413, "live upload exceeds the size limit")
                payload.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "live upload timed out") from None
    return payload


def _manifest(payload: bytearray, run_id: str, camera_id: str) -> RunManifest:
    try:
        manifest = RunManifest.model_validate_json(payload)
    except ValidationError:
        raise HTTPException(422, "invalid run manifest") from None
    if (
        manifest.run_id != run_id
        or manifest.camera_id != camera_id
        or manifest.timestamp_anchor is None
        or (manifest.rule_coverage is not None
            and manifest.rule_coverage.provenance is not None
            and manifest.rule_coverage.provenance.input_kind == "synthetic")
        or manifest.video_path != _SOURCE + manifest.camera_id
        or manifest.timestamp_source != TimestampSource.CLI
        or manifest.outputs
        or manifest.device.split(":")[0] != "cuda"
        or not manifest.models
        or any(model.backend != "ultralytics" for model in manifest.models)
    ):
        raise HTTPException(422, "invalid live run provenance or outputs")
    return manifest


def _audit(request: Request, actor: AuthContext, action: str, run_id: str) -> None:
    request.app.state.auth_service.record_audit_event(
        actor=actor, action=action, outcome="success", target_type="run",
        target_id=run_id, metadata={}, fail_closed=False,
    )


async def _run_persistence(operation: Callable[..., _T], *args: object) -> _T:
    try:
        return await anyio.to_thread.run_sync(operation, *args)
    except (SQLAlchemyError, StorageError):
        raise HTTPException(503, "live event persistence unavailable") from None


@router.put("/runs/{run_id}/start", status_code=204)
async def start_run(run_id: str, request: Request, actor: Writer) -> Response:
    key_id, camera_id = _worker(request, actor)
    target = _root(request, run_id)
    manifest = _manifest(await _body(request, MAX_MANIFEST_BODY), run_id, camera_id)
    if manifest.status != RunStatus.RUNNING or manifest.processed_frames:
        raise HTTPException(422, "the initial live run must be empty and running")
    repository = request.app.state.repository

    def start() -> None:
        try:
            repository.save_run(manifest, target, live_key_id=key_id)
        except DuplicateRunError:
            stored = repository.get_run(run_id)
            if (stored is None or stored.output_dir != target or stored.manifest != manifest
                    or repository.live_run_key(run_id) != key_id):
                raise HTTPException(409, "live run ID is already in use") from None
        else:
            _audit(request, actor, "pipeline.live_started", run_id)

    await _run_persistence(start)
    return Response(status_code=204)


@router.put("/runs/{run_id}/finish", status_code=204)
async def finish_run(run_id: str, request: Request, actor: Writer) -> Response:
    key_id, camera_id = _worker(request, actor)
    target = _root(request, run_id)
    manifest = _manifest(await _body(request, MAX_MANIFEST_BODY), run_id, camera_id)
    if manifest.status == RunStatus.RUNNING:
        raise HTTPException(422, "a terminal run state is required")
    def finish() -> None:
        if not request.app.state.repository.finish_live_run(manifest, target, key_id):
            raise HTTPException(409, "live run does not match the registered run")
        _audit(request, actor, "pipeline.live_finished", run_id)

    await _run_persistence(finish)
    return Response(status_code=204)


def _validate_mp4(path: Path, frame_count: int) -> None:
    with path.open("rb") as file:
        signature = file.read(12)[4:8]
    if signature != b"ftyp":
        raise ValueError("missing MP4 header")
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
             "-enable_drefs", "0", "-show_streams", "-show_format",
             "-of", "json", str(path)],
            capture_output=True, check=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise HTTPException(503, "live evidence validation unavailable") from None
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise ValueError("invalid MP4 metadata")
    streams = data.get("streams")
    container = data.get("format")
    if (
        not isinstance(streams, list) or len(streams) != 1
        or not isinstance(streams[0], dict) or not isinstance(container, dict)
    ):
        raise ValueError("invalid MP4 metadata")
    stream = streams[0]
    try:
        width, height = int(stream["width"]), int(stream["height"])
        duration = float(container["duration"])
        frames = int(stream["nb_frames"])
    except (TypeError, OverflowError):
        raise ValueError("invalid MP4 metadata") from None
    if (
        stream["codec_type"] != "video" or stream["codec_name"] != "h264"
        or not 1 <= width <= 4096 or not 1 <= height <= 4096
        or not 0 < duration <= 600 or frames != frame_count
    ):
        raise ValueError("unsupported MP4 video")
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
             "-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0", "-i",
             str(path), "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=12,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise HTTPException(503, "live evidence validation unavailable") from None


def _validated_files(upload: EvidenceUpload, temporary: Path) -> dict[str, Path]:
    evidence = upload.event.evidence
    event_id = upload.event.event_id
    clip = f"clips/{event_id}.mp4"
    keyframes = set(evidence.keyframe_paths)
    if evidence.training_frames:
        raise ValueError("live evidence cannot reference training frames")
    if evidence.clip_path is None and not keyframes and not upload.files:
        if evidence.frame_count or evidence.start_frame is not None or evidence.end_frame is not None:
            raise ValueError("invalid frame references without live evidence")
        return {}
    if (
        evidence.clip_path != clip or not evidence.frame_count
        or len(keyframes) != len(evidence.keyframe_paths)
        or not keyframes <= {f"keyframes/{event_id}_{part}.jpg" for part in ("start", "peak", "end")}
        or set(upload.files) != {clip, *keyframes}
    ):
        raise ValueError("invalid live evidence paths or frame count")

    files = {}
    for relative, encoded in upload.files.items():
        content = base64.b64decode(encoded, validate=True)
        path = temporary / Path(relative).name
        if relative == clip:
            path.write_bytes(content)
            _validate_mp4(path, evidence.frame_count)
        else:
            if len(content) > 2 * 1024 * 1024 or not content.endswith(b"\xff\xd9"):
                raise ValueError("invalid JPEG file")
            try:
                with Image.open(BytesIO(content), formats=["JPEG"]) as image:
                    if max(image.size) > 4096:
                        raise ValueError("JPEG dimensions exceed limit")
                    image.load()
            except OSError:
                # Pillow reports corrupt in-memory JPEG data as an I/O error.
                raise ValueError("invalid JPEG file") from None
            path.write_bytes(content)
        files[relative] = path
    return files


def _persist_event(
    request: Request, target: Path, payload: bytearray, key_id: str, camera_id: str,
) -> None:
    try:
        upload = EvidenceUpload.model_validate_json(payload)
        event = upload.event
        if (
            event.run_id != target.name
            or event.camera_id != camera_id
            or not 0 <= event.start_video_time_s <= event.end_video_time_s <= 3600
            or not re.fullmatch(rf"evt_{target.name}_[0-9]{{4,10}}", event.event_id)
            or event.review_status != ReviewStatus.PENDING
            or event.review_note is not None or event.reviewed_at is not None
            or event.rule_id != event.event_type
            or event.timestamp_source != TimestampSource.CLI
            or not event.model_info
            or any(model.backend != "ultralytics" for model in event.model_info)
        ):
            raise ValueError("invalid live event provenance or lifecycle")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".live-", dir=target.parent) as dirname:
            files = _validated_files(upload, Path(dirname))
            digest = sha256(event.model_dump_json().encode())
            for relative in sorted(files):
                digest.update(relative.encode())
                digest.update(sha256(upload.files[relative].encode()).digest())

            def publish():
                written: list[tuple[Path, tuple[int, int]]] = []

                def rollback() -> None:
                    for path, identity in written:
                        try:
                            current = path.lstat()
                            if (current.st_dev, current.st_ino) == identity:
                                path.unlink()
                        except FileNotFoundError:
                            continue

                targets = {target / relative: source for relative, source in files.items()}
                for destination in targets:
                    destination.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
                    if destination.parent.resolve() != destination.parent:
                        raise ValueError("evidence directory contains a symlink")
                try:
                    for destination, source in targets.items():
                        info = source.stat()
                        source.replace(destination)
                        written.append((destination, (info.st_dev, info.st_ino)))
                except OSError:
                    rollback()
                    raise
                return rollback

            if not request.app.state.repository.append_live_event(
                event, target, key_id, digest.hexdigest(), publish,
            ):
                raise HTTPException(409, "event conflicts with the registered live run")
    except (ValidationError, ValueError, KeyError, binascii.Error, json.JSONDecodeError,
            subprocess.CalledProcessError, Image.DecompressionBombError, UnidentifiedImageError):
        raise HTTPException(422, "invalid live event or evidence content") from None
    except OSError:
        raise HTTPException(503, "live evidence storage unavailable") from None


@router.put("/runs/{run_id}/events", status_code=204)
async def append_event(run_id: str, request: Request, actor: Writer) -> Response:
    key_id, camera_id = _worker(request, actor)
    target = _root(request, run_id)
    if await _run_persistence(request.app.state.repository.live_run_key, run_id) != key_id:
        raise HTTPException(409, "event conflicts with the registered live run")
    try:
        _upload_slots.acquire_nowait()
    except anyio.WouldBlock:
        raise HTTPException(503, "live evidence validation is busy") from None
    try:
        payload = await _body(request, MAX_LIVE_BODY)
        await _run_persistence(_persist_event, request, target, payload, key_id, camera_id)
    finally:
        _upload_slots.release()
    return Response(status_code=204)
