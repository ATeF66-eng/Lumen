"""Opt-in API for authenticated camera workers and their finalized evidence."""

from __future__ import annotations

import base64
import binascii
import json
import re
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from lumen.api.auth import require_permission
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.schemas import Event, ReviewStatus, RunManifest, RunStatus, TimestampSource
from lumen.storage import DuplicateRunError

MAX_LIVE_BODY = 32 * 1024 * 1024
MAX_MANIFEST_BODY = 2 * 1024 * 1024
_RUN_ID = re.compile(r"live_[0-9a-f]{32}")
_SOURCE = "live://camera/"
router = APIRouter(prefix="/live")
_upload_slots = anyio.Semaphore(2)
Writer = Annotated[
    AuthContext, Depends(require_permission(Permission.RUNS_WRITE, require_authenticated=True))
]


class EvidenceUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event: Event
    files: dict[str, str]


def _root(request: Request, run_id: str, actor: AuthContext) -> Path:
    if not request.app.state.settings.live_ingestion_enabled:
        raise HTTPException(404)
    if actor.auth_method != "api_key" or actor.user_id is None:
        raise HTTPException(403, "a dedicated user API key is required")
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


def _manifest(payload: bytearray, run_id: str) -> RunManifest:
    try:
        manifest = RunManifest.model_validate_json(payload)
    except ValidationError:
        raise HTTPException(422, "invalid run manifest") from None
    if (
        manifest.run_id != run_id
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


@router.put("/runs/{run_id}/start", status_code=204)
async def start_run(run_id: str, request: Request, actor: Writer) -> Response:
    target = _root(request, run_id, actor)
    manifest = _manifest(await _body(request, MAX_MANIFEST_BODY), run_id)
    if manifest.status != RunStatus.RUNNING or manifest.processed_frames:
        raise HTTPException(422, "the initial live run must be empty and running")
    repository = request.app.state.repository

    def start() -> None:
        try:
            repository.save_run(manifest, target)
        except DuplicateRunError:
            stored = repository.get_run(run_id)
            if stored is None or stored.output_dir != target or stored.manifest != manifest:
                raise HTTPException(409, "live run ID is already in use") from None
        else:
            _audit(request, actor, "pipeline.live_started", run_id)

    await anyio.to_thread.run_sync(start)
    return Response(status_code=204)


@router.put("/runs/{run_id}/finish", status_code=204)
async def finish_run(run_id: str, request: Request, actor: Writer) -> Response:
    target = _root(request, run_id, actor)
    manifest = _manifest(await _body(request, MAX_MANIFEST_BODY), run_id)
    if manifest.status == RunStatus.RUNNING:
        raise HTTPException(422, "a terminal run state is required")
    if not await anyio.to_thread.run_sync(
        request.app.state.repository.finish_live_run, manifest, target
    ):
        raise HTTPException(409, "live run does not match the registered run")
    _audit(request, actor, "pipeline.live_finished", run_id)
    return Response(status_code=204)


def _validate_mp4(path: Path, frame_count: int) -> None:
    with path.open("rb") as file:
        signature = file.read(12)[4:8]
    if signature != b"ftyp":
        raise ValueError("missing MP4 header")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
         "-enable_drefs", "0", "-show_streams", "-show_format",
         "-of", "json", str(path)],
        capture_output=True, check=True, timeout=5,
    )
    data = json.loads(result.stdout)
    stream, = data["streams"]
    if (
        stream["codec_type"] != "video" or stream["codec_name"] != "h264"
        or not 1 <= int(stream["width"]) <= 4096 or not 1 <= int(stream["height"]) <= 4096
        or not 0 < float(data["format"]["duration"]) <= 600
        or int(stream["nb_frames"]) != frame_count
    ):
        raise ValueError("unsupported MP4 video")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
         "-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0", "-i",
         str(path), "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=12,
    )


def _validated_files(upload: EvidenceUpload, temporary: Path) -> dict[str, Path]:
    evidence = upload.event.evidence
    event_id = upload.event.event_id
    clip = f"clips/{event_id}.mp4"
    keyframes = set(evidence.keyframe_paths)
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
            with Image.open(BytesIO(content), formats=["JPEG"]) as image:
                if max(image.size) > 4096:
                    raise ValueError("JPEG dimensions exceed limit")
                image.load()
            path.write_bytes(content)
        files[relative] = path
    return files


def _persist_event(request: Request, target: Path, payload: bytearray) -> None:
    try:
        upload = EvidenceUpload.model_validate_json(payload)
        event = upload.event
        if (
            event.run_id != target.name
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

            def publish() -> None:
                for relative, source in files.items():
                    destination = target / relative
                    destination.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
                    if destination.parent.resolve() != destination.parent:
                        raise ValueError("evidence directory contains a symlink")
                    source.replace(destination)

            if not request.app.state.repository.append_live_event(event, target, publish):
                raise HTTPException(409, "event conflicts with the registered live run")
    except (ValidationError, ValueError, OSError, KeyError, binascii.Error,
            subprocess.SubprocessError, Image.DecompressionBombError):
        raise HTTPException(422, "invalid live event or evidence content") from None


@router.put("/runs/{run_id}/events", status_code=204)
async def append_event(run_id: str, request: Request, actor: Writer) -> Response:
    target = _root(request, run_id, actor)
    try:
        _upload_slots.acquire_nowait()
    except anyio.WouldBlock:
        raise HTTPException(503, "live evidence validation is busy") from None
    try:
        payload = await _body(request, MAX_LIVE_BODY)
        await anyio.to_thread.run_sync(_persist_event, request, target, payload)
    finally:
        _upload_slots.release()
    return Response(status_code=204)
