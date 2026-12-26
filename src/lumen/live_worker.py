"""Run the shared Lumen pipeline on a host CUDA device and publish live JPEGs."""

from __future__ import annotations

import argparse
import hmac
import logging
import math
import os
import re
import shutil
import signal
import socket
import ssl
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from threading import Event as ThreadEvent
from threading import Thread
from time import monotonic
from uuid import uuid4

import anyio
import cv2
import httpx2 as httpx
import numpy as np
import psutil
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from lumen.camera.history import HealthHistory, export_json, history_path
from lumen.camera.observer import watch_camera
from lumen.config import LoadedConfig, get_settings, load_config, with_config
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.live import CameraCapture, LatestFrameBuffer, LiveReader
from lumen.ingestion.video import resize_for_inference
from lumen.live_delivery import EventDelivery
from lumen.live_delivery import LiveApi as LiveApi
from lumen.live_metrics import LiveMetrics
from lumen.live_stream import CONTENT_TYPE, MEDIA_HEADERS, mjpeg_frames
from lumen.perception.factory import (
    build_detector,
    build_person_checker,
    build_phone_detector,
    build_pose_estimator,
    build_ppe_detector,
)
from lumen.pipeline.run import run_ingestion
from lumen.schemas import FrameResult, RunManifest, TimestampSource, utcnow

logger = logging.getLogger(__name__)


def _publish_jpeg(
    frames: LatestFrameBuffer[bytes], frame: np.ndarray, reader: LiveReader,
    video_time_s: float, metrics: LiveMetrics | None,
) -> tuple[float, float]:
    resize_started = monotonic() if metrics is not None else 0.0
    image, *_ = resize_for_inference(frame, 1280)
    encode_started = monotonic() if metrics is not None else 0.0
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 83])
    if not ok:
        raise RuntimeError("live JPEG encoding failed")
    encoded_at = monotonic() if metrics is not None else 0.0
    frames.publish(jpeg.tobytes())
    published_at = monotonic()
    age = reader.frame_age(published_at, video_time_s)
    if metrics is not None:
        metrics.count("jpeg_publications")
        metrics.observe("jpeg_resize", (encode_started - resize_started) * 1000)
        metrics.observe("jpeg_encode", (encoded_at - encode_started) * 1000)
        metrics.observe("capture_to_jpeg", age * 1000)
    return published_at, age


def origin_app(
    frames: LatestFrameBuffer[bytes], token: str, *, delivery: EventDelivery | None = None,
    health: HealthHistory | None = None,
) -> Starlette:
    """Require the dashboard's upstream credential and bound concurrent viewers."""
    slots = anyio.Semaphore(8)

    async def serve(request: Request) -> Response:
        received = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(received, f"Bearer {token}".encode()):
            return Response(status_code=401, headers=MEDIA_HEADERS)
        if request.method == "HEAD":
            return Response(status_code=204, headers=MEDIA_HEADERS)
        try:
            slots.acquire_nowait()
        except anyio.WouldBlock:
            return Response(status_code=503, headers=MEDIA_HEADERS)

        class StreamResponse(StreamingResponse):
            async def __call__(self, scope, receive, send) -> None:
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    slots.release()

        return StreamResponse(mjpeg_frames(frames), media_type=CONTENT_TYPE, headers=MEDIA_HEADERS)

    async def delivery_status(request: Request) -> Response:
        if not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {token}".encode(),
        ):
            return Response(status_code=401, headers=MEDIA_HEADERS)
        health = delivery.health() if delivery else {"delivery": "disabled", "pending": 0}
        return JSONResponse(health, headers=MEDIA_HEADERS)

    async def camera_health(request: Request) -> Response:
        """Camera health of the last ``hours``, for a dashboard that cannot read this computer's files."""
        if not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {token}".encode(),
        ):
            return Response(status_code=401, headers=MEDIA_HEADERS)
        hours = request.query_params.get("hours", "24")
        if health is None or not hours.isascii() or not hours.isdigit() or not 1 <= int(hours) <= 24 * 31:
            return Response(status_code=404 if health is None else 400, headers=MEDIA_HEADERS)
        now = utcnow()
        text = await anyio.to_thread.run_sync(
            export_json, health, now - timedelta(hours=int(hours)), now + timedelta(minutes=1)
        )
        return Response(text, headers=MEDIA_HEADERS, media_type="application/json")

    return Starlette(routes=[
        Route("/video", serve), Route("/delivery", delivery_status), Route("/camera-health", camera_health),
    ])


def _live_target_fps(value: str) -> float:
    try:
        fps = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("live target FPS must be a number") from exc
    if not math.isfinite(fps) or not 0 < fps <= 120:
        raise argparse.ArgumentTypeError("live target FPS must be greater than 0 and at most 120")
    return fps


def _configuration(
    path: Path, weights: Path, device: str, *, live_target_fps: float | None = None,
) -> LoadedConfig:
    loaded = load_config(path)
    config = loaded.config
    perception = config.perception
    if perception.detector.backend != "yolo" or perception.tracker.backend == "fake":
        raise ValueError("live input requires YOLO and a real tracker")

    def configured_model(model):
        staged = (weights / model.model).resolve()
        if not staged.is_file() or staged.suffix != ".pt":
            raise ValueError(f"stage local model weights before starting: {staged.name}")
        return model.model_copy(update={"model": str(staged), "device": device})

    updates = {"detector": configured_model(perception.detector)}
    if perception.pose.enabled:
        if perception.pose.backend != "yolo":
            raise ValueError("live pose requires a real YOLO model")
        updates["pose"] = configured_model(perception.pose)
    if perception.phone_detection.model is not None:
        if perception.phone_detection.backend == "fake":
            raise ValueError("live phone detection requires a real model")
        updates["phone_detection"] = configured_model(perception.phone_detection)
    if perception.ppe.enabled:
        if perception.ppe.backend == "fake" or perception.ppe.model is None:
            raise ValueError("live PPE requires a staged real model")
        updates["ppe"] = configured_model(perception.ppe)
    if perception.person_check.enabled:
        if perception.person_check.backend == "fake" or perception.person_check.model is None:
            raise ValueError("live person check requires a staged real model")
        updates["person_check"] = configured_model(perception.person_check)
    config = config.model_copy(update={
        "perception": perception.model_copy(update=updates),
        "output": config.output.model_copy(update={
            "write_db": False, "write_jsonl": False, "annotated_video": False,
        }),
    })
    if live_target_fps is not None:
        config = config.model_copy(update={
            "ingestion": config.ingestion.model_copy(update={"target_fps": live_target_fps}),
        })
    return with_config(loaded, config, comment="Host live camera pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path.home() / ".cache/lumen/models")
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument(
        "--live-target-fps", type=_live_target_fps,
        help="override the live inference rate (default: ingestion.target_fps from --config)",
    )
    parser.add_argument("--live-metrics", action="store_true", help="log live metrics every 10 seconds")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--segment-frames", type=int, default=600)
    parser.add_argument("--api-url")
    parser.add_argument("--api-ca", type=Path)
    parser.add_argument("--queue-days", type=int, default=7, help="days an undelivered recording segment is kept")
    parser.add_argument("--queue-gb", type=int, default=10, help="largest size of the delivery queue")
    args = parser.parse_args()
    settings = get_settings()
    token = settings.live_stream_upstream_token
    if settings.is_public_demo or token is None or len(token.get_secret_value()) < 32:
        parser.error("normal mode and a live stream upstream token of at least 32 characters are required")
    if not 1 <= args.segment_frames <= 600 or not re.fullmatch(r"video[0-9]+", args.camera.name):
        parser.error("use a V4L2 camera and 1â€“600 frames per segment")

    if not 1 <= args.queue_days <= 90 or not 1 <= args.queue_gb <= 1000:
        parser.error("use 1 to 90 queue days and 1 to 1000 queue GB")

    api_key = os.environ.get("LUMEN_LIVE_WORKER_API_KEY")
    if args.api_url and (
        not args.api_url.startswith("https://") or not api_key or not settings.live_ingestion_enabled
    ):
        parser.error("live persistence requires HTTPS, live ingestion opt-in and a dedicated API key")

    import torch

    if not 0 <= args.cuda_device < torch.cuda.device_count():
        parser.error("requested CUDA device is unavailable")
    device = f"cuda:{args.cuda_device}"
    loaded = _configuration(args.config, args.weights, device, live_target_fps=args.live_target_fps)
    camera_id = loaded.config.camera.id
    source = f"live://camera/{camera_id}"
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("live inference device %s (%s)", device, torch.cuda.get_device_name(args.cuda_device))
    logger.info("live inference target %.2f FPS", loaded.config.ingestion.target_fps)

    perception = loaded.config.perception
    # Only the prediction backends live across segments. The pipeline creates fresh
    # tracker and safety-rule state for every run, including after a camera outage.
    detector = build_detector(
        perception.detector,
        allowed_missing_classes=frozenset({"person", *perception.phone_detection.class_names}),
    )
    pose = build_pose_estimator(perception.pose) if perception.pose.enabled else None
    phone = build_phone_detector(perception.phone_detection, perception.detector)
    ppe = build_ppe_detector(perception.ppe, perception.detector)
    checker = build_person_checker(perception.person_check, perception.detector)

    # Ultralytics disables OpenCV threading at import. This worker does single-image
    # prediction, and a small pool shortens the native-resolution CPU resizes.
    cv2.setNumThreads(min(3, len(os.sched_getaffinity(0))))
    logger.info("live CPU threads: OpenCV %d, PyTorch %d", cv2.getNumThreads(), torch.get_num_threads())

    stop = ThreadEvent()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    frames: LatestFrameBuffer[bytes] = LatestFrameBuffer()
    metrics = LiveMetrics() if args.live_metrics else None
    verification = ssl.create_default_context(cafile=str(args.api_ca) if args.api_ca else None)

    with socket.create_server((args.bind, args.port), backlog=16) as sock, httpx.Client(
        base_url=args.api_url or "", verify=verification, trust_env=False,
        headers={"X-API-Key": api_key} if api_key else None,
        timeout=httpx.Timeout(35, connect=3),
    ) as client:
        runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache")
        spool = args.weights.parent / "spool" / args.camera.name
        delivery = EventDelivery(
            client, spool, keep=timedelta(days=args.queue_days), limit_bytes=args.queue_gb * 1024**3,
        ) if args.api_url else None
        camera = CameraCapture(args.camera, stop, runtime_dir / "lumen" / "locks", metrics=metrics)
        app = origin_app(
            frames, token.get_secret_value(), delivery=delivery,
            health=HealthHistory(history_path(settings)) if settings.camera_health_monitoring else None,
        )
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        web = Thread(target=server.run, kwargs={"sockets": [sock]}, name="lumen-live-origin")
        web.start()
        try:
            with (
                metrics.reporting() if metrics is not None else nullcontext(),
                camera,
                delivery if delivery is not None else nullcontext(),
                watch_camera(
                    camera_id, "v4l2", capture=camera, label=loaded.config.camera.name, kind="network",
                    expected_fps=loaded.config.camera.fps,
                    expected_static=loaded.config.camera.expected_static, stopped=stop.is_set,
                ) as health,
            ):
                spool.mkdir(mode=0o700, parents=True, exist_ok=True)
                while (reader := camera.next_run(source)) is not None:
                    output_dir = Path(mkdtemp(prefix="run-", dir=spool))
                    last_report = monotonic()
                    samples = 0
                    latency_sum = 0.0
                    seen_tracks: set[int] = set()
                    process = psutil.Process()

                    def render(
                        frame: np.ndarray, result: FrameResult,
                        tracks=seen_tracks, worker_process=process,
                    ) -> None:
                        nonlocal samples, latency_sum, last_report
                        now, age = _publish_jpeg(frames, frame, reader, result.video_time_s, metrics)
                        samples += 1
                        latency_sum += age
                        health.analysed(age)
                        tracks.update(
                            item.track_id for item in result.detections
                            if item.class_name == "person" and item.track_id is not None
                        )
                        if now - last_report >= 10:
                            logger.info(
                                "live %.2f FPS, mean capture-to-JPEG %.1f ms, RSS %.0f MiB, tracks %s",
                                samples / (now - last_report), latency_sum * 1000 / samples,
                                worker_process.memory_info().rss / 1024**2, len(tracks),
                            )
                            last_report = now
                            samples = 0
                            latency_sum = 0
                            tracks.clear()

                    try:
                        result = run_ingestion(
                            video_path=source, camera_id=camera_id,
                            loaded_config=loaded, reader=reader, output_dir=output_dir,
                            run_id=f"live_{uuid4().hex}", max_frames=args.segment_frames,
                            detector=detector, pose_estimator=pose, phone_detector=phone, ppe_detector=ppe,
                            person_checker=checker,
                            timestamp_anchor=TimestampAnchor(reader.started_at, TimestampSource.CLI),
                            on_frame=render,
                            on_running=partial(delivery.register, output_dir) if delivery else None,
                            on_live_event=partial(delivery.enqueue, output_dir) if delivery else None,
                            live_metrics=metrics,
                        )
                        manifest = RunManifest.model_validate_json(result.manifest_path.read_bytes())
                        motion = manifest.camera_motion
                        if motion is not None:
                            logger.info(
                                "live native motion %s %dx%d: %d/%d over %.1f px "
                                "(median=%s px, p95=%s px, exceeded=%s)",
                                camera_id, manifest.source_width, manifest.source_height,
                                motion.frames_with_motion, motion.frames_analyzed,
                                motion.threshold_px, motion.median_motion_px,
                                motion.p95_motion_px, motion.exceeded,
                            )
                    finally:
                        if reader.termination_reason != "processing_limit":
                            frames.clear()
                        if delivery is not None:
                            delivery.seal(output_dir)
                        else:
                            shutil.rmtree(output_dir)
        finally:
            frames.close()
            server.should_exit = True
            web.join()


if __name__ == "__main__":
    main()
