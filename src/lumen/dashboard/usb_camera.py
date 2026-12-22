"""One shared Windows camera run for authenticated dashboard sessions."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, fields
from math import ceil
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from lumen.config import (
    AppConfig,
    ConfigError,
    ContextConfig,
    HeadBlurConfig,
    LoadedConfig,
    get_settings,
    load_config,
    load_config_context,
    with_config,
)
from lumen.dashboard.pipeline_config import (
    WINDOWS_SAFETY_CONFIG,
    head_blur_toggle_allowed,
    resolve_local_checkpoints,
)
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.live import wait_for_live_reader
from lumen.ingestion.usb_camera import HEIGHT, WIDTH, CameraDevice, UsbCapture, encode_preview
from lumen.ingestion.video import VideoError, resize_for_inference
from lumen.perception.detector import YoloDetector
from lumen.perception.factory import (
    build_detector,
    build_phone_detector,
    build_pose_estimator,
    build_ppe_detector,
)
from lumen.perception.pose import YoloPoseEstimator
from lumen.perception.tensorrt import InputShape, use_engine
from lumen.pipeline.run import run_ingestion
from lumen.schemas import Detection, FrameResult, TimestampSource

# Live detection runs until stopped. Each interval is saved as its own run, which
# bounds memory use and makes alerts reviewable while the camera keeps running.
SAVE_INTERVAL_SECONDS = 300
LIVE_FPS = 15.0
_CONFIGS = Path(__file__).resolve().parents[3] / "configs"
logger = logging.getLogger(__name__)


def _live_config() -> LoadedConfig:
    settings = get_settings()
    loaded = resolve_local_checkpoints(
        load_config(_CONFIGS / WINDOWS_SAFETY_CONFIG),
        (settings.usb_model_root, _CONFIGS.parent),
    )
    if settings.deployment_profile != "local" or not head_blur_toggle_allowed():
        config = loaded.config.model_copy(deep=True)
        config.evidence.head_blur = HeadBlurConfig()
        loaded = with_config(loaded, config)
    return loaded


def _at_live_fps(loaded: LoadedConfig) -> LoadedConfig:
    """Raise the sampling rate while keeping frame-count settings equal in seconds."""
    config = loaded.config.model_copy(deep=True)
    scale = LIVE_FPS / config.ingestion.target_fps
    if scale <= 1:
        return loaded
    config.ingestion.target_fps = LIVE_FPS
    if config.perception.tracker.backend == "bytetrack":
        config.perception.tracker.tracker_yaml = "bytetrack_15fps.yaml"
    perception, events = config.perception, config.events
    for owner, stage, names in (
        (
            perception,
            "phone_detection",
            ("confirmation_window", "owner_memory_frames"),
        ),
        (perception, "features", ("min_frames",)),
        (events, "zone_entry", ("debounce_frames", "hysteresis_frames")),
        (events, "restricted_zone_entry", ("debounce_frames", "hysteresis_frames")),
        (events, "possible_phone_use", ("debounce_gap_frames", "hysteresis_frames")),
        (events, "possible_missing_ppe", ("debounce_gap_frames", "hysteresis_frames")),
    ):
        part = getattr(owner, stage)
        scaled = {
            name: round(frames * scale)
            for name in names
            if (frames := getattr(part, name)) is not None
        }
        if stage == "phone_detection":
            # Keep the same majority: 3 of 5 becomes 8 of 15. Nine would be a stricter test.
            scaled["confirmation_hits"] = round((part.confirmation_hits - 0.5) * scale + 0.5)
        setattr(owner, stage, part.model_copy(update=scaled))
    return with_config(loaded, config)


def _bind_usb_camera(
    loaded: LoadedConfig, device: CameraDevice, resolution: tuple[int, int],
) -> LoadedConfig:
    """Attach context for this device without transferring another camera's geometry."""
    config = loaded.config.model_copy(deep=True)
    camera_id = device.camera_id
    if camera_id != config.camera.id:
        config.context = ContextConfig()
    config.camera.id = camera_id
    config.camera.name = device.label

    for directory, field in (("zones", "zones_file"), ("workstations", "workstation_files")):
        if getattr(config.context, field):
            continue
        path = loaded.path.parent / directory / f"{camera_id}.yaml"
        if path.is_file():
            setattr(config.context, field, path if field == "zones_file" else [path])

    # The run's coverage check compares the configured polygons to the capture size.
    config.camera.resolution = None
    bound = load_config_context(config, loaded.path)
    config = bound.config.model_copy(deep=True)
    config.camera.resolution = resolution
    return with_config(bound, config)


@dataclass(frozen=True)
class LiveDetection:
    jpeg: str
    completed_at: float
    fps: float
    detections: int
    frame_index: int


@dataclass(frozen=True)
class _LiveModels:
    person: YoloDetector
    pose: YoloPoseEstimator
    phone: YoloDetector
    ppe: YoloDetector


def load_live_models(config: AppConfig) -> _LiveModels:
    """Load the four configured checkpoints with PyTorch."""
    perception = config.perception
    for part in (perception.detector, perception.pose, perception.phone_detection, perception.ppe):
        if not part.model:
            raise VideoError("Live detection requires person, pose, phone and PPE models.")
        weight = Path(part.model).resolve()
        if not weight.is_file():
            raise VideoError(f"Missing live model: {weight.name}.")
    person = build_detector(perception.detector)
    pose = build_pose_estimator(perception.pose)
    phone = build_phone_detector(perception.phone_detection, perception.detector)
    ppe = build_ppe_detector(perception.ppe, perception.detector)
    if phone is None or ppe is None:
        raise VideoError("Both dedicated phone and PPE models are required for live detection.")
    return _LiveModels(person, pose, phone, ppe)  # type: ignore[arg-type]


def live_input_shapes(config: AppConfig) -> dict[str, InputShape]:
    """Fixed ``(height, width)`` model inputs for live frames and square person crops."""

    def frame(imgsz: int) -> InputShape:
        scale = imgsz / WIDTH / 32
        return ceil(HEIGHT * scale) * 32, ceil(WIDTH * scale) * 32

    perception = config.perception
    phone = perception.phone_detection.imgsz or perception.detector.imgsz
    ppe = perception.ppe.imgsz or perception.detector.imgsz
    return {
        "person": frame(perception.detector.imgsz),
        "pose": frame(perception.pose.imgsz),
        "phone": (phone, phone),
        "ppe": (ppe, ppe),
    }


class CameraRun:
    def __init__(self, notify: Callable[[], None]) -> None:
        self._lock = Lock()
        self._notify = notify
        self._warm_models: Future[tuple[LoadedConfig, _LiveModels]] = Future()
        self.model_status = "Model ready to load"
        self._stop = Event()
        self._worker: Thread | None = None
        self.status = "Ready for Admin to connect a camera."
        self.live_detection: LiveDetection | None = None
        self._frame_times: deque[float] = deque(maxlen=20)
        Thread(target=self._warm, name="lumen-usb-warmup").start()

    def _warm(self) -> None:
        try:
            loaded = _at_live_fps(_live_config())
            self._warm_models.set_result((loaded, self._models(loaded.config)))
        except (ConfigError, VideoError) as exc:
            self.model_status = str(exc)
            self._warm_models.set_exception(exc)
        except Exception as exc:
            self.model_status = "Model loading failed"
            self._warm_models.set_exception(exc)
        finally:
            self._notify()

    @property
    def running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def _models(self, config: AppConfig) -> _LiveModels:
        self.model_status = "Loading person, pose, phone and PPE models…"
        models = load_live_models(config)
        person, pose, phone, ppe = models.person, models.pose, models.phone, models.ppe
        shapes = live_input_shapes(config)
        compiled = [use_engine(getattr(models, f.name), shapes[f.name]) for f in fields(models)]
        warmup_image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        warmup_input, _, _ = resize_for_inference(
            warmup_image, config.ingestion.max_inference_width
        )
        person.detect(warmup_input, frame_index=0, camera_id="warmup")
        placeholder = Detection(
            class_name="person",
            confidence=1,
            track_id=1,
            bbox=(WIDTH / 4, HEIGHT / 4, WIDTH * 3 / 4, HEIGHT * 3 / 4),
            model=person.model_info,
        )
        pose.estimate(
            warmup_image, detections=[placeholder], frame_index=0, camera_id="warmup"
        )
        crop = np.zeros((512, 512, 3), dtype=np.uint8)
        phone.detect(crop, frame_index=0, camera_id="warmup")
        ppe.detect(crop, frame_index=0, camera_id="warmup")
        runtime = f"TensorRT {sum(compiled)}/4" if any(compiled) else "PyTorch"
        self.model_status = f"4 models ready · {person.device.upper()} · {runtime}"
        return models

    def start(self, device: CameraDevice) -> None:
        with self._lock:
            if self.running:
                raise ValueError("A camera test is already running.")
            self._stop.clear()
            self.status = "Opening camera…"
            self.live_detection = None
            self._frame_times.clear()
            self._worker = Thread(
                target=self._run, args=(device,), name="lumen-usb-run", daemon=True
            )
            self._worker.start()

    def stop(self) -> None:
        with self._lock:
            if self.running:
                self._stop.set()

    def wait(self) -> None:
        if self._worker is not None:
            self._worker.join()

    def _publish_detection(self, annotated: np.ndarray, result: FrameResult) -> None:
        if self._stop.is_set():
            return
        jpeg = encode_preview(annotated)
        if not jpeg:
            return
        now = monotonic()
        timestamps = self._frame_times
        timestamps.append(now)
        fps = (len(timestamps) - 1) / max(now - timestamps[0], 1e-6)
        self.live_detection = LiveDetection(
            jpeg,
            now,
            fps,
            len(result.detections),
            result.frame_index,
        )
        self._notify()

    def _run(self, device: CameraDevice) -> None:
        try:
            with UsbCapture(device, self._stop) as capture:
                self.status = "Opening camera and preparing protected preview…"
                loaded, models = self._warm_models.result()
                if self._stop.is_set():
                    self.status = "Camera stopped."
                    return
                source = f"live://camera/{device.camera_id}"
                reader = wait_for_live_reader(capture, source, timeout=8)
                if reader is None:
                    if self._stop.is_set():
                        self.status = "Camera stopped."
                        return
                    raise VideoError("No frames arrived from the selected Windows camera.")
                loaded = _bind_usb_camera(
                    loaded, device, (reader.metadata.width, reader.metadata.height),
                )
                samples = alerts = 0
                while reader is not None:
                    reader.max_duration_s = SAVE_INTERVAL_SECONDS
                    result = run_ingestion(
                        video_path=source, reader=reader, camera_id=device.camera_id,
                        loaded_config=loaded, probe_container=False,
                        timestamp_anchor=TimestampAnchor(reader.started_at, TimestampSource.CLI),
                        detector=models.person, pose_estimator=models.pose,
                        phone_detector=models.phone, ppe_detector=models.ppe,
                        on_frame=self._publish_detection,
                    )
                    samples += result.processed_frames
                    alerts += result.event_count
                    saved = f"{samples} samples · {alerts} alerts"
                    self.status = f"Results saved · {saved}"
                    if self._stop.is_set():
                        return
                    reader = wait_for_live_reader(capture, source, timeout=8)
                if not self._stop.is_set():
                    self.status = f"The camera stopped sending video. Results saved · {saved}"
        except (ConfigError, VideoError) as exc:
            self.status = str(exc)
        except Exception:
            logger.exception("USB camera run failed")
            self.status = "Processing failed. Check the launch window for details."
        finally:
            self.live_detection = None
            self._notify()
