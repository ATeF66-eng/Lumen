"""One shared Windows camera run for authenticated dashboard sessions."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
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
from lumen.perception.base import Detector, PoseEstimator
from lumen.perception.factory import (
    build_detector,
    build_phone_detector,
    build_pose_estimator,
    build_ppe_detector,
)
from lumen.pipeline.run import run_ingestion
from lumen.schemas import Detection, FrameResult, TimestampSource

RUN_SECONDS = 90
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
    person: Detector
    pose: PoseEstimator
    phone: Detector
    ppe: Detector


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
            loaded = _live_config()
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
        perception = config.perception
        for part in (perception.detector, perception.pose, perception.phone_detection, perception.ppe):
            if not part.model:
                raise VideoError("Live detection requires person, pose, phone and PPE models.")
            weight = Path(part.model).resolve()
            if not weight.is_file():
                raise VideoError(f"Missing live model: {weight.name}.")

        self.model_status = "Loading person, pose, phone and PPE models…"
        person = build_detector(perception.detector)
        pose = build_pose_estimator(perception.pose)
        phone = build_phone_detector(perception.phone_detection, perception.detector)
        ppe = build_ppe_detector(perception.ppe, perception.detector)
        if phone is None or ppe is None:
            raise VideoError(
                "Both dedicated phone and PPE models are required for live detection."
            )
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
        device = person.model_info.device or "CPU"
        self.model_status = f"4 models ready · {device.upper()}"
        return _LiveModels(person, pose, phone, ppe)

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
                reader.max_duration_s = RUN_SECONDS
                loaded = _bind_usb_camera(
                    loaded, device, (reader.metadata.width, reader.metadata.height),
                )
                result = run_ingestion(
                    video_path=source, reader=reader, camera_id=device.camera_id,
                    loaded_config=loaded, probe_container=False,
                    timestamp_anchor=TimestampAnchor(reader.started_at, TimestampSource.CLI),
                    detector=models.person, pose_estimator=models.pose, phone_detector=models.phone,
                    ppe_detector=models.ppe, on_frame=self._publish_detection,
                )
                self.status = (
                    f"Test saved · {result.processed_frames} samples · {result.event_count} alerts"
                )
        except (ConfigError, VideoError) as exc:
            self.status = str(exc)
        except Exception:
            logger.exception("USB camera run failed")
            self.status = "Processing failed. Check the launch window for details."
        finally:
            self.live_detection = None
            self._notify()
