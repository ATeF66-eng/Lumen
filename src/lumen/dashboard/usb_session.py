"""Control a private live camera subprocess from the authenticated dashboard."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from threading import Event, Lock, Thread, Timer
from time import sleep

import numpy as np

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Role
from lumen.config import get_settings
from lumen.dashboard.inference_resources import gate, register_live_session
from lumen.dashboard.live_replay import ReplayBuffer
from lumen.dashboard.model_training import running_job
from lumen.dashboard.usb_camera import LiveDetection
from lumen.ingestion.latest_frame import LatestFrameBuffer
from lumen.ingestion.usb_camera import CameraDevice, UsbCapture
from lumen.ingestion.video import VideoError

logger = logging.getLogger(__name__)
_WARM_IDLE_SECONDS = 90
_CALIBRATION_COUNTDOWN_SECONDS = 5


@dataclass(frozen=True)
class Preview:
    status: str = "Ready for Admin to connect a camera."
    model_status: str = "Models load when detection starts"
    detection: LiveDetection | None = None
    camera_id: str | None = None


class CameraSession:
    def __init__(self) -> None:
        self._lock = Lock()
        self._worker: subprocess.Popen[str] | None = None
        self._idle_timer: Timer | None = None
        self.preview = Preview()
        # Base64 JPEGs of the current run. Each run gets its own buffer.
        self.frames: LatestFrameBuffer[str] = LatestFrameBuffer()
        #: The last seconds of this run, if the site allows looking back.
        self.replay: ReplayBuffer | None = None
        self.has_video = False
        self.stopping = False
        self.running = False
        register_live_session(self)

    def _forget_replay(self) -> None:
        if self.replay is not None:
            self.replay.close()
            self.replay = None

    def prepare(self, account: AuthContext) -> None:
        if not account.is_authenticated or account.role is not Role.ADMIN:
            raise PermissionError("Camera controls are available to Admin.")
        if running_job() is not None:
            return
        with self._lock:
            if self._worker is None:
                try:
                    self._launch()
                except ValueError as exc:
                    self.preview = Preview(model_status=str(exc))

    def capture_calibration_frame(
        self,
        account: AuthContext,
        device: CameraDevice,
        *,
        on_countdown: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        """Open the camera, wait for warm-up, then read a fresh native-size frame."""
        if not account.is_authenticated or account.role is not Role.ADMIN:
            raise PermissionError("Camera controls are available to Admin.")
        with self._lock:
            if self.running:
                raise VideoError("Stop live detection before taking a calibration frame.")
            with UsbCapture(device, Event()) as capture:
                for seconds_left in range(_CALIBRATION_COUNTDOWN_SECONDS, -1, -1):
                    if on_countdown is not None:
                        on_countdown(seconds_left)
                    if seconds_left:
                        sleep(1)
                buffered = capture.frames.wait(0, timeout=0)
                cursor = buffered[0] if buffered is not None else 0
                captured = capture.frames.wait(cursor, timeout=6)
                if captured is None:
                    raise VideoError("No frame arrived from the selected camera.")
                return captured[1].image

    def _launch(self) -> subprocess.Popen[str]:
        try:
            worker = subprocess.Popen(
                [sys.executable, "-m", "lumen.dashboard.usb_worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise ValueError("Could not start the camera process.") from exc
        self._worker = worker
        self.preview = Preview(model_status="Loading the four models…")
        Thread(
            target=self._receive, args=(worker,),
            name="lumen-usb-preview", daemon=True,
        ).start()
        self._idle_timer = Timer(_WARM_IDLE_SECONDS, self._release_idle, args=(worker,))
        self._idle_timer.daemon = True
        self._idle_timer.start()
        return worker

    def release_idle(self) -> None:
        """Unload models that only wait for a start."""
        with self._lock:
            worker = self._worker
        if worker is not None:
            self._release_idle(worker)

    def _release_idle(self, worker: subprocess.Popen[str]) -> None:
        with self._lock:
            if worker is self._worker and not self.running:
                self._worker = None
                self._idle_timer = None
                self.preview = Preview()
                assert worker.stdin is not None
                worker.stdin.close()

    def start(self, account: AuthContext, device: CameraDevice) -> None:
        if not account.is_authenticated or account.role is not Role.ADMIN:
            raise PermissionError("Camera controls are available to Admin.")
        # Visitors make room by themselves within a second. Monitoring never waits for them.
        with gate, self._lock:
            if self.running:
                raise ValueError("A camera test is already running.")
            if running_job() is not None:
                raise ValueError("A model is training. Start live detection when it ends.")
            worker = self._worker or self._launch()
            assert worker.stdin is not None
            try:
                worker.stdin.write(json.dumps(asdict(device)) + "\n")
                worker.stdin.flush()
            except (OSError, ValueError) as exc:
                raise ValueError("The camera process closed. Start detection again.") from exc
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self.running = True
            self.stopping = False
            self.frames.close()
            self.frames = LatestFrameBuffer()
            self._forget_replay()
            if seconds := get_settings().live_replay_seconds:
                self.replay = ReplayBuffer(device.camera_id, seconds)
            self.has_video = False
            self.preview = Preview("Opening camera…", self.preview.model_status, camera_id=device.camera_id)

    def _receive(self, worker: subprocess.Popen[str]) -> None:
        assert worker.stdin is not None and worker.stdout is not None
        try:
            with worker.stdin, worker.stdout:
                for line in worker.stdout:
                    update = json.loads(line)
                    detection = update["detection"]
                    with self._lock:
                        if worker is self._worker:
                            self.preview = Preview(
                                update["status"], update["model_status"],
                                LiveDetection(**detection) if detection is not None else None,
                                self.preview.camera_id,
                            )
                            if detection is not None:
                                self.frames.publish(detection["jpeg"])
                                if self.replay is not None and not self.stopping:
                                    self.replay.add(detection["jpeg"])
                                self.has_video = True
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Camera preview connection failed")
            with self._lock:
                if worker is self._worker:
                    self.preview = Preview("Camera preview connection failed.")
        finally:
            exit_status = worker.wait()
            with self._lock:
                if worker is self._worker:
                    self._worker = None
                    self.running = False
                    self.frames.close()
                    self._forget_replay()
                    if self._idle_timer is not None:
                        self._idle_timer.cancel()
                        self._idle_timer = None
                    if exit_status != 0:
                        self.preview = Preview(
                            "Camera process exited. Check the launch window for details."
                        )

    def stop(self, account: AuthContext) -> None:
        if not account.is_authenticated or account.role is not Role.ADMIN:
            raise PermissionError("Camera controls are available to Admin.")
        with self._lock:
            worker = self._worker
            if not self.running or self.stopping or worker is None:
                return
            self.stopping = True
            self._forget_replay()
            if worker.stdin is not None:
                try:
                    worker.stdin.write("s")
                    worker.stdin.flush()
                except (OSError, ValueError):
                    pass
