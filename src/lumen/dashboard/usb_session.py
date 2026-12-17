"""Control a private live camera subprocess from the authenticated dashboard."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from dataclasses import asdict, dataclass
from threading import Lock, Thread, Timer

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Role
from lumen.dashboard.usb_camera import LiveDetection
from lumen.ingestion.usb_camera import CameraDevice

logger = logging.getLogger(__name__)
_WARM_IDLE_SECONDS = 90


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
        self.stopping = False
        self.running = False

    def prepare(self, account: AuthContext) -> None:
        if not account.is_authenticated or account.role is not Role.ADMIN:
            raise PermissionError("Camera controls are available to Admin.")
        with self._lock:
            if self._worker is None:
                try:
                    self._launch()
                except ValueError as exc:
                    self.preview = Preview(model_status=str(exc))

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
        with self._lock:
            if self.running:
                raise ValueError("A camera test is already running.")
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
            if worker.stdin is not None:
                try:
                    worker.stdin.write("s")
                    worker.stdin.flush()
                except (OSError, ValueError):
                    pass
