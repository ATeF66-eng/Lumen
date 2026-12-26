"""Run visitor detection outside the dashboard process.

``isolated`` starts one process per turn. ``shared`` keeps one process with one set of models for all
visitors. Both speak the messages in :mod:`lumen.dashboard.guest_protocol`, and both look the same to
the rest of the dashboard: one :class:`GuestCamera` per turn.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median
from threading import Condition, Event, Lock, Thread, Timer
from time import monotonic
from typing import Any

from lumen.dashboard.guest_protocol import JPEG_QUALITY, read_message, write_message

logger = logging.getLogger(__name__)
#: How long a process may take to stop by itself before it is ended.
STOP_SECONDS = 4.0
#: Loading the models from a cold disk took 12 seconds on the reference laptop.
START_SECONDS = 90.0
#: A process that takes nothing from its input for this long is stuck.
STUCK_SECONDS = 5.0
COMMAND = (sys.executable, "-m", "lumen.dashboard.guest_worker")


@dataclass(frozen=True)
class Result:
    """One picture with the detections drawn in."""

    jpeg: bytes
    frame: int
    objects: int
    fps: float
    milliseconds: float
    classes: dict[str, int]


class GuestProcess:
    """One detection process and the turns inside it."""

    def __init__(self, *, shared: bool, places: int) -> None:
        self.shared = shared
        self.started = monotonic()
        self.failure = ""
        self.detail = ""
        #: Failures of single turns inside a shared process.
        self.problems: list[tuple[str, str]] = []
        self.model_status = "Loading"
        self.load_seconds: float | None = None
        self.stop_seconds: float | None = None
        self._cameras: dict[str, GuestCamera] = {}
        self._lock = Lock()
        self._writing = Lock()
        self._write_began: float | None = None
        self._closing = False
        self._gone = Event()
        self._process = subprocess.Popen(
            [*COMMAND, "shared" if shared else "isolated", str(places)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        Thread(target=self._receive, name="lumen-guest-results", daemon=True).start()

    @property
    def running(self) -> bool:
        if self.load_seconds is None and monotonic() - self.started > START_SECONDS:
            self.fail("timeout", "The models did not load in time.")
        return not self._closing and not self._gone.is_set()

    @property
    def gone(self) -> bool:
        return self._gone.is_set()

    @property
    def cameras(self) -> int:
        with self._lock:
            return len(self._cameras)

    def add(self, camera: GuestCamera) -> None:
        with self._lock:
            self._cameras[camera.session] = camera
        self.send({"do": "open", "session": camera.session})

    def remove(self, camera: GuestCamera) -> None:
        with self._lock:
            self._cameras.pop(camera.session, None)
        if self.shared:
            self.send({"do": "close", "session": camera.session})
        else:
            self.close()

    def send(self, meta: dict[str, Any], payload: bytes = b"", *, wait: bool = True) -> bool:
        """Write one message. With ``wait`` off, give up while another one is being written."""
        if not self._writing.acquire(timeout=STUCK_SECONDS if wait else 0):
            if wait:
                self.fail("stuck", "The detection process stopped reading its input.")
            return False
        self._write_began = monotonic()
        try:
            assert self._process.stdin is not None
            write_message(self._process.stdin, meta, payload)
            return True
        except (OSError, ValueError):
            self.close()
            return False
        finally:
            self._write_began = None
            self._writing.release()

    def check(self) -> None:
        """End a process that is stuck in the middle of a message."""
        began = self._write_began
        if began is not None and monotonic() - began > STUCK_SECONDS:
            self.fail("stuck", "The detection process stopped reading its input.")

    def fail(self, code: str, detail: str) -> None:
        """Keep the reason for administrators, then stop."""
        self.failure, self.detail = self.failure or code, self.detail or detail
        self.close()

    def _receive(self) -> None:
        assert self._process.stdout is not None
        try:
            while (message := read_message(self._process.stdout)) is not None:
                self._handle(*message)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning("A visitor detection process sent unreadable results.")
            self.failure = self.failure or "worker"
        finally:
            self.close()

    def _handle(self, meta: dict[str, Any], payload: bytes) -> None:
        kind = meta["kind"]
        if kind == "ready":
            self.load_seconds = float(meta["seconds"])
            self.model_status = str(meta["models"])[:200]
            return
        if kind == "failed" and not meta.get("session"):
            self.fail(str(meta["code"])[:40], str(meta.get("detail", ""))[:500])
            return
        with self._lock:
            camera = self._cameras.get(str(meta["session"]))
        # Results of a turn that already ended have no receiver and are dropped here.
        if camera is None:
            return
        if kind != "failed":
            camera.receive(kind, meta, payload)
            return
        code, detail = str(meta["code"])[:40], str(meta.get("detail", ""))[:500]
        if self.shared and code not in {"memory", "gpu"}:
            # Only this turn is affected. The others continue.
            self.problems.append((code, detail))
            camera.close()
        else:
            self.fail(code, detail)

    def close(self) -> None:
        """Ask the process to stop, and end it if it does not. Returns at once."""
        with self._lock:
            if self._closing:
                return
            self._closing = True
            cameras = list(self._cameras.values())
        for camera in cameras:
            camera.end()
        Thread(target=self._finish, name="lumen-guest-stop", daemon=True).start()

    def _finish(self) -> None:
        began = monotonic()
        # Closing the pipe is the signal to stop. A process that no longer reads would block a
        # writer, so the time limit covers that too.
        killer = Timer(STOP_SECONDS, self._process.kill)
        killer.daemon = True
        killer.start()
        try:
            assert self._process.stdin is not None
            with self._writing:
                self._process.stdin.close()
        except (OSError, ValueError):
            pass
        self._process.wait()
        killer.cancel()
        self.stop_seconds = monotonic() - began
        if self._process.returncode and not self.failure and self.stop_seconds < STOP_SECONDS:
            self.failure = "worker"
            self.detail = f"The detection process ended with code {self._process.returncode}."
        self._gone.set()


class GuestCamera:
    """One turn's pictures and results. Keeps only the newest result, in memory."""

    def __init__(self, process: GuestProcess, session: str) -> None:
        self.process, self.session = process, session
        self.started = self.last_picture = monotonic()
        self.status = "loading"
        self.events: list[dict[str, Any]] = []
        self.metrics = TurnMetrics()
        self._condition = Condition()
        self._result: Result | None = None
        self.last_frame = 0
        self._ended = False
        process.add(self)

    @property
    def running(self) -> bool:
        return not self._ended and self.process.running

    @property
    def gone(self) -> bool:
        """A shared process stays, so there only this turn has to end."""
        return self._ended if self.process.shared else self.process.gone

    def submit(self, picture: bytes, frame: int, quality: str) -> None:
        """Pass on a picture. Late older ones, and ones that find the way busy, are dropped."""
        with self._condition:
            self.last_picture = monotonic()
            self.metrics.received += 1
            self.metrics.bytes_in += len(picture)
            if frame <= self.last_frame:
                self.metrics.dropped += 1
                return
            self.last_frame = frame
        meta = {
            "do": "picture", "session": self.session, "frame": frame,
            "quality": JPEG_QUALITY[quality],
        }
        if not self.process.send(meta, picture, wait=False):
            self.metrics.dropped += 1

    def receive(self, kind: str, meta: dict[str, Any], jpeg: bytes) -> None:
        with self._condition:
            if self._ended:
                return
            if kind == "state":
                self.status = str(meta["status"])
                self.events = [
                    {"id": str(item["id"]), "text": str(item["text"])[:200]}
                    for item in meta["events"][-5:]
                ]
            elif kind == "result":
                result = Result(
                    jpeg, int(meta["frame"]), int(meta["objects"]), float(meta["fps"]),
                    float(meta["ms"]),
                    {str(name)[:40]: int(count) for name, count in meta["classes"].items()},
                )
                if self.metrics.first_result_seconds is None:
                    self.metrics.first_result_seconds = monotonic() - self.started
                self.metrics.processed += 1
                self.metrics.milliseconds.append(result.milliseconds)
                self.metrics.fps = result.fps
                self._result = result
                self._condition.notify_all()

    def take(self, timeout: float) -> Result | None:
        """Wait for a result nobody has fetched yet. Each one is handed out once."""
        with self._condition:
            self._condition.wait_for(lambda: self._ended or self._result is not None, timeout)
            result, self._result = self._result, None
            if result is not None:
                self.metrics.sent += 1
                self.metrics.bytes_out += len(result.jpeg)
            return result

    def end(self) -> None:
        """Forget the pictures and results of this turn."""
        with self._condition:
            self._ended = True
            self._result = None
            self.events = []
            self._condition.notify_all()

    def close(self) -> None:
        if not self._ended:
            self.end()
            self.process.remove(self)


@dataclass
class TurnMetrics:
    """Numbers about one turn. No pictures, no detections, and no account."""

    received: int = 0
    dropped: int = 0
    rejected: int = 0
    processed: int = 0
    sent: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    fps: float = 0.0
    first_result_seconds: float | None = None
    milliseconds: deque[float] = field(default_factory=lambda: deque(maxlen=300))

    @property
    def median_milliseconds(self) -> float | None:
        values = list(self.milliseconds)
        return median(values) if values else None


class GuestRuntime:
    """Create cameras in the configured mode and remember how the last ones went."""

    def __init__(self, *, places: int, shared_idle_seconds: float) -> None:
        self._places, self._idle_seconds = places, shared_idle_seconds
        self._lock = Lock()
        self._shared: GuestProcess | None = None
        self._processes: list[GuestProcess] = []
        self._shared_failures = 0
        self._empty_since: float | None = None
        self._serial = 0
        self.last_failure = ""
        self.last_problem = ""
        self.load_seconds: float | None = None
        self.stop_seconds: float | None = None
        self.model_status = ""
        self.failures: Counter[str] = Counter()

    def mode(self, wanted: str) -> str:
        """Shared detection that failed twice in a row falls back to separate processes."""
        return "isolated" if self._shared_failures >= 2 else wanted

    def retry_shared(self) -> None:
        self._shared_failures = 0

    def start(self, wanted: str) -> GuestCamera:
        with self._lock:
            self._serial += 1
            session = str(self._serial)
            if self.mode(wanted) == "shared":
                if self._shared is None or not self._shared.running:
                    self._shared = self._launch(shared=True)
                self._empty_since = None
                return GuestCamera(self._shared, session)
            return GuestCamera(self._launch(shared=False), session)

    def _launch(self, *, shared: bool) -> GuestProcess:
        process = GuestProcess(shared=shared, places=self._places)
        self._processes.append(process)
        return process

    @property
    def shared_loaded(self) -> bool:
        return self._shared is not None and self._shared.running

    def tick(self, *, keep_shared: bool) -> None:
        """Collect the numbers of finished processes, and unload shared models nobody uses."""
        with self._lock:
            shared = self._shared
            if shared is not None and shared.running:
                if shared.cameras:
                    self._empty_since = None
                elif self._empty_since is None:
                    self._empty_since = monotonic()
                if not shared.cameras and (
                    not keep_shared
                    or monotonic() - (self._empty_since or 0) >= self._idle_seconds
                ):
                    shared.close()
            for process in list(self._processes):
                if process.load_seconds is not None:
                    self.load_seconds = process.load_seconds
                    self.model_status = process.model_status
                process.check()
                while process.problems:
                    self._note(*process.problems.pop(0))
                if not process.gone:
                    continue
                self._processes.remove(process)
                self.stop_seconds = process.stop_seconds
                if process.failure:
                    self._note(process.failure, process.detail)
                if process.shared:
                    self._shared_failures = self._shared_failures + 1 if process.failure else 0
                if process is self._shared:
                    self._shared = None

    def _note(self, code: str, detail: str) -> None:
        self.failures[code] += 1
        self.last_failure, self.last_problem = code, detail

    @property
    def processes(self) -> int:
        with self._lock:
            return len(self._processes)

    def close(self) -> None:
        with self._lock:
            processes = list(self._processes)
        for process in processes:
            process.close()
