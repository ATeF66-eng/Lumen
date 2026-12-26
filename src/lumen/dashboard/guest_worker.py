"""Detect on visitors' own cameras, in a process of its own that stores nothing.

``isolated`` serves one turn and ends with it. ``shared`` serves several turns with one set of models.
Untrusted pictures are opened only here, never in the dashboard. See ``guest_protocol`` for the
messages and ``docs/GUEST_EXPERIENCE.md`` for the two modes.
"""

from __future__ import annotations

import io
import logging
import os
import sys
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import Any, BinaryIO, TypeVar

import cv2
import numpy as np
from PIL import Image

from lumen.alerts import TITLES
from lumen.config import ConfigError, LoadedConfig, get_settings, with_config
from lumen.dashboard.guest_protocol import read_message, write_message
from lumen.dashboard.inference_resources import hold_guest_slots
from lumen.dashboard.usb_camera import SAVE_INTERVAL_SECONDS, _live_config, load_ready_models
from lumen.events import OpenedEvent
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.latest_frame import LatestFrameBuffer
from lumen.ingestion.live import CapturedFrame, wait_for_live_reader
from lumen.ingestion.video import VideoError
from lumen.perception.base import Detector, InferencePass, PerceptionError, inference_pass
from lumen.pipeline.run import run_ingestion
from lumen.schemas import Detection, EventType, FrameResult, Keypoints, TimestampSource

_CAMERA_ID = "guest-camera"
_SOURCE = f"live://camera/{_CAMERA_ID}"
#: The pipeline never samples faster than this. The browser decides the real rate.
_FPS = 15.0
_NAMES = {
    "person": "Person", "phone": "Phone", "cell phone": "Phone", "helmet": "Helmet",
    "no_helmet": "No helmet", "vest": "Vest", "no_vest": "No vest",
}
logger = logging.getLogger(__name__)
T = TypeVar("T")
Send = Callable[..., None]


def decode_picture(data: bytes, *, max_side: int, max_pixels: int) -> np.ndarray | None:
    """Return the picture in its own shape, or None for anything that is not a normal JPEG."""
    try:
        # Read the size first: a tiny file can claim to be a picture that fills the memory.
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as header:
            width, height = header.size
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    if min(width, height) < 32 or max(width, height) > max_side or width * height > max_pixels:
        return None
    # The browser already turned the picture upright, so ignore any rotation note inside.
    return cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )


@dataclass(frozen=True)
class GuestFrame(CapturedFrame):
    """A picture with its number and the JPEG quality wanted for the answer."""

    number: int = 0
    quality: int = 70


class _GuestFrames(LatestFrameBuffer[CapturedFrame]):
    """Remember which picture the pipeline took last, because results only carry a time."""

    taken: GuestFrame | None = None

    def wait(self, after: int, timeout: float) -> tuple[int, CapturedFrame] | None:
        item = super().wait(after, timeout)
        if item is not None and isinstance(item[1], GuestFrame):
            self.taken = item[1]
        return item


class BrowserCapture:
    """Hold the newest picture that the visitor's browser sent."""

    def __init__(self, stop: Event) -> None:
        self.stop = stop
        self.frames = _GuestFrames()
        self._shape: tuple[int, ...] | None = None
        self._generation = 0

    def feed(self, image: np.ndarray, number: int, quality: int) -> None:
        if image.shape != self._shape:
            # Another camera, a turned phone, or another quality. Tracking starts again, because
            # the old positions mean nothing in the new picture.
            self._shape = image.shape
            self._generation += 1
        self.frames.publish(
            GuestFrame(image, monotonic(), _FPS, self._generation, number, quality)
        )


def private_config(loaded: LoadedConfig) -> LoadedConfig:
    """Turn off everything that stores the visitor's video or looks for registered workers."""
    config = loaded.config.model_copy(deep=True)
    config.camera.id = _CAMERA_ID
    config.camera.name = "Visitor camera"
    config.camera.resolution = None
    # People hold their phones, so a moving picture is normal here.
    config.camera.expected_static = False
    config.context = type(config.context)()
    config.perception.worker_id.enabled = False
    config.output.write_db = False
    config.output.write_jsonl = False
    config.output.annotated_video = False
    return with_config(
        loaded, config, zones=None, zones_path=None, workstations=(), workstation_paths=()
    )


@dataclass(frozen=True)
class Models:
    """What a turn needs to detect. Shared turns get wrapped models."""

    config: LoadedConfig
    person: Any
    pose: Any
    phone: Any
    ppe: Any
    checker: Detector | None


class FairTurns:
    """Run every model call on one thread and let the turns alternate.

    The model libraries keep state between calls and are not safe to call from several threads. Each
    turn waits for its own call, so at most one call per turn is ever waiting here.
    """

    def __init__(self) -> None:
        self._waiting: OrderedDict[str, tuple[Callable[[], Any], Future[Any]]] = OrderedDict()
        self._ready = Condition()
        self._last = ""
        self._closed = False
        self._thread = Thread(target=self._work, name="lumen-guest-models", daemon=True)
        self._thread.start()

    def call(self, turn: str, work: Callable[[], T]) -> T:
        future: Future[T] = Future()
        with self._ready:
            if self._closed:
                raise PerceptionError("detection is stopping")
            if turn in self._waiting:
                raise RuntimeError("a turn can only wait for one model call")
            self._waiting[turn] = work, future
            self._ready.notify()
        return future.result()

    def _next(self) -> tuple[Callable[[], Any], Future[Any]] | None:
        with self._ready:
            self._ready.wait_for(lambda: self._closed or self._waiting)
            if self._closed:
                for _, future in self._waiting.values():
                    future.set_exception(PerceptionError("detection is stopping"))
                self._waiting.clear()
                return None
            # Calls wait in arrival order. The turn served last goes behind any other.
            turn = next((name for name in self._waiting if name != self._last), self._last)
            self._last = turn
            return self._waiting.pop(turn)

    def _work(self) -> None:
        while (item := self._next()) is not None:
            work, future = item
            try:
                future.set_result(work())
            except BaseException as exc:
                future.set_exception(exc)

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._ready.notify_all()


class SharedModel:
    """One turn's view of a shared model. Everything that differs between calls stays here."""

    def __init__(self, model: Any, turns: FairTurns, turn: str) -> None:
        self._model, self._turns, self._turn = model, turns, turn
        self.last_inference_pass = InferencePass(False, False)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def _run(self, method: str, frame: np.ndarray, **values: Any) -> Any:
        def work() -> tuple[Any, InferencePass]:
            answer = getattr(self._model, method)(frame, **values)
            # Read it in the same step, before another turn's call replaces it.
            return answer, inference_pass(self._model)

        answer, self.last_inference_pass = self._turns.call(self._turn, work)
        return answer

    def detect(self, frame: np.ndarray, *, frame_index: int, camera_id: str) -> list[Detection]:
        return self._run("detect", frame, frame_index=frame_index, camera_id=camera_id)

    def detect_phones(
        self, frame: np.ndarray, *, confidence: float, class_names: Sequence[str],
        region: tuple[int, int, int, int] | None, frame_index: int, camera_id: str,
    ) -> list[Detection]:
        return self._run(
            "detect_phones", frame, confidence=confidence, class_names=class_names,
            region=region, frame_index=frame_index, camera_id=camera_id,
        )

    def estimate(
        self, frame: np.ndarray, *, detections: list[Detection], frame_index: int, camera_id: str,
    ) -> list[Keypoints]:
        return self._run(
            "estimate", frame, detections=detections, frame_index=frame_index, camera_id=camera_id,
        )


def share_models(models: Models, turns: FairTurns, turn: str) -> Models:
    """Give one turn its own view of every model."""
    return Models(
        models.config,
        *(SharedModel(item, turns, turn)
          for item in (models.person, models.pose, models.phone, models.ppe)),
        checker=None if models.checker is None else SharedModel(models.checker, turns, turn),
    )


def failure_code(error: BaseException) -> str:
    """Name a failure without exposing its text to visitors."""
    text = str(error).lower()
    if "out of memory" in text or isinstance(error, MemoryError):
        return "memory"
    if "cuda" in text or "tensorrt" in text:
        return "gpu"
    if isinstance(error, (ConfigError, VideoError, PerceptionError, OSError)):
        return "models"
    return "worker"


class GuestTurn:
    """One visitor: own pictures, own tracking, own events. Nothing here is shared or stored."""

    def __init__(
        self, name: str, send: Send, models: Callable[[], Models], *, max_side: int, max_pixels: int,
    ) -> None:
        self.name = name
        self._send, self._models = send, models
        self._limits = {"max_side": max_side, "max_pixels": max_pixels}
        self._stop = Event()
        self.capture = BrowserCapture(self._stop)
        self._pictures: LatestFrameBuffer[tuple[int, int, bytes]] = LatestFrameBuffer()
        self._events: deque[dict[str, str]] = deque(maxlen=5)
        self._status = "loading"
        self._times: deque[float] = deque(maxlen=20)
        self._threads = [
            Thread(target=self._decode, name="lumen-guest-decode", daemon=True),
            Thread(target=self._detect, name="lumen-guest-run", daemon=True),
        ]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def picture(self, number: int, quality: int, data: bytes) -> None:
        """Take a new picture. One that was not opened yet is replaced."""
        self._pictures.publish((number, quality, data))

    def stop(self) -> None:
        self._stop.set()
        self._pictures.close()
        self.capture.frames.close()

    def join(self, timeout: float) -> None:
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout)

    def _decode(self) -> None:
        cursor = 0
        while not self._stop.is_set():
            item = self._pictures.wait(cursor, 0.5)
            if item is None:
                continue
            cursor, (number, quality, data) = item
            image = decode_picture(data, **self._limits)
            if image is not None:
                self.capture.feed(image, number, quality)

    def _say(self, status: str) -> None:
        self._status = status
        self._tell()

    def _tell(self) -> None:
        self._send({
            "kind": "state", "session": self.name, "status": self._status,
            "events": list(self._events),
        })

    def _opened(self, event: OpenedEvent) -> None:
        missing = ", ".join(map(str, event.params.get("missing_items") or ()))
        title = TITLES["en"][EventType(event.event_type)]
        self._events.append({
            "id": event.event_id, "text": f"{title}: {missing}" if missing else title,
        })
        self._tell()

    def _publish(self, annotated: np.ndarray, result: FrameResult) -> None:
        taken = self.capture.frames.taken
        if self._stop.is_set() or taken is None:
            return
        ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, taken.quality])
        if not ok:
            return
        now = monotonic()
        self._times.append(now)
        fps = (len(self._times) - 1) / max(now - self._times[0], 1e-6)
        if self._status != "detecting":
            self._say("detecting")
        classes = Counter(_NAMES.get(item.class_name, item.class_name) for item in result.detections)
        self._send({
            "kind": "result", "session": self.name, "frame": taken.number,
            "objects": len(result.detections), "classes": classes, "fps": round(fps, 1),
            "ms": round(result.processing_ms, 1),
        }, jpeg.tobytes())

    def _detect(self) -> None:
        try:
            self._say("loading")
            models = self._models()
            private = private_config(models.config)
            self._say("warming")
            while not self._stop.is_set():
                reader = wait_for_live_reader(self.capture, _SOURCE, timeout=5)
                if reader is None:
                    continue
                # Starting again now and then keeps the memory of a long turn small.
                reader.max_duration_s = SAVE_INTERVAL_SECONDS
                run_ingestion(
                    video_path=_SOURCE, reader=reader, camera_id=_CAMERA_ID,
                    loaded_config=private, probe_container=False, ephemeral=True,
                    timestamp_anchor=TimestampAnchor(reader.started_at, TimestampSource.CLI),
                    detector=models.person, pose_estimator=models.pose,
                    phone_detector=models.phone, ppe_detector=models.ppe,
                    person_checker=models.checker,
                    on_frame=self._publish, on_event_opened=self._opened,
                )
        except Exception as exc:
            if not self._stop.is_set():
                logger.exception("visitor detection failed")
                self._send({
                    "kind": "failed", "session": self.name, "code": failure_code(exc),
                    "detail": str(exc)[:500],
                })


class Worker:
    """Read messages, keep the turns, and share one set of models between them."""

    def __init__(self, output: BinaryIO, *, shared: bool, places: int) -> None:
        self._output, self._shared, self._places = output, shared, places
        self._writing = Lock()
        self._models: Future[Models] = Future()
        self._fair = FairTurns() if shared else None
        self.turns: dict[str, GuestTurn] = {}

    def send(self, meta: dict[str, Any], payload: bytes = b"") -> None:
        with self._writing:
            write_message(self._output, meta, payload)

    def load(self) -> None:
        """Load the models once. A failure ends the process, so the memory is free again."""
        began = monotonic()

        def work() -> tuple[Models, str]:
            loaded = _live_config()
            models, checker, summary = load_ready_models(loaded.config)
            return Models(
                loaded, models.person, models.pose, models.phone, models.ppe, checker
            ), summary

        try:
            models, summary = self._fair.call("", work) if self._fair else work()
        except Exception as exc:
            logger.exception("visitor detection models did not load")
            self._failed(failure_code(exc), str(exc))
            self._models.set_exception(exc)
            return
        self.send({"kind": "ready", "seconds": round(monotonic() - began, 2), "models": summary})
        self._models.set_result(models)

    def _failed(self, code: str, detail: str) -> None:
        self.send({"kind": "failed", "code": code, "detail": detail[:500]})

    def _models_for(self, name: str) -> Models:
        models = self._models.result()
        return share_models(models, self._fair, name) if self._fair is not None else models

    def handle(self, meta: dict[str, Any], payload: bytes) -> None:
        name, action = str(meta["session"]), meta["do"]
        if action == "open":
            settings = get_settings()
            if name not in self.turns and len(self.turns) < (self._places if self._shared else 1):
                turn = self.turns[name] = GuestTurn(
                    name, self.send, lambda: self._models_for(name),
                    max_side=settings.guest_max_side, max_pixels=settings.guest_max_pixels,
                )
                turn.start()
        elif action == "picture" and name in self.turns:
            self.turns[name].picture(int(meta["frame"]), int(meta["quality"]), payload)
        elif action == "close" and name in self.turns:
            self.turns.pop(name).stop()

    def run(self, stream: BinaryIO) -> None:
        """Work until the dashboard closes the pipe or is gone."""
        held = hold_guest_slots(self._places, every=self._shared)
        if held is None:
            self._failed("busy", "Another Lumen process already runs visitor detection.")
            return
        Thread(target=self.load, name="lumen-guest-load", daemon=True).start()
        try:
            while (message := read_message(stream)) is not None:
                self.handle(*message)
        finally:
            turns = list(self.turns.values())
            for turn in turns:
                turn.stop()
            for turn in turns:
                turn.join(1.0)
            if self._fair is not None:
                self._fair.close()


def main() -> None:
    # Keep results apart from library messages, which native code also writes.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    worker = Worker(output, shared=sys.argv[1] == "shared", places=int(sys.argv[2]))
    try:
        worker.run(sys.stdin.buffer)
    except (OSError, ValueError, KeyError):
        logger.warning("the connection to the dashboard broke")
    # The turns have stopped and nothing is left to save. Normal interpreter shutdown can hang in the
    # model libraries, so leave directly; the operating system frees the memory and the locks.
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
