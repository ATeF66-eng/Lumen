"""Durable, ordered delivery of finalized camera observations."""

from __future__ import annotations

import base64
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event as Signal
from time import monotonic, sleep

import httpx2 as httpx

from lumen.schemas import Event, RunManifest, RunStatus, utcnow

logger = logging.getLogger(__name__)


class LiveApi:
    def __init__(self, client: httpx.Client, directory: Path) -> None:
        self.client = client
        self.directory = directory
        self.initial_manifest: RunManifest | None = None
        self.running: RunManifest | None = None
        self.delivery_failed = False

    def put(self, run_id: str, action: str, **kwargs) -> None:
        for attempt in range(3):
            try:
                response = self.client.put(f"/live/runs/{run_id}/{action}", **kwargs)
            except httpx.TransportError:
                if attempt == 2:
                    raise RuntimeError(f"live API {action} transport failed") from None
            else:
                if response.status_code == 204:
                    return
                if response.status_code < 500 or attempt == 2:
                    raise RuntimeError(f"live API {action} returned HTTP {response.status_code}")
            sleep(0.25 * (attempt + 1))

    def start(self, manifest: RunManifest) -> None:
        self.put(manifest.run_id, "start", content=manifest.model_dump_json())
        self.running = manifest

    def event(self, event: Event) -> None:
        paths = [event.evidence.clip_path, *event.evidence.keyframe_paths]
        # Leave space for JSON and base64 expansion under the 32 MiB server limit.
        if sum((self.directory / path).stat().st_size for path in paths if path) > 23 * 1024**2:
            raise RuntimeError("encoded live evidence exceeds the API upload limit")
        files = {
            path: base64.b64encode((self.directory / path).read_bytes()).decode()
            for path in paths if path is not None
        }
        self.put(event.run_id, "events", json={"event": event.model_dump(mode="json"), "files": files})

    def finish(self, *, delivery_failed: bool = False) -> None:
        if self.running is None:
            return
        manifest = RunManifest.model_validate_json((self.directory / "manifest.json").read_bytes())
        if manifest.status == RunStatus.FAILED or delivery_failed:
            manifest = manifest.model_copy(update={
                "status": RunStatus.FAILED, "error": "live pipeline failed; see worker logs",
            })
        self.put(manifest.run_id, "finish", content=manifest.model_copy(
            update={"outputs": {}},
        ).model_dump_json())


def _put_file(path: Path, text: str) -> None:
    pending = path.with_suffix(".pending")
    with pending.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


class EventDelivery:
    """Spool observations before delivery, retrying until the remote receipt is acknowledged."""

    def __init__(self, client: httpx.Client, spool: Path) -> None:
        self.client = client
        self.spool = spool
        self._wake = Signal()
        self._stop = Signal()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumen-delivery")
        self._retry: dict[Path, tuple[float, float]] = {}
        self._failed = False

    def __enter__(self) -> EventDelivery:
        self.spool.mkdir(mode=0o700, parents=True, exist_ok=True)
        for directory in self.spool.glob("run-*"):
            journal = directory / ".delivery"
            if not (journal / "initial.json").is_file() or (journal / "sealed").exists():
                continue
            try:
                initial = RunManifest.model_validate_json((journal / "initial.json").read_bytes())
                terminal = directory / "manifest.json"
                if not terminal.is_file():
                    _put_file(terminal, initial.model_copy(update={
                        "status": RunStatus.FAILED,
                        "error": "capture interrupted before finalization",
                        "finished_at": utcnow(),
                    }).model_dump_json())
                self.seal(directory)
            except (OSError, ValueError):
                logger.exception("unable to recover an interrupted delivery segment")
        self._executor.submit(self._pump)
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._wake.set()
        self._executor.shutdown(wait=True)

    def register(self, directory: Path, manifest: RunManifest) -> None:
        journal = directory / ".delivery"
        journal.mkdir(mode=0o700)
        _put_file(journal / "initial.json", manifest.model_dump_json())

    def enqueue(self, directory: Path, event: Event) -> None:
        journal = directory / ".delivery"
        _put_file(journal / f"event-{event.event_id}.json", event.model_dump_json())
        self._wake.set()

    def seal(self, directory: Path) -> None:
        journal = directory / ".delivery"
        if (journal / "initial.json").is_file():
            _put_file(journal / "sealed", "")
            self._wake.set()

    def health(self) -> dict[str, str | int]:
        return {
            "delivery": "retrying" if self._failed else "ready",
            "pending": sum(1 for _ in self.spool.glob("run-*/.delivery/event-*.json")),
        }

    def _pump(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            for directory in sorted(self.spool.glob("run-*")):
                if self._stop.is_set():
                    return
                next_at, delay = self._retry.get(directory, (0.0, 1.0))
                if monotonic() < next_at:
                    continue
                try:
                    self._deliver(directory)
                except (RuntimeError, ValueError, OSError):
                    self._retry[directory] = (monotonic() + delay, min(60.0, delay * 2))
                    logger.warning("live delivery deferred for %s", directory.name, exc_info=True)
                else:
                    self._retry.pop(directory, None)
                self._failed = bool(self._retry)
            self._wake.wait(1.0)

    def _deliver(self, directory: Path) -> None:
        journal = directory / ".delivery"
        initial_path = journal / "initial.json"
        if not initial_path.is_file():
            return
        sealed = (journal / "sealed").is_file()
        events = sorted(journal.glob("event-*.json"))
        started = journal / "started"
        if events or started.is_file():
            initial = RunManifest.model_validate_json(initial_path.read_bytes())
            api = LiveApi(self.client, directory)
            if not started.is_file():
                api.start(initial)
                _put_file(started, "")
            api.running = initial
            for path in events:
                if self._stop.is_set():
                    return
                api.event(Event.model_validate_json(path.read_bytes()))
                path.unlink()
            if sealed:
                api.finish()
        if sealed:
            shutil.rmtree(directory)
