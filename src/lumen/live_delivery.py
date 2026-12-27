"""Durable, ordered delivery of finalized camera observations.

One queue on the private disk of the camera computer: a folder for each recording segment, with its journal. The start of a
run, its observations in order, and its end are sent one after another, and each is forgotten only after the server said yes.
A yes that got lost is asked for again; the server knows every observation by its number and content, so nothing is stored
twice. What can never be delivered is set aside and counted. Nothing is dropped without being counted.

What is older than allowed is never sent. That is decided before every single request, also after the computer was off.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Event as Signal
from threading import Lock
from time import monotonic, sleep

import httpx2 as httpx

from lumen.schemas import Event, RunManifest, RunStatus, utcnow

logger = logging.getLogger(__name__)
#: Longest wait between two tries, before a random part that keeps many cameras from asking at the same moment.
_LONGEST_WAIT_S = 60.0
_MEASURE_EVERY_S = 5.0
#: Never fill the disk of the camera computer completely.
_KEEP_FREE_BYTES = 1024**3


class DeliveryError(RuntimeError):
    """Something was not delivered. ``kind`` says what to do.

    ``later``: this segment again after a while. ``blocked``: nothing works until somebody changes the setup or the network is
    back. ``never``: the server will always refuse this.
    """

    def __init__(self, text: str, kind: str, reason: str) -> None:
        super().__init__(text)
        self.kind, self.reason = kind, reason


def _refusal(action: str, status: int) -> DeliveryError:
    text = f"live API {action} returned HTTP {status}"
    if status in {401, 403}:
        return DeliveryError(text, "blocked", "credential_refused")
    if status == 404 or status < 400:
        # Also a friendly answer that is not the agreed one: a login page or a proxy took it, and Lumen never saw it.
        return DeliveryError(text, "blocked", "ingestion_off")
    if status in {408, 425, 429} or status >= 500:
        return DeliveryError(text, "later", "server_busy")
    return DeliveryError(text, "never", "refused_by_server")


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
                    raise DeliveryError(f"live API {action} transport failed", "blocked", "not_reachable") from None
            else:
                if response.status_code == 204:
                    return
                if response.status_code < 500 or attempt == 2:
                    raise _refusal(action, response.status_code)
            sleep(0.25 * (attempt + 1))

    def start(self, manifest: RunManifest) -> None:
        self.put(manifest.run_id, "start", content=manifest.model_dump_json())
        self.running = manifest

    def event(self, event: Event) -> None:
        paths = [event.evidence.clip_path, *event.evidence.keyframe_paths]
        try:
            # Leave space for JSON and base64 expansion under the 32 MiB server limit.
            if sum((self.directory / path).stat().st_size for path in paths if path) > 23 * 1024**2:
                raise DeliveryError("encoded live evidence exceeds the API upload limit", "never", "too_large")
            files = {
                path: base64.b64encode((self.directory / path).read_bytes()).decode()
                for path in paths if path is not None
            }
        except FileNotFoundError:
            raise DeliveryError("live evidence is missing", "never", "evidence_missing") from None
        self.put(event.run_id, "events", json={"event": event.model_dump(mode="json"), "files": files})

    def finish(self, *, delivery_failed: bool = False) -> None:
        if self.running is None:
            return
        manifest = RunManifest.model_validate_json((self.directory / "manifest.json").read_bytes())
        if manifest.status == RunStatus.FAILED or delivery_failed:
            manifest = manifest.model_copy(update={
                "status": RunStatus.FAILED, "error": "live pipeline failed; see worker logs" if not delivery_failed else (
                    "some observations could not be delivered; see worker logs"),
            })
        self.put(manifest.run_id, "finish", content=manifest.model_copy(
            update={"outputs": {}},
        ).model_dump_json())


def _put_file(path: Path, text: str) -> None:
    pending = path.with_suffix(".pending")
    try:
        with pending.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    except OSError:
        pending.unlink(missing_ok=True)
        raise


def _number(path: Path) -> tuple[int, str]:
    """Sort observations by their number, also after 9999."""
    tail = path.stem.rsplit("_", 1)[-1]
    return (int(tail) if tail.isascii() and tail.isdigit() else 0), path.stem


class EventDelivery:
    """Spool observations before delivery, retrying until the remote receipt is acknowledged.

    ``keep`` is how long an undelivered segment stays, ``limit_bytes`` how large the queue may become. When it is full, new
    observations are not queued any more and are counted; what is already queued keeps its place.
    """

    def __init__(
        self, client: httpx.Client, spool: Path, *, keep: timedelta = timedelta(days=7), limit_bytes: int = 10 * 1024**3,
        clock: Callable[[], datetime] = utcnow, free_bytes: Callable[[Path], int] | None = None,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.client = client
        self.spool = spool
        self._keep, self._limit, self._clock, self._jitter = keep, limit_bytes, clock, jitter
        self._free = free_bytes or (lambda path: shutil.disk_usage(path).free)
        self._destination = sha256(str(getattr(client, "base_url", "")).rstrip("/").encode()).hexdigest()
        self._wake = Signal()
        self._stop = Signal()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumen-delivery")
        self._retry: dict[Path, tuple[float, float]] = {}
        #: While nothing works at all, one segment is tried for all of them.
        self._pause = (0.0, 1.0)
        #: Why each segment waits, and why everything does.
        self._why: dict[Path, str] = {}
        self._reason = ""
        self._storage_reason = ""
        self._began: dict[Path, tuple[datetime, str]] = {}
        self._since: dict[Path, datetime] = {}
        #: Whether something was deleted since the last measurement.
        self._smaller = False
        self._bytes, self._measured_at = 0, float("-inf")
        #: Everything that was ever added, so a measurement notices what came while it was running.
        self._added = 0
        self._lock = Lock()
        self._counts = {"expired": 0, "not_queued": 0}

    def __enter__(self) -> EventDelivery:
        self.spool.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            kept = json.loads((self.spool / "counts.json").read_text(encoding="utf-8"))
            self._counts.update({name: int(kept[name]) for name in self._counts if name in kept})
        except (OSError, ValueError, TypeError):
            pass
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
        self._measure()
        self._executor.submit(self._pump)
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._wake.set()
        self._executor.shutdown(wait=True)

    # ---------- Filling ----------

    def register(self, directory: Path, manifest: RunManifest) -> None:
        journal = directory / ".delivery"
        try:
            journal.mkdir(mode=0o700)
            # Where it was meant to go. Another server later is not the same permission.
            text = manifest.model_dump_json()
            _put_file(journal / "destination", self._destination)
            # The limit of time counts from here, by the clock of this computer.
            _put_file(journal / "queued", self._clock().isoformat())
            _put_file(journal / "initial.json", text)
            self._add(len(self._destination) + len(text.encode("utf-8")))
        except OSError:
            # The camera goes on. Its observations are counted as not queued.
            self._storage_reason = "disk_full"
            logger.exception("a recording segment cannot be queued")

    def enqueue(self, directory: Path, event: Event) -> bool:
        """Queue one observation. Returns false, and counts it, when there is no room."""
        journal = directory / ".delivery"
        paths = [directory / path for path in (event.evidence.clip_path, *event.evidence.keyframe_paths) if path]
        text = event.model_dump_json()
        size = len(text.encode("utf-8"))
        files = sum(path.stat().st_size for path in paths if path.is_file())
        full = self._bytes + files + size > self._limit
        if full:
            # The estimate can hold a file twice, or one that is gone already. Nothing is refused because of an estimate.
            self._measure()
            full = self._bytes + size > self._limit
        problem = "queue_full" if full else (
            "disk_full" if self._free(self.spool) < _KEEP_FREE_BYTES or not (journal / "initial.json").is_file() else "")
        if not problem:
            try:
                _put_file(journal / f"event-{event.event_id}.json", text)
            except OSError:
                problem = "disk_full"
        self._storage_reason = problem
        if problem:
            logger.error("an observation was not queued: %s", problem)
            self._count("not_queued")
            for path in paths:
                path.unlink(missing_ok=True)
            try:
                (journal / "incomplete").touch()
            except OSError:
                logger.warning("a segment could not be marked as incomplete")
            return False
        self._add(files + size)
        self._wake.set()
        return True

    def _add(self, size: int) -> None:
        with self._lock:
            self._bytes += size
            self._added += size

    def seal(self, directory: Path) -> None:
        journal = directory / ".delivery"
        if (journal / "initial.json").is_file():
            _put_file(journal / "sealed", "")
            self._wake.set()

    def _count(self, name: str, by: int = 1) -> None:
        with self._lock:
            self._counts[name] += by
            try:
                _put_file(self.spool / "counts.json", json.dumps(self._counts))
            except OSError:
                logger.warning("delivery counts could not be saved")

    # ---------- Telling ----------

    def health(self) -> dict[str, str | int]:
        """Say how delivery is doing. Every loss has a number, and every stop a reason somebody can act on."""
        pending = sum(1 for _ in self.spool.glob("run-*/.delivery/event-*.json"))
        set_aside = sum(1 for _ in self.spool.glob("run-*/.delivery/rejected-*.json")) + sum(
            1 for path in self.spool.glob("run-*/.delivery/refused") for _ in path.parent.glob("event-*.json"))
        reason = self._storage_reason or self._reason or next(iter(list(self._why.values())), "")
        return {
            "delivery": "retrying" if reason else "ready", "pending": pending - sum(
                1 for path in self.spool.glob("run-*/.delivery/refused") for _ in path.parent.glob("event-*.json")),
            "reason": reason, "set_aside": set_aside, "bytes": self._bytes,
            **self._counts,
        }

    def _measure(self) -> None:
        with self._lock:
            before = self._added
        self._smaller, total = False, 0
        for path in self.spool.rglob("*"):
            try:
                total += path.stat().st_size if path.is_file() else 0
            except OSError:
                continue
        with self._lock:
            self._bytes, self._measured_at = total + self._added - before, monotonic()
        if self._storage_reason and total < self._limit and self._free(self.spool) >= _KEEP_FREE_BYTES:
            self._storage_reason = ""

    # ---------- Emptying ----------

    def _begun(self, directory: Path) -> tuple[datetime, str]:
        if (known := self._began.get(directory)) is not None:
            return known
        try:
            began = RunManifest.model_validate_json((directory / ".delivery/initial.json").read_bytes()).started_at
        except (OSError, ValueError):
            # Not registered, or not yet. Look again next time.
            return datetime.fromtimestamp(directory.stat().st_mtime, tz=self._clock().tzinfo), directory.name
        self._began[directory] = began, directory.name
        return self._began[directory]

    def _forget(self, directory: Path) -> None:
        for kept in (self._retry, self._why, self._began, self._since):
            kept.pop(directory, None)

    def _segments(self) -> list[tuple[datetime, Path]]:
        """Return all segments, the oldest first. Their folder names are random."""
        found = []
        for directory in self.spool.glob("run-*"):
            try:
                found.append((*self._begun(directory), directory))
            except OSError:
                continue
        return [(began, directory) for began, _, directory in sorted(found)]

    def _queued(self, directory: Path, began: datetime) -> datetime:
        """Return since when a segment waits. Segments of older versions do not say it. They began when they were recorded."""
        if (known := self._since.get(directory)) is None:
            try:
                known = datetime.fromisoformat((directory / ".delivery/queued").read_text(encoding="utf-8"))
                self._since[directory] = known
            except (OSError, ValueError):
                known = began
        return known

    def _too_old(self, directory: Path, began: datetime, times: int = 1) -> bool:
        if self._queued(directory, began) >= self._clock() - times * self._keep:
            return False
        journal = directory / ".delivery"
        # A segment that is still being recorded is never too old.
        return not (journal / "initial.json").is_file() or (journal / "sealed").is_file()

    def _expire(self, directory: Path, began: datetime) -> None:
        """Delete the observations of a segment that is too old, with their evidence, and count them.

        If the server already knows the recording, only the note that it ended stays, for as long again. Otherwise it would be
        "running" there for ever. That note holds no observation.
        """
        if not self._too_old(directory, began):
            return
        journal = directory / ".delivery"
        if (journal / "closing").is_file() and not self._too_old(directory, began, times=2):
            return
        lost = [*journal.glob("event-*.json"), *journal.glob("rejected-*.json")]
        open_there = (journal / "started").is_file() and (directory / "manifest.json").is_file() and not any(
            (journal / name).is_file() for name in ("finished", "refused")) and not self._too_old(directory, began, times=2)
        if lost:
            logger.error("delivery segment %s expired with %d undelivered observations", directory.name, len(lost))
        if open_there and lost:
            # Marked first, so a crash in between cannot make the recording look complete. If only its end was still missing at the
            # server, it is complete.
            (journal / "incomplete").touch()
        for path in lost:
            path.unlink(missing_ok=True)
        if lost:
            self._count("expired", len(lost))
        self._smaller = True
        if not open_there:
            shutil.rmtree(directory)
            self._forget(directory)
            return
        for path in directory.iterdir():
            if path.is_dir() and path != journal:
                shutil.rmtree(path)
            elif path.is_file() and path.name != "manifest.json":
                path.unlink()
        # Written last, so a crash in between lets the next round go on with it.
        (journal / "closing").touch()

    def _wait(self, delay: float) -> tuple[float, float]:
        return monotonic() + delay * self._jitter(0.75, 1.25), min(_LONGEST_WAIT_S, delay * 2)

    def _pump(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                self._round()
            except Exception:
                # The thread must not end quietly: nobody else delivers.
                logger.exception("live delivery round failed")
            self._wake.wait(1.0)

    def _round(self) -> None:
        if monotonic() - self._measured_at >= _MEASURE_EVERY_S:
            self._measure()
        # Before the first try: what became too old while the worker was off, or the line broken, must not leave any more.
        for began, directory in self._segments():
            self._expire(directory, began)
        self._send()
        if self._smaller:
            # What left makes room at once.
            self._measure()

    def _send(self) -> None:
        for began, directory in self._segments():
            if self._stop.is_set() or monotonic() < self._pause[0]:
                return
            next_at, delay = self._retry.get(directory, (0.0, 1.0))
            if monotonic() < next_at:
                continue
            try:
                self._deliver(directory, began)
            except DeliveryError as problem:
                logger.warning("live delivery deferred for %s: %s", directory.name, problem)
                if problem.kind == "blocked":
                    self._reason = problem.reason
                    self._pause = self._wait(self._pause[1])
                    return
                self._retry[directory], self._why[directory] = self._wait(delay), problem.reason
            except (RuntimeError, ValueError, OSError):
                self._retry[directory], self._why[directory] = self._wait(delay), "damaged"
                logger.warning("live delivery deferred for %s", directory.name, exc_info=True)
            else:
                self._retry.pop(directory, None)
                self._why.pop(directory, None)
                if not directory.exists():
                    self._forget(directory)

    def _worked(self) -> None:
        self._pause = (0.0, 1.0)
        self._reason = ""

    def _deliver(self, directory: Path, began: datetime) -> None:
        journal = directory / ".delivery"
        initial_path = journal / "initial.json"
        if not initial_path.is_file() or (journal / "refused").is_file() or (journal / "finished").is_file():
            return
        sealed = (journal / "sealed").is_file()
        events = sorted(journal.glob("event-*.json"), key=_number)
        started = journal / "started"
        if events and self._too_old(directory, began):
            return
        if events or started.is_file():
            destination = journal / "destination"
            if destination.is_file() and destination.read_text(encoding="utf-8") != self._destination:
                raise DeliveryError("the server address changed since this was recorded", "later", "destination_changed")
            initial = RunManifest.model_validate_json(initial_path.read_bytes())
            api = LiveApi(self.client, directory)
            if not started.is_file():
                try:
                    api.start(initial)
                except DeliveryError as problem:
                    if problem.kind == "never":
                        self._set_aside(journal / "refused", problem)
                        return
                    raise
                _put_file(started, "")
            api.running = initial
            for path in events:
                # Sending a long segment takes time too. The next round deletes what became too old meanwhile.
                if self._stop.is_set() or self._too_old(directory, began):
                    return
                try:
                    try:
                        event = Event.model_validate_json(path.read_bytes())
                    except ValueError:
                        raise DeliveryError("a queued observation is damaged", "never", "damaged") from None
                    api.event(event)
                except DeliveryError as problem:
                    if problem.kind != "never":
                        raise
                    # The others behind it are not to blame. The run will say that something is missing.
                    path.replace(path.with_name(f"rejected-{path.name.removeprefix('event-')}"))
                    logger.error("an observation was set aside: %s", problem)
                else:
                    path.unlink()
                    self._smaller = True
                    self._worked()
            if sealed:
                missing = (journal / "incomplete").is_file() or any(journal.glob("rejected-*.json"))
                try:
                    api.finish(delivery_failed=missing)
                except DeliveryError as problem:
                    if problem.kind == "never":
                        self._set_aside(journal / "refused", problem)
                        return
                    raise
                self._worked()
                if any(journal.glob("rejected-*.json")):
                    # Keep what was set aside until it expires, so somebody can look at it.
                    _put_file(journal / "finished", "")
                    return
        if sealed:
            shutil.rmtree(directory)
            self._smaller = True

    def _set_aside(self, marker: Path, problem: DeliveryError) -> None:
        _put_file(marker, problem.reason)
        logger.error("delivery segment %s was set aside: %s", marker.parent.parent.name, problem)
