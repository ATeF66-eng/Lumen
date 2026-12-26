"""Run the model in use and another one over the same recording, and count where they differ.

This is the part that analyzes. It runs in a process of its own, which :mod:`lumen.dashboard.shadow_evaluation`
starts, watches, and ends. Each model gets its own complete pass through the normal pipeline in its mode that stores
nothing, so trackers, rules, and random numbers are never shared. Without labels a difference is only a difference:
nothing here says which model is right.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
import random
import sys
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter
from typing import IO, Any, Literal
from zlib import crc32

import cv2
import numpy as np
from pydantic import ConfigDict, Field

from lumen.config import LoadedConfig
from lumen.eval.comparison import ModelRef, Setup
from lumen.eval.review_learning import match
from lumen.events import OpenedEvent
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.video import FrameSample, VideoError, VideoReader
from lumen.perception.base import PerceptionError
from lumen.schemas import EventType, FrameResult, LumenModel

SHADOW_SCHEMA_VERSION = "1.0"
#: Two observations are the same one if they have the same kind and place, and begin this close together.
SAME_START_S = 2.0
_WARMUP = 10
_MIN_TIMED = 20
_SLOW_WINDOW = 15
_EXAMPLES = 12


class _ResultModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Budget(_ResultModel):
    """What one evaluation may use. It ends early instead of using more."""

    #: The stretch of each recording, in video seconds.
    start_s: float = Field(default=0.0, ge=0)
    seconds: float = Field(default=120.0, gt=0, le=3600)
    recordings: int = Field(default=3, ge=1, le=20)
    #: Graphics memory for the models, and memory of the whole process.
    gpu_mb: int = Field(default=1000, ge=64)
    memory_mb: int = Field(default=4000, ge=512)
    #: Half of the last pictures must be faster than this.
    frame_ms: float = Field(default=500.0, gt=0)
    timeout_s: float = Field(default=1800.0, gt=0)


class Coverage(_ResultModel):
    """The part of a recording that both models saw."""

    start_s: float
    end_s: float
    recording_s: float
    frames: int
    frames_per_second: float
    #: Whether this is the whole recording.
    complete: bool
    #: Why it ended before the planned end, if it did.
    stopped: str | None = None


class ClassAgreement(_ResultModel):
    """Boxes of one class. ``both`` were in the same place in the same picture."""

    name: str
    both: int
    only_current: int
    only_candidate: int
    mean_confidence_current: float | None
    mean_confidence_candidate: float | None


class ObservationAgreement(_ResultModel):
    """Observations of one kind that the rules opened."""

    event_type: EventType
    both: int
    only_current: int
    only_candidate: int


class SideRuntime(_ResultModel):
    """Time for one picture through the whole pipeline, after a warm-up."""

    p50_ms: float
    p95_ms: float
    samples: int


class FrameReference(_ResultModel):
    """Where a difference can be found again. No picture is kept."""

    frame_index: int
    video_time_s: float
    only_current: int
    only_candidate: int


class RecordingResult(_ResultModel):
    """Both models on one recording. ``reasons`` says why there are no numbers."""

    run_id: str
    camera_id: str
    #: ``recording``: the settings that recording was analyzed with. ``in_use``: today's settings without zones,
    #: because the recording's own cannot be proven.
    settings: Literal["recording", "in_use"]
    reasons: tuple[str, ...] = ()
    coverage: Coverage | None = None
    #: Fingerprint of the numbers, times, and content of all pictures. Both models saw exactly these.
    frames_digest: str | None = None
    frames_that_differ: int | None = None
    classes: tuple[ClassAgreement, ...] = ()
    observations: tuple[ObservationAgreement, ...] = ()
    current_runtime: SideRuntime | None = None
    candidate_runtime: SideRuntime | None = None
    examples: tuple[FrameReference, ...] = ()


class ShadowResult(_ResultModel):
    """Totals only. There is no picture, no path, and no judgement about right and wrong."""

    schema_version: Literal["1.0"] = SHADOW_SCHEMA_VERSION
    shadow_id: str
    created_at: datetime
    model: Literal["phone", "ppe", "person"]
    current: ModelRef
    candidate: ModelRef
    setup: Setup
    budget: Budget
    recordings: tuple[RecordingResult, ...]
    #: The comparison of the same two files on labelled images, if there is one.
    comparison_id: str | None = None
    #: Nobody labelled these recordings, so no error can be counted.
    labels: Literal["none"] = "none"


# ---------- What the process is told ----------


@dataclass(frozen=True)
class Recording:
    """One recording, with settings that differ in one model file only."""

    run_id: str
    camera_id: str
    video: Path
    anchor: TimestampAnchor
    settings: Literal["recording", "in_use"]
    current: LoadedConfig
    candidate: LoadedConfig


@dataclass(frozen=True)
class Job:
    """Everything one evaluation needs."""

    model: str
    weights: tuple[Path, Path]
    confidence: float
    image_size: int
    recordings: tuple[Recording, ...]
    budget: Budget
    seed: int = 0
    #: Test doubles: called with ``current`` or ``candidate``, returns arguments for ``run_ingestion``.
    backends: Callable[[str], dict[str, Any]] | None = None


class ShadowError(RuntimeError):
    """The evaluation cannot go on. ``code`` says why."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


# ---------- One pass ----------


class _Stretch(VideoReader):
    """Read one stretch, note every picture, and stop when the models are too slow."""

    def __init__(self, path: Path, budget: Budget, limit: int | None) -> None:
        super().__init__(path)
        self._budget, self._limit = budget, limit
        self.keys: list[tuple[int, float, int]] = []
        self.stopped: str | None = None

    def iter_sampled(
        self, target_fps: float, max_inference_width: int = 1280, max_frames: int | None = None, *,
        start_s: float = 0.0,
    ) -> Iterator[FrameSample]:
        recent: deque[float] = deque(maxlen=_SLOW_WINDOW)
        end = self._budget.start_s + self._budget.seconds
        for sample in super().iter_sampled(target_fps, max_inference_width, start_s=self._budget.start_s):
            if sample.video_time_s >= end or len(self.keys) == self._limit:
                self.termination_reason = "processing_limit"
                return
            # The models may change the picture, so it is noted first.
            self.keys.append((sample.frame_index, sample.video_time_s, crc32(np.ascontiguousarray(sample.original))))
            begin = perf_counter()
            yield sample
            recent.append((perf_counter() - begin) * 1000)
            if len(recent) == _SLOW_WINDOW and median(recent) > self._budget.frame_ms:
                self.stopped, self.termination_reason = "too_slow", "processing_limit"
                return
        if self.termination_reason not in {"end_of_input", "processing_limit"}:
            self.stopped = "video_ended_early"


@dataclass
class _Pass:
    keys: list[tuple[int, float, int]] = field(default_factory=list)
    boxes: list[list[tuple[str, list[float]]]] = field(default_factory=list)
    #: The number of the picture in which an observation opened, its kind and place, and its beginning.
    opened: list[tuple[int, tuple[EventType, str | None, str | None], float]] = field(default_factory=list)
    milliseconds: list[float] = field(default_factory=list)
    stopped: str | None = None
    recording_s: float = 0.0
    reached_end: bool = False


def _fresh_start(seed: int) -> None:
    """Give a pass its own random numbers and an empty graphics card."""
    gc.collect()
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    if (torch := sys.modules.get("torch")) is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.empty_cache()


def _analyze(
    job: Job, recording: Recording, side: Literal["current", "candidate"], limit: int | None,
    progress: Callable[[float], None],
) -> _Pass:
    from lumen.pipeline.run import run_ingestion

    _fresh_start(job.seed)
    result = _Pass()

    def keep(_: np.ndarray, frame: FrameResult) -> None:
        result.boxes.append([
            (item.class_name, [*item.bbox, 0.0, item.confidence]) for item in frame.detections
        ])
        result.milliseconds.append(frame.processing_ms)
        progress(min(1.0, (frame.video_time_s - job.budget.start_s) / seconds))

    def opened(event: OpenedEvent) -> None:
        place = event.event_type, event.key.zone_id, event.key.workstation_id
        # The picture in which it opened is still being worked on.
        result.opened.append((len(result.boxes), place, event.start_video_time_s))

    with _Stretch(recording.video, job.budget, limit) as reader:
        rest = reader.metadata.duration_s - job.budget.start_s
        seconds = min(job.budget.seconds, rest) if rest > 0 else job.budget.seconds
        run_ingestion(
            # The pipeline promises to store nothing only for sources that are not files.
            video_path=f"live://camera/{recording.camera_id}", reader=reader, ephemeral=True,
            camera_id=recording.camera_id, loaded_config=getattr(recording, side),
            timestamp_anchor=recording.anchor, probe_container=False, on_frame=keep, on_event_opened=opened,
            **(job.backends(side) if job.backends is not None else {}),
        )
        result.keys, result.stopped = reader.keys, reader.stopped
        result.recording_s = reader.metadata.duration_s
        result.reached_end = reader.termination_reason == "end_of_input"
    return result


# ---------- Counting ----------


def agreement(
    name: str, current: Sequence[Sequence[list[float]]], candidate: Sequence[Sequence[list[float]]],
) -> ClassAgreement:
    """Compare the boxes of one class picture by picture, matched as everywhere else in Lumen."""
    both = only_current = only_candidate = 0
    for first, second in zip(current, candidate, strict=True):
        hits, extra = match(list(first), list(second))
        both, only_current, only_candidate = both + hits, only_current + len(first) - hits, only_candidate + extra

    def mean(side: Sequence[Sequence[list[float]]]) -> float | None:
        values = [row[5] for rows in side for row in rows]
        return round(float(np.mean(values)), 4) if values else None

    return ClassAgreement(
        name=name, both=both, only_current=only_current, only_candidate=only_candidate,
        mean_confidence_current=mean(current), mean_confidence_candidate=mean(candidate),
    )


def _observations(current: _Pass, candidate: _Pass, count: int) -> tuple[ObservationAgreement, ...]:
    starts: list[dict[tuple, list[float]]] = []
    for side in (current, candidate):
        found: dict[tuple, list[float]] = defaultdict(list)
        for picture, place, start in side.opened:
            if picture < count:
                found[place].append(start)
        starts.append(found)
    totals: dict[EventType, list[int]] = defaultdict(lambda: [0, 0, 0])
    for place in {*starts[0], *starts[1]}:
        free = sorted(starts[1].get(place, []))
        for start in sorted(starts[0].get(place, [])):
            near = [other for other in free if abs(other - start) <= SAME_START_S]
            if near:
                free.remove(min(near, key=lambda other: abs(other - start)))
            totals[place[0]][0 if near else 1] += 1
        totals[place[0]][2] += len(free)
    return tuple(
        ObservationAgreement(event_type=kind, both=both, only_current=first, only_candidate=second)
        for kind, (both, first, second) in sorted(totals.items())
    )


def _runtime(milliseconds: Sequence[float]) -> SideRuntime | None:
    timed = milliseconds[_WARMUP:]
    if len(timed) < _MIN_TIMED:
        return None
    return SideRuntime(
        p50_ms=round(float(np.percentile(timed, 50)), 2), p95_ms=round(float(np.percentile(timed, 95)), 2),
        samples=len(timed),
    )


def compare_recording(job: Job, recording: Recording, progress: Callable[[float], None]) -> RecordingResult:
    """Run both models over one recording, one after the other, and count."""
    base = {"run_id": recording.run_id, "camera_id": recording.camera_id, "settings": recording.settings}
    first = _analyze(job, recording, "current", None, lambda share: progress(share / 2))
    if not first.boxes:
        return RecordingResult(**base, reasons=(first.stopped or "nothing_in_this_stretch",))
    second = _analyze(job, recording, "candidate", len(first.boxes), lambda share: progress(0.5 + share / 2))
    count = min(len(first.boxes), len(second.boxes))
    if not count or first.keys[:count] != second.keys[:count]:
        return RecordingResult(**base, reasons=("unequal_pictures",))
    stopped = second.stopped or first.stopped
    keys = first.keys[:count]
    sides = first.boxes[:count], second.boxes[:count]
    names = sorted({name for side in sides for rows in side for name, _ in rows})
    tables = {
        name: tuple([[row for kind, row in rows if kind == name] for rows in side] for side in sides) for name in names
    }
    differences = []
    for index, (frame, at, _) in enumerate(keys):
        missing = extra = 0
        for current, candidate in tables.values():
            hits, more = match(list(current[index]), list(candidate[index]))
            missing, extra = missing + len(current[index]) - hits, extra + more
        if missing or extra:
            differences.append(FrameReference(
                frame_index=frame, video_time_s=round(at, 3), only_current=missing, only_candidate=extra))
    worst = sorted(differences, key=lambda item: (-item.only_current - item.only_candidate, item.frame_index))
    return RecordingResult(
        **base,
        coverage=Coverage(
            start_s=round(keys[0][1], 3), end_s=round(keys[-1][1], 3), recording_s=round(first.recording_s, 3),
            frames=count, frames_per_second=recording.current.config.ingestion.target_fps,
            complete=job.budget.start_s == 0 and stopped is None and first.reached_end, stopped=stopped,
        ),
        frames_digest=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
        frames_that_differ=len(differences),
        classes=tuple(agreement(name, *tables[name]) for name in names),
        observations=_observations(first, second, count),
        current_runtime=_runtime(first.milliseconds[:count]), candidate_runtime=_runtime(second.milliseconds[:count]),
        examples=tuple(worst[:_EXAMPLES]),
    )


def out_of_memory(error: BaseException) -> bool:
    """Recognize a lack of memory, on the computer or on the graphics card."""
    return isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError" or (
        "out of memory" in str(error).lower())


def evaluate(job: Job, progress: Callable[[str, float], None]) -> dict[str, Any]:
    """Do the work of one job. Returns the models, the setup, and one result for each recording."""
    from lumen.eval.comparison_run import model_ref, setup_for
    from lumen.events.coverage import RuleCoverageBlocked

    progress("Loading the models", 0.0)
    if job.backends is None:
        refs = [model_ref(path) for path in job.weights]
    else:
        refs = [ModelRef(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), classes=(job.model,))
                for path in job.weights]
    if refs[0].classes != refs[1].classes:
        raise ShadowError("different_classes")
    results = []
    for number, recording in enumerate(job.recordings):
        def share(value: float, number: int = number) -> None:
            step = f"Recording {number + 1} of {len(job.recordings)}"
            progress(step, (number + value) / len(job.recordings))

        try:
            results.append(compare_recording(job, recording, share))
        except RuleCoverageBlocked:
            reason = "rules_cannot_run"
        except VideoError:
            reason = "video_unreadable"
        except PerceptionError as exc:
            if out_of_memory(exc):
                raise
            reason = "model_failed"
        else:
            continue
        results.append(RecordingResult(
            run_id=recording.run_id, camera_id=recording.camera_id, settings=recording.settings, reasons=(reason,)))
    return {
        "current": refs[0].model_dump(mode="json"), "candidate": refs[1].model_dump(mode="json"),
        "setup": setup_for(job.image_size, job.confidence, seed=job.seed).model_dump(mode="json"),
        "recordings": [item.model_dump(mode="json") for item in results],
    }


# ---------- The process ----------


def _limit_memory(budget: Budget) -> None:
    """Make the graphics card refuse this process more than its part, so that others keep theirs."""
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget.gpu_mb / total))


def main() -> None:
    """Read one job from the parent, send progress and one result as lines, and end with the parent."""
    # Keep results apart from library messages, which native code also writes.
    output: IO[str] = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    job: Job = pickle.load(sys.stdin.buffer)  # Written by the parent process only.

    def follow_parent() -> None:
        sys.stdin.buffer.read(1)
        os._exit(1)

    Thread(target=follow_parent, daemon=True, name="lumen-shadow-parent").start()
    last = 0.0

    def send(message: dict[str, Any]) -> None:
        output.write(json.dumps(message) + "\n")
        output.flush()

    def progress(step: str, share: float) -> None:
        nonlocal last
        if perf_counter() - last > 0.5:
            last = perf_counter()
            send({"step": step, "share": share})

    try:
        _limit_memory(job.budget)
        send({"result": evaluate(job, progress)})
    except ShadowError as exc:
        send({"failed": exc.code})
    except Exception as exc:
        if not out_of_memory(exc):
            import traceback

            traceback.print_exc()
        send({"failed": "out_of_memory" if out_of_memory(exc) else "worker_failed"})
    # Normal shutdown can hang in the model libraries. The operating system frees everything.
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    # Pickle knows the classes by the name of the module, not as "__main__".
    from lumen.eval.shadow import main as run

    run()
