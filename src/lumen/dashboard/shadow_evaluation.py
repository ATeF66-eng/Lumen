"""Start, watch, and end an evaluation of two models on finished recordings, and read the results.

It has the lowest rank of everything that uses the models. It starts only when nothing else runs, leaves the memory
that a visitor needs, and is ended at once when live detection, a visitor, training, or a video analysis begins.
Nothing is switched, and only totals are stored.
"""

from __future__ import annotations

import contextlib
import json
import logging
import pickle
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from typing import Any

import psutil
from pydantic import ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.config import (
    ConfigError,
    ContextConfig,
    LoadedConfig,
    Settings,
    get_settings,
    load_config,
    load_config_context,
    with_config,
)
from lumen.dashboard import inference_resources as resources
from lumen.dashboard import model_training
from lumen.dashboard.model_comparison import _candidate, authorized_comparison_reader
from lumen.dashboard.pipeline_config import (
    WINDOWS_SAFETY_CONFIG,
    at_source_fps,
    find_local_checkpoint,
    resolve_local_checkpoints,
)
from lumen.eval.review_eligibility import is_demonstration
from lumen.eval.review_learning import RECIPES
from lumen.eval.shadow import Budget, Job, Recording, ShadowResult
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.video import VideoError, read_video_metadata
from lumen.schemas import RunStatus, TimestampSource, utcnow
from lumen.storage import Repository, StoredRun

logger = logging.getLogger(__name__)
COMMAND = (sys.executable, "-m", "lumen.eval.shadow")
_KEPT = 100
_LOOK_SECONDS = 0.25

REASONS = {
    "live_running": "Live detection is running.",
    "training": "A model is training.",
    "visitor": "A visitor uses detection, or models are being compared.",
    "analysis_running": "A video is being analyzed.",
    "graphics_card_busy": "Another program uses the graphics card.",
    "another_evaluation": "Another evaluation is running.",
    "too_little_memory": "There is too little free memory beside what visitors need.",
    "memory_needed": "Memory became short.",
    "too_much_memory": "The evaluation used more memory than it may.",
    "timeout": "The evaluation took longer than it may.",
    "no_longer_allowed": "The account may no longer do this, or a recording was deleted.",
    "worker_crashed": "The evaluation process ended unexpectedly.",
    "worker_failed": "The evaluation process failed.",
    "out_of_memory": "The models did not fit into the memory they may use.",
    "different_classes": "The two models do not know the same classes.",
    "no_recordings": "No finished recording can be used. Its video file must still exist.",
    "not_finished": "The analysis of this recording did not finish.",
    "demonstration": "This is a demonstration, not a recording of the site.",
    "live_recording": "Live detection keeps no video without drawings, so it cannot be analyzed again.",
    "video_gone": "The video file was deleted or cannot be read.",
    "video_changed": "The video file is not the one that was analyzed.",
    "too_slow": "One model was slower than allowed, so only the part before that counts.",
    "video_ended_early": "The video could not be read to its end.",
    "nothing_in_this_stretch": "The recording has no pictures in this stretch.",
    "unequal_pictures": "The two models did not see the same pictures, so nothing was counted.",
    "rules_cannot_run": "The rules of this recording cannot run with these models.",
    "video_unreadable": "The video could not be read.",
    "model_failed": "A model could not be used.",
    "model_file_missing": "A model file these settings need is not on this computer.",
}


class ShadowStopped(ValueError):
    """There is no result. ``code`` says why, and the message says it in words."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(REASONS.get(code, code))


# ---------- Who goes first ----------


class _Others:
    """Notice everything that goes before an evaluation. Looking never disturbs it."""

    def __init__(self, settings: Settings) -> None:
        self._output = settings.effective_output_dir.resolve()
        guests = settings.guest_cameras > 0
        self._memory_mb = settings.guest_min_free_memory_mb if guests else 0
        self._gpu_mb = settings.guest_min_free_gpu_mb if guests else 0
        self._sizes: dict[Path, int] = {}
        self._looked = float("-inf")

    def _analysis(self) -> bool:
        """Whether an unfinished recording is growing on disk. An analysis takes no lock that could be seen."""
        if monotonic() - self._looked < 1.0:
            return False
        self._looked = monotonic()
        sizes = {}
        for folder in self._output.iterdir() if self._output.is_dir() else ():
            path = folder / "frames.jsonl"
            try:
                if not (folder / "manifest.json").exists():
                    sizes[path] = path.stat().st_size
            except OSError:
                continue
        grown = any(path in self._sizes and size > self._sizes[path] for path, size in sizes.items())
        self._sizes = sizes
        return grown

    def busy(self) -> str | None:
        """Return why an evaluation must not run now."""
        if resources.looks_locked("live"):
            return "live_running"
        if model_training.running_job() is not None:
            return "training"
        if any(resources.looks_locked(f"guest-{index}") for index in range(resources.MAX_GUEST_SLOTS)):
            return "visitor"
        return "analysis_running" if self._analysis() else None

    def short(self, *, memory_mb: float = 0, gpu_mb: float = 0) -> bool:
        """Whether a visitor would find too little memory after this much more is used."""
        if resources.free_memory_mb() < self._memory_mb + memory_mb:
            return True
        card = resources.gpu_status()
        return card is not None and float(card["free_mb"]) < self._gpu_mb + gpu_mb

    def admit(self, budget: Budget) -> None:
        """Refuse a start unless everything is quiet for a moment and the memory is enough."""
        for wait in (1.1, 0.0):
            if (reason := self.busy()) is not None:
                raise ShadowStopped(reason)
            card = resources.gpu_status()
            if card is not None and float(card["load"]) > 30:
                raise ShadowStopped("graphics_card_busy")
            sleep(wait)
        if self.short(memory_mb=budget.memory_mb, gpu_mb=budget.gpu_mb):
            raise ShadowStopped("too_little_memory")


# ---------- Recordings and settings ----------


def problem_with(run: StoredRun) -> str | None:
    """Say why a recording cannot be used, or ``None``."""
    manifest = run.manifest
    if manifest.status is not RunStatus.COMPLETED:
        return "not_finished"
    if is_demonstration(run) or manifest.timestamp_source is TimestampSource.SYNTHETIC:
        return "demonstration"
    if manifest.video_path.startswith("live://"):
        return "live_recording"
    if "://" in manifest.video_path or not Path(manifest.video_path).is_file():
        return "video_gone"
    try:
        video = read_video_metadata(Path(manifest.video_path))
    except VideoError:
        return "video_gone"
    same = (video.width, video.height) == (manifest.source_width, manifest.source_height)
    return None if same and abs(video.fps - manifest.source_fps) < 0.01 else "video_changed"


def _recorded_settings(run: StoredRun) -> LoadedConfig | None:
    """Return the settings of a run if the files on disk provably still say the same."""
    for path in (run.output_dir / "config.yaml", Path(run.manifest.config_path)):
        try:
            loaded = load_config(path) if path.is_file() else None
        except (ConfigError, OSError, ValueError):
            continue
        if loaded is not None and loaded.config_hash == run.manifest.config_hash:
            return loaded
    return None


def _nothing_stored(loaded: LoadedConfig, model: str, weights: Path, roots: tuple[Path, ...]) -> LoadedConfig:
    """Put one model file into the settings and turn off everything that stores or names."""
    config = loaded.config.model_copy(deep=True)
    perception = config.perception
    for part, used in (
        (perception.detector, True), (perception.pose, perception.pose.enabled),
        (perception.phone_detection, True), (perception.ppe, perception.ppe.enabled),
        (perception.person_check, perception.person_check.enabled),
    ):
        if not used or not part.model or (part.backend or perception.detector.backend) == "fake":
            continue
        # The model library would download a missing file.
        if (found := find_local_checkpoint(part.model, roots)) is None:
            raise ShadowStopped("model_file_missing")
        part.model = str(found)
    model_training._stage(config, model)[0].model = str(weights)
    config.output = config.output.model_copy(
        update={"write_db": False, "write_jsonl": False, "annotated_video": False})
    config.perception.worker_id = config.perception.worker_id.model_copy(update={"enabled": False})
    return with_config(loaded, config)


def _recording(
    run: StoredRun, model: str, weights: tuple[Path, Path], in_use: LoadedConfig, roots: tuple[Path, ...],
) -> Recording:
    manifest = run.manifest
    loaded, origin = _recorded_settings(run), "recording"
    if loaded is None:
        origin = "in_use"
        config = in_use.config.model_copy(deep=True)
        config.camera.id, config.camera.resolution = manifest.camera_id, None
        config.context = ContextConfig()
        loaded = at_source_fps(load_config_context(config, in_use.path), manifest.source_fps)
    current, candidate = (_nothing_stored(loaded, model, path, roots) for path in weights)
    return Recording(
        run_id=manifest.run_id, camera_id=manifest.camera_id, video=Path(manifest.video_path),
        anchor=TimestampAnchor(manifest.timestamp_anchor, manifest.timestamp_source),
        settings=origin, current=current, candidate=candidate,
    )


def _choose(repository: Repository, run_ids: Sequence[str] | None, budget: Budget) -> list[StoredRun]:
    if run_ids:
        chosen = []
        for run_id in dict.fromkeys(run_ids):
            run = repository.get_run(run_id)
            if run is None:
                raise ShadowStopped("no_recordings")
            if (problem := problem_with(run)) is not None:
                raise ShadowStopped(problem)
            chosen.append(run)
        return chosen[:budget.recordings]
    # The newest ones that still can be analyzed.
    chosen = []
    for run in repository.list_runs(limit=200):
        if problem_with(run) is None:
            chosen.append(run)
            if len(chosen) == budget.recordings:
                break
    if not chosen:
        raise ShadowStopped("no_recordings")
    return chosen


# ---------- Run ----------


def _family(process: subprocess.Popen[bytes]) -> list[psutil.Process]:
    try:
        own = psutil.Process(process.pid)
        return [*own.children(recursive=True), own]
    except psutil.Error:
        return []


def _end(process: subprocess.Popen[bytes]) -> None:
    """End the process and the one Windows starts inside a virtual environment. This frees the graphics card."""
    family = _family(process)
    for item in family:
        try:
            item.kill()
        except psutil.Error:
            continue
    psutil.wait_procs(family, timeout=10)
    process.wait(timeout=10)
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()


def _memory_mb(process: subprocess.Popen[bytes]) -> float:
    total = 0
    for item in _family(process):
        try:
            memory = item.memory_info()
            total += getattr(memory, "private", memory.rss)
        except psutil.Error:
            continue
    return total / 2**20


def _supervise(
    job: Job, stop: Callable[[], str | None], progress: Callable[[str, float], None],
) -> dict[str, Any]:
    """Run the job in its own process of the lowest rank until it is done or something goes before it."""
    if sys.platform == "win32":
        options: dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS}
    else:
        options = {}
    process = subprocess.Popen(COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **options)
    # Only the newest message is kept, so a fast sender cannot fill the memory.
    latest: dict[str, Any] = {}
    answer: dict[str, Any] = {}
    done = Event()

    def receive() -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                message = json.loads(line)
                if "step" in message:
                    latest.update(message)
                else:
                    answer.update(message)
                    break
        except (OSError, ValueError):
            logger.warning("the evaluation process sent something unreadable")
        finally:
            done.set()

    reader = Thread(target=receive, name="lumen-shadow-results", daemon=True)
    try:
        if sys.platform != "win32":
            psutil.Process(process.pid).nice(19)
        reader.start()
        assert process.stdin is not None
        try:
            process.stdin.write(pickle.dumps(job))
            process.stdin.flush()
        except OSError:
            raise ShadowStopped("worker_crashed") from None
        end, measured, shown = monotonic() + job.budget.timeout_s, monotonic(), 0.0
        while not done.wait(_LOOK_SECONDS):
            reason = stop()
            if reason is None and monotonic() > end:
                reason = "timeout"
            if reason is None and monotonic() - measured > 1:
                measured = monotonic()
                reason = "too_much_memory" if _memory_mb(process) > job.budget.memory_mb else None
            if reason is not None:
                raise ShadowStopped(reason)
            if latest and (latest["share"] >= shown + 0.05 or not shown):
                shown = max(0.001, float(latest["share"]))
                progress(str(latest["step"]), float(latest["share"]))
        if "failed" in answer:
            raise ShadowStopped(str(answer["failed"]))
        if "result" not in answer:
            raise ShadowStopped("worker_crashed")
        return answer["result"]
    finally:
        _end(process)
        reader.join(2)


def _folder(settings: Settings) -> Path:
    return settings.effective_output_dir.resolve() / "shadow-evaluations"


def _same_files(context: AuthContext, settings: Settings, model: str, prints: tuple[str, str]) -> str | None:
    """Return the newest comparison of the same two files on labelled images."""
    for item in authorized_comparison_reader(context, settings).all(model):
        if item.current and item.candidate and (item.current.sha256, item.candidate.sha256) == prints:
            return item.comparison_id
    return None


def run_shadow(
    context: AuthContext, repository: Repository, model: str, candidate: str, run_ids: Sequence[str] | None = None, *,
    budget: Budget | None = None, recheck: Callable[[], AuthContext | None] | None = None,
    progress: Callable[[str, float], None] = lambda step, share: None,
    backends: Callable[[str], dict[str, Any]] | None = None,
) -> ShadowResult:
    """Compare the model in use with ``candidate`` on finished recordings this account may see.

    ``recheck`` returns the account as it is now, for callers whose account can lose its rights meanwhile.
    Raises :class:`ShadowStopped` when there is no result. Stores only the returned totals.
    """
    settings, budget = get_settings(), budget or Budget()
    if settings.is_public_demo:
        raise ValueError("Evaluating models is not available in the public demo.")
    context.require(Permission.MODELS_MANAGE)
    context.require(Permission.RUNS_READ)
    if model not in RECIPES:
        raise ValueError(f"unknown model: {model}")
    scoped = repository.scoped_to(context.camera_scope)
    root = settings.usb_model_root.resolve()
    roots = root, model_training._ROOT
    in_use = resolve_local_checkpoints(load_config(model_training._ROOT / "configs" / WINDOWS_SAFETY_CONFIG), roots)
    stage, confidence = model_training._stage(in_use.config, model)
    weights = Path(stage.model), _candidate(root, candidate)
    if weights[0].resolve() == weights[1].resolve():
        raise ValueError("This model is already in use. Choose another one.")
    runs = _choose(scoped, run_ids, budget)
    slot = resources.hold_shadow_slot()
    if slot is None:
        raise ShadowStopped("another_evaluation")
    try:
        others = _Others(settings)
        others.admit(budget)
        job = Job(
            model=model, weights=weights, confidence=confidence, image_size=RECIPES[model].imgsz,
            recordings=tuple(_recording(run, model, weights, in_use, roots) for run in runs), budget=budget,
            backends=backends,
        )
        checked = monotonic()

        def allowed() -> bool:
            now = context if recheck is None else recheck()
            return now is not None and now.can(Permission.MODELS_MANAGE) and now.can(Permission.RUNS_READ) and all(
                now.can_access_camera(run.manifest.camera_id) and scoped.get_run(run.manifest.run_id) is not None
                for run in runs)

        def stop() -> str | None:
            nonlocal checked
            if (reason := others.busy()) is not None:
                return reason
            if monotonic() - checked < 1:
                return None
            checked = monotonic()
            if others.short():
                return "memory_needed"
            return None if allowed() else "no_longer_allowed"

        found = _supervise(job, stop, progress)
        if not allowed():
            raise ShadowStopped("no_longer_allowed")
    finally:
        slot.close()
    created = utcnow()
    result = ShadowResult.model_validate({
        "shadow_id": f"{created:%Y%m%dT%H%M%S%f}-{model}", "created_at": created, "model": model,
        "budget": budget, **found,
        "comparison_id": _same_files(
            context, settings, model, (found["current"]["sha256"], found["candidate"]["sha256"])),
    })
    store = _folder(settings)
    store.mkdir(parents=True, exist_ok=True)
    temporary = store / f"{result.shadow_id}.tmp"
    temporary.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    temporary.replace(temporary.with_suffix(".json"))
    progress("Done", 1.0)
    return result


# ---------- Read ----------


class ShadowReader:
    """Stored evaluations, newest first. Use :func:`authorized_shadow_reader` to create it."""

    def __init__(self, folder: Path, context: AuthContext) -> None:
        self._folder, self._context = folder, context

    def all(self, model: str | None = None) -> list[ShadowResult]:
        """Return the evaluations with only the recordings of cameras this account may see."""
        found = []
        for path in sorted(self._folder.glob("2*.json"), reverse=True)[:_KEPT]:
            try:
                result = ShadowResult.model_validate_json(path.read_bytes())
            except (OSError, ValidationError):
                logger.warning("a stored evaluation cannot be read")
                continue
            visible = tuple(item for item in result.recordings if self._context.can_access_camera(item.camera_id))
            if visible and model in (None, result.model):
                found.append(result.model_copy(update={"recordings": visible}))
        return found

    def latest(self, model: str) -> ShadowResult | None:
        """Return the newest evaluation of one model."""
        return next(iter(self.all(model)), None)


def authorized_shadow_reader(context: AuthContext, settings: Settings | None = None) -> ShadowReader:
    """Return the reader for an account that may manage models. The public demo has none."""
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.MODELS_MANAGE, "the public demo has no models to evaluate")
    context.require(Permission.MODELS_MANAGE)
    context.require(Permission.RUNS_READ)
    return ShadowReader(_folder(resolved), context)


def summary_lines(result: ShadowResult) -> list[str]:
    """Say a result in plain lines."""
    lines = []
    for item in result.recordings:
        if item.coverage is None:
            lines.append(f"{item.run_id}: {' '.join(REASONS.get(code, code) for code in item.reasons)}")
            continue
        part = item.coverage
        whole = "the whole recording" if part.complete else f"{part.start_s:.0f}-{part.end_s:.0f} s of {part.recording_s:.0f} s"
        lines.append(f"{item.run_id} ({item.camera_id}), {whole}, {part.frames:,} pictures, "
                     f"{item.frames_that_differ:,} differ")
        if part.stopped:
            lines.append(f"  {REASONS.get(part.stopped, part.stopped)}")
        if item.settings == "in_use":
            lines.append("  Today's settings without zones, because the recording's own cannot be proven.")
        lines += [f"  {row.name}: {row.both:,} boxes from both, {row.only_current:,} only from the model in use, "
                  f"{row.only_candidate:,} only from the candidate" for row in item.classes]
        lines += [f"  {row.event_type.value}: {row.both} from both, {row.only_current} only with the model in use, "
                  f"{row.only_candidate} only with the candidate" for row in item.observations]
        if item.current_runtime and item.candidate_runtime:
            lines.append(f"  Half of the pictures within {item.current_runtime.p50_ms:.0f} ms in use, "
                         f"{item.candidate_runtime.p50_ms:.0f} ms candidate ({item.candidate_runtime.samples:,} pictures)")
    lines.append("Nobody labelled these recordings. A difference does not say which model is right.")
    return lines


__all__ = [
    "REASONS", "ShadowReader", "ShadowStopped", "authorized_shadow_reader", "problem_with", "run_shadow",
    "summary_lines",
]
