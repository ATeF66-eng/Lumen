"""Run training from reviews in its own process, and switch models on or back.

Training takes minutes and needs the graphics card, so it must survive page reloads and must never
run beside live detection or visitors. One job runs at a time. Everything stays on this computer.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import sleep
from typing import Any

import psutil

from lumen.config import AppConfig, get_settings, load_config
from lumen.dashboard.inference_resources import (
    gate,
    live_running,
    release_idle_live,
    training_slot,
)
from lumen.dashboard.pipeline_config import (
    MODEL_REPLACEMENTS,
    WINDOWS_SAFETY_CONFIG,
    read_replacements,
    resolve_local_checkpoints,
)
from lumen.eval.review_learning import RECIPES, learn_from_reviews
from lumen.schemas import utcnow
from lumen.storage import Repository

_ROOT = Path(__file__).resolve().parents[3]
_start_lock = Lock()


@dataclass(frozen=True)
class Job:
    """One training job as the dashboard shows it."""

    folder: Path
    model: str
    state: str
    step: str
    progress: float
    report: dict[str, Any] | None = None
    checkpoint: str | None = None

    @property
    def running(self) -> bool:
        """Whether the job is still working."""
        return self.state == "running"


def _jobs_dir() -> Path:
    return get_settings().effective_output_dir.resolve() / "review-training" / "jobs"


def _write(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # Windows refuses while the dashboard is reading the old file.
            if attempt == 4:
                raise
            sleep(0.1)


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _process(folder: Path) -> psutil.Process | None:
    """Return the job's own process, never another one that reuses its number."""
    saved = _read(folder / "process.json")
    try:
        process = psutil.Process(int(saved["pid"]))
        if abs(process.create_time() - float(saved["started"])) < 1.0 and process.is_running():
            return process
    except (KeyError, TypeError, ValueError, psutil.Error):
        pass
    return None


def read_job(folder: Path) -> Job:
    """Read one job. A job whose process is gone counts as failed."""
    data = _read(folder / "status.json")
    state, step = data.get("state", "failed"), data.get("step", "The job could not be read.")
    if state == "running" and _process(folder) is None:
        # The process may have finished between the two reads.
        data = _read(folder / "status.json")
        state, step = data.get("state", "failed"), data.get("step", "")
        if state == "running":
            state, step = "failed", "Training stopped before it finished."
    return Job(
        folder, str(data.get("model", "")), state, step, float(data.get("progress", 0.0)),
        data.get("report"), data.get("checkpoint"),
    )


def latest_jobs() -> dict[str, Job]:
    """Return the newest job of each model."""
    jobs: dict[str, Job] = {}
    folder = _jobs_dir()
    for path in sorted(folder.iterdir()) if folder.is_dir() else ():
        if (path / "status.json").is_file():
            job = read_job(path)
            jobs[job.model] = job
    return jobs


def running_job() -> Job | None:
    """Return the job that is using the graphics card, if any."""
    return next((job for job in latest_jobs().values() if job.running), None)


def start_training(model: str) -> Job:
    """Start one background job."""
    if model not in RECIPES:
        raise ValueError(f"unknown model: {model}")
    with gate, _start_lock:
        if running_job() is not None:
            raise ValueError("Another model is already training.")
        if live_running():
            raise ValueError("Live detection is running. Stop it before training.")
        release_idle_live()
        # From here on the job counts as running. That keeps new visitors out and ends the others;
        # the job itself waits until their memory is free.
        folder = _jobs_dir() / f"{utcnow():%Y%m%dT%H%M%S%f}-{model}"
        folder.mkdir(parents=True)
        _write(folder / "status.json", {
            "model": model, "state": "running", "step": "Starting", "progress": 0.0,
        })
        with (folder / "log.txt").open("w", encoding="utf-8") as log:
            try:
                process = subprocess.Popen(
                    [sys.executable, "-m", "lumen", "train-from-reviews", "--model", model,
                     "--job", str(folder)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as exc:
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("Could not start training.") from exc
        _write(folder / "process.json", {
            "pid": process.pid, "started": psutil.Process(process.pid).create_time(),
        })
        return read_job(folder)


def stop_training(job: Job) -> None:
    """Stop this job's own process and its children."""
    process = _process(job.folder)
    if process is not None:
        family = [*process.children(recursive=True), process]
        for item in family:
            try:
                item.kill()
            except psutil.NoSuchProcess:
                continue
        psutil.wait_procs(family, timeout=10)
    data = _read(job.folder / "status.json")
    if data.get("state") == "running":
        _write(job.folder / "status.json", {**data, "state": "stopped", "step": "Stopped by you."})
    _clean(job.folder)


def _clean(folder: Path) -> None:
    """Delete the job's image copies and training files. The report and log stay."""
    for name in ("export", "allowed", "data", "run"):
        shutil.rmtree(folder / name, ignore_errors=True)
    (folder / "candidate.pt").unlink(missing_ok=True)


def _stage(config: AppConfig, model: str) -> tuple[Any, float]:
    """Return the configuration part and the confidence Lumen uses for one model."""
    perception = config.perception
    if model == "phone":
        return perception.phone_detection, perception.phone_detection.hand_roi_confidence
    if model == "ppe":
        return perception.ppe, perception.ppe.confidence
    detector = perception.detector
    return detector, (
        detector.confidence if detector.person_confidence is None else detector.person_confidence
    )


def _build_engine(config: AppConfig, model: str, checkpoint: Path) -> None:
    from lumen.dashboard.usb_camera import live_input_shapes, load_live_models
    from lumen.perception.tensorrt import build_engine, engine_path

    config = config.model_copy(deep=True)
    _stage(config, model)[0].model = str(checkpoint)
    backend, shape = getattr(load_live_models(config), model), live_input_shapes(config)[model]
    path = engine_path(backend, shape)
    if backend.uses_cuda and path is not None and not path.is_file():
        build_engine(backend, shape)


def run_job(repository: Repository, model: str, folder: Path | None) -> Job:
    """Do the work of one job and record every step. Called by the command line."""
    if folder is None:
        folder = _jobs_dir() / f"{utcnow():%Y%m%dT%H%M%S%f}-{model}"
        folder.mkdir(parents=True)
    if not (folder / "process.json").is_file() and _read(folder / "status.json") == {}:
        own = psutil.Process()
        _write(folder / "process.json", {"pid": own.pid, "started": own.create_time()})
    status: dict[str, Any] = {"model": model, "state": "running", "step": "", "progress": 0.0}

    def progress(step: str, share: float) -> None:
        status.update(step=step, progress=share)
        _write(folder / "status.json", status)

    try:
        progress("Waiting for visitors to leave", 0.0)
        with training_slot():
            _learn(repository, model, folder, status, progress)
    except Exception as exc:
        status["state"] = "failed"
        progress(str(exc) or type(exc).__name__, status["progress"])
        raise
    finally:
        _clean(folder)
    return read_job(folder)


def _learn(
    repository: Repository, model: str, folder: Path, status: dict[str, Any],
    progress: Callable[[str, float], None],
) -> None:
    """Train, compare, and keep the new model only when it is better."""
    progress("Checking the current model", 0.01)
    root = get_settings().usb_model_root.resolve()
    loaded = resolve_local_checkpoints(
        load_config(_ROOT / "configs" / WINDOWS_SAFETY_CONFIG), (root, _ROOT)
    )
    stage, confidence = _stage(loaded.config, model)
    report, candidate = learn_from_reviews(
        repository, model, current=Path(stage.model), confidence=confidence,
        base=get_settings().data_root / "external/review_base" / model, work=folder,
        split_file=folder.parent.parent / "split.json", progress=progress,
        cache=get_settings().effective_output_dir / "model-comparisons",
    )
    status["report"] = report.to_dict()
    if report.better:
        checkpoint = root / "models" / f"{model}_reviews_{utcnow():%Y%m%dT%H%M%S}.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        shutil.copyfile(candidate, checkpoint)
        status["checkpoint"] = f"models/{checkpoint.name}"
        progress("Preparing the new model for live speed", 0.93)
        try:
            _build_engine(loaded.config, model, checkpoint)
        except Exception as exc:
            # Live detection still works with the plain checkpoint, only slower.
            print(f"No fast engine was built: {exc}", flush=True)
    status["state"] = "finished"
    progress(report.reason, 1.0)


def _configured(model: str) -> str:
    config = load_config(_ROOT / "configs" / WINDOWS_SAFETY_CONFIG).config
    return str(_stage(config, model)[0].model)


def _change_replacement(change: Callable[[dict[str, str]], None]) -> None:
    root = get_settings().usb_model_root.resolve()
    path = root / MODEL_REPLACEMENTS
    path.parent.mkdir(exist_ok=True)
    replacements = read_replacements(root)
    change(replacements)
    _write(path, replacements)


def model_in_use(model: str) -> str:
    """Return the replacement in use, or the configured checkpoint."""
    configured = _configured(model)
    return read_replacements(get_settings().usb_model_root.resolve()).get(configured, configured)


def use_model(job: Job) -> None:
    """Switch to the checkpoint of a finished job that passed the comparison."""
    root = get_settings().usb_model_root.resolve()
    if job.state != "finished" or not (job.report or {}).get("better") or not job.checkpoint:
        raise ValueError("Only a model that passed the comparison can be used.")
    if not (root / job.checkpoint).is_file():
        raise ValueError("The new model file is missing.")
    configured, checkpoint = _configured(job.model), job.checkpoint
    _change_replacement(lambda items: items.update({configured: checkpoint}))


def use_configured_model(model: str) -> None:
    """Go back to the checkpoint named in the configuration."""
    configured = _configured(model)
    _change_replacement(lambda items: items.pop(configured, None))


__all__ = [
    "Job", "latest_jobs", "model_in_use", "read_job", "run_job", "running_job",
    "start_training", "stop_training", "use_configured_model", "use_model",
]
