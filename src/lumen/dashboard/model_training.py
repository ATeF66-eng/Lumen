"""Run training from reviews in its own process, and switch models on or back.

Training takes minutes and needs the graphics card, so it must survive page reloads and must never
run beside live detection. One job runs at a time. Everything stays on this computer.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from time import sleep
from typing import TYPE_CHECKING, Any

import psutil

from lumen.auth.audit import sanitize_audit_text
from lumen.auth.rbac import Permission
from lumen.auth.tokens import hash_token
from lumen.config import AppConfig, Settings, get_settings, load_config
from lumen.dashboard.pipeline_config import (
    MODEL_REPLACEMENTS,
    WINDOWS_SAFETY_CONFIG,
    read_replacements,
    resolve_local_checkpoints,
)
from lumen.eval.review_learning import RECIPES, learn_from_reviews
from lumen.schemas import utcnow
from lumen.storage import Repository

if TYPE_CHECKING:
    from lumen.auth.context import AuthContext
    from lumen.auth.service import AuthService

TRAINING_JOB_TOKEN_ENV = "LUMEN_TRAINING_JOB_TOKEN"
_JOB_AUTH_FILE = ".job_auth.json"
_JOB_AUTH_CONSUMED_FILE = ".job_auth.consumed"
_JOB_ACCEPTED_FILE = "accepted.json"
_JOB_AUTH_VERSION = 1
_JOB_AUTH_TTL_SECONDS = 60
_EXPECTED_GRANT_KEYS = frozenset({
    "version",
    "token_sha256",
    "job_dir",
    "model",
    "user_id",
    "session_id",
    "permission",
    "issued_at",
    "expires_at",
    "sig",
})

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


def _require_job_signing_secret(settings: Settings) -> str:
    secret = settings.auth_secret
    if secret is None:
        raise PermissionError(
            "LUMEN_AUTH_SECRET must be configured (at least 32 characters) "
            "for training job authorization."
        )
    raw = secret.get_secret_value().strip()
    if len(raw) < 32:
        raise PermissionError("LUMEN_AUTH_SECRET must be at least 32 characters.")
    return raw


def _canonical_grant_bytes(claims: dict[str, Any]) -> bytes:
    return json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _sign_job_grant(claims: dict[str, Any], secret: str) -> str:
    return hmac.new(
        secret.encode("utf-8"), _canonical_grant_bytes(claims), hashlib.sha256
    ).hexdigest()


def _write_exclusive_private_json(path: Path, payload: dict[str, Any]) -> None:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _parse_utc_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


def _require_training_actor(actor: AuthContext) -> None:
    if (
        not actor.is_authenticated
        or actor.auth_method != "session"
        or not actor.user_id
        or not actor.session_id
    ):
        raise PermissionError("An authenticated named account session is required.")
    if not actor.can(Permission.MODELS_MANAGE) or not actor.can(Permission.REVIEW_EXPORT):
        raise PermissionError("Training requires models:manage and review:export permissions.")


def issue_job_auth_grant(
    folder: Path,
    *,
    model: str,
    actor: AuthContext,
    settings: Settings,
    ttl_seconds: int = _JOB_AUTH_TTL_SECONDS,
    now: datetime | None = None,
) -> str:
    """Atomically write a signed, single-use, job-bound grant and return its one-time token."""
    secret = _require_job_signing_secret(settings)
    _require_training_actor(actor)
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be positive.")
    raw_token = secrets.token_urlsafe(32)
    issued_at = (now or datetime.now(UTC)).astimezone(UTC)
    expires_at = issued_at + timedelta(seconds=ttl_seconds)
    claims: dict[str, Any] = {
        "version": _JOB_AUTH_VERSION,
        "token_sha256": hash_token(raw_token),
        "job_dir": str(folder.resolve()),
        "model": model,
        "user_id": actor.user_id,
        "session_id": actor.session_id,
        "permission": Permission.REVIEW_EXPORT.value,
        "issued_at": issued_at.isoformat(),
        "expires_at": expires_at.isoformat(),
    }
    record = {**claims, "sig": _sign_job_grant(claims, secret)}
    _write_exclusive_private_json(folder / _JOB_AUTH_FILE, record)
    return raw_token


def consume_job_auth_grant(
    folder: Path,
    *,
    raw_token: str,
    model: str,
    settings: Settings,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically consume and verify a job-bound grant, always removing the grant file."""
    secret = _require_job_signing_secret(settings)
    if not raw_token or not raw_token.strip():
        raise PermissionError("Training job authorization token is empty.")
    consumed_marker = folder / _JOB_AUTH_CONSUMED_FILE
    grant_path = folder / _JOB_AUTH_FILE
    try:
        fd = os.open(consumed_marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise PermissionError("Training job authorization has already been used.") from exc
    except OSError as exc:
        raise PermissionError("Training job authorization folder is not accessible.") from exc
    else:
        os.close(fd)

    try:
        raw_text = grant_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PermissionError("Training job authorization grant is missing.") from exc
    finally:
        grant_path.unlink(missing_ok=True)

    try:
        data = json.loads(raw_text)
    except ValueError as exc:
        raise PermissionError("Training job authorization grant is malformed.") from exc
    if not isinstance(data, dict) or set(data.keys()) != _EXPECTED_GRANT_KEYS:
        raise PermissionError("Training job authorization grant is malformed.")

    provided_sig = data.get("sig")
    if not isinstance(provided_sig, str) or not provided_sig:
        raise PermissionError("Training job authorization signature is missing.")
    claims = {key: value for key, value in data.items() if key != "sig"}
    expected_sig = _sign_job_grant(claims, secret)
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise PermissionError("Training job authorization signature is invalid.")

    token_sha256 = claims.get("token_sha256")
    if not isinstance(token_sha256, str) or not hmac.compare_digest(
        hash_token(raw_token), token_sha256
    ):
        raise PermissionError("Training job authorization token does not match grant.")

    version = claims.get("version")
    if isinstance(version, bool) or version != _JOB_AUTH_VERSION:
        raise PermissionError("Unsupported training job authorization version.")
    if claims.get("permission") != Permission.REVIEW_EXPORT.value:
        raise PermissionError("Training job authorization lacks required permission.")
    if claims.get("model") != model:
        raise PermissionError("Training job authorization does not match requested model.")
    job_dir_claim = claims.get("job_dir")
    if not isinstance(job_dir_claim, str) or not job_dir_claim:
        raise PermissionError("Training job authorization is missing job directory.")
    if Path(job_dir_claim).resolve() != folder.resolve():
        raise PermissionError("Training job authorization does not match job directory.")

    user_id = claims.get("user_id")
    session_id = claims.get("session_id")
    if (
        not isinstance(user_id, str)
        or not user_id
        or not isinstance(session_id, str)
        or not session_id
    ):
        raise PermissionError("Training job authorization is missing identity claims.")

    issued_at = _parse_utc_iso(claims.get("issued_at"))
    expires_at = _parse_utc_iso(claims.get("expires_at"))
    if issued_at is None or expires_at is None or expires_at <= issued_at:
        raise PermissionError("Training job authorization timestamps are invalid.")
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if current < issued_at:
        raise PermissionError("Training job authorization is not yet valid.")
    if current >= expires_at:
        raise PermissionError("Training job authorization has expired.")
    return claims


def write_job_accepted(folder: Path, *, model: str, actor: AuthContext) -> None:
    """Atomically record that the worker verified authorization and accepted the job."""
    _write_exclusive_private_json(folder / _JOB_ACCEPTED_FILE, {
        "accepted": True,
        "model": model,
        "actor_user_id": actor.user_id,
        "actor_label": actor.actor_label,
    })


def _accepted_by_worker(folder: Path, *, model: str, actor_user_id: str) -> bool:
    accepted = _read(folder / _JOB_ACCEPTED_FILE)
    return (
        accepted.get("accepted") is True
        and accepted.get("model") == model
        and accepted.get("actor_user_id") == actor_user_id
    )


def _sanitized_log_tail(path: Path, *, redact: tuple[str, ...], max_chars: int = 400) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    for value in redact:
        if value:
            text = text.replace(value, "[REDACTED]")
    return sanitize_audit_text(text, max_length=max_chars) or ""


def _terminate_popen(process: subprocess.Popen[Any]) -> None:
    try:
        parent = psutil.Process(process.pid)
        family = [*parent.children(recursive=True), parent]
        for item in family:
            try:
                item.kill()
            except psutil.NoSuchProcess:
                continue
        psutil.wait_procs(family, timeout=5)
    except psutil.Error:
        try:
            process.kill()
            process.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass


def start_training(
    model: str,
    *,
    actor: AuthContext,
    auth_service: AuthService,
    accept_timeout_s: float = 15.0,
) -> Job:
    """Start one background job bound to the initiating session and wait for acceptance."""
    settings = get_settings()
    if not settings.review_export_allowed:
        raise PermissionError("Training from reviews is disabled pending owner approval.")
    if model not in RECIPES:
        raise ValueError(f"unknown model: {model}")
    _require_training_actor(actor)
    if auth_service.read_only:
        raise PermissionError("A writable security audit store is required.")
    secret = _require_job_signing_secret(settings)
    if accept_timeout_s <= 0:
        raise ValueError("accept_timeout_s must be positive.")
    assert actor.user_id is not None

    with _start_lock:
        if running_job() is not None:
            raise ValueError("Another model is already training.")
        folder = _jobs_dir() / f"{utcnow():%Y%m%dT%H%M%S%f}-{model}"
        folder.mkdir(parents=True)
        _write(folder / "status.json", {
            "model": model, "state": "running", "step": "Starting", "progress": 0.0,
        })
        try:
            raw_token = issue_job_auth_grant(folder, model=model, actor=actor, settings=settings)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        env = os.environ.copy()
        env.pop("LUMEN_REVIEW_EXPORT_API_KEY", None)
        env[TRAINING_JOB_TOKEN_ENV] = raw_token
        log_path = folder / "log.txt"
        with log_path.open("w", encoding="utf-8") as log:
            try:
                process = subprocess.Popen(
                    [sys.executable, "-m", "lumen", "train-from-reviews", "--model", model,
                     "--job", str(folder)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as exc:
                (folder / _JOB_AUTH_FILE).unlink(missing_ok=True)
                shutil.rmtree(folder, ignore_errors=True)
                raise ValueError("Could not start training.") from exc
        with contextlib.suppress(psutil.NoSuchProcess):
            _write(folder / "process.json", {
                "pid": process.pid, "started": psutil.Process(process.pid).create_time(),
            })

        deadline = time.monotonic() + accept_timeout_s
        while True:
            if _accepted_by_worker(folder, model=model, actor_user_id=actor.user_id):
                return read_job(folder)
            if process.poll() is not None:
                if _accepted_by_worker(folder, model=model, actor_user_id=actor.user_id):
                    return read_job(folder)
                (folder / _JOB_AUTH_FILE).unlink(missing_ok=True)
                tail = _sanitized_log_tail(log_path, redact=(raw_token, secret))
                shutil.rmtree(folder, ignore_errors=True)
                message = (
                    f"Training worker rejected the job: {tail}"
                    if tail
                    else "Training worker exited before accepting the job."
                )
                raise PermissionError(message)
            if time.monotonic() >= deadline:
                if _accepted_by_worker(folder, model=model, actor_user_id=actor.user_id):
                    return read_job(folder)
                _terminate_popen(process)
                (folder / _JOB_AUTH_FILE).unlink(missing_ok=True)
                shutil.rmtree(folder, ignore_errors=True)
                raise RuntimeError("Training worker did not accept the job in time.")
            sleep(0.05)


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
    for name in ("export", "data", "run"):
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
    if not get_settings().review_export_allowed:
        raise PermissionError("Training from reviews is disabled pending owner approval.")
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
    except Exception as exc:
        status["state"] = "failed"
        progress(str(exc) or type(exc).__name__, status["progress"])
        raise
    finally:
        _clean(folder)
    return read_job(folder)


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
    "TRAINING_JOB_TOKEN_ENV", "Job", "consume_job_auth_grant", "issue_job_auth_grant",
    "latest_jobs", "model_in_use", "read_job", "run_job", "running_job",
    "start_training", "stop_training", "use_configured_model", "use_model",
    "write_job_accepted",
]
