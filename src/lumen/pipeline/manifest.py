"""Run manifest construction and traceability helpers."""

from __future__ import annotations

import logging
import platform
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from lumen import __version__
from lumen.config import AppConfig, LoadedConfig
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.video import VideoMetadata
from lumen.pipeline.writers import write_json
from lumen.schemas import (
    CameraMotionStats,
    ModelInfo,
    RunManifest,
    RunRuleCoverage,
    RunStatus,
    RunTimings,
)

logger = logging.getLogger(__name__)


def _find_repo_root() -> Path | None:
    for candidate in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        current = candidate
        while True:
            if (current / ".git").exists():
                return current
            if current.parent == current:
                break
            current = current.parent
    return None


def get_git_state() -> tuple[str | None, bool]:
    """Return the current git commit and whether the working tree is dirty."""
    repo = _find_repo_root()
    if repo is None:
        return None, False
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode != 0:
            return None, False
        commit = completed.stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, False
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else False
    return commit, dirty


def relative_display_path(path: Path | str) -> str:
    """Use a relative path for files and a fixed placeholder for network sources."""
    if isinstance(path, str) and "://" in path:
        if re.fullmatch(r"live://camera/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", path):
            return path
        return "stream://redacted"
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def configured_models(config: AppConfig, device: str) -> list[ModelInfo]:
    """Describe the detector, tracker, and optional pose model a run is configured to use.

    Version is left null until a backend reports a real identity. Pose is included only when
    enabled, so a manifest never claims pose output that the pipeline did not produce.
    """
    models: list[ModelInfo] = []
    detector = config.perception.detector
    if detector.backend == "yolo":
        models.append(
            ModelInfo(
                name=Path(detector.model).name,
                version=None,
                backend="ultralytics",
                device=device,
            )
        )
    else:
        models.append(ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu"))

    tracker = config.perception.tracker
    if tracker.backend == "fake":
        models.append(ModelInfo(name="fake-tracker", version="1.0", backend="fake", device="cpu"))
    else:
        models.append(
            ModelInfo(name=tracker.backend, version=None, backend="ultralytics", device=None)
        )

    pose = config.perception.pose
    if pose.enabled:
        if pose.backend == "fake":
            models.append(ModelInfo(name="fake-pose", version="1.0", backend="fake", device="cpu"))
        else:
            models.append(
                ModelInfo(
                    name=Path(pose.model).name,
                    version=None,
                    backend="ultralytics",
                    device=None,
                )
            )
    phone_cfg = config.perception.phone_detection
    if phone_cfg.model is not None:
        phone_backend = phone_cfg.backend or detector.backend
        if phone_backend == "fake":
            models.append(
                ModelInfo(name="fake-phone-detector", version="1.0", backend="fake", device="cpu")
            )
        else:
            models.append(
                ModelInfo(
                    name=Path(phone_cfg.model).name,
                    version=None,
                    backend="ultralytics",
                    device=phone_cfg.device or device,
                )
            )
    ppe_cfg = config.perception.ppe
    if ppe_cfg.enabled:
        ppe_backend = ppe_cfg.backend or detector.backend
        if ppe_backend == "fake":
            models.append(
                ModelInfo(name="fake-ppe-detector", version="1.0", backend="fake", device="cpu")
            )
        elif ppe_cfg.model is not None:
            models.append(
                ModelInfo(
                    name=Path(ppe_cfg.model).name,
                    version=None,
                    backend="ultralytics",
                    device=ppe_cfg.device or device,
                )
            )
    check_cfg = config.perception.person_check
    if check_cfg.enabled:
        if (check_cfg.backend or detector.backend) == "fake":
            models.append(
                ModelInfo(name="fake-person-check", version="1.0", backend="fake", device="cpu")
            )
        elif check_cfg.model is not None:
            models.append(
                ModelInfo(
                    name=Path(check_cfg.model).name,
                    version=None,
                    backend="ultralytics",
                    device=check_cfg.device or device,
                )
            )
    return models


def build_manifest(
    *,
    run_id: str,
    loaded_config: LoadedConfig,
    video: VideoMetadata,
    target_fps: float,
    processed_frames: int,
    started_at: datetime,
    finished_at: datetime,
    timestamp_anchor: TimestampAnchor,
    outputs: dict[str, str],
    counts: dict[str, int],
    status: RunStatus,
    error: str | None,
    device: str,
    duration_s: float | None = None,
    models: list[ModelInfo] | None = None,
    peak_rss_mb: float | None = None,
    camera_motion: CameraMotionStats | None = None,
    rule_coverage: RunRuleCoverage | None = None,
    timings: RunTimings | None = None,
) -> RunManifest:
    """Build a schema-valid run manifest."""
    config = loaded_config.config
    git_commit, git_dirty = get_git_state()
    return RunManifest(
        run_id=run_id,
        lumen_version=__version__,
        git_commit=git_commit,
        git_dirty=git_dirty,
        config_path=relative_display_path(loaded_config.path),
        config_hash=loaded_config.config_hash,
        video_path=relative_display_path(video.path),
        camera_id=config.camera.id,
        timestamp_anchor=timestamp_anchor.wall_clock,
        timestamp_source=timestamp_anchor.source,
        target_fps=target_fps,
        source_fps=video.fps,
        source_width=video.width,
        source_height=video.height,
        processed_frames=processed_frames,
        duration_s=video.duration_s if duration_s is None else duration_s,
        started_at=started_at,
        finished_at=finished_at,
        device=device,
        peak_rss_mb=peak_rss_mb,
        models=models if models else configured_models(config, device),
        outputs=outputs,
        counts=counts,
        camera_motion=camera_motion,
        rule_coverage=rule_coverage,
        timings=timings,
        status=status,
        error=error,
        python_version=platform.python_version(),
        platform=platform.platform(),
        seed=config.seed,
    )


@contextmanager
def staged_manifest(path: Path, manifest: RunManifest) -> Iterator[Path]:
    """Prepare manifest JSON on the destination filesystem before publishing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".manifest-", delete=False) as file:
        temporary = Path(file.name)
    try:
        write_json(temporary, manifest)
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def write_manifest(path: Path, manifest: RunManifest) -> None:
    """Replace the manifest atomically once its JSON is ready."""
    with staged_manifest(path, manifest) as temporary:
        temporary.replace(path)
