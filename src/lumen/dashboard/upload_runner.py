"""Pure helpers for interactive video upload and pipeline execution in the dashboard."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lumen.config import (
    ConfigError,
    LoadedConfig,
    get_settings,
    load_config,
    load_preset,
    with_config,
)
from lumen.context.zones import ZoneError, read_zones_file
from lumen.demo.synthetic import DEMO_START_TIME
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.video import VideoMetadata, VideoReader
from lumen.perception.base import Detector, PoseEstimator, Tracker
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.pipeline.run import RunResult, run_ingestion
from lumen.schemas import TimestampSource, ZonesFile
from lumen.storage import Repository

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

#: Legacy cwd-relative upload directory used by the Draw Zones tool.
#: New code should call :func:`default_uploads_dir` so ``LUMEN_OUTPUT_DIR`` is honored.
DEFAULT_UPLOADS_DIR = Path("outputs/uploads")


def default_uploads_dir() -> Path:
    """Return the configured artifact root's ``uploads`` subdirectory."""
    return Path(get_settings().output_dir) / "uploads"


def head_blur_toggle_allowed() -> bool:
    """Return whether operators may disable privacy head blur.

    Hosted deployments set ``LUMEN_ALLOW_HEAD_BLUR_DISABLE=0`` so blur stays on
    for uploaded footage regardless of the selected YAML.
    """
    raw = os.environ.get("LUMEN_ALLOW_HEAD_BLUR_DISABLE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing ``configs/``."""
    base = (start or Path.cwd()).resolve()
    for candidate in (base, *base.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    module_root = Path(__file__).resolve().parents[3]
    if (module_root / "configs").is_dir():
        return module_root
    return base


def sanitize_upload_filename(filename: str) -> str:
    """Return a traversal-free filename keeping an allowed video extension."""
    raw_name = Path(filename.replace("\\", "/")).name
    stem = _SAFE_NAME_RE.sub("_", Path(raw_name).stem).strip("._") or "uploaded_video"
    suffix = Path(raw_name).suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        suffix = ".mp4"
    return f"{stem}{suffix}"


def discover_run_configs(repo_root: Path | None = None) -> list[Path]:
    """Discover runnable YAML config files under ``configs/`` and ``demo/configs/``."""
    root = repo_root or find_repo_root()
    candidates: list[Path] = []
    for folder in (root / "configs", root / "demo" / "configs"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.yaml")):
            candidates.append(path)

    priority = {"combined_test.yaml": 0, "default.yaml": 1, "demo.yaml": 2}
    candidates.sort(key=lambda p: (priority.get(p.name, 10), p.as_posix()))
    return candidates


def discover_presets(repo_root: Path | None = None) -> list[str]:
    """Return sorted preset names found in ``configs/presets/``."""
    root = repo_root or find_repo_root()
    presets_dir = root / "configs" / "presets"
    if not presets_dir.is_dir():
        return []
    return sorted(path.stem for path in presets_dir.glob("*.yaml"))


def discover_zone_catalog(repo_root: Path | None = None) -> list[tuple[Path, ZonesFile]]:
    """Return valid ``(path, ZonesFile)`` entries across ``configs/zones`` and ``demo/zones``."""
    root = repo_root or find_repo_root()
    entries: list[tuple[Path, ZonesFile]] = []
    for folder in (root / "configs" / "zones", root / "demo" / "zones"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.yaml")):
            try:
                zones = read_zones_file(path)
            except ZoneError:
                continue
            entries.append((path, zones))
    return entries


def probe_uploaded_video(video_path: Path) -> VideoMetadata:
    """Read width, height, FPS, frame count, and duration from an uploaded clip."""
    with VideoReader(video_path) as reader:
        return reader.metadata


def _rebind_zones(zones: ZonesFile, camera_id: str) -> ZonesFile:
    return zones.model_copy(
        update={
            "camera_id": camera_id,
            "zones": [z.model_copy(update={"camera_id": camera_id}) for z in zones.zones],
        }
    )


def prepare_uploaded_config(
    config_path: Path,
    *,
    preset_name: str | None = None,
    camera_id: str | None = None,
    zones_choice: str = "__keep__",
    video_resolution: tuple[int, int] | None = None,
    auto_match_resolution: bool = True,
    head_blur: bool | None = None,
    use_fake_backend: bool = False,
    repo_root: Path | None = None,
) -> tuple[LoadedConfig, list[str]]:
    """Load, override, and validate a dashboard-runnable ``LoadedConfig`` with notes."""
    root = repo_root or find_repo_root()
    preset = (
        load_preset(root / "configs" / "presets" / f"{preset_name}.yaml")
        if preset_name
        else None
    )
    loaded = load_config(config_path, preset=preset)
    notes: list[str] = []

    resolved_cam_id = (camera_id or loaded.config.camera.id).strip() or loaded.config.camera.id
    data: dict[str, Any] = loaded.config.model_dump(mode="json")
    data["camera"]["id"] = resolved_cam_id
    data["output"]["write_db"] = True
    data["output"]["write_jsonl"] = True
    data["output"]["annotated_video"] = True

    if head_blur is not None:
        data["evidence"]["head_blur"]["enabled"] = head_blur
        data["evidence"]["head_blur"]["apply_to_annotated_video"] = head_blur
        data["evidence"]["head_blur"]["apply_to_evidence"] = head_blur

    if use_fake_backend:
        data["perception"]["detector"]["backend"] = "fake"
        data["perception"]["detector"]["model"] = "fake-detector"
        data["perception"]["detector"]["device"] = "cpu"
        data["perception"]["detector"]["half"] = False
        data["perception"]["tracker"]["backend"] = "fake"
        if data["perception"]["pose"]["enabled"]:
            data["perception"]["pose"]["backend"] = "fake"
            data["perception"]["pose"]["model"] = "fake-pose"
            data["perception"]["pose"]["device"] = "cpu"
        data["perception"]["phone_detection"]["mode"] = "full_frame"
        data["perception"]["phone_detection"]["model"] = None
        data["perception"]["ppe"]["enabled"] = False

    zones_override: ZonesFile | None = loaded.zones
    zones_path: Path | None = loaded.zones_path
    workstations = loaded.workstations
    workstation_paths = loaded.workstation_paths

    if zones_choice == "__none__":
        zones_override = None
        zones_path = None
        workstations = ()
        workstation_paths = ()
        data["context"]["zones_file"] = None
        data["context"]["workstation_files"] = []
    elif zones_choice != "__keep__":
        chosen = Path(zones_choice)
        raw_zones = read_zones_file(chosen)
        zones_override = _rebind_zones(raw_zones, resolved_cam_id)
        zones_path = chosen
        workstations = ()
        workstation_paths = ()
        data["camera"]["resolution"] = list(zones_override.resolution)
        data["context"]["zones_file"] = str(chosen)
        data["context"]["workstation_files"] = []

    if zones_override is not None and zones_override.camera_id != resolved_cam_id:
        zones_override = _rebind_zones(zones_override, resolved_cam_id)

    if auto_match_resolution and video_resolution is not None:
        if zones_override is not None and tuple(zones_override.resolution) != video_resolution:
            notes.append(
                f"Skipped zones {zones_path.name if zones_path else ''} "
                f"({zones_override.resolution[0]}x{zones_override.resolution[1]}) because uploaded "
                f"video is {video_resolution[0]}x{video_resolution[1]}."
            )
            zones_override = None
            zones_path = None
            workstations = ()
            workstation_paths = ()
            data["context"]["zones_file"] = None
            data["context"]["workstation_files"] = []

        cfg_res = data["camera"].get("resolution")
        if cfg_res is not None and tuple(cfg_res) != video_resolution:
            notes.append(
                f"Adjusted camera.resolution from {cfg_res[0]}x{cfg_res[1]} to "
                f"{video_resolution[0]}x{video_resolution[1]}."
            )
            data["camera"]["resolution"] = list(video_resolution)

    try:
        updated_cfg = type(loaded.config).model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid uploaded run configuration:\n{exc}") from exc

    rebuilt = with_config(
        loaded,
        updated_cfg,
        comment=(
            "Dashboard upload configuration with preset"
            if preset is not None
            else "Dashboard upload configuration"
        ),
        zones=zones_override,
        zones_path=zones_path,
        workstations=workstations,
        workstation_paths=workstation_paths,
    )
    return rebuilt, notes


def execute_uploaded_run(
    *,
    video_path: Path,
    loaded_config: LoadedConfig,
    repository: Repository,
    start_time: str | None = None,
    max_frames: int | None = None,
    output_dir: Path | None = None,
    use_fake_backend: bool = False,
    detector: Detector | None = None,
    tracker: Tracker | None = None,
    pose_estimator: PoseEstimator | None = None,
) -> RunResult:
    """Execute the Lumen pipeline on an uploaded clip and persist results to ``repository``."""
    anchor = (
        None
        if start_time
        else (
            TimestampAnchor(wall_clock=DEMO_START_TIME, source=TimestampSource.SYNTHETIC)
            if use_fake_backend
            else None
        )
    )
    det = detector if detector is not None else (FakeDetector() if use_fake_backend else None)
    trk = tracker if tracker is not None else (FakeTracker() if use_fake_backend else None)
    pose = (
        pose_estimator
        if pose_estimator is not None
        else (FakePose() if use_fake_backend and loaded_config.config.perception.pose.enabled else None)
    )
    return run_ingestion(
        video_path=video_path,
        camera_id=loaded_config.config.camera.id,
        loaded_config=loaded_config,
        start_time=start_time or None,
        timestamp_anchor=anchor,
        output_dir=output_dir,
        max_frames=max_frames,
        probe_container=not use_fake_backend,
        detector=det,
        tracker=trk,
        pose_estimator=pose,
        repository=repository,
    )
