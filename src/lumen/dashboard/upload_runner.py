"""Pure helpers for interactive video upload and pipeline execution in the dashboard."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import math
import os
import re
import stat
import tempfile
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from lumen.alerts import Alert, AlertSender
from lumen.config import (
    _SYSTEM_SYMLINK_STOP_PARENTS,
    ConfigError,
    ContextConfig,
    LoadedConfig,
    _has_parent_traversal,
    _has_user_symlink_component,
    _unnormalized_absolute,
    get_settings,
    load_config,
    load_preset,
    with_config,
)
from lumen.context.zones import ZoneError, read_zones_file
from lumen.dashboard.pipeline_config import (
    WINDOWS_SAFETY_CONFIG,
    at_source_fps,
    find_local_checkpoint,
    head_blur_toggle_allowed,
    resolve_local_checkpoints,
)
from lumen.demo.synthetic import DEMO_START_TIME
from lumen.events import OpenedEvent
from lumen.ingestion.camera import TimestampAnchor
from lumen.ingestion.video import VideoMetadata, VideoReader
from lumen.perception.base import Detector, PoseEstimator, Tracker
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.pipeline.run import RunResult, run_ingestion
from lumen.rule_builder.release import rules_for_run
from lumen.schemas import TimestampSource, ZonesFile, utcnow
from lumen.storage import Repository

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_STORED_PREFIX_RE = re.compile(r"^\d{8}T\d{6}Z_(?:[0-9a-f]{16}_)?")
_ALLOWED_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

#: Legacy cwd-relative upload directory used by the Draw Zones tool.
#: New code should call :func:`default_uploads_dir` so ``LUMEN_OUTPUT_DIR`` is honored.
DEFAULT_UPLOADS_DIR = Path("outputs/uploads")
AUTO_UPLOAD_PRESET = "__auto__"
_OCCLUDED_PEOPLE_PRESET = "occluded_people"
_OCCLUDED_PERSON_MODEL = "models/person_yolo11s_v2.pt"


def default_uploads_dir() -> Path:
    """Return the configured artifact root's ``uploads`` subdirectory."""
    return Path(get_settings().output_dir) / "uploads"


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
    cleaned = filename.replace("\x00", "").replace("\\", "/")
    raw_name = Path(cleaned).name
    stem = _SAFE_NAME_RE.sub("_", Path(raw_name).stem).strip("._") or "uploaded_video"
    suffix = Path(raw_name).suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        suffix = ".mp4"
    return f"{stem}{suffix}"


@dataclass(frozen=True)
class PersistedUpload:
    """Metadata for one exclusively persisted uploaded video file."""

    upload_id: str
    path: Path
    original_name: str
    safe_name: str
    size_bytes: int
    sha256: str


def upload_content_signature(
    name: str,
    data: bytes,
    *,
    file_id: str | None = None,
) -> str:
    """Return a content-aware upload signature that never keys only on name and size."""
    safe_name = sanitize_upload_filename(name)
    digest = hashlib.sha256(data).hexdigest()
    parts = [safe_name, str(len(data)), digest]
    if file_id:
        parts.append(str(file_id))
    return ":".join(parts)


def _checked_uploads_path(target_dir: Path) -> Path:
    raw_str = str(target_dir)
    if "\x00" in raw_str:
        raise ValueError("uploads directory path must not contain null bytes")
    if _has_parent_traversal(target_dir):
        raise ValueError("uploads directory path must not contain '..' traversal")
    try:
        unnormalized = _unnormalized_absolute(target_dir)
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc
    if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
        raise ValueError("uploads directory and its ancestors must not be symlinks")
    return unnormalized


def _open_uploads_dir_fd(unnormalized: Path, *, create: bool) -> int:
    """Pin a POSIX upload directory without following user symlinks."""
    stop_dirs = {
        *_SYSTEM_SYMLINK_STOP_PARENTS,
        Path(tempfile.gettempdir()),
        Path(tempfile.gettempdir()).resolve(),
    }
    anchor = Path(unnormalized.anchor or "/")
    remaining_parts: list[str] = []
    for candidate in (unnormalized, *unnormalized.parents):
        if candidate in stop_dirs and candidate.exists():
            anchor = candidate
            remaining_parts = list(unnormalized.relative_to(anchor).parts)
            break
    else:
        remaining_parts = [part for part in unnormalized.parts if part not in {"", unnormalized.anchor}]

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    if anchor not in stop_dirs:
        dir_flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        cur_fd = os.open(anchor, dir_flags)
    except OSError as exc:
        raise ValueError(f"uploads directory anchor is inaccessible: {exc}") from exc

    nofollow_dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        for part in remaining_parts:
            if part in {"", ".", ".."}:
                raise ValueError("uploads directory contains unsafe traversal component")
            try:
                child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    raise
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=cur_fd)
                try:
                    child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise ValueError("uploads directory or ancestor must not be a symlink") from exc
                    if exc.errno == errno.ENOTDIR:
                        raise ValueError("uploads path component is not a directory") from exc
                    raise ValueError(f"cannot open uploads directory component: {exc}") from exc
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError("uploads directory or ancestor must not be a symlink") from exc
                if exc.errno == errno.ENOTDIR:
                    raise ValueError("uploads path component is not a directory") from exc
                raise ValueError(f"cannot open uploads directory component: {exc}") from exc
            os.close(cur_fd)
            cur_fd = child_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


@contextlib.contextmanager
def _uploads_directory(target_dir: Path, *, create: bool) -> Iterator[tuple[int | None, Path]]:
    path = _checked_uploads_path(target_dir)
    if os.name == "nt":
        from lumen.storage.windows_paths import pin_directory_tree

        with pin_directory_tree(path, create=create):
            yield None, path
    else:
        fd = _open_uploads_dir_fd(path, create=create)
        try:
            yield fd, path
        finally:
            os.close(fd)


def _unlink_upload(path: Path, dir_fd: int | None) -> None:
    if dir_fd is None:
        from lumen.storage.windows_paths import unlink_regular_file

        unlink_regular_file(path)
    else:
        os.unlink(path.name, dir_fd=dir_fd)


def persist_uploaded_file(
    name: str,
    data: bytes,
    *,
    uploads_dir: Path | None = None,
) -> PersistedUpload:
    """Persist uploaded video bytes exclusively with a unique upload ID."""
    target_dir = uploads_dir if uploads_dir is not None else default_uploads_dir()
    with _uploads_directory(target_dir, create=True) as (dir_fd, unnormalized_dir):
        dir_stat = os.fstat(dir_fd) if dir_fd is not None else unnormalized_dir.lstat()
        if not stat.S_ISDIR(dir_stat.st_mode):
            raise ValueError("uploads path is not a directory")
        dir_identity = (dir_stat.st_dev, dir_stat.st_ino)
        resolved_dir = unnormalized_dir.resolve()
        if not resolved_dir.is_dir():
            raise ValueError("uploads path is not a directory")

        safe_name = sanitize_upload_filename(name)
        digest = hashlib.sha256(data).hexdigest()
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        )

        for _ in range(16):
            try:
                cur_lstat = os.lstat(unnormalized_dir)
            except OSError as exc:
                raise ValueError("uploads directory disappeared before file creation") from exc
            if stat.S_ISLNK(cur_lstat.st_mode) or (cur_lstat.st_dev, cur_lstat.st_ino) != dir_identity:
                raise ValueError("uploads directory changed or became a symlink before upload")

            upload_id = uuid4().hex[:16]
            filename = f"{stamp}_{upload_id}_{safe_name}"
            candidate = resolved_dir / filename
            if candidate.parent != resolved_dir or not candidate.is_relative_to(resolved_dir):
                raise ValueError("unsafe upload destination path")
            upload_name = filename if dir_fd is not None else str(candidate)
            try:
                fd = os.open(upload_name, flags, 0o600, dir_fd=dir_fd)
            except FileExistsError:
                continue
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError("upload destination must not be a symlink") from exc
                raise
            verified = dir_fd is not None
            try:
                with os.fdopen(fd, "wb") as handle:
                    if dir_fd is None:
                        import msvcrt

                        from lumen.storage.windows_paths import handle_matches_path

                        if not handle_matches_path(msvcrt.get_osfhandle(handle.fileno()), candidate):
                            raise ValueError("upload destination was replaced before writing")
                        verified = True
                    elif hasattr(os, "fchmod"):
                        os.fchmod(handle.fileno(), 0o600)
                    handle.write(data)
                    handle.flush()
                post_lstat = os.lstat(unnormalized_dir)
                if stat.S_ISLNK(post_lstat.st_mode) or (post_lstat.st_dev, post_lstat.st_ino) != dir_identity:
                    raise ValueError("uploads directory was replaced during upload")
            except Exception:
                if verified:
                    with contextlib.suppress(OSError, ValueError):
                        _unlink_upload(candidate, dir_fd)
                raise
            return PersistedUpload(
                upload_id=upload_id,
                path=candidate,
                original_name=name,
                safe_name=safe_name,
                size_bytes=len(data),
                sha256=digest,
            )

        raise RuntimeError("could not allocate a unique upload filename after repeated collisions")


def cleanup_uploaded_file(
    upload_path: Path,
    *,
    uploads_dir: Path | None = None,
) -> bool:
    """Safely remove a persisted upload inside ``uploads_dir`` without following symlinks."""
    raw_str = str(upload_path)
    if "\x00" in raw_str or _has_parent_traversal(upload_path):
        raise ValueError("refusing to clean up unsafe upload path")
    if upload_path.is_symlink() or _has_user_symlink_component(upload_path):
        raise ValueError("refusing to clean up symlinked upload file")

    target_dir = uploads_dir if uploads_dir is not None else default_uploads_dir()
    try:
        with _uploads_directory(target_dir, create=False) as (dir_fd, path):
            dir_stat = os.fstat(dir_fd) if dir_fd is not None else path.lstat()
            parent_lstat = os.lstat(upload_path.parent)
            if stat.S_ISLNK(parent_lstat.st_mode) or (parent_lstat.st_dev, parent_lstat.st_ino) != (
                dir_stat.st_dev,
                dir_stat.st_ino,
            ):
                raise ValueError("upload file is outside the verified uploads directory")

            confined = path / upload_path.name
            file_lstat = os.lstat(upload_path.name if dir_fd is not None else confined, dir_fd=dir_fd)
            if stat.S_ISLNK(file_lstat.st_mode):
                raise ValueError("refusing to clean up symlinked upload file")
            if not stat.S_ISREG(file_lstat.st_mode):
                raise ValueError("refusing to clean up non-regular upload path")
            _unlink_upload(confined, dir_fd)
            return True
    except FileNotFoundError:
        return False


def commit_validated_upload(
    session_state: MutableMapping[str, Any],
    *,
    name: str,
    data: bytes,
    sig: str,
    uploads_dir: Path | None = None,
    sig_key: str,
    path_key: str,
    id_key: str,
    mirror_keys: tuple[tuple[str, str, str], ...] = (),
    persist_fn: Callable[..., PersistedUpload] = persist_uploaded_file,
    validator: Callable[[Path], VideoMetadata] | None = None,
) -> tuple[Path, VideoMetadata]:
    """Persist, decode-validate, and only then commit an upload to session state.

    If decoding/validation fails, the newly created upload file is safely removed
    and the previous valid session-state selection is preserved intact.
    """
    target_dir = uploads_dir if uploads_dir is not None else default_uploads_dir()
    validate_fn = validator or probe_uploaded_video

    saved_raw = session_state.get(path_key)
    if session_state.get(sig_key) == sig and isinstance(saved_raw, str):
        saved_path = Path(saved_raw)
        if (
            "\x00" not in saved_raw
            and not _has_parent_traversal(saved_path)
            and not saved_path.is_symlink()
            and not _has_user_symlink_component(saved_path)
            and saved_path.is_file()
        ):
            meta = validate_fn(saved_path)
            for m_sig, m_path, m_id in mirror_keys:
                session_state[m_sig] = sig
                session_state[m_path] = saved_raw
                if id_key in session_state:
                    session_state[m_id] = session_state[id_key]
            return saved_path, meta

    persisted = persist_fn(name, data, uploads_dir=target_dir)
    try:
        meta = validate_fn(persisted.path)
    except Exception:
        cleanup_uploaded_file(persisted.path, uploads_dir=target_dir)
        raise

    session_state[sig_key] = sig
    session_state[path_key] = str(persisted.path)
    session_state[id_key] = persisted.upload_id
    for m_sig, m_path, m_id in mirror_keys:
        session_state[m_sig] = sig
        session_state[m_path] = str(persisted.path)
        session_state[m_id] = persisted.upload_id
    return persisted.path, meta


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
    settings = get_settings()
    if settings.dashboard_usb_camera and settings.deployment_profile == "local":
        priority[WINDOWS_SAFETY_CONFIG] = -1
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


def estimated_upload_samples(
    metadata: VideoMetadata, target_fps: float, max_frames: int | None,
) -> int | None:
    """Estimate the frame budget from the same nominal sampling grid as VideoReader."""
    if metadata.frame_count <= 0 or metadata.fps <= 0:
        return max_frames
    last_frame_s = (metadata.frame_count - 1) / metadata.fps
    effective_fps = min(target_fps, metadata.fps)
    count = min(metadata.frame_count, math.floor((last_frame_s + 1e-6) * effective_fps) + 1)
    return min(count, max_frames) if max_frames is not None else count


def _rebind_zones(zones: ZonesFile, camera_id: str) -> ZonesFile:
    return zones.model_copy(
        update={
            "camera_id": camera_id,
            "zones": [z.model_copy(update={"camera_id": camera_id}) for z in zones.zones],
        }
    )


def _with_released_rules(
    loaded: LoadedConfig, camera_id: str, size: tuple[int, int], notes: list[str],
) -> LoadedConfig:
    """Use the released rules of this camera, and say so. Without any, nothing changes."""
    config = loaded.config.model_copy(deep=True)
    bound = loaded
    if camera_id and camera_id != config.camera.id:
        config.camera.id, config.camera.resolution, config.context = camera_id, None, ContextConfig()
        bound = with_config(
            loaded, config, zones=None, zones_path=None, workstations=(), workstation_paths=())
    rules = rules_for_run(bound, size)
    if rules.problem:
        notes.append(f"Released rules are not used: {rules.problem}")
    if rules.entry is None:
        return loaded
    notes.append(f"Using release {rules.entry.version} of the rules of {rules.entry.camera_id}.")
    return rules.loaded


def prepare_uploaded_config(
    config_path: Path,
    *,
    preset_name: str | None = None,
    camera_id: str | None = None,
    zones_choice: str = "__keep__",
    video_resolution: tuple[int, int] | None = None,
    video_fps: float | None = None,
    auto_match_resolution: bool = True,
    head_blur: bool | None = None,
    use_fake_backend: bool = False,
    repo_root: Path | None = None,
) -> tuple[LoadedConfig, list[str]]:
    """Load, override, and validate a dashboard-runnable ``LoadedConfig`` with notes."""
    root = repo_root or find_repo_root()
    settings = get_settings()
    model_roots = (settings.usb_model_root, root)
    safety_pipeline = config_path.resolve() == (root / "configs" / WINDOWS_SAFETY_CONFIG).resolve()
    if safety_pipeline and use_fake_backend:
        raise ConfigError(
            "Select a test config to use fake backends. The full pipeline uses four checkpoints."
        )
    if preset_name == AUTO_UPLOAD_PRESET:
        preset_name = (
            _OCCLUDED_PEOPLE_PRESET
            if not use_fake_backend
            and settings.deployment_profile == "local"
            and config_path.resolve() == (root / "configs" / "default.yaml").resolve()
            and find_local_checkpoint(_OCCLUDED_PERSON_MODEL, model_roots) is not None
            else None
        )
    preset = (
        load_preset(root / "configs" / "presets" / f"{preset_name}.yaml")
        if preset_name
        else None
    )
    loaded = load_config(config_path, preset=preset)
    if not use_fake_backend and (safety_pipeline or preset_name == _OCCLUDED_PEOPLE_PRESET):
        loaded = resolve_local_checkpoints(loaded, model_roots)
    notes: list[str] = []
    if safety_pipeline and zones_choice == "__keep__" and preset is None and video_resolution is not None:
        # Before the numbers of pictures are scaled, because a release holds them unscaled.
        loaded = _with_released_rules(loaded, (camera_id or "").strip(), video_resolution, notes)
    if safety_pipeline and video_fps:
        loaded = at_source_fps(loaded, video_fps)

    resolved_cam_id = (camera_id or loaded.config.camera.id).strip() or loaded.config.camera.id
    data: dict[str, Any] = loaded.config.model_dump(mode="json")
    data["camera"]["id"] = resolved_cam_id
    data["output"]["write_db"] = True
    data["output"]["write_jsonl"] = True
    data["output"]["annotated_video"] = True

    blur = (
        head_blur is True
        or settings.deployment_profile != "local"
        or not head_blur_toggle_allowed()
    )
    data["evidence"]["head_blur"].update(
        enabled=blur, apply_to_annotated_video=blur, apply_to_evidence=blur,
    )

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
    elif preset_name == _OCCLUDED_PEOPLE_PRESET:
        notes.append("Using the occluded people preset for seated and partially visible workers.")

    zones_override: ZonesFile | None = loaded.zones
    zones_path: Path | None = loaded.zones_path
    workstations = loaded.workstations
    workstation_paths = loaded.workstation_paths
    autofit_excluded_zones_json = None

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
        zone_ids = {zone.id for zone in zones_override.zones}
        retained = [
            (profile, path)
            for profile, path in zip(workstations, workstation_paths, strict=True)
            if zone_ids.issuperset(profile.zone_ids)
        ]
        workstations = tuple(profile for profile, _ in retained)
        workstation_paths = tuple(path for _, path in retained)
        data["camera"]["resolution"] = list(zones_override.resolution)
        data["context"]["zones_file"] = str(chosen)
        data["context"]["workstation_files"] = [str(path) for path in workstation_paths]

    if zones_override is not None and zones_override.camera_id != resolved_cam_id:
        zones_override = _rebind_zones(zones_override, resolved_cam_id)
    if resolved_cam_id != loaded.config.camera.id:
        workstations = tuple(
            profile.model_copy(update={"camera_id": resolved_cam_id}) for profile in workstations
        )

    if auto_match_resolution and video_resolution is not None:
        if zones_override is not None and tuple(zones_override.resolution) != video_resolution:
            autofit_excluded_zones_json = zones_override.model_dump_json()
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
    return replace(
        rebuilt,
        autofit_excluded_zones_json=autofit_excluded_zones_json,
    ), notes


def _fast_models(video_path: Path, loaded: LoadedConfig) -> tuple[Any, Any, Any, Any]:
    """Load the four models, using each TensorRT engine that fits this video's shape."""
    from lumen.dashboard.usb_camera import live_input_shapes, load_live_models
    from lumen.perception.tensorrt import use_engine

    video = probe_uploaded_video(video_path)
    models = load_live_models(loaded.config)
    for role, shape in live_input_shapes(loaded.config, (video.width, video.height)).items():
        use_engine(getattr(models, role), shape)
    return models.person, models.pose, models.phone, models.ppe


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
    on_progress: Callable[[int, float], None] | None = None,
) -> RunResult:
    """Execute the Lumen pipeline on an uploaded clip and persist results to ``repository``."""
    if get_settings().is_public_demo:
        raise ConfigError(
            "Uploaded pipeline runs are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or production runs."
        )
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
    phone = ppe = None
    if (
        det is None and pose is None and loaded_config.path is not None
        and loaded_config.path.name == WINDOWS_SAFETY_CONFIG
    ):
        det, pose, phone, ppe = _fast_models(video_path, loaded_config)
    # The name the user gave the file, without the prefix added when it was stored.
    video_name = _STORED_PREFIX_RE.sub("", video_path.name)
    # A new sender for each run, so events in one video never hold back alerts from the next.
    alerts = AlertSender(get_settings())

    def alert(event: OpenedEvent) -> None:
        alerts(Alert(
            event_type=event.event_type,
            camera_id=loaded_config.config.camera.id,
            camera_name=video_name,
            at=utcnow(),
            zone_id=event.key.zone_id or event.key.workstation_id,
            missing_items=tuple(map(str, event.params.get("missing_items") or ())),
            video_time_s=event.start_video_time_s,
        ))

    try:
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
            phone_detector=phone,
            ppe_detector=ppe,
            repository=repository,
            on_progress=on_progress,
            # The fake backend invents events, so it must not alert anyone.
            on_event_opened=None if use_fake_backend else alert,
        )
    finally:
        alerts.finish()
