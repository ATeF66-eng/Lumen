"""Isolated public-demonstration bootstrap and dataset validation.

The public demo is intentionally boring: four deterministic synthetic camera runs,
one dedicated SQLite file, and generated MP4 artifacts inside an explicitly owned
leaf directory. Nothing in this module reads, writes, or deletes operational or
shared host storage.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from sqlalchemy.exc import SQLAlchemyError

from lumen.config import (
    PublicDemoPaths,
    Settings,
    get_settings,
    unsafe_demo_output_reason,
)
from lumen.demo.scenario import DemoError
from lumen.demo.seed import (
    DEFAULT_DEMO_MANIFEST,
    DemoSeedSession,
    load_demo_manifest,
    seed_demo_manifest,
)
from lumen.schemas import LumenModel, TimestampSource, utcnow
from lumen.storage import Repository
from lumen.storage.db import StorageError

logger = logging.getLogger(__name__)

PUBLIC_DEMO_CAMERA_COUNT = 4
PUBLIC_DEMO_ID = "demo-site-v1"
PUBLIC_DEMO_OWNER_ID = "lumen-public-demo"
PUBLIC_DEMO_OWNER_MARKER = ".lumen_public_demo_owner.json"
PUBLIC_DEMO_LABEL = "PUBLIC DEMONSTRATION · SYNTHETIC DATA · READ-ONLY"
PUBLIC_DEMO_FOOTNOTE = (
    "Synthetic demonstration data only. This is not an industrial pilot and must not be "
    "used for operational decisions."
)


class PublicDemoError(DemoError):
    """Raised when the isolated public demonstration cannot be prepared safely."""


class PublicDemoOwnershipMarker(LumenModel):
    """Explicit ownership marker proving an isolated directory belongs to public demo."""

    schema_version: str = "1.0"
    owner: Literal["lumen-public-demo"] = PUBLIC_DEMO_OWNER_ID
    demo_id: str
    output_dir: str
    managed_cameras: list[str]
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class PublicDemoBootstrapResult:
    """Result of ensuring the public demonstration dataset is ready."""

    session: DemoSeedSession
    output_dir: Path
    database_url: str
    session_path: Path
    seeded: bool


def _safe_error(detail: str) -> PublicDemoError:
    """Build a user-facing error without filesystem or repository secrets."""
    return PublicDemoError(
        "Public demonstration data is unavailable. "
        f"The isolated demo bootstrap failed safely ({detail}); no operational storage was used."
    )


def _path_within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _package_repo_root() -> Path | None:
    """Locate the repository/package root containing ``demo/demo.yaml``."""
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / DEFAULT_DEMO_MANIFEST).is_file() and (parent / "src" / "lumen").is_dir():
            return parent
    for parent in module_path.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "lumen").is_dir():
            return parent
    return None


def _resolve_demo_manifest_path(manifest_path: Path | None = None) -> Path:
    """Resolve the demo manifest relative to the package/repository, not only cwd."""
    repo_root = _package_repo_root()
    if manifest_path is None:
        if repo_root is not None:
            candidate = (repo_root / DEFAULT_DEMO_MANIFEST).resolve()
            if candidate.is_file():
                return candidate
        return (Path.cwd() / DEFAULT_DEMO_MANIFEST).resolve()

    candidate = Path(manifest_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    from_cwd = (Path.cwd() / candidate).resolve()
    if from_cwd.is_file():
        return from_cwd
    if repo_root is not None:
        from_root = (repo_root / candidate).resolve()
        if from_root.is_file():
            return from_root
    return from_cwd


def _validate_safe_entry_name(name: str) -> str:
    stripped = name.strip()
    if (
        not stripped
        or stripped in {".", ".."}
        or "/" in stripped
        or "\\" in stripped
        or Path(stripped).name != stripped
    ):
        raise _safe_error("unsafe entry name in public demo ownership metadata")
    return stripped


def _validate_output_dir_safety(settings: Settings, paths: PublicDemoPaths) -> None:
    """Defense-in-depth verification that demo output and DB paths are safe leaf targets."""
    unsafe_reason = unsafe_demo_output_reason(settings.demo_output_dir)
    if unsafe_reason is not None:
        raise _safe_error(unsafe_reason)
    unsafe_resolved = unsafe_demo_output_reason(paths.output_dir)
    if unsafe_resolved is not None:
        raise _safe_error(unsafe_resolved)
    if paths.output_dir.is_symlink() or paths.database_path.is_symlink():
        raise _safe_error("public demo path must not be a symlink")
    if paths.output_dir.exists() and not paths.output_dir.is_dir():
        raise _safe_error("public demo output path is not a directory")


def _read_ownership_marker(paths: PublicDemoPaths) -> PublicDemoOwnershipMarker | None:
    """Read and validate the explicit ownership marker inside ``paths.output_dir``."""
    marker_path = paths.output_dir / PUBLIC_DEMO_OWNER_MARKER
    if marker_path.is_symlink():
        raise _safe_error("ownership marker must not be a symlink")
    if not marker_path.exists():
        return None
    if not marker_path.is_file():
        raise _safe_error("ownership marker is not a regular file")
    try:
        marker = PublicDemoOwnershipMarker.model_validate_json(
            marker_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise _safe_error("ownership marker is invalid") from exc
    if marker.owner != PUBLIC_DEMO_OWNER_ID:
        raise _safe_error("ownership marker has unexpected owner")
    if marker.output_dir != str(paths.output_dir.resolve()):
        raise _safe_error("ownership marker does not match configured output directory")
    for entry in marker.managed_cameras:
        _validate_safe_entry_name(entry)
    return marker


def _write_ownership_marker(
    paths: PublicDemoPaths,
    *,
    demo_id: str,
    camera_ids: list[str],
    existing: PublicDemoOwnershipMarker | None = None,
) -> PublicDemoOwnershipMarker:
    """Atomically write or update the explicit ownership marker."""
    marker_path = paths.output_dir / PUBLIC_DEMO_OWNER_MARKER
    temp_path = paths.output_dir / f"{PUBLIC_DEMO_OWNER_MARKER}.tmp"
    if marker_path.is_symlink() or temp_path.is_symlink():
        raise _safe_error("ownership marker path must not be a symlink")
    now = utcnow()
    merged_cameras = sorted(
        {
            _validate_safe_entry_name(cam_id)
            for cam_id in ([*(existing.managed_cameras if existing else []), *camera_ids])
        }
    )
    marker = PublicDemoOwnershipMarker(
        demo_id=demo_id,
        output_dir=str(paths.output_dir.resolve()),
        managed_cameras=merged_cameras,
        created_at=existing.created_at if existing is not None else now,
        updated_at=now,
    )
    temp_path.write_text(marker.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, marker_path)
    return marker


def _ensure_output_ownership(
    paths: PublicDemoPaths,
    *,
    demo_id: str,
    camera_ids: list[str],
) -> PublicDemoOwnershipMarker:
    """Establish or verify explicit ownership of ``paths.output_dir``, failing closed."""
    if paths.output_dir.is_symlink():
        raise _safe_error("public demo output directory must not be a symlink")
    if paths.output_dir.exists():
        if not paths.output_dir.is_dir():
            raise _safe_error("public demo output path is not a directory")
        marker = _read_ownership_marker(paths)
        if marker is None:
            if any(paths.output_dir.iterdir()):
                raise _safe_error(
                    "output directory is non-empty and lacks public demo ownership"
                )
            return _write_ownership_marker(
                paths,
                demo_id=demo_id,
                camera_ids=camera_ids,
            )
        return marker

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    return _write_ownership_marker(
        paths,
        demo_id=demo_id,
        camera_ids=camera_ids,
    )


def _safe_delete_owned_directory(target: Path, *, expected_parent: Path) -> None:
    """Recursively remove an owned subdirectory without ever following symlinks."""
    if target.is_symlink():
        raise _safe_error("refusing to delete symlinked demo directory")
    if not target.exists():
        return
    if not target.is_dir():
        raise _safe_error("expected owned demo subdirectory is not a directory")
    resolved_target = target.resolve()
    resolved_parent = expected_parent.resolve()
    if resolved_target.parent != resolved_parent:
        raise _safe_error("owned demo subdirectory escaped parent directory")
    for child in list(target.iterdir()):
        if child.is_symlink():
            raise _safe_error("refusing to traverse symlink inside demo directory")
        if child.is_dir():
            _safe_delete_owned_directory(child, expected_parent=resolved_target)
        else:
            child.unlink()
    target.rmdir()


def _safe_unlink_owned_file(target: Path) -> None:
    if target.is_symlink():
        raise _safe_error("refusing to unlink symlinked demo artifact")
    if target.exists():
        if not target.is_file():
            raise _safe_error("expected owned demo artifact is not a file")
        target.unlink()


def _clean_owned_demo_artifacts(
    paths: PublicDemoPaths,
    *,
    marker: PublicDemoOwnershipMarker,
    camera_ids: list[str],
) -> None:
    """Remove only files and camera directories demonstrably owned by public demo."""
    _safe_unlink_owned_file(paths.session_path)
    _safe_unlink_owned_file(paths.session_path.with_suffix(".json.tmp"))

    owned_cameras = sorted(
        {_validate_safe_entry_name(name) for name in [*marker.managed_cameras, *camera_ids]}
    )
    for cam_id in owned_cameras:
        _safe_delete_owned_directory(
            paths.output_dir / cam_id,
            expected_parent=paths.output_dir,
        )


def _validate_finite_non_negative(value: float, field: str) -> None:
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise PublicDemoError(f"demo session {field} is invalid")


def _validate_repository_runs_exact(
    session: DemoSeedSession,
    *,
    output_root: Path,
    repository: Repository,
    expected_cameras: int,
    expected_camera_ids: Collection[str] | None,
) -> None:
    """Verify the isolated DB contains exactly the expected camera runs and no extras."""
    persisted_runs = repository.list_runs(limit=expected_cameras + 1)
    if len(persisted_runs) < expected_cameras:
        raise PublicDemoError("demo database does not contain all expected pipeline runs")
    if len(persisted_runs) > expected_cameras:
        raise PublicDemoError("demo database contains unexpected extra pipeline runs")

    persisted_run_ids = [run.manifest.run_id for run in persisted_runs]
    if len(set(persisted_run_ids)) != expected_cameras:
        raise PublicDemoError("demo database contains duplicate pipeline run ids")

    persisted_camera_ids = [run.manifest.camera_id for run in persisted_runs]
    if len(set(persisted_camera_ids)) != expected_cameras:
        raise PublicDemoError("demo database contains duplicate camera runs")

    session_run_ids = {camera.run_id for camera in session.cameras}
    session_camera_ids = {camera.camera_id for camera in session.cameras}
    if set(persisted_run_ids) != session_run_ids:
        raise PublicDemoError("demo database runs do not match the demo session")
    if set(persisted_camera_ids) != session_camera_ids:
        raise PublicDemoError("demo database cameras do not match the demo session")
    if expected_camera_ids is not None and set(persisted_camera_ids) != set(expected_camera_ids):
        raise PublicDemoError("demo database cameras do not match the public demo manifest")

    for run in persisted_runs:
        if run.manifest.timestamp_source is not TimestampSource.SYNTHETIC:
            raise PublicDemoError("demo database run timestamps must be synthetic")
        if run.manifest.processed_frames <= 0:
            raise PublicDemoError("demo database run has no processed frames")
        run_dir = Path(run.output_dir)
        if run_dir.is_symlink() or not run_dir.is_absolute() or not _path_within(run_dir, output_root):
            raise PublicDemoError("demo session run output escaped the demo directory")


def _validate_camera_artifacts(
    session: DemoSeedSession,
    *,
    output_root: Path,
    repository: Repository | None,
    expected_cameras: int,
    expected_camera_ids: Collection[str] | None,
) -> None:
    seen_camera_ids: set[str] = set()
    seen_run_ids: set[str] = set()
    for camera in session.cameras:
        if not camera.camera_id.strip():
            raise PublicDemoError("demo session contains an empty camera id")
        if camera.camera_id in seen_camera_ids:
            raise PublicDemoError("demo session contains duplicate camera ids")
        seen_camera_ids.add(camera.camera_id)

        if not camera.run_id.strip() or camera.run_id in seen_run_ids:
            raise PublicDemoError("demo session contains an invalid or duplicate run id")
        seen_run_ids.add(camera.run_id)

        _validate_finite_non_negative(camera.loop_length_s, "loop length")
        _validate_finite_non_negative(camera.offset_s, "camera offset")
        _validate_finite_non_negative(camera.duration_s, "run duration")
        if camera.loop_length_s <= 0.0:
            raise PublicDemoError("demo session camera loop length must be positive")
        if camera.processed_frames <= 0:
            raise PublicDemoError("demo session run has no processed frames")
        if not camera.used_synthetic_fallback:
            raise PublicDemoError("public demo runs must use synthetic footage")

        if camera.annotated_video is None or not camera.annotated_video.strip():
            raise PublicDemoError("demo session is missing an annotated video")
        annotated_relative = Path(camera.annotated_video)
        if annotated_relative.is_absolute():
            raise PublicDemoError("demo session annotated video path must be relative")
        camera_root = Path(camera.output_dir)
        if camera_root.is_symlink():
            raise PublicDemoError("demo session camera output must not be a symlink")
        if not camera_root.is_absolute() or not _path_within(camera_root, output_root):
            raise PublicDemoError("demo session camera output escaped the demo directory")
        if camera_root.resolve() == output_root.resolve():
            raise PublicDemoError("demo session camera output must be a camera subdirectory")
        annotated_candidate = camera_root / annotated_relative
        if annotated_candidate.is_symlink():
            raise PublicDemoError("demo session annotated video must not be a symlink")
        annotated_path = annotated_candidate.resolve()
        if not annotated_path.is_relative_to(camera_root.resolve()):
            raise PublicDemoError("demo session annotated video path escaped its camera directory")
        if not annotated_path.is_file() or annotated_path.stat().st_size <= 0:
            raise PublicDemoError("demo session annotated video is missing or empty")
        if annotated_path.suffix.lower() != ".mp4":
            raise PublicDemoError("demo session annotated video must be an MP4")

    if expected_camera_ids is not None and seen_camera_ids != set(expected_camera_ids):
        raise PublicDemoError("demo session cameras do not match the public demo manifest")

    if repository is not None:
        _validate_repository_runs_exact(
            session,
            output_root=output_root,
            repository=repository,
            expected_cameras=expected_cameras,
            expected_camera_ids=expected_camera_ids,
        )
        for camera in session.cameras:
            run = repository.get_run(camera.run_id)
            if run is None:
                raise PublicDemoError("demo session references a missing pipeline run")
            if run.manifest.camera_id != camera.camera_id:
                raise PublicDemoError("demo session run camera does not match its camera entry")


def validate_public_demo_session(
    session: DemoSeedSession | Path,
    *,
    output_dir: Path,
    database_url: str | None = None,
    repository: Repository | None = None,
    expected_cameras: int = PUBLIC_DEMO_CAMERA_COUNT,
    expected_demo_id: str | None = None,
    expected_camera_ids: Collection[str] | None = None,
) -> DemoSeedSession:
    """Validate the generated public demo dataset and fail closed on any mismatch."""
    if isinstance(session, Path):
        if session.is_symlink():
            raise PublicDemoError("demo session marker must not be a symlink")
        if not session.is_file():
            raise PublicDemoError("demo session marker is missing")
        try:
            loaded = DemoSeedSession.model_validate_json(session.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PublicDemoError("demo session marker is invalid") from exc
        session = loaded

    if expected_cameras < 1:
        raise ValueError("expected_cameras must be positive")
    if len(session.cameras) != expected_cameras:
        raise PublicDemoError(
            f"demo session must contain exactly {expected_cameras} cameras"
        )
    if expected_camera_ids is not None and len(set(expected_camera_ids)) != expected_cameras:
        raise PublicDemoError(
            f"expected_camera_ids must contain exactly {expected_cameras} unique cameras"
        )
    if not session.demo_id.strip():
        raise PublicDemoError("demo session has an empty demo id")
    if expected_demo_id is not None and session.demo_id != expected_demo_id:
        raise PublicDemoError("demo session demo id does not match the public demo manifest")
    if not session.title.strip():
        raise PublicDemoError("demo session title is empty")
    if session.timestamp_source is not TimestampSource.SYNTHETIC:
        raise PublicDemoError("public demo session timestamps must be synthetic")
    if not isinstance(session.timeline_start, datetime) or session.timeline_start.tzinfo is None:
        raise PublicDemoError("demo session timeline start must be timezone-aware")
    if not isinstance(session.seeded_at, datetime) or session.seeded_at.tzinfo is None:
        raise PublicDemoError("demo session seeded_at must be timezone-aware")
    if not session.database_url.strip():
        raise PublicDemoError("demo session database metadata is missing")
    _validate_finite_non_negative(session.loop_duration_s, "loop duration")
    if session.loop_duration_s <= 0.0:
        raise PublicDemoError("demo session loop duration must be positive")
    if not session.manifest_path.strip():
        raise PublicDemoError("demo session manifest metadata is missing")

    if Path(output_dir).is_symlink():
        raise PublicDemoError("demo session output directory must not be a symlink")
    resolved_output = Path(output_dir).resolve()
    if not resolved_output.is_dir():
        raise PublicDemoError("demo session output directory is missing")
    _validate_camera_artifacts(
        session,
        output_root=resolved_output,
        repository=repository,
        expected_cameras=expected_cameras,
        expected_camera_ids=expected_camera_ids,
    )

    if database_url is not None and not database_url.strip():
        raise PublicDemoError("demo database URL is empty")
    return session


def public_demo_is_ready(
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
) -> bool:
    """Return true only when ownership, marker, database, and exact four runs validate."""
    resolved = settings or get_settings()
    if not resolved.is_public_demo:
        return False
    try:
        paths = resolved.public_demo_paths
        _validate_output_dir_safety(resolved, paths)
        if (
            _read_ownership_marker(paths) is None
            or paths.session_path.is_symlink()
            or not paths.session_path.is_file()
            or paths.database_path.is_symlink()
            or not paths.database_path.is_file()
        ):
            return False
        resolved_manifest = _resolve_demo_manifest_path(manifest_path)
        manifest = load_demo_manifest(resolved_manifest)
        if len(manifest.cameras) != PUBLIC_DEMO_CAMERA_COUNT:
            return False
        repository = Repository.from_url(paths.database_url, read_only=True)
        try:
            repository.ping()
            validate_public_demo_session(
                paths.session_path,
                output_dir=paths.output_dir,
                database_url=paths.database_url,
                repository=repository,
                expected_demo_id=manifest.demo_id,
                expected_camera_ids=[camera.id for camera in manifest.cameras],
            )
        finally:
            repository.dispose()
    except Exception:
        return False
    return True


@contextmanager
def _exclusive_bootstrap_lock(lock_path: Path) -> Iterator[None]:
    """Hold an inter-process exclusive lock while rebuilding the public demo dataset."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows fallback
            try:
                import msvcrt
            except ImportError:
                yield
                return
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # type: ignore[attr-defined]
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _write_session_marker(paths: PublicDemoPaths, session: DemoSeedSession) -> None:
    """Atomically publish the session marker after every artifact and run validates."""
    temporary = paths.session_path.with_suffix(".json.tmp")
    if paths.session_path.is_symlink() or temporary.is_symlink():
        raise _safe_error("demo session marker path must not be a symlink")
    temporary.write_text(session.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, paths.session_path)


def _unlink_owned_sqlite_files(paths: PublicDemoPaths) -> None:
    """Delete an owned corrupt SQLite file inside ``paths.output_dir`` and its sidecars."""
    if paths.database_path.resolve().parent != paths.output_dir.resolve():
        raise _safe_error("isolated demo database could not be reset")
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(f"{paths.database_path}{suffix}")
        _safe_unlink_owned_file(candidate)


def _reset_public_repository(paths: PublicDemoPaths) -> None:
    """Clear only the isolated demo repository before a rebuild.

    A custom ``LUMEN_DEMO_DATABASE_URL`` may live outside ``LUMEN_DEMO_OUTPUT_DIR``.
    Removing owned camera directories therefore cannot be assumed to remove stale
    runs, so explicitly reset the validated isolated database. This repository is
    writable only during bootstrap and is discarded before the dashboard opens
    read-only.
    """
    repository = Repository.from_url(paths.database_url)
    try:
        repository.initialize()
        repository.clear_all()
    except (StorageError, SQLAlchemyError):
        repository.dispose()
        _unlink_owned_sqlite_files(paths)
        rebuilt = Repository.from_url(paths.database_url)
        try:
            rebuilt.initialize()
            rebuilt.clear_all()
        finally:
            rebuilt.dispose()
        return
    repository.dispose()


def _validate_repository_runs(
    paths: PublicDemoPaths,
    session: DemoSeedSession,
    *,
    expected_demo_id: str,
    expected_camera_ids: Collection[str],
) -> None:
    repository = Repository.from_url(paths.database_url)
    try:
        repository.initialize()
        validate_public_demo_session(
            session,
            output_dir=paths.output_dir,
            database_url=paths.database_url,
            repository=repository,
            expected_demo_id=expected_demo_id,
            expected_camera_ids=expected_camera_ids,
        )
    finally:
        repository.dispose()


def _existing_session_is_valid(
    paths: PublicDemoPaths,
    *,
    expected_demo_id: str,
    expected_camera_ids: Collection[str],
) -> DemoSeedSession | None:
    if (
        paths.session_path.is_symlink()
        or not paths.session_path.is_file()
        or paths.database_path.is_symlink()
        or not paths.database_path.is_file()
    ):
        return None
    repository: Repository | None = None
    try:
        repository = Repository.from_url(paths.database_url, read_only=True)
        repository.ping()
        session = validate_public_demo_session(
            paths.session_path,
            output_dir=paths.output_dir,
            database_url=paths.database_url,
            repository=repository,
            expected_demo_id=expected_demo_id,
            expected_camera_ids=expected_camera_ids,
        )
    except Exception:
        # A missing table, corrupt SQLite file, extra run, stale schema, or invalid
        # marker all mean the isolated dataset must be rebuilt from scratch.
        return None
    finally:
        if repository is not None:
            repository.dispose()
    return session


def ensure_public_demo(
    settings: Settings | None = None,
    *,
    manifest_path: Path | None = None,
) -> PublicDemoBootstrapResult:
    """Ensure the isolated public demo exists, rebuilding only owned artifacts when needed."""
    resolved = settings or get_settings()
    if not resolved.is_public_demo:
        raise PublicDemoError(
            "public demonstration bootstrap is only available when LUMEN_DEMO_MODE=public"
        )

    paths = resolved.public_demo_paths
    _validate_output_dir_safety(resolved, paths)
    resolved_manifest = _resolve_demo_manifest_path(manifest_path)

    try:
        manifest = load_demo_manifest(resolved_manifest)
    except DemoError as exc:
        raise _safe_error("manifest could not be validated") from exc
    if len(manifest.cameras) != PUBLIC_DEMO_CAMERA_COUNT:
        raise _safe_error(
            f"the public demo manifest must contain exactly {PUBLIC_DEMO_CAMERA_COUNT} cameras"
        )
    camera_ids = [camera.id for camera in manifest.cameras]

    lock_digest = hashlib.sha256(
        str(paths.output_dir).encode("utf-8", errors="surrogateescape")
    ).hexdigest()[:20]
    lock_path = (
        Path(tempfile.gettempdir())
        / f"lumen-public-demo-{lock_digest}.bootstrap.lock"
    )
    with _exclusive_bootstrap_lock(lock_path):
        marker = _ensure_output_ownership(
            paths,
            demo_id=manifest.demo_id,
            camera_ids=camera_ids,
        )
        existing = _existing_session_is_valid(
            paths,
            expected_demo_id=manifest.demo_id,
            expected_camera_ids=camera_ids,
        )
        if existing is not None:
            return PublicDemoBootstrapResult(
                session=existing,
                output_dir=paths.output_dir,
                database_url=paths.database_url,
                session_path=paths.session_path,
                seeded=False,
            )

        _safe_unlink_owned_file(paths.session_path)
        try:
            _clean_owned_demo_artifacts(
                paths,
                marker=marker,
                camera_ids=camera_ids,
            )
            _write_ownership_marker(
                paths,
                demo_id=manifest.demo_id,
                camera_ids=camera_ids,
                existing=marker,
            )
            _reset_public_repository(paths)
            session = seed_demo_manifest(
                manifest_path=resolved_manifest,
                output_dir=paths.output_dir,
                force=False,
                allow_nonempty_output=True,
                force_synthetic=True,
                database_url=paths.database_url,
                write_session_marker=False,
            )
            _validate_repository_runs(
                paths,
                session,
                expected_demo_id=manifest.demo_id,
                expected_camera_ids=camera_ids,
            )
            _write_session_marker(paths, session)
        except Exception as exc:
            if not paths.session_path.is_symlink():
                paths.session_path.unlink(missing_ok=True)
            logger.exception(
                "public demo bootstrap failed",
                extra={"context": {"demo_id": manifest.demo_id}},
            )
            if isinstance(exc, PublicDemoError):
                raise
            raise _safe_error("dataset generation or validation failed") from exc

    return PublicDemoBootstrapResult(
        session=session,
        output_dir=paths.output_dir,
        database_url=paths.database_url,
        session_path=paths.session_path,
        seeded=True,
    )


__all__ = [
    "PUBLIC_DEMO_CAMERA_COUNT",
    "PUBLIC_DEMO_FOOTNOTE",
    "PUBLIC_DEMO_ID",
    "PUBLIC_DEMO_LABEL",
    "PUBLIC_DEMO_OWNER_ID",
    "PUBLIC_DEMO_OWNER_MARKER",
    "PublicDemoBootstrapResult",
    "PublicDemoError",
    "PublicDemoOwnershipMarker",
    "ensure_public_demo",
    "public_demo_is_ready",
    "validate_public_demo_session",
]
