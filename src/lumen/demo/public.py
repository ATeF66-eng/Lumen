"""Isolated public-demonstration bootstrap and dataset validation.

The public demo is intentionally boring: four deterministic synthetic camera runs,
one dedicated SQLite file, and generated MP4 artifacts inside an explicitly owned
leaf directory. Nothing in this module reads, writes, or deletes operational or
shared host storage.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import logging
import math
import os
import sqlite3
import stat
import struct
import tempfile
import threading
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from lumen.config import (
    _SYSTEM_SYMLINK_STOP_PARENTS,
    ConfigError,
    PublicDemoPaths,
    Settings,
    _has_parent_traversal,
    _has_user_symlink_component,
    _unnormalized_absolute,
    get_settings,
    public_demo_seed_scope,
    unsafe_demo_output_reason,
    validate_demo_database_url,
    validate_public_demo_paths_against_active_settings,
)
from lumen.demo.scenario import DemoError
from lumen.demo.seed import (
    DEFAULT_DEMO_MANIFEST,
    DemoSeedSession,
    load_demo_manifest,
    seed_demo_manifest,
    validate_demo_id,
)
from lumen.schemas import LumenModel, TimestampSource, utcnow
from lumen.storage import Repository
from lumen.storage.db import StorageError, install_sqlite_read_only_guard

logger = logging.getLogger(__name__)

PUBLIC_DEMO_CAMERA_COUNT = 4
PUBLIC_DEMO_ID = "demo-site-v1"
PUBLIC_DEMO_OWNER_ID = "lumen-public-demo"
PUBLIC_DEMO_OWNER_MARKER = ".lumen_public_demo_owner.json"
PUBLIC_DEMO_DB_OWNER_TABLE = "public_demo_ownership"
_SQLITE_SIDECAR_SUFFIXES: tuple[str, ...] = ("-wal", "-shm", "-journal")
PUBLIC_DEMO_LABEL = "PUBLIC DEMONSTRATION · SYNTHETIC DATA · READ-ONLY"
PUBLIC_DEMO_FOOTNOTE = (
    "Synthetic demonstration data only. This is not an industrial pilot and must not be "
    "used for operational decisions."
)


class PublicDemoError(DemoError):
    """Raised when the isolated public demonstration cannot be prepared safely."""


class _RecoverableSidecarError(PublicDemoError):
    """Internal error for unrecovered/inconsistent SQLite sidecars on read-only open."""


class PublicDemoGenerationMismatchError(PublicDemoError):
    """Raised when a cached or requested public-demo generation was superseded by a rebuild."""


class PublicDemoOwnershipMarker(LumenModel):
    """Explicit ownership marker proving an isolated directory belongs to public demo."""

    schema_version: str = "1.0"
    owner: Literal["lumen-public-demo"] = PUBLIC_DEMO_OWNER_ID
    instance_id: str | None = None
    demo_id: str
    output_dir: str
    database_path: str | None = None
    database_dev: int | None = None
    database_ino: int | None = None
    database_provisioned: bool = False
    provisioning_state: Literal[
        "pending",
        "creating",
        "ownership_recorded",
        "migrating",
        "schema_initialized",
        "provisioned",
    ] | None = None
    staging_db_path: str | None = None
    staging_nonce: str | None = None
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


def _validate_demo_id(demo_id: str, *, context: str = "public demo identifier") -> str:
    try:
        return validate_demo_id(demo_id)
    except ValueError as exc:
        raise _safe_error(f"{context} has invalid demo_id") from exc


_MAX_DESERIALIZE_BYTES = 256 * 1024 * 1024
_WAL_MAGIC_VALUES = {0x377F0682, 0x377F0683}
_SHM_MIN_BYTES = 32768
_SHM_VERSION = 3007000


class _ReadWriteLock:
    """Re-entrant, writer-preferring read/write lock for public-demo lifecycle coordination."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers_by_thread: dict[int, int] = {}
        self._writer_thread: int | None = None
        self._writer_depth = 0
        self._waiting_writers = 0

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_thread == tid:
                self._writer_depth += 1
                is_writer_reentry = True
            else:
                is_writer_reentry = False
                if self._readers_by_thread.get(tid, 0) == 0:
                    while self._writer_thread is not None or self._waiting_writers > 0:
                        self._cond.wait()
                self._readers_by_thread[tid] = self._readers_by_thread.get(tid, 0) + 1
        try:
            yield
        finally:
            with self._cond:
                if is_writer_reentry:
                    self._writer_depth -= 1
                else:
                    remaining = self._readers_by_thread.get(tid, 0) - 1
                    if remaining <= 0:
                        self._readers_by_thread.pop(tid, None)
                    else:
                        self._readers_by_thread[tid] = remaining
                    if not self._readers_by_thread:
                        self._cond.notify_all()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_thread == tid:
                self._writer_depth += 1
                reentrant = True
            else:
                reentrant = False
                if self._readers_by_thread.get(tid, 0) > 0:
                    raise RuntimeError("cannot upgrade read lock to write lock")
                self._waiting_writers += 1
                try:
                    while self._writer_thread is not None or self._readers_by_thread:
                        self._cond.wait()
                    self._writer_thread = tid
                    self._writer_depth = 1
                finally:
                    self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_depth -= 1
                if not reentrant and self._writer_depth == 0:
                    self._writer_thread = None
                    self._cond.notify_all()


@dataclass
class _DemoLifecycleState:
    rwlock: _ReadWriteLock = field(default_factory=_ReadWriteLock)
    generation: int = 1


_LIFECYCLE_REGISTRY_LOCK = threading.Lock()
_LIFECYCLE_STATES: dict[tuple[str, str], _DemoLifecycleState] = {}
_INPROC_BOOTSTRAP_LOCKS: dict[str, threading.Lock] = {}


def _lifecycle_key(output_dir: Path, database_path: Path) -> tuple[str, str]:
    return (str(output_dir.resolve()), str(database_path.resolve()))


def _lifecycle_state_for_paths(paths: PublicDemoPaths) -> _DemoLifecycleState:
    key = _lifecycle_key(paths.output_dir, paths.database_path)
    with _LIFECYCLE_REGISTRY_LOCK:
        state = _LIFECYCLE_STATES.get(key)
        if state is None:
            state = _DemoLifecycleState()
            _LIFECYCLE_STATES[key] = state
        return state


def _inproc_bootstrap_lock(lock_path: Path) -> threading.Lock:
    key = str(lock_path)
    with _LIFECYCLE_REGISTRY_LOCK:
        lock = _INPROC_BOOTSTRAP_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INPROC_BOOTSTRAP_LOCKS[key] = lock
        return lock


def _resolve_public_demo_paths(
    settings: Settings | None = None,
    *,
    output_dir: Path | None = None,
    database_url: str | None = None,
) -> PublicDemoPaths:
    if output_dir is not None and database_url is not None:
        unsafe_reason = unsafe_demo_output_reason(output_dir)
        if unsafe_reason is not None:
            raise _safe_error(unsafe_reason)
        try:
            db_path = validate_demo_database_url(database_url)
        except ConfigError as exc:
            raise _safe_error(str(exc)) from exc
        resolved_out = Path(output_dir).resolve()
        paths = PublicDemoPaths(
            output_dir=resolved_out,
            database_url=f"sqlite:///{db_path.as_posix()}",
            database_path=db_path,
            session_path=resolved_out / "demo_session.json",
        )
        try:
            validate_public_demo_paths_against_active_settings(paths)
        except ConfigError as exc:
            raise _safe_error(str(exc)) from exc
        return paths

    resolved = settings or get_settings()
    if not resolved.is_public_demo:
        raise _safe_error("public demo mode is not enabled")
    try:
        return resolved.public_demo_paths
    except ConfigError as exc:
        raise _safe_error(str(exc)) from exc


def public_demo_generation(
    settings: Settings | None = None,
    *,
    output_dir: Path | None = None,
    database_url: str | None = None,
) -> int:
    """Return the current lifecycle generation for the configured public demo target."""
    paths = _resolve_public_demo_paths(
        settings,
        output_dir=output_dir,
        database_url=database_url,
    )
    state = _lifecycle_state_for_paths(paths)
    with state.rwlock.read_lock():
        return state.generation


def _validate_dir_stat(
    st: os.stat_result,
    *,
    is_leaf: bool,
    require_private_mode: bool = False,
    prev_was_root_sticky: bool = False,
    label: str = "public demo directory",
) -> bool:
    """Validate directory ownership and write permissions; return True if root-owned sticky."""
    if not stat.S_ISDIR(st.st_mode):
        raise _safe_error(f"{label} is not a directory")
    if not hasattr(os, "geteuid"):
        return False
    euid = os.geteuid()
    if prev_was_root_sticky:
        if st.st_uid != euid:
            raise _safe_error(
                f"{label} child inside sticky directory has unexpected owner"
            )
        if (st.st_mode & 0o022) != 0:
            raise _safe_error(
                f"{label} child inside sticky directory has unsafe group/world-writable permissions"
            )
    if is_leaf:
        if st.st_uid != euid:
            raise _safe_error(f"{label} has unexpected owner")
        if (st.st_mode & 0o022) != 0:
            raise _safe_error(
                f"{label} has unsafe group/world-writable permissions"
            )
        if require_private_mode and (st.st_mode & 0o077) != 0:
            raise _safe_error(f"{label} has unsafe permissions")
        return False

    if st.st_uid not in {euid, 0}:
        raise _safe_error(f"{label} ancestor has unexpected owner")
    if (st.st_mode & 0o022) != 0:
        if st.st_uid == 0 and bool(st.st_mode & stat.S_ISVTX):
            return True
        raise _safe_error(
            f"{label} ancestor has unsafe group/world-writable permissions"
        )
    return False


def _can_safely_create_child_dir(st: os.stat_result) -> bool:
    """Return true when ``st`` is owned by ``euid`` (non-writable) or root-owned sticky."""
    if not stat.S_ISDIR(st.st_mode):
        return False
    if not hasattr(os, "geteuid"):
        return True
    euid = os.geteuid()
    if st.st_uid == euid and (st.st_mode & 0o022) == 0:
        return True
    return st.st_uid == 0 and bool(st.st_mode & stat.S_ISVTX)


def _open_dir_nofollow(
    directory: Path,
    *,
    create: bool = False,
    mode: int = 0o700,
    require_private_leaf: bool = False,
    label: str = "public demo directory",
    _allow_system_stop_symlinks: bool = True,
) -> int:
    """Open ``directory`` component-by-component without following user symlinks, validating every ancestor."""
    from lumen.config import ConfigError

    try:
        unnormalized = _unnormalized_absolute(directory)
    except ConfigError as exc:
        raise _safe_error(str(exc)) from exc
    if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
        raise _safe_error(f"{label} must not be a symlink")
    if _has_parent_traversal(directory):
        raise _safe_error(f"{label} must not contain '..' path traversal")

    anchor = Path(unnormalized.anchor or "/")
    remaining_parts = [part for part in unnormalized.parts if part not in {"", unnormalized.anchor}]
    anchor_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        cur_fd = os.open(anchor, anchor_flags)
    except OSError as exc:
        raise _safe_error(f"{label} anchor is inaccessible") from exc

    nofollow_dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        cur_st = os.fstat(cur_fd)
        prev_was_root_sticky = _validate_dir_stat(
            cur_st,
            is_leaf=(len(remaining_parts) == 0),
            require_private_mode=(require_private_leaf and len(remaining_parts) == 0),
            label=label,
        )
        for idx, part in enumerate(remaining_parts):
            if part in {"", ".", ".."}:
                raise _safe_error(f"{label} contains unsafe traversal component")
            is_leaf = idx == len(remaining_parts) - 1
            lexical_prefix = anchor.joinpath(*remaining_parts[: idx + 1])
            try:
                child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    raise
                if not _can_safely_create_child_dir(os.fstat(cur_fd)):
                    raise _safe_error(
                        f"{label} ancestor is unsafe for directory creation"
                    ) from None
                with suppress(FileExistsError):
                    os.mkdir(part, mode, dir_fd=cur_fd)
                try:
                    child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise _safe_error(
                            f"{label} must not traverse a symlink or non-directory"
                        ) from exc
                    raise _safe_error(f"{label} is inaccessible") from exc
            except OSError as exc:
                if (
                    exc.errno == errno.ELOOP
                    and _allow_system_stop_symlinks
                    and lexical_prefix in _SYSTEM_SYMLINK_STOP_PARENTS
                ):
                    try:
                        sym_st = os.lstat(part, dir_fd=cur_fd)
                    except OSError as sym_exc:
                        raise _safe_error(f"{label} is inaccessible") from sym_exc
                    if hasattr(os, "geteuid") and sym_st.st_uid != 0:
                        raise _safe_error(
                            f"{label} system symlink has unexpected owner"
                        ) from exc
                    resolved_prefix = lexical_prefix.resolve()
                    if resolved_prefix == lexical_prefix:
                        raise _safe_error(
                            f"{label} must not traverse a symlink or non-directory"
                        ) from exc
                    child_fd = _open_dir_nofollow(
                        resolved_prefix,
                        create=False,
                        require_private_leaf=False,
                        label=label,
                        _allow_system_stop_symlinks=False,
                    )
                    try:
                        child_st = os.fstat(child_fd)
                        prev_was_root_sticky = _validate_dir_stat(
                            child_st,
                            is_leaf=is_leaf,
                            require_private_mode=(require_private_leaf and is_leaf),
                            prev_was_root_sticky=False,
                            label=label,
                        )
                    except Exception:
                        os.close(child_fd)
                        raise
                    os.close(cur_fd)
                    cur_fd = child_fd
                    continue
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise _safe_error(
                        f"{label} must not traverse a symlink or non-directory"
                    ) from exc
                raise _safe_error(f"{label} is inaccessible") from exc

            try:
                child_st = os.fstat(child_fd)
                prev_was_root_sticky = _validate_dir_stat(
                    child_st,
                    is_leaf=is_leaf,
                    require_private_mode=(require_private_leaf and is_leaf),
                    prev_was_root_sticky=prev_was_root_sticky,
                    label=label,
                )
            except Exception:
                os.close(child_fd)
                raise
            os.close(cur_fd)
            cur_fd = child_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _validate_directory_confinement(
    directory: Path,
    *,
    allow_missing: bool = False,
    require_private_leaf: bool = False,
    label: str = "public demo directory",
) -> tuple[int, int] | None:
    """Validate ownership, permissions, and no-symlink ancestry for ``directory``."""
    from lumen.config import ConfigError

    try:
        unnormalized = _unnormalized_absolute(directory)
    except ConfigError as exc:
        raise _safe_error(str(exc)) from exc
    if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
        raise _safe_error(f"{label} must not be a symlink")
    if _has_parent_traversal(directory):
        raise _safe_error(f"{label} must not contain '..' path traversal")

    anchor = Path(unnormalized.anchor or "/")
    parts = [part for part in unnormalized.parts if part not in {"", unnormalized.anchor}]
    cur_fd = os.open(
        anchor,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
    )
    nofollow_dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        cur_st = os.fstat(cur_fd)
        prev_was_root_sticky = _validate_dir_stat(
            cur_st,
            is_leaf=(len(parts) == 0),
            require_private_mode=(require_private_leaf and len(parts) == 0),
            label=label,
        )
        for idx, part in enumerate(parts):
            if part in {"", ".", ".."}:
                raise _safe_error(f"{label} contains unsafe traversal component")
            is_leaf = idx == len(parts) - 1
            lexical_prefix = anchor.joinpath(*parts[: idx + 1])
            try:
                child_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
            except FileNotFoundError as exc:
                if not allow_missing:
                    raise _safe_error(f"{label} is missing") from exc
                if not _can_safely_create_child_dir(os.fstat(cur_fd)):
                    raise _safe_error(
                        f"{label} ancestor is unsafe for directory creation"
                    ) from exc
                return None
            except OSError as exc:
                if (
                    exc.errno == errno.ELOOP
                    and lexical_prefix in _SYSTEM_SYMLINK_STOP_PARENTS
                ):
                    sym_st = os.lstat(part, dir_fd=cur_fd)
                    if hasattr(os, "geteuid") and sym_st.st_uid != 0:
                        raise _safe_error(
                            f"{label} system symlink has unexpected owner"
                        ) from exc
                    resolved_prefix = lexical_prefix.resolve()
                    child_fd = _open_dir_nofollow(
                        resolved_prefix,
                        create=False,
                        require_private_leaf=False,
                        label=label,
                        _allow_system_stop_symlinks=False,
                    )
                    try:
                        child_st = os.fstat(child_fd)
                        prev_was_root_sticky = _validate_dir_stat(
                            child_st,
                            is_leaf=is_leaf,
                            require_private_mode=(require_private_leaf and is_leaf),
                            prev_was_root_sticky=False,
                            label=label,
                        )
                    except Exception:
                        os.close(child_fd)
                        raise
                    os.close(cur_fd)
                    cur_fd = child_fd
                    continue
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise _safe_error(
                        f"{label} must not traverse a symlink or non-directory"
                    ) from exc
                raise _safe_error(f"{label} is inaccessible") from exc

            try:
                child_st = os.fstat(child_fd)
                prev_was_root_sticky = _validate_dir_stat(
                    child_st,
                    is_leaf=is_leaf,
                    require_private_mode=(require_private_leaf and is_leaf),
                    prev_was_root_sticky=prev_was_root_sticky,
                    label=label,
                )
            except Exception:
                os.close(child_fd)
                raise
            os.close(cur_fd)
            cur_fd = child_fd

        leaf_st = os.fstat(cur_fd)
        return (leaf_st.st_dev, leaf_st.st_ino)
    finally:
        os.close(cur_fd)


def _verify_dir_fd_matches_path(
    dir_fd: int,
    directory: Path,
    *,
    require_private_leaf: bool = False,
    label: str = "public demo directory",
) -> tuple[int, int]:
    """Re-resolve ``directory`` without symlinks and verify ``dir_fd`` still points to it."""
    fresh_fd = _open_dir_nofollow(
        directory,
        create=False,
        require_private_leaf=require_private_leaf,
        label=label,
    )
    try:
        held_st = os.fstat(dir_fd)
        fresh_st = os.fstat(fresh_fd)
    except OSError as exc:
        os.close(fresh_fd)
        raise _safe_error(f"{label} is inaccessible") from exc
    os.close(fresh_fd)
    if (
        not stat.S_ISDIR(held_st.st_mode)
        or not stat.S_ISDIR(fresh_st.st_mode)
        or held_st.st_nlink <= 0
        or (held_st.st_dev, held_st.st_ino) != (fresh_st.st_dev, fresh_st.st_ino)
    ):
        raise _safe_error(f"{label} changed during operation")
    return (held_st.st_dev, held_st.st_ino)


def _validate_regular_file_stat(st: os.stat_result, *, label: str) -> None:
    if stat.S_ISLNK(st.st_mode):
        raise _safe_error(f"{label} must not be a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise _safe_error(f"{label} is not a regular file")
    if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
        raise _safe_error(f"{label} has unexpected owner")
    if (st.st_mode & 0o022) != 0:
        raise _safe_error(f"{label} has unsafe group/world-writable permissions")


def _open_regular_file_in_dir(
    parent_fd: int,
    name: str,
    *,
    flags: int,
    label: str,
    allow_missing: bool = False,
    propagate_perm_errors: bool = False,
) -> tuple[int, os.stat_result] | None:
    """Safely open ``name`` inside ``parent_fd`` without blocking on FIFOs or opening devices."""
    try:
        lst = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError as exc:
        if allow_missing:
            return None
        raise _safe_error(f"{label} is missing") from exc
    except OSError as exc:
        raise _safe_error(f"{label} is inaccessible") from exc

    _validate_regular_file_stat(lst, label=label)

    open_flags = (
        flags
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(name, open_flags, dir_fd=parent_fd)
    except FileNotFoundError as exc:
        if allow_missing:
            return None
        raise _safe_error(f"{label} is missing") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _safe_error(f"{label} must not be a symlink") from exc
        if propagate_perm_errors and exc.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
            raise
        raise _safe_error(f"{label} is inaccessible") from exc

    try:
        st = os.fstat(fd)
        _validate_regular_file_stat(st, label=label)
        if (st.st_dev, st.st_ino) != (lst.st_dev, lst.st_ino):
            raise _safe_error(f"{label} changed during validation")
    except Exception:
        os.close(fd)
        raise
    return fd, st


def _validate_sqlite_file_and_sidecars(db_path: Path) -> None:
    """Validate that a SQLite file, its confined directory tree, and sidecars are safe."""
    if "\x00" in str(db_path):
        raise _safe_error("public demo database path must not contain null bytes")
    if _has_parent_traversal(db_path):
        raise _safe_error("public demo database path must not contain '..' path traversal")
    if db_path.is_symlink() or _has_user_symlink_component(db_path):
        raise _safe_error("public demo database path must not be a symlink")

    _validate_directory_confinement(
        db_path.parent,
        allow_missing=True,
        label="public demo database directory",
    )

    try:
        parent_fd = _open_dir_nofollow(
            db_path.parent,
            create=False,
            label="public demo database directory",
        )
    except FileNotFoundError:
        parent_fd = None

    try:
        db_exists = False
        if parent_fd is not None:
            opened = _open_regular_file_in_dir(
                parent_fd,
                db_path.name,
                flags=os.O_RDONLY,
                label="public demo database path",
                allow_missing=True,
            )
            if opened is not None:
                db_fd, _ = opened
                os.close(db_fd)
                db_exists = True

        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.is_symlink() or _has_user_symlink_component(sidecar):
                raise _safe_error("public demo database sidecar must not be a symlink")
            if parent_fd is not None:
                sc_opened = _open_regular_file_in_dir(
                    parent_fd,
                    sidecar.name,
                    flags=os.O_RDONLY,
                    label="public demo database sidecar",
                    allow_missing=True,
                )
                if sc_opened is not None:
                    sc_fd, _ = sc_opened
                    os.close(sc_fd)
                    if not db_exists:
                        raise _safe_error(
                            "orphan SQLite sidecar exists without a verified public demo database"
                        )
            elif sidecar.exists() or sidecar.is_symlink():
                raise _safe_error(
                    "orphan SQLite sidecar exists without a verified public demo database"
                )
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def _validate_sqlite_path_and_sidecars(paths: PublicDemoPaths) -> None:
    """Validate that the SQLite file, its confined directory tree, and sidecars are safe."""
    _validate_sqlite_file_and_sidecars(paths.database_path)


def _validate_output_dir_safety(settings: Settings, paths: PublicDemoPaths) -> None:
    """Defense-in-depth verification that demo output and DB paths are safe confined targets."""
    unsafe_reason = unsafe_demo_output_reason(settings.demo_output_dir)
    if unsafe_reason is not None:
        raise _safe_error(unsafe_reason)
    unsafe_resolved = unsafe_demo_output_reason(paths.output_dir)
    if unsafe_resolved is not None:
        raise _safe_error(unsafe_resolved)
    if paths.output_dir.is_symlink() or _has_user_symlink_component(paths.output_dir):
        raise _safe_error("public demo path must not be a symlink")
    if paths.output_dir.exists() and not paths.output_dir.is_dir():
        raise _safe_error("public demo output path is not a directory")
    _validate_directory_confinement(
        paths.output_dir,
        allow_missing=True,
        label="public demo output directory",
    )
    if settings.demo_database_url is not None and settings.demo_database_url.strip():
        try:
            validate_demo_database_url(settings.demo_database_url.strip())
        except ConfigError as exc:
            raise _safe_error(str(exc)) from exc
    _validate_sqlite_path_and_sidecars(paths)

    try:
        validate_public_demo_paths_against_active_settings(paths)
    except ConfigError as exc:
        raise _safe_error(str(exc)) from exc


def _read_ownership_marker_from_dir_fd(
    paths: PublicDemoPaths,
    dir_fd: int,
) -> PublicDemoOwnershipMarker | None:
    """Read and validate the explicit ownership marker via an already-opened ``dir_fd``."""
    try:
        fd = os.open(
            PUBLIC_DEMO_OWNER_MARKER,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
            dir_fd=dir_fd,
        )
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _safe_error("ownership marker must not be a symlink") from exc
        raise _safe_error("ownership marker is invalid") from exc
    try:
        st = os.fstat(fd)
        lst = os.lstat(PUBLIC_DEMO_OWNER_MARKER, dir_fd=dir_fd)
        if stat.S_ISLNK(lst.st_mode):
            raise _safe_error("ownership marker must not be a symlink")
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (lst.st_dev, lst.st_ino):
            raise _safe_error("ownership marker is not a regular file")
    except PublicDemoError:
        os.close(fd)
        raise
    except OSError as exc:
        os.close(fd)
        raise _safe_error("ownership marker is invalid") from exc
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        raw_text = handle.read()

    try:
        marker = PublicDemoOwnershipMarker.model_validate_json(raw_text)
    except ValueError as exc:
        raise _safe_error("ownership marker is invalid") from exc
    if marker.owner != PUBLIC_DEMO_OWNER_ID:
        raise _safe_error("ownership marker has unexpected owner")
    _validate_demo_id(marker.demo_id, context="ownership marker")
    if marker.output_dir != str(paths.output_dir.resolve()):
        raise _safe_error("ownership marker does not match configured output directory")
    if marker.database_path is not None and not marker.database_path.strip():
        raise _safe_error("ownership marker has empty database_path")
    for entry in marker.managed_cameras:
        _validate_safe_entry_name(entry)
    return marker


def _read_ownership_marker(paths: PublicDemoPaths) -> PublicDemoOwnershipMarker | None:
    """Read and validate the explicit ownership marker inside ``paths.output_dir``."""
    try:
        dir_fd = _open_dir_nofollow(paths.output_dir, create=False)
    except FileNotFoundError:
        return None
    try:
        return _read_ownership_marker_from_dir_fd(paths, dir_fd)
    finally:
        os.close(dir_fd)


def _write_marker_payload(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    dir_fd: int | None = None,
) -> PublicDemoOwnershipMarker:
    """Atomically persist ``marker`` inside ``paths.output_dir`` without following symlinks."""
    owned_dir_fd: int | None = None
    active_dir_fd = dir_fd
    if active_dir_fd is None:
        owned_dir_fd = _open_dir_nofollow(paths.output_dir, create=True, mode=0o700)
        active_dir_fd = owned_dir_fd
    tmp_name = f"{PUBLIC_DEMO_OWNER_MARKER}.{uuid4().hex[:8]}.tmp"
    try:
        try:
            _verify_dir_fd_matches_path(
                active_dir_fd,
                paths.output_dir,
                label="public demo output directory",
            )
        except PublicDemoError:
            raise
        except OSError as exc:
            raise _safe_error("public demo output directory is inaccessible") from exc
        try:
            marker_st = os.lstat(PUBLIC_DEMO_OWNER_MARKER, dir_fd=active_dir_fd)
            if stat.S_ISLNK(marker_st.st_mode):
                raise _safe_error("ownership marker path must not be a symlink")
        except FileNotFoundError:
            pass
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd = os.open(tmp_name, flags, 0o600, dir_fd=active_dir_fd)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(marker.model_dump_json(indent=2) + "\n")
                handle.flush()
            os.replace(
                tmp_name,
                PUBLIC_DEMO_OWNER_MARKER,
                src_dir_fd=active_dir_fd,
                dst_dir_fd=active_dir_fd,
            )
        except Exception:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=active_dir_fd)
            raise
    finally:
        if owned_dir_fd is not None:
            os.close(owned_dir_fd)
    return marker


def _write_ownership_marker(
    paths: PublicDemoPaths,
    *,
    demo_id: str,
    camera_ids: list[str],
    existing: PublicDemoOwnershipMarker | None = None,
    provisioning_state: Literal[
        "pending",
        "creating",
        "ownership_recorded",
        "migrating",
        "schema_initialized",
        "provisioned",
    ]
    | None = None,
    database_provisioned: bool | None = None,
    database_dev: int | None = None,
    database_ino: int | None = None,
    clear_database_identity: bool = False,
    staging_db_path: str | None = None,
    staging_nonce: str | None = None,
    clear_staging: bool = False,
    dir_fd: int | None = None,
) -> PublicDemoOwnershipMarker:
    """Atomically write or update the explicit ownership marker."""
    validated_demo_id = _validate_demo_id(demo_id, context="public demo ownership marker")
    now = utcnow()
    merged_cameras = sorted(
        {
            _validate_safe_entry_name(cam_id)
            for cam_id in ([*(existing.managed_cameras if existing else []), *camera_ids])
        }
    )
    resolved_db = str(paths.database_path.resolve())
    instance_id = (
        existing.instance_id
        if existing is not None and existing.instance_id
        else uuid4().hex
    )
    if database_provisioned is not None:
        final_provisioned = database_provisioned
    elif existing is not None and existing.database_path == resolved_db:
        final_provisioned = existing.database_provisioned
    else:
        final_provisioned = False

    if provisioning_state is not None:
        final_state = provisioning_state
    elif existing is not None and existing.database_path == resolved_db:
        final_state = existing.provisioning_state or (
            "provisioned" if final_provisioned else "pending"
        )
    else:
        final_state = "pending"

    if clear_database_identity:
        final_dev: int | None = None
        final_ino: int | None = None
    elif database_dev is not None and database_ino is not None:
        final_dev = database_dev
        final_ino = database_ino
    elif existing is not None and existing.database_path == resolved_db:
        final_dev = existing.database_dev
        final_ino = existing.database_ino
    else:
        final_dev = None
        final_ino = None

    final_staging_path = (
        None
        if clear_staging
        else (staging_db_path if staging_db_path is not None else (existing.staging_db_path if existing else None))
    )
    final_staging_nonce = (
        None
        if clear_staging
        else (staging_nonce if staging_nonce is not None else (existing.staging_nonce if existing else None))
    )
    marker = PublicDemoOwnershipMarker(
        instance_id=instance_id,
        demo_id=validated_demo_id,
        output_dir=str(paths.output_dir.resolve()),
        database_path=resolved_db,
        database_dev=final_dev,
        database_ino=final_ino,
        database_provisioned=final_provisioned,
        provisioning_state=final_state,
        staging_db_path=final_staging_path,
        staging_nonce=final_staging_nonce,
        managed_cameras=merged_cameras,
        created_at=existing.created_at if existing is not None else now,
        updated_at=now,
    )
    return _write_marker_payload(paths, marker, dir_fd=dir_fd)


def _list_dir_entries_on_fd(dir_fd: int, directory: Path) -> list[str]:
    """List directory entries using an already-opened ``dir_fd`` whenever supported."""
    if os.listdir in os.supports_fd:
        return [name for name in os.listdir(dir_fd) if name not in {".", ".."}]
    try:
        fd_st = os.fstat(dir_fd)
        path_st = os.lstat(directory)
    except OSError as exc:
        raise _safe_error("public demo directory is inaccessible") from exc
    if (fd_st.st_dev, fd_st.st_ino) != (path_st.st_dev, path_st.st_ino):
        raise _safe_error("public demo directory changed during inspection")
    return [entry.name for entry in directory.iterdir()]


def _ensure_output_ownership(
    paths: PublicDemoPaths,
    *,
    demo_id: str,
    camera_ids: list[str],
) -> PublicDemoOwnershipMarker:
    """Establish or verify explicit ownership of ``paths.output_dir``, failing closed."""
    validated_demo_id = _validate_demo_id(demo_id, context="public demo manifest")
    if paths.output_dir.is_symlink() or _has_user_symlink_component(paths.output_dir):
        raise _safe_error("public demo output directory must not be a symlink")
    try:
        dir_fd = _open_dir_nofollow(paths.output_dir, create=False)
        created_new = False
    except FileNotFoundError:
        dir_fd = _open_dir_nofollow(paths.output_dir, create=True, mode=0o700)
        created_new = True

    try:
        if not created_new:
            marker = _read_ownership_marker_from_dir_fd(paths, dir_fd)
            if marker is not None:
                if marker.demo_id != validated_demo_id:
                    raise _safe_error(
                        "public demo ownership marker demo_id does not match manifest"
                    )
                return marker
            if _list_dir_entries_on_fd(dir_fd, paths.output_dir):
                raise _safe_error(
                    "output directory is non-empty and lacks public demo ownership"
                )
        return _write_ownership_marker(
            paths,
            demo_id=validated_demo_id,
            camera_ids=camera_ids,
            provisioning_state="pending",
            dir_fd=dir_fd,
        )
    finally:
        os.close(dir_fd)


def _safe_delete_owned_directory(
    target: Path,
    *,
    expected_parent: Path,
    parent_fd: int | None = None,
) -> None:
    """Recursively remove an owned subdirectory via ``dir_fd`` without following symlinks."""
    if "\x00" in str(target) or _has_parent_traversal(target):
        raise _safe_error("refusing to delete unsafe demo directory path")
    if target.is_symlink() or _has_user_symlink_component(target):
        raise _safe_error("refusing to delete symlinked demo directory")
    entry_name = _validate_safe_entry_name(target.name)

    own_parent_fd: int | None = None
    active_parent_fd = parent_fd
    if active_parent_fd is None:
        if target.parent.resolve() != expected_parent.resolve():
            raise _safe_error("owned demo subdirectory escaped parent directory")
        try:
            own_parent_fd = _open_dir_nofollow(expected_parent, create=False)
        except FileNotFoundError:
            return
        active_parent_fd = own_parent_fd

    nofollow_dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        try:
            lst = os.lstat(entry_name, dir_fd=active_parent_fd)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(lst.st_mode):
            raise _safe_error("refusing to delete symlinked demo directory")
        if not stat.S_ISDIR(lst.st_mode):
            raise _safe_error("expected owned demo subdirectory is not a directory")
        try:
            dir_fd = os.open(entry_name, nofollow_dir_flags, dir_fd=active_parent_fd)
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise _safe_error("refusing to delete symlinked demo directory") from exc
            raise _safe_error("owned demo subdirectory is inaccessible") from exc

        try:
            dir_st = os.fstat(dir_fd)
            if not stat.S_ISDIR(dir_st.st_mode) or (dir_st.st_dev, dir_st.st_ino) != (
                lst.st_dev,
                lst.st_ino,
            ):
                raise _safe_error("owned demo subdirectory changed during deletion")
            for child_name in _list_dir_entries_on_fd(dir_fd, target):
                if child_name in {".", ".."}:
                    continue
                child_st = os.lstat(child_name, dir_fd=dir_fd)
                if stat.S_ISLNK(child_st.st_mode):
                    raise _safe_error("refusing to traverse symlink inside demo directory")
                if stat.S_ISDIR(child_st.st_mode):
                    _safe_delete_owned_directory(
                        target / child_name,
                        expected_parent=target,
                        parent_fd=dir_fd,
                    )
                elif stat.S_ISREG(child_st.st_mode):
                    os.unlink(child_name, dir_fd=dir_fd)
                else:
                    raise _safe_error(
                        "expected owned demo artifact is not a regular file or directory"
                    )
        finally:
            os.close(dir_fd)

        post_lst = os.lstat(entry_name, dir_fd=active_parent_fd)
        if stat.S_ISLNK(post_lst.st_mode) or (post_lst.st_dev, post_lst.st_ino) != (
            lst.st_dev,
            lst.st_ino,
        ):
            raise _safe_error("owned demo subdirectory changed before removal")
        os.rmdir(entry_name, dir_fd=active_parent_fd)
    finally:
        if own_parent_fd is not None:
            os.close(own_parent_fd)


def _safe_unlink_owned_file(target: Path) -> None:
    if "\x00" in str(target) or _has_parent_traversal(target):
        raise _safe_error("refusing to unlink unsafe demo artifact path")
    if target.is_symlink() or _has_user_symlink_component(target):
        raise _safe_error("refusing to unlink symlinked demo artifact")
    try:
        parent_fd = _open_dir_nofollow(target.parent, create=False)
    except FileNotFoundError:
        return
    try:
        _verify_dir_fd_matches_path(parent_fd, target.parent)
        try:
            st = os.lstat(target.name, dir_fd=parent_fd)
        except FileNotFoundError:
            return
        _validate_regular_file_stat(st, label="owned demo artifact")
        os.unlink(target.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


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
        if "\x00" in camera.output_dir or _has_parent_traversal(Path(camera.output_dir)):
            raise PublicDemoError("demo session camera output path is unsafe")
        camera_root = Path(camera.output_dir)
        if camera_root.is_symlink() or _has_user_symlink_component(camera_root):
            raise PublicDemoError("demo session camera output must not be a symlink")
        try:
            cam_dir_fd = _open_dir_nofollow(camera_root, create=False)
        except FileNotFoundError as exc:
            raise PublicDemoError("demo session annotated video is missing or empty") from exc
        except PublicDemoError as exc:
            raise PublicDemoError("demo session camera output must not be a symlink") from exc
        os.close(cam_dir_fd)

        if not camera_root.is_absolute() or not _path_within(camera_root, output_root):
            raise PublicDemoError("demo session camera output escaped the demo directory")
        if camera_root.resolve() == output_root.resolve():
            raise PublicDemoError("demo session camera output must be a camera subdirectory")
        annotated_candidate = camera_root / annotated_relative
        if annotated_candidate.is_symlink() or _has_user_symlink_component(annotated_candidate):
            raise PublicDemoError("demo session annotated video must not be a symlink")
        annotated_path = annotated_candidate.resolve()
        if not annotated_path.is_relative_to(camera_root.resolve()):
            raise PublicDemoError("demo session annotated video path escaped its camera directory")
        if annotated_path.suffix.lower() != ".mp4":
            raise PublicDemoError("demo session annotated video must be an MP4")
        try:
            ann_parent_fd = _open_dir_nofollow(annotated_candidate.parent, create=False)
        except FileNotFoundError as exc:
            raise PublicDemoError("demo session annotated video is missing or empty") from exc
        except PublicDemoError as exc:
            raise PublicDemoError("demo session annotated video must not be a symlink") from exc
        try:
            try:
                ann_lst = os.lstat(annotated_candidate.name, dir_fd=ann_parent_fd)
            except FileNotFoundError as exc:
                raise PublicDemoError("demo session annotated video is missing or empty") from exc
            if stat.S_ISLNK(ann_lst.st_mode):
                raise PublicDemoError("demo session annotated video must not be a symlink")
            try:
                ann_fd = os.open(
                    annotated_candidate.name,
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
                    dir_fd=ann_parent_fd,
                )
            except FileNotFoundError as exc:
                raise PublicDemoError("demo session annotated video is missing or empty") from exc
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise PublicDemoError("demo session annotated video must not be a symlink") from exc
                raise PublicDemoError("demo session annotated video is missing or empty") from exc
            try:
                ann_st = os.fstat(ann_fd)
                if (
                    not stat.S_ISREG(ann_st.st_mode)
                    or (ann_st.st_dev, ann_st.st_ino) != (ann_lst.st_dev, ann_lst.st_ino)
                    or ann_st.st_size <= 0
                ):
                    raise PublicDemoError("demo session annotated video is missing or empty")
            finally:
                os.close(ann_fd)
        finally:
            os.close(ann_parent_fd)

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


def _read_session_marker_nofollow(session_path: Path) -> DemoSeedSession:
    """Read and parse a session marker file without following symlinks."""
    if "\x00" in str(session_path) or _has_parent_traversal(session_path):
        raise PublicDemoError("demo session marker path is invalid")
    if session_path.is_symlink() or _has_user_symlink_component(session_path):
        raise PublicDemoError("demo session marker must not be a symlink")
    try:
        parent_fd = _open_dir_nofollow(session_path.parent, create=False)
    except FileNotFoundError as exc:
        raise PublicDemoError("demo session marker is missing") from exc
    except PublicDemoError as exc:
        raise PublicDemoError("demo session marker must not be a symlink") from exc

    try:
        try:
            lst = os.lstat(session_path.name, dir_fd=parent_fd)
        except FileNotFoundError as exc:
            raise PublicDemoError("demo session marker is missing") from exc
        except OSError as exc:
            raise PublicDemoError("demo session marker is invalid") from exc
        if stat.S_ISLNK(lst.st_mode):
            raise PublicDemoError("demo session marker must not be a symlink")
        if not stat.S_ISREG(lst.st_mode):
            raise PublicDemoError("demo session marker is missing")

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(session_path.name, flags, dir_fd=parent_fd)
        except FileNotFoundError as exc:
            raise PublicDemoError("demo session marker is missing") from exc
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PublicDemoError("demo session marker must not be a symlink") from exc
            raise PublicDemoError("demo session marker is invalid") from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (
                lst.st_dev,
                lst.st_ino,
            ):
                raise PublicDemoError("demo session marker changed during validation")
        except Exception:
            os.close(fd)
            raise

        try:
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                raw_text = handle.read()
        except (OSError, ValueError) as exc:
            raise PublicDemoError("demo session marker is invalid") from exc
    finally:
        os.close(parent_fd)

    try:
        return DemoSeedSession.model_validate_json(raw_text)
    except ValueError as exc:
        raise PublicDemoError("demo session marker is invalid") from exc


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
        session = _read_session_marker_nofollow(session)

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
    try:
        validate_demo_id(session.demo_id)
    except ValueError as exc:
        raise PublicDemoError("demo session has an invalid demo id") from exc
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

    output_path = Path(output_dir)
    if output_path.is_symlink() or _has_user_symlink_component(output_path):
        raise PublicDemoError("demo session output directory must not be a symlink")
    try:
        out_fd = _open_dir_nofollow(output_path, create=False)
    except FileNotFoundError as exc:
        raise PublicDemoError("demo session output directory is missing") from exc
    except PublicDemoError as exc:
        raise PublicDemoError("demo session output directory must not be a symlink") from exc
    os.close(out_fd)
    resolved_output = output_path.resolve()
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
        state = _lifecycle_state_for_paths(paths)
        with state.rwlock.read_lock():
            marker = _read_ownership_marker(paths)
            if marker is None:
                return False
            resolved_manifest = _resolve_demo_manifest_path(manifest_path)
            manifest = load_demo_manifest(resolved_manifest)
            validate_demo_id(manifest.demo_id)
            if len(manifest.cameras) != PUBLIC_DEMO_CAMERA_COUNT:
                return False
            status, identity = _verify_database_ownership_with_identity(
                paths,
                marker,
                allow_corrupt_owned_internal=False,
                expected_demo_id=manifest.demo_id,
            )
            if status != "verified":
                return False
            repository = _open_verified_public_repository(
                paths,
                marker,
                read_only=True,
                expected_demo_id=manifest.demo_id,
                expected_identity=identity,
                lifecycle_state=state,
                bound_generation=state.generation,
            )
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


def _bootstrap_lock_dir() -> Path:
    """Return an owner-private directory for public demo bootstrap locks."""
    uid_suffix = str(os.geteuid()) if hasattr(os, "geteuid") else "local"
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_runtime:
        xdg_path = Path(xdg_runtime)
        if "\x00" in xdg_runtime or _has_parent_traversal(xdg_path) or xdg_path.is_symlink():
            raise _safe_error("bootstrap runtime directory is unsafe")
        if _has_user_symlink_component(xdg_path):
            raise _safe_error("bootstrap runtime directory must not traverse symlinks")
        try:
            st = os.lstat(xdg_path)
        except OSError as exc:
            raise _safe_error("bootstrap runtime directory is inaccessible") from exc
        if not stat.S_ISDIR(st.st_mode):
            raise _safe_error("bootstrap runtime directory is not a directory")
        if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
            raise _safe_error("bootstrap runtime directory has unexpected owner")
        if (st.st_mode & 0o077) != 0:
            raise _safe_error("bootstrap runtime directory has unsafe permissions")
        return xdg_path / "lumen-public-demo-locks"
    return Path(tempfile.gettempdir()) / f"lumen-public-demo-locks-{uid_suffix}"


def _bootstrap_lock_path(paths: PublicDemoPaths) -> Path:
    """Return the owner-private bootstrap lock file path for ``paths``."""
    lock_digest = hashlib.sha256(
        f"{paths.output_dir.resolve()}|{paths.database_path.resolve()}".encode(
            "utf-8", errors="surrogateescape"
        )
    ).hexdigest()[:20]
    return _bootstrap_lock_dir() / f"lumen-public-demo-{lock_digest}.bootstrap.lock"


def _ensure_private_lock_dir(lock_dir: Path) -> int:
    """Ensure ``lock_dir`` exists as an owner-private ``0o700`` directory and return its fd."""
    return _open_dir_nofollow(
        lock_dir,
        create=True,
        mode=0o700,
        require_private_leaf=True,
        label="bootstrap lock directory",
    )


@contextmanager
def _exclusive_bootstrap_lock(lock_path: Path) -> Iterator[None]:
    """Hold an intra-process and inter-process exclusive lock inside an owner-private directory."""
    if "\x00" in str(lock_path) or _has_parent_traversal(lock_path):
        raise _safe_error("bootstrap lock path is unsafe")
    lock_name = _validate_safe_entry_name(lock_path.name)
    inproc_lock = _inproc_bootstrap_lock(lock_path)
    with inproc_lock:
        dir_fd = _ensure_private_lock_dir(lock_path.parent)
        nofollow_flags = (
            os.O_RDWR
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        excl_flags = os.O_CREAT | os.O_EXCL | nofollow_flags
        fd: int | None = None
        try:
            try:
                fd = os.open(lock_name, excl_flags, 0o600, dir_fd=dir_fd)
            except FileExistsError:
                try:
                    fd = os.open(lock_name, nofollow_flags, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise _safe_error("bootstrap lock path must not be a symlink") from exc
                    raise _safe_error("cannot open public demo bootstrap lock") from exc
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise _safe_error("bootstrap lock path must not be a symlink") from exc
                raise _safe_error("cannot create public demo bootstrap lock") from exc

            try:
                st = os.fstat(fd)
                lst = os.lstat(lock_name, dir_fd=dir_fd)
            except OSError as exc:
                raise _safe_error("cannot inspect public demo bootstrap lock") from exc
            if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(lst.st_mode):
                raise _safe_error("bootstrap lock path must be a regular file")
            if (st.st_dev, st.st_ino) != (lst.st_dev, lst.st_ino):
                raise _safe_error("bootstrap lock file changed during open")
            if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
                raise _safe_error("bootstrap lock file has unexpected owner")
            if (st.st_mode & 0o077) != 0:
                raise _safe_error("bootstrap lock file has unsafe permissions")

            handle = os.fdopen(fd, "a+", encoding="utf-8")
            fd = None  # Owned by handle now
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
        finally:
            if fd is not None:
                with suppress(OSError):
                    os.close(fd)
            os.close(dir_fd)


def _write_session_marker(paths: PublicDemoPaths, session: DemoSeedSession) -> None:
    """Atomically publish the session marker after every artifact and run validates."""
    dir_fd = _open_dir_nofollow(paths.output_dir, create=True, mode=0o700)
    session_name = paths.session_path.name
    tmp_name = f"{session_name}.{uuid4().hex[:8]}.tmp"
    try:
        _verify_dir_fd_matches_path(
            dir_fd,
            paths.output_dir,
            label="public demo output directory",
        )
        try:
            existing_st = os.lstat(session_name, dir_fd=dir_fd)
            if stat.S_ISLNK(existing_st.st_mode):
                raise _safe_error("demo session marker path must not be a symlink")
        except FileNotFoundError:
            pass
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(session.model_dump_json(indent=2) + "\n")
                handle.flush()
            os.replace(tmp_name, session_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except Exception:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)


def _classify_sqlite_error(exc: BaseException) -> Literal["transient", "corruption", "other"]:
    """Distinguish transient operational SQLite/OS errors from database corruption.

    Primary classification uses SQLite error codes along the wrapped exception
    chain and OS errnos. Narrow SQLite diagnostic messages are used only as a
    fallback when no explicit non-corruption SQLite error code was reported, so
    arbitrary filesystem names like ``corrupt-production.db`` never trigger
    false corruption classification.
    """
    transient_codes = {
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
        sqlite3.SQLITE_PERM,
        sqlite3.SQLITE_READONLY,
        sqlite3.SQLITE_CANTOPEN,
        sqlite3.SQLITE_FULL,
        sqlite3.SQLITE_IOERR,
        sqlite3.SQLITE_NOMEM,
    }
    corruption_codes = {
        sqlite3.SQLITE_CORRUPT,
        sqlite3.SQLITE_NOTADB,
        sqlite3.SQLITE_FORMAT,
    }
    transient_errnos = {
        errno.EACCES,
        errno.EPERM,
        errno.EROFS,
        errno.ENOSPC,
        errno.EDQUOT,
        errno.EBUSY,
        errno.EAGAIN,
    }
    transient_phrases = (
        "database is locked",
        "database table is locked",
        "database or disk is full",
        "no space left on device",
        "disk i/o error",
        "unable to open database file",
        "attempt to write a readonly database",
        "permission denied",
    )
    corruption_phrases = (
        "database disk image is malformed",
        "file is not a database",
        "malformed database schema",
    )

    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    saw_corruption = False
    saw_explicit_other_sqlite_code = False

    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))

        if isinstance(current, PermissionError):
            return "transient"
        if isinstance(current, OSError) and current.errno in transient_errnos:
            return "transient"

        has_explicit_code = False
        if isinstance(current, sqlite3.Error):
            code = getattr(current, "sqlite_errorcode", None)
            if isinstance(code, int):
                has_explicit_code = True
                base_code = code & 0xFF
                if base_code in transient_codes:
                    return "transient"
                if base_code in corruption_codes:
                    saw_corruption = True
                else:
                    saw_explicit_other_sqlite_code = True

        if not has_explicit_code:
            msg = str(current).lower()
            if any(phrase in msg for phrase in transient_phrases):
                return "transient"
            if any(phrase in msg for phrase in corruption_phrases):
                saw_corruption = True

        orig = getattr(current, "orig", None)
        if isinstance(orig, BaseException):
            stack.append(orig)
        stack.append(current.__cause__)
        stack.append(current.__context__)

    if saw_corruption and not saw_explicit_other_sqlite_code:
        return "corruption"
    return "other"


def _validate_ownership_marker_for_db(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker | None,
    *,
    expected_demo_id: str | None = None,
) -> tuple[PublicDemoOwnershipMarker, str, str]:
    if marker is None or not marker.instance_id or not marker.instance_id.strip():
        raise _safe_error("existing database lacks public demo ownership metadata")
    if marker.owner != PUBLIC_DEMO_OWNER_ID:
        raise _safe_error("public demo ownership marker has invalid owner")
    _validate_demo_id(marker.demo_id, context="public demo ownership marker")
    if expected_demo_id is not None and marker.demo_id != expected_demo_id:
        raise _safe_error("public demo ownership marker demo_id mismatch")
    resolved_db = str(paths.database_path.resolve())
    resolved_output = str(paths.output_dir.resolve())
    if marker.output_dir != resolved_output:
        raise _safe_error("public demo ownership marker output_dir mismatch")
    if marker.database_path != resolved_db:
        raise _safe_error("public demo ownership marker database_path mismatch")
    return marker, resolved_output, resolved_db


def _verify_ownership_rows_on_cursor(
    cursor: sqlite3.Cursor,
    *,
    marker: PublicDemoOwnershipMarker,
    resolved_output: str,
    resolved_db: str,
    expected_demo_id: str | None = None,
) -> None:
    table_row = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (PUBLIC_DEMO_DB_OWNER_TABLE,),
    ).fetchone()
    if table_row is None:
        raise _safe_error("existing database is not owned by public demo")

    rows = cursor.execute(
        f"SELECT owner, instance_id, demo_id, output_dir, database_path, created_at "
        f"FROM {PUBLIC_DEMO_DB_OWNER_TABLE}"
    ).fetchall()
    if len(rows) != 1:
        raise _safe_error("existing database has invalid public demo ownership record")
    owner, db_instance_id, db_demo_id, db_output_dir, db_recorded_path, db_created_at = rows[0]
    if (
        owner != PUBLIC_DEMO_OWNER_ID
        or not isinstance(db_instance_id, str)
        or not db_instance_id.strip()
        or not hmac.compare_digest(db_instance_id, str(marker.instance_id))
        or not isinstance(db_demo_id, str)
        or not db_demo_id.strip()
        or db_demo_id != marker.demo_id
        or (expected_demo_id is not None and db_demo_id != expected_demo_id)
        or not isinstance(db_output_dir, str)
        or db_output_dir != resolved_output
        or not isinstance(db_recorded_path, str)
        or db_recorded_path != resolved_db
        or not isinstance(db_created_at, str)
        or not db_created_at.strip()
    ):
        raise _safe_error("existing database does not belong to this public demo instance")
    _validate_demo_id(db_demo_id, context="existing database ownership record")


def _validate_sidecars_in_dir(
    parent_fd: int,
    db_name: str,
) -> tuple[os.stat_result | None, os.stat_result | None, os.stat_result | None]:
    """Validate SQLite sidecars inside ``parent_fd`` and return ``(wal_st, shm_st, journal_st)``."""
    wal_st: os.stat_result | None = None
    shm_st: os.stat_result | None = None
    journal_st: os.stat_result | None = None
    for suffix in _SQLITE_SIDECAR_SUFFIXES:
        sidecar_name = f"{db_name}{suffix}"
        opened = _open_regular_file_in_dir(
            parent_fd,
            sidecar_name,
            flags=os.O_RDONLY,
            label="public demo database sidecar",
            allow_missing=True,
        )
        if opened is None:
            continue
        sc_fd, sc_st = opened
        os.close(sc_fd)
        if suffix == "-wal":
            wal_st = sc_st
        elif suffix == "-shm":
            shm_st = sc_st
        elif suffix == "-journal":
            journal_st = sc_st
    return wal_st, shm_st, journal_st


def _read_exact_prefix_from_fd(fd: int, length: int) -> bytes:
    if hasattr(os, "pread"):
        return os.pread(fd, length, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    return os.read(fd, length)


def _read_all_from_fd(
    fd: int,
    *,
    initial_stat: os.stat_result,
    max_size: int = _MAX_DESERIALIZE_BYTES,
) -> bytes:
    """Read an entire regular file from an already-opened ``O_NOFOLLOW`` descriptor."""
    expected_size = initial_stat.st_size
    if expected_size <= 0:
        raise _safe_error("existing database is empty and lacks public demo ownership")
    if expected_size > max_size:
        raise _safe_error("public demo database exceeds maximum snapshot size")
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(fd, 1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_size:
            raise _safe_error("public demo database exceeds maximum snapshot size")
        chunks.append(chunk)
    data = b"".join(chunks)
    post_st = os.fstat(fd)
    if (
        len(data) != expected_size
        or post_st.st_size != expected_size
        or post_st.st_mtime_ns != initial_stat.st_mtime_ns
    ):
        raise _safe_error("public demo database file changed during read")
    return data


def _read_sqlite_header_versions(fd: int) -> tuple[int, int]:
    """Validate SQLite header magic from ``fd`` and return ``(write_version, read_version)``."""
    header = _read_exact_prefix_from_fd(fd, 100)
    if len(header) < 100 or header[:16] != b"SQLite format 3\x00":
        err = sqlite3.DatabaseError("file is not a database")
        with suppress(AttributeError):
            err.sqlite_errorcode = sqlite3.SQLITE_NOTADB  # type: ignore[attr-defined]
        raise err
    write_ver = header[18]
    read_ver = header[19]
    if (write_ver, read_ver) not in {(1, 1), (2, 2)}:
        err = sqlite3.DatabaseError("file is not a database")
        with suppress(AttributeError):
            err.sqlite_errorcode = sqlite3.SQLITE_NOTADB  # type: ignore[attr-defined]
        raise err
    return write_ver, read_ver


def _validate_active_wal_and_shm(
    parent_fd: int,
    db_name: str,
    *,
    wal_st: os.stat_result | None,
    shm_st: os.stat_result | None,
) -> None:
    """Validate active WAL + SHM sidecars before read-only WAL connection, failing closed."""
    if wal_st is not None and wal_st.st_size > 0 and shm_st is None:
        raise _RecoverableSidecarError("public demo database has active WAL without SHM index")
    if shm_st is None or shm_st.st_size < _SHM_MIN_BYTES:
        raise _RecoverableSidecarError("public demo database is in WAL mode without active SHM index")
    if wal_st is None:
        raise _RecoverableSidecarError("public demo database has SHM index without WAL file")

    if wal_st.st_size >= 32:
        opened_wal = _open_regular_file_in_dir(
            parent_fd,
            f"{db_name}-wal",
            flags=os.O_RDONLY,
            label="public demo database sidecar",
        )
        assert opened_wal is not None
        wal_fd, wal_open_st = opened_wal
        try:
            if (wal_open_st.st_dev, wal_open_st.st_ino) != (wal_st.st_dev, wal_st.st_ino):
                raise _safe_error("public demo database sidecar changed during validation")
            wal_hdr = _read_exact_prefix_from_fd(wal_fd, 4)
        finally:
            os.close(wal_fd)
        if len(wal_hdr) < 4 or struct.unpack(">I", wal_hdr)[0] not in _WAL_MAGIC_VALUES:
            err = sqlite3.DatabaseError("database disk image is malformed")
            with suppress(AttributeError):
                err.sqlite_errorcode = sqlite3.SQLITE_CORRUPT  # type: ignore[attr-defined]
            raise err

    opened_shm = _open_regular_file_in_dir(
        parent_fd,
        f"{db_name}-shm",
        flags=os.O_RDONLY,
        label="public demo database sidecar",
    )
    assert opened_shm is not None
    shm_fd, shm_open_st = opened_shm
    try:
        if (shm_open_st.st_dev, shm_open_st.st_ino) != (shm_st.st_dev, shm_st.st_ino):
            raise _safe_error("public demo database sidecar changed during validation")
        shm_hdr = _read_exact_prefix_from_fd(shm_fd, 4)
    finally:
        os.close(shm_fd)
    if len(shm_hdr) < 4 or struct.unpack("=I", shm_hdr)[0] != _SHM_VERSION:
        raise _RecoverableSidecarError("public demo database has invalid SHM index")


def _open_verified_sqlite_connection(
    db_path: Path,
    *,
    read_only: bool,
    timeout: float,
    marker: PublicDemoOwnershipMarker,
    resolved_output: str,
    resolved_db: str,
    expected_demo_id: str | None = None,
    expected_identity: tuple[int, int] | None = None,
    verify_ownership_rows: bool = True,
    allow_empty: bool = False,
    allow_closed_wal_snapshot: bool = False,
) -> tuple[sqlite3.Connection, tuple[int, int]]:
    """Open a public demo SQLite connection safely under directory confinement or FD-pinned snapshot.

    Security architecture and threat model:
    - All ancestor and parent directories are verified component-by-component via
      ``_open_dir_nofollow`` (rejecting symlinks, non-owner leaf/sticky-child dirs, and
      group/world-writable directories), protecting the database and sidecars against
      different-UID replacement or FIFO/device planting.
    - For ``read_only=True`` on finalized ``DELETE``-mode databases (no WAL/SHM/journal),
      bytes are read directly from the ``O_NOFOLLOW | O_NONBLOCK`` regular-file descriptor
      and loaded via ``sqlite3.Connection.deserialize()`` into ``:memory:``, eliminating
      pathname reopening and ``immutable=1`` side-effects completely.
    - For ``read_only=True`` with an active WAL + valid SHM, SQLite opens via ``?mode=ro``
      (without ``immutable=1``) so active WAL frames remain visible without creating new
      sidecars or silently serving stale snapshots.
    - For ``read_only=False`` writes (under ``_exclusive_bootstrap_lock``), SQLite opens via
      ``?mode=rw`` inside the confined owner-private directory and enforces ``DELETE``
      journal mode. Arbitrary malicious processes running as the *same* effective UID are
      outside the pathname-open threat model for write/active-WAL operations because
      Python's stdlib ``sqlite3`` does not expose an ``openat()`` VFS.
    """
    if "\x00" in str(db_path) or _has_parent_traversal(db_path):
        raise _safe_error("public demo database path is unsafe")
    if db_path.is_symlink() or _has_user_symlink_component(db_path):
        raise _safe_error("public demo database path must not be a symlink")

    try:
        parent_fd = _open_dir_nofollow(
            db_path.parent,
            create=False,
            label="public demo database directory",
        )
    except FileNotFoundError as exc:
        raise _safe_error("public demo database directory is missing") from exc

    verified_fd: int | None = None
    try:
        parent_identity = _verify_dir_fd_matches_path(
            parent_fd,
            db_path.parent,
            label="public demo database directory",
        )
        opened_db = _open_regular_file_in_dir(
            parent_fd,
            db_path.name,
            flags=os.O_RDONLY if read_only else os.O_RDWR,
            label="public demo database",
            allow_missing=False,
            propagate_perm_errors=not read_only,
        )
        assert opened_db is not None
        verified_fd, st = opened_db

        if not allow_empty and st.st_size <= 0:
            raise _safe_error("existing database is empty and lacks public demo ownership")
        identity = (st.st_dev, st.st_ino)
        if expected_identity is not None and identity != expected_identity:
            raise _safe_error("public demo database file was replaced before connect")

        wal_st, shm_st, journal_st = _validate_sidecars_in_dir(parent_fd, db_path.name)
        resolved_target = db_path.resolve()

        if read_only:
            if journal_st is not None:
                raise _RecoverableSidecarError(
                    "public demo database has an active or unrecovered rollback journal"
                )
            write_ver, read_ver = _read_sqlite_header_versions(verified_fd)

            if (
                ((write_ver, read_ver) == (1, 1) or allow_closed_wal_snapshot)
                and wal_st is None
                and shm_st is None
            ):
                db_bytes = _read_all_from_fd(verified_fd, initial_stat=st)
                if (
                    _verify_dir_fd_matches_path(
                        parent_fd,
                        db_path.parent,
                        label="public demo database directory",
                    )
                    != parent_identity
                ):
                    raise _safe_error("public demo database directory changed during open")
                post_lst = os.lstat(db_path.name, dir_fd=parent_fd)
                _validate_regular_file_stat(post_lst, label="public demo database")
                if (post_lst.st_dev, post_lst.st_ino) != identity:
                    raise _safe_error("public demo database file was replaced before connect")
                if _validate_sidecars_in_dir(parent_fd, db_path.name) != (None, None, None):
                    raise _safe_error("public demo database sidecar appeared during read-only open")

                if (write_ver, read_ver) == (2, 2):
                    # Cleanly closed WAL-mode inspection (no -wal/-shm sidecars): normalize
                    # format version bytes in memory only so SQLite :memory: deserialize
                    # inspects ownership without creating -wal/-shm sidecars on disk.
                    db_buf = bytearray(db_bytes)
                    db_buf[18] = 1
                    db_buf[19] = 1
                    db_bytes = bytes(db_buf)

                conn = sqlite3.connect(":memory:", timeout=timeout, check_same_thread=False)
                try:
                    conn.deserialize(db_bytes)
                    # Install query_only + SQLite authorizer BEFORE ownership queries or returning to SQLAlchemy.
                    install_sqlite_read_only_guard(conn)
                    if verify_ownership_rows:
                        cursor = conn.cursor()
                        try:
                            _verify_ownership_rows_on_cursor(
                                cursor,
                                marker=marker,
                                resolved_output=resolved_output,
                                resolved_db=resolved_db,
                                expected_demo_id=expected_demo_id,
                            )
                        finally:
                            cursor.close()
                except Exception:
                    conn.close()
                    raise
                return conn, identity

            _validate_active_wal_and_shm(
                parent_fd,
                db_path.name,
                wal_st=wal_st,
                shm_st=shm_st,
            )
            assert wal_st is not None and shm_st is not None
            if (
                _verify_dir_fd_matches_path(
                    parent_fd,
                    db_path.parent,
                    label="public demo database directory",
                )
                != parent_identity
            ):
                raise _safe_error("public demo database directory changed before connect")
            conn = sqlite3.connect(
                f"{resolved_target.as_uri()}?mode=ro",
                uri=True,
                timeout=timeout,
                check_same_thread=False,
            )
            try:
                if (
                    _verify_dir_fd_matches_path(
                        parent_fd,
                        db_path.parent,
                        label="public demo database directory",
                    )
                    != parent_identity
                ):
                    raise _safe_error("public demo database directory changed during connect")
                post_lst = os.lstat(db_path.name, dir_fd=parent_fd)
                _validate_regular_file_stat(post_lst, label="public demo database")
                if (post_lst.st_dev, post_lst.st_ino) != identity:
                    raise _safe_error("public demo database file was replaced before connect")
                post_wal, post_shm, post_journal = _validate_sidecars_in_dir(
                    parent_fd,
                    db_path.name,
                )
                if post_journal is not None:
                    raise _safe_error("public demo database rollback journal appeared during connect")
                if (
                    post_wal is None
                    or post_shm is None
                    or (post_wal.st_dev, post_wal.st_ino) != (wal_st.st_dev, wal_st.st_ino)
                    or (post_shm.st_dev, post_shm.st_ino) != (shm_st.st_dev, shm_st.st_ino)
                ):
                    raise _safe_error("public demo database sidecar changed during connect")
                install_sqlite_read_only_guard(conn)
                if verify_ownership_rows:
                    cursor = conn.cursor()
                    try:
                        _verify_ownership_rows_on_cursor(
                            cursor,
                            marker=marker,
                            resolved_output=resolved_output,
                            resolved_db=resolved_db,
                            expected_demo_id=expected_demo_id,
                        )
                    finally:
                        cursor.close()
            except Exception:
                conn.close()
                raise
            return conn, identity

        if (
            _verify_dir_fd_matches_path(
                parent_fd,
                db_path.parent,
                label="public demo database directory",
            )
            != parent_identity
        ):
            raise _safe_error("public demo database directory changed before connect")
        conn = sqlite3.connect(
            f"{resolved_target.as_uri()}?mode=rw",
            uri=True,
            timeout=timeout,
            check_same_thread=False,
        )
        try:
            if (
                _verify_dir_fd_matches_path(
                    parent_fd,
                    db_path.parent,
                    label="public demo database directory",
                )
                != parent_identity
            ):
                raise _safe_error("public demo database directory changed during connect")
            post_lst = os.lstat(db_path.name, dir_fd=parent_fd)
            _validate_regular_file_stat(post_lst, label="public demo database")
            if (post_lst.st_dev, post_lst.st_ino) != identity:
                raise _safe_error("public demo database file was replaced before connect")
            _validate_sidecars_in_dir(parent_fd, db_path.name)
            mode_row = conn.execute("PRAGMA journal_mode=DELETE").fetchone()
            if mode_row is None or str(mode_row[0]).lower() != "delete":
                raise _safe_error("public demo database failed to enter DELETE journal mode")
            _validate_sidecars_in_dir(parent_fd, db_path.name)
            if verify_ownership_rows:
                cursor = conn.cursor()
                try:
                    _verify_ownership_rows_on_cursor(
                        cursor,
                        marker=marker,
                        resolved_output=resolved_output,
                        resolved_db=resolved_db,
                        expected_demo_id=expected_demo_id,
                    )
                finally:
                    cursor.close()
        except Exception:
            conn.close()
            raise
        return conn, identity
    finally:
        if verified_fd is not None:
            with suppress(OSError):
                os.close(verified_fd)
        os.close(parent_fd)


def _make_verified_sqlite_creator(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    read_only: bool,
    expected_demo_id: str | None = None,
    expected_identity: tuple[int, int],
    timeout: float = 5.0,
    db_path_override: Path | None = None,
    lifecycle_state: _DemoLifecycleState | None = None,
    bound_generation: int | None = None,
) -> Callable[[], sqlite3.Connection]:
    """Return a SQLAlchemy ``creator`` that verifies fd/inode, generation, and ownership on every connect."""
    validated_marker, resolved_output, resolved_db = _validate_ownership_marker_for_db(
        paths,
        marker,
        expected_demo_id=expected_demo_id,
    )
    target_db_path = db_path_override or paths.database_path

    def _creator() -> sqlite3.Connection:
        def _open_conn() -> sqlite3.Connection:
            _validate_sqlite_file_and_sidecars(target_db_path)
            conn, _ = _open_verified_sqlite_connection(
                target_db_path,
                read_only=read_only,
                timeout=timeout,
                marker=validated_marker,
                resolved_output=resolved_output,
                resolved_db=resolved_db,
                expected_demo_id=expected_demo_id,
                expected_identity=expected_identity,
                verify_ownership_rows=True,
            )
            return conn

        if lifecycle_state is not None:
            with lifecycle_state.rwlock.read_lock():
                if bound_generation is not None and lifecycle_state.generation != bound_generation:
                    raise PublicDemoGenerationMismatchError(
                        "public demo repository generation invalidated by rebuild"
                    )
                return _open_conn()
        return _open_conn()

    return _creator


def _verify_database_ownership_with_identity(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker | None,
    *,
    allow_corrupt_owned_internal: bool = False,
    expected_demo_id: str | None = None,
    db_path_override: Path | None = None,
) -> tuple[Literal["verified", "corrupt_owned"], tuple[int, int]]:
    """Verify read-only DB ownership and return status plus ``(st_dev, st_ino)`` identity."""
    target_db_path = db_path_override or paths.database_path
    _validate_sqlite_file_and_sidecars(target_db_path)
    validated_marker, resolved_output, resolved_db = _validate_ownership_marker_for_db(
        paths,
        marker,
        expected_demo_id=expected_demo_id,
    )
    is_internal_db = (
        db_path_override is None
        and paths.database_path.resolve().parent == paths.output_dir.resolve()
    )

    # Obtain initial regular-file identity while holding O_NOFOLLOW fd open.
    try:
        parent_fd = _open_dir_nofollow(
            target_db_path.parent,
            create=False,
            label="public demo database directory",
        )
    except FileNotFoundError as exc:
        raise _safe_error("public demo database directory is missing") from exc
    try:
        opened_db = _open_regular_file_in_dir(
            parent_fd,
            target_db_path.name,
            flags=os.O_RDONLY,
            label="public demo database",
            allow_missing=False,
        )
        assert opened_db is not None
        db_fd, st = opened_db
        try:
            identity = (st.st_dev, st.st_ino)
        finally:
            os.close(db_fd)
    finally:
        os.close(parent_fd)

    if db_path_override is None and (
        validated_marker.database_dev is not None
        and validated_marker.database_ino is not None
        and identity != (validated_marker.database_dev, validated_marker.database_ino)
    ):
        raise _safe_error("existing database inode does not match public demo ownership marker")

    recoverable_owned_internal = (
        db_path_override is None
        and allow_corrupt_owned_internal
        and is_internal_db
        and validated_marker.database_path == resolved_db
        and (
            validated_marker.database_provisioned
            or validated_marker.provisioning_state in {"schema_initialized", "provisioned"}
        )
        and validated_marker.database_dev is not None
        and validated_marker.database_ino is not None
        and identity == (validated_marker.database_dev, validated_marker.database_ino)
    )

    if st.st_size <= 0:
        if recoverable_owned_internal:
            return "corrupt_owned", identity
        raise _safe_error("existing database is empty and lacks public demo ownership")

    conn: sqlite3.Connection | None = None
    try:
        conn, identity = _open_verified_sqlite_connection(
            target_db_path,
            read_only=True,
            timeout=0.5,
            marker=validated_marker,
            resolved_output=resolved_output,
            resolved_db=resolved_db,
            expected_demo_id=expected_demo_id,
            expected_identity=identity,
            verify_ownership_rows=True,
            allow_closed_wal_snapshot=allow_corrupt_owned_internal,
        )
        cursor = conn.cursor()
        try:
            integrity = cursor.execute("PRAGMA quick_check(1)").fetchone()
            if integrity is None or str(integrity[0]).lower() != "ok":
                if recoverable_owned_internal:
                    return "corrupt_owned", identity
                raise _safe_error("owned public demo database failed integrity check")
        finally:
            cursor.close()
    except _RecoverableSidecarError:
        if recoverable_owned_internal:
            return "corrupt_owned", identity
        raise
    except PublicDemoError:
        raise
    except (sqlite3.Error, OSError) as exc:
        kind = _classify_sqlite_error(exc)
        if kind == "corruption":
            if recoverable_owned_internal:
                return "corrupt_owned", identity
            raise _safe_error("existing database failed public demo ownership verification") from exc
        raise _safe_error("public demo database is locked or inaccessible") from exc
    finally:
        if conn is not None:
            conn.close()

    _validate_sqlite_file_and_sidecars(target_db_path)
    return "verified", identity


def _verify_database_ownership(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker | None,
    *,
    allow_corrupt_owned_internal: bool = False,
    expected_demo_id: str | None = None,
) -> Literal["verified", "corrupt_owned"]:
    """Strictly verify in read-only mode that an existing SQLite DB belongs to this demo instance."""
    status, _identity = _verify_database_ownership_with_identity(
        paths,
        marker,
        allow_corrupt_owned_internal=allow_corrupt_owned_internal,
        expected_demo_id=expected_demo_id,
    )
    return status


def _open_verified_public_repository(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    read_only: bool,
    expected_demo_id: str | None = None,
    expected_identity: tuple[int, int],
    db_path_override: Path | None = None,
    lifecycle_state: _DemoLifecycleState | None = None,
    bound_generation: int | None = None,
) -> Repository:
    """Open ``Repository`` using a verified SQLite creator."""
    target_db_path = db_path_override or paths.database_path
    _validate_sqlite_file_and_sidecars(target_db_path)
    creator = _make_verified_sqlite_creator(
        paths,
        marker,
        read_only=read_only,
        expected_demo_id=expected_demo_id,
        expected_identity=expected_identity,
        db_path_override=db_path_override,
        lifecycle_state=lifecycle_state,
        bound_generation=bound_generation,
    )
    repository = Repository.from_url(
        paths.database_url,
        read_only=read_only,
        sqlite_creator=creator,
        sqlite_journal_mode="DELETE" if not read_only else None,
    )
    try:
        with repository.database.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except PublicDemoError:
        repository.dispose()
        raise
    except Exception as exc:
        repository.dispose()
        raise _safe_error("public demo database verification on connect failed") from exc
    return repository


def open_verified_public_repository(
    settings: Settings | None = None,
    *,
    output_dir: Path | None = None,
    database_url: str | None = None,
    read_only: bool = True,
    expected_generation: int | None = None,
) -> Repository:
    """Verify ownership and open an isolated public demo repository safely."""
    if not read_only:
        raise _safe_error("public repository helper only permits read-only access")
    if output_dir is not None and database_url is not None:
        paths = _resolve_public_demo_paths(
            output_dir=output_dir,
            database_url=database_url,
        )
        _validate_directory_confinement(
            paths.output_dir,
            allow_missing=False,
            label="public demo output directory",
        )
        _validate_directory_confinement(
            paths.database_path.parent,
            allow_missing=False,
            label="public demo database directory",
        )
    else:
        resolved = settings or get_settings()
        if not resolved.is_public_demo:
            raise _safe_error("public demo mode is not enabled")
        try:
            paths = resolved.public_demo_paths
        except ConfigError as exc:
            raise _safe_error(str(exc)) from exc
        _validate_output_dir_safety(resolved, paths)
        _validate_directory_confinement(
            paths.output_dir,
            allow_missing=False,
            label="public demo output directory",
        )
        _validate_directory_confinement(
            paths.database_path.parent,
            allow_missing=False,
            label="public demo database directory",
        )

    state = _lifecycle_state_for_paths(paths)
    with state.rwlock.read_lock():
        if expected_generation is not None and state.generation != expected_generation:
            raise PublicDemoGenerationMismatchError(
                "public demo repository generation changed before open"
            )
        bound_generation = state.generation
        _validate_sqlite_path_and_sidecars(paths)
        marker = _read_ownership_marker(paths)
        if marker is None:
            raise _safe_error("public demo ownership marker is missing")
        status, identity = _verify_database_ownership_with_identity(
            paths,
            marker,
            allow_corrupt_owned_internal=False,
            expected_demo_id=marker.demo_id,
        )
        if status != "verified":
            raise _safe_error("public demo database ownership verification failed")
        return _open_verified_public_repository(
            paths,
            marker,
            read_only=True,
            expected_demo_id=marker.demo_id,
            expected_identity=identity,
            lifecycle_state=state,
            bound_generation=bound_generation,
        )


def _record_database_ownership(
    repository: Repository,
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
) -> None:
    """Persist durable ownership metadata inside the provisioned public demo database."""
    if not marker.instance_id:
        raise _safe_error("public demo ownership marker is missing instance_id")
    now_iso = utcnow().isoformat()
    resolved_output = str(paths.output_dir.resolve())
    resolved_db = str(paths.database_path.resolve())
    with repository.database.write_session() as session:
        session.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {PUBLIC_DEMO_DB_OWNER_TABLE} (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    owner TEXT NOT NULL,
                    instance_id TEXT NOT NULL,
                    demo_id TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    database_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
        )
        session.execute(
            text(
                f"""
                INSERT INTO {PUBLIC_DEMO_DB_OWNER_TABLE} (
                    id, owner, instance_id, demo_id, output_dir, database_path, created_at
                ) VALUES (
                    1, :owner, :instance_id, :demo_id, :output_dir, :database_path, :created_at
                )
                ON CONFLICT(id) DO UPDATE SET
                    owner = excluded.owner,
                    instance_id = excluded.instance_id,
                    demo_id = excluded.demo_id,
                    output_dir = excluded.output_dir,
                    database_path = excluded.database_path
                """
            ),
            {
                "owner": PUBLIC_DEMO_OWNER_ID,
                "instance_id": marker.instance_id,
                "demo_id": marker.demo_id,
                "output_dir": resolved_output,
                "database_path": resolved_db,
                "created_at": now_iso,
            },
        )


def _mark_database_provisioned(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    database_dev: int | None = None,
    database_ino: int | None = None,
) -> PublicDemoOwnershipMarker:
    """Record in the output ownership marker that this instance provisioned its DB."""
    final_dev = database_dev if database_dev is not None else marker.database_dev
    final_ino = database_ino if database_ino is not None else marker.database_ino
    updated = marker.model_copy(
        update={
            "database_path": str(paths.database_path.resolve()),
            "database_dev": final_dev,
            "database_ino": final_ino,
            "database_provisioned": True,
            "provisioning_state": "provisioned",
            "staging_db_path": None,
            "staging_nonce": None,
            "updated_at": utcnow(),
        }
    )
    return _write_marker_payload(paths, updated)


def _unlink_owned_sqlite_files(
    paths: PublicDemoPaths,
    *,
    ownership_verified: bool = False,
) -> None:
    """Delete an owned corrupt SQLite file and its sidecars after ownership verification."""
    if not ownership_verified:
        raise _safe_error("refusing to unlink SQLite database without verified ownership")
    _validate_sqlite_path_and_sidecars(paths)
    for suffix in ("", *_SQLITE_SIDECAR_SUFFIXES):
        candidate = Path(f"{paths.database_path}{suffix}")
        _safe_unlink_owned_file(candidate)


def _validated_staging_path(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
) -> Path | None:
    """Return validated staging path from ``marker`` if present."""
    if not marker.staging_db_path or not marker.instance_id:
        return None
    staging_path = Path(marker.staging_db_path)
    if "\x00" in marker.staging_db_path or _has_parent_traversal(staging_path):
        raise _safe_error("staging database path in ownership marker is unsafe")
    if staging_path.parent != paths.database_path.parent:
        raise _safe_error("staging database path escaped database parent directory")
    expected_prefix = f".{paths.database_path.name}.{marker.instance_id}."
    if not staging_path.name.startswith(expected_prefix):
        raise _safe_error("staging database path does not match instance ownership")
    return staging_path


def _cleanup_owned_staging_artifacts(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
) -> None:
    """Clean up only staging artifacts created by this exact demo instance."""
    staging_path = _validated_staging_path(paths, marker)
    if staging_path is None:
        return

    for suffix in ("", *_SQLITE_SIDECAR_SUFFIXES):
        candidate = Path(f"{staging_path}{suffix}")
        _safe_unlink_owned_file(candidate)


def _create_staging_database_file(parent_fd: int, staging_path: Path) -> tuple[int, int]:
    """Exclusively create the private staging database file with mode ``0o600``."""
    flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_RDWR
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        fd = os.open(staging_path.name, flags, 0o600, dir_fd=parent_fd)
    except OSError as exc:
        raise _safe_error("cannot create isolated staging database") from exc
    try:
        st = os.fstat(fd)
        return (st.st_dev, st.st_ino)
    finally:
        os.close(fd)


def _initialize_staging_schema(
    staging_repo: Repository,
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
) -> PublicDemoOwnershipMarker:
    """Run migrations and schema initialization on a staging DB after ownership is recorded."""
    marker = _write_ownership_marker(
        paths,
        demo_id=marker.demo_id,
        camera_ids=marker.managed_cameras,
        existing=marker,
        provisioning_state="migrating",
        database_provisioned=marker.database_provisioned if paths.database_path.exists() else False,
    )
    staging_repo.initialize()
    staging_repo.clear_all()
    _record_database_ownership(staging_repo, paths, marker)
    return marker


def _publish_staging_database(
    staging_path: Path,
    paths: PublicDemoPaths,
    parent_fd: int,
    marker: PublicDemoOwnershipMarker,
    *,
    staging_identity: tuple[int, int] | None = None,
    replace_existing: bool = False,
    expected_target_identity: tuple[int, int] | None = None,
) -> PublicDemoOwnershipMarker:
    """Checkpoint WAL, switch to DELETE journal mode, and atomically publish staging DB."""
    resolved_output = str(paths.output_dir.resolve())
    resolved_db = str(paths.database_path.resolve())
    conn, finalized_identity = _open_verified_sqlite_connection(
        staging_path,
        read_only=False,
        timeout=5.0,
        marker=marker,
        resolved_output=resolved_output,
        resolved_db=resolved_db,
        expected_demo_id=marker.demo_id,
        expected_identity=staging_identity,
        verify_ownership_rows=True,
    )
    try:
        ckpt = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if ckpt is None or int(ckpt[0]) != 0:
            raise _safe_error("staging public demo database WAL checkpoint was blocked")
        mode_row = conn.execute("PRAGMA journal_mode=DELETE").fetchone()
        if mode_row is None or str(mode_row[0]).lower() != "delete":
            raise _safe_error("staging public demo database failed to enter DELETE journal mode")
        cursor = conn.cursor()
        try:
            _verify_ownership_rows_on_cursor(
                cursor,
                marker=marker,
                resolved_output=resolved_output,
                resolved_db=resolved_db,
                expected_demo_id=marker.demo_id,
            )
        finally:
            cursor.close()
        conn.commit()
    finally:
        conn.close()

    _verify_dir_fd_matches_path(
        parent_fd,
        paths.database_path.parent,
        label="public demo database directory",
    )
    if _validate_sidecars_in_dir(parent_fd, staging_path.name) != (None, None, None):
        raise _safe_error("staging public demo database left unexpected sidecar files")
    opened_staged = _open_regular_file_in_dir(
        parent_fd,
        staging_path.name,
        flags=os.O_RDONLY,
        label="staging public demo database",
    )
    assert opened_staged is not None
    staged_fd, staged_st = opened_staged
    try:
        if (staged_st.st_dev, staged_st.st_ino) != finalized_identity:
            raise _safe_error("staging public demo database changed before publication")
        if _read_sqlite_header_versions(staged_fd) != (1, 1):
            raise _safe_error("staging public demo database is not finalized in DELETE mode")
    finally:
        os.close(staged_fd)

    marker = _write_ownership_marker(
        paths,
        demo_id=marker.demo_id,
        camera_ids=marker.managed_cameras,
        existing=marker,
        provisioning_state="schema_initialized",
        database_provisioned=False,
        database_dev=finalized_identity[0],
        database_ino=finalized_identity[1],
    )
    if replace_existing:
        opened_target = _open_regular_file_in_dir(
            parent_fd,
            paths.database_path.name,
            flags=os.O_RDONLY,
            label="public demo database",
            allow_missing=True,
        )
        if opened_target is not None:
            target_fd, target_st = opened_target
            os.close(target_fd)
            if (
                expected_target_identity is not None
                and (target_st.st_dev, target_st.st_ino) != expected_target_identity
            ):
                raise _safe_error("target public demo database changed before publication")
        for suffix in _SQLITE_SIDECAR_SUFFIXES:
            _safe_unlink_owned_file(Path(f"{paths.database_path}{suffix}"))
        os.replace(
            staging_path.name,
            paths.database_path.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        if _validate_sidecars_in_dir(parent_fd, paths.database_path.name) != (None, None, None):
            raise _safe_error("public demo database left stale WAL or journal sidecars")
        return marker

    try:
        os.link(
            staging_path.name,
            paths.database_path.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
    except FileExistsError as exc:
        raise _safe_error("target public demo database appeared unexpectedly during provisioning") from exc
    except OSError as exc:
        if exc.errno in {errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV}:
            try:
                os.lstat(paths.database_path.name, dir_fd=parent_fd)
            except FileNotFoundError:
                os.replace(
                    staging_path.name,
                    paths.database_path.name,
                    src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd,
                )
                return marker
            raise _safe_error("target public demo database appeared unexpectedly during provisioning") from exc
        raise _safe_error("cannot publish provisioned public demo database") from exc
    _safe_unlink_owned_file(staging_path)
    return marker


def _prepare_staging_database(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    expected_demo_id: str | None = None,
    preserve_existing_db_flag: bool = False,
) -> tuple[PublicDemoOwnershipMarker, Path, tuple[int, int]]:
    """Create and initialize schema on an isolated staging DB without publishing it yet."""
    if not marker.instance_id:
        raise _safe_error("public demo ownership marker is missing instance_id")
    validated_demo_id = _validate_demo_id(marker.demo_id, context="public demo ownership marker")
    if expected_demo_id is not None and validated_demo_id != expected_demo_id:
        raise _safe_error("public demo ownership marker demo_id mismatch")
    parent_fd = _open_dir_nofollow(paths.database_path.parent, create=True, mode=0o700)
    try:
        nonce = uuid4().hex[:16]
        staging_path = (
            paths.database_path.parent
            / f".{paths.database_path.name}.{marker.instance_id}.{nonce}.staging.db"
        )
        keep_provisioned = preserve_existing_db_flag and marker.database_provisioned
        marker = _write_ownership_marker(
            paths,
            demo_id=validated_demo_id,
            camera_ids=marker.managed_cameras,
            existing=marker,
            provisioning_state="creating",
            database_provisioned=keep_provisioned,
            staging_db_path=str(staging_path),
            staging_nonce=nonce,
        )
        staging_identity = _create_staging_database_file(parent_fd, staging_path)
        resolved_output = str(paths.output_dir.resolve())
        resolved_db = str(paths.database_path.resolve())

        def _staging_creator() -> sqlite3.Connection:
            conn, _ = _open_verified_sqlite_connection(
                staging_path,
                read_only=False,
                timeout=5.0,
                marker=marker,
                resolved_output=resolved_output,
                resolved_db=resolved_db,
                expected_demo_id=validated_demo_id,
                expected_identity=staging_identity,
                verify_ownership_rows=False,
                allow_empty=True,
            )
            return conn

        staging_repo = Repository.from_url(
            f"sqlite:///{staging_path.as_posix()}",
            sqlite_creator=_staging_creator,
            sqlite_journal_mode="DELETE",
        )
        try:
            _record_database_ownership(staging_repo, paths, marker)
            marker = _write_ownership_marker(
                paths,
                demo_id=validated_demo_id,
                camera_ids=marker.managed_cameras,
                existing=marker,
                provisioning_state="ownership_recorded",
                database_provisioned=keep_provisioned,
            )
            marker = _initialize_staging_schema(staging_repo, paths, marker)
        except (StorageError, SQLAlchemyError, sqlite3.Error, OSError) as exc:
            raise _safe_error("public demo database could not be reset safely") from exc
        finally:
            staging_repo.dispose()
        return marker, staging_path, staging_identity
    finally:
        os.close(parent_fd)


def _provision_database_via_staging(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    expected_demo_id: str | None = None,
) -> PublicDemoOwnershipMarker:
    """Provision a new public demo SQLite database using durable staging states."""
    marker, staging_path, staging_identity = _prepare_staging_database(
        paths,
        marker,
        expected_demo_id=expected_demo_id,
        preserve_existing_db_flag=False,
    )
    parent_fd = _open_dir_nofollow(paths.database_path.parent, create=False)
    try:
        marker = _publish_staging_database(
            staging_path,
            paths,
            parent_fd,
            marker,
            staging_identity=staging_identity,
        )
    finally:
        os.close(parent_fd)
    return _mark_database_provisioned(paths, marker)


def _probe_writable_target_db(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    expected_demo_id: str,
    expected_identity: tuple[int, int],
) -> None:
    """Verify an existing owned DB is writable and not exclusively locked without mutating it."""
    resolved_output = str(paths.output_dir.resolve())
    resolved_db = str(paths.database_path.resolve())
    conn, _ = _open_verified_sqlite_connection(
        paths.database_path,
        read_only=False,
        timeout=0.2,
        marker=marker,
        resolved_output=resolved_output,
        resolved_db=resolved_db,
        expected_demo_id=expected_demo_id,
        expected_identity=expected_identity,
        verify_ownership_rows=True,
    )
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
    finally:
        conn.close()


def _reset_public_repository(
    paths: PublicDemoPaths,
    *,
    expected_demo_id: str,
) -> None:
    """Stage a fresh isolated demo repository without mutating any live owned DB in place.

    Lifecycle states:
    ``pending`` -> ``creating`` -> ``ownership_recorded`` -> ``migrating`` ->
    ``schema_initialized`` -> ``provisioned``.
    Unowned or mismatched pre-existing databases always fail closed without
    migration, initialization, clearing, or unlinking.
    """
    validated_demo_id = _validate_demo_id(expected_demo_id, context="public demo manifest")
    _validate_sqlite_path_and_sidecars(paths)
    marker = _read_ownership_marker(paths)
    if marker is None or not marker.instance_id:
        raise _safe_error("public demo ownership marker is missing before repository reset")
    if marker.demo_id != validated_demo_id:
        raise _safe_error("public demo ownership marker demo_id mismatch")

    if paths.database_path.exists():
        db_status, identity = _verify_database_ownership_with_identity(
            paths,
            marker,
            allow_corrupt_owned_internal=True,
            expected_demo_id=validated_demo_id,
        )
        _cleanup_owned_staging_artifacts(paths, marker)
        if db_status == "corrupt_owned":
            _unlink_owned_sqlite_files(paths, ownership_verified=True)
            marker = _write_ownership_marker(
                paths,
                demo_id=validated_demo_id,
                camera_ids=marker.managed_cameras,
                existing=marker,
                provisioning_state="pending",
                database_provisioned=False,
                clear_database_identity=True,
                clear_staging=True,
            )
            _prepare_staging_database(
                paths,
                marker,
                expected_demo_id=validated_demo_id,
                preserve_existing_db_flag=False,
            )
            return

        try:
            _probe_writable_target_db(
                paths,
                marker,
                expected_demo_id=validated_demo_id,
                expected_identity=identity,
            )
        except PublicDemoError:
            raise
        except (StorageError, SQLAlchemyError, sqlite3.Error, OSError) as exc:
            if _classify_sqlite_error(exc) == "corruption":
                is_internal_db = paths.database_path.resolve().parent == paths.output_dir.resolve()
                if is_internal_db and marker.database_provisioned:
                    _unlink_owned_sqlite_files(paths, ownership_verified=True)
                    marker = _write_ownership_marker(
                        paths,
                        demo_id=validated_demo_id,
                        camera_ids=marker.managed_cameras,
                        existing=marker,
                        provisioning_state="pending",
                        database_provisioned=False,
                        clear_database_identity=True,
                        clear_staging=True,
                    )
                    _prepare_staging_database(
                        paths,
                        marker,
                        expected_demo_id=validated_demo_id,
                        preserve_existing_db_flag=False,
                    )
                    return
            raise _safe_error("public demo database could not be reset safely") from exc

        marker = _write_ownership_marker(
            paths,
            demo_id=validated_demo_id,
            camera_ids=marker.managed_cameras,
            existing=marker,
            database_dev=identity[0],
            database_ino=identity[1],
            clear_staging=True,
        )
        _prepare_staging_database(
            paths,
            marker,
            expected_demo_id=validated_demo_id,
            preserve_existing_db_flag=True,
        )
        return

    _cleanup_owned_staging_artifacts(paths, marker)
    marker = _write_ownership_marker(
        paths,
        demo_id=validated_demo_id,
        camera_ids=marker.managed_cameras,
        existing=marker,
        provisioning_state="pending",
        database_provisioned=False,
        clear_database_identity=True,
        clear_staging=True,
    )
    _prepare_staging_database(
        paths,
        marker,
        expected_demo_id=validated_demo_id,
        preserve_existing_db_flag=False,
    )


def _finalize_public_database(
    paths: PublicDemoPaths,
    marker: PublicDemoOwnershipMarker,
    *,
    expected_demo_id: str,
    expected_identity: tuple[int, int] | None = None,
    db_path_override: Path | None = None,
) -> tuple[int, int]:
    """Checkpoint WAL if present, switch to DELETE mode, and verify zero sidecars remain."""
    target_db_path = db_path_override or paths.database_path
    validated_marker, resolved_output, resolved_db = _validate_ownership_marker_for_db(
        paths,
        marker,
        expected_demo_id=expected_demo_id,
    )
    conn, identity = _open_verified_sqlite_connection(
        target_db_path,
        read_only=False,
        timeout=5.0,
        marker=validated_marker,
        resolved_output=resolved_output,
        resolved_db=resolved_db,
        expected_demo_id=expected_demo_id,
        expected_identity=expected_identity,
        verify_ownership_rows=True,
    )
    try:
        ckpt = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if ckpt is None or int(ckpt[0]) != 0:
            raise _safe_error("public demo database WAL checkpoint was blocked")
        mode_row = conn.execute("PRAGMA journal_mode=DELETE").fetchone()
        if mode_row is None or str(mode_row[0]).lower() != "delete":
            raise _safe_error("public demo database failed to finalize to DELETE journal mode")
        cursor = conn.cursor()
        try:
            _verify_ownership_rows_on_cursor(
                cursor,
                marker=validated_marker,
                resolved_output=resolved_output,
                resolved_db=resolved_db,
                expected_demo_id=expected_demo_id,
            )
        finally:
            cursor.close()
        conn.commit()
    finally:
        conn.close()

    parent_fd = _open_dir_nofollow(
        target_db_path.parent,
        create=False,
        label="public demo database directory",
    )
    try:
        _verify_dir_fd_matches_path(
            parent_fd,
            target_db_path.parent,
            label="public demo database directory",
        )
        opened_db = _open_regular_file_in_dir(
            parent_fd,
            target_db_path.name,
            flags=os.O_RDONLY,
            label="public demo database",
        )
        assert opened_db is not None
        db_fd, db_st = opened_db
        try:
            if (db_st.st_dev, db_st.st_ino) != identity:
                raise _safe_error("public demo database file changed during finalization")
            if _read_sqlite_header_versions(db_fd) != (1, 1):
                raise _safe_error("public demo database is not finalized in DELETE mode")
        finally:
            os.close(db_fd)
        if _validate_sidecars_in_dir(parent_fd, target_db_path.name) != (None, None, None):
            raise _safe_error("public demo database left stale WAL or journal sidecars")
    finally:
        os.close(parent_fd)
    return identity


def _validate_repository_runs(
    paths: PublicDemoPaths,
    session: DemoSeedSession,
    *,
    expected_demo_id: str,
    expected_camera_ids: Collection[str],
    marker: PublicDemoOwnershipMarker | None = None,
) -> None:
    resolved_marker = marker or _read_ownership_marker(paths)
    if resolved_marker is None:
        raise _safe_error("public demo ownership marker is missing during run validation")
    staging_path = _validated_staging_path(paths, resolved_marker)
    if staging_path is not None and staging_path.exists():
        staging_identity = _finalize_public_database(
            paths,
            resolved_marker,
            expected_demo_id=expected_demo_id,
            db_path_override=staging_path,
        )
        repository = _open_verified_public_repository(
            paths,
            resolved_marker,
            read_only=True,
            expected_demo_id=expected_demo_id,
            expected_identity=staging_identity,
            db_path_override=staging_path,
        )
        try:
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

        expected_target_identity = (
            (resolved_marker.database_dev, resolved_marker.database_ino)
            if resolved_marker.database_dev is not None and resolved_marker.database_ino is not None
            else None
        )
        replace_existing = paths.database_path.exists()
        parent_fd = _open_dir_nofollow(paths.database_path.parent, create=False)
        try:
            published_marker = _publish_staging_database(
                staging_path,
                paths,
                parent_fd,
                resolved_marker,
                staging_identity=staging_identity,
                replace_existing=replace_existing,
                expected_target_identity=expected_target_identity,
            )
        finally:
            os.close(parent_fd)
        _mark_database_provisioned(
            paths,
            published_marker,
            database_dev=staging_identity[0],
            database_ino=staging_identity[1],
        )
        return

    identity = _finalize_public_database(
        paths,
        resolved_marker,
        expected_demo_id=expected_demo_id,
    )
    repository = _open_verified_public_repository(
        paths,
        resolved_marker,
        read_only=True,
        expected_demo_id=expected_demo_id,
        expected_identity=identity,
    )
    try:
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
    _mark_database_provisioned(
        paths,
        resolved_marker,
        database_dev=identity[0],
        database_ino=identity[1],
    )


def _existing_session_is_valid(
    paths: PublicDemoPaths,
    *,
    expected_demo_id: str,
    expected_camera_ids: Collection[str],
    marker: PublicDemoOwnershipMarker | None = None,
) -> DemoSeedSession | None:
    repository: Repository | None = None
    try:
        resolved_marker = marker or _read_ownership_marker(paths)
        if resolved_marker is None:
            return None
        status, identity = _verify_database_ownership_with_identity(
            paths,
            resolved_marker,
            allow_corrupt_owned_internal=False,
            expected_demo_id=expected_demo_id,
        )
        if status != "verified":
            return None
        repository = _open_verified_public_repository(
            paths,
            resolved_marker,
            read_only=True,
            expected_demo_id=expected_demo_id,
            expected_identity=identity,
        )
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

    try:
        paths = resolved.public_demo_paths
    except ConfigError as exc:
        raise _safe_error(str(exc)) from exc
    _validate_output_dir_safety(resolved, paths)
    resolved_manifest = _resolve_demo_manifest_path(manifest_path)

    try:
        manifest = load_demo_manifest(resolved_manifest)
    except DemoError as exc:
        raise _safe_error("manifest could not be validated") from exc
    demo_id = _validate_demo_id(manifest.demo_id, context="public demo manifest")
    if len(manifest.cameras) != PUBLIC_DEMO_CAMERA_COUNT:
        raise _safe_error(
            f"the public demo manifest must contain exactly {PUBLIC_DEMO_CAMERA_COUNT} cameras"
        )
    camera_ids = [camera.id for camera in manifest.cameras]

    state = _lifecycle_state_for_paths(paths)
    lock_path = _bootstrap_lock_path(paths)
    with _exclusive_bootstrap_lock(lock_path):
        marker = _ensure_output_ownership(
            paths,
            demo_id=demo_id,
            camera_ids=camera_ids,
        )
        if marker.demo_id != demo_id:
            raise _safe_error("public demo ownership marker demo_id does not match manifest")
        if paths.database_path.exists():
            _verify_database_ownership(
                paths,
                marker,
                allow_corrupt_owned_internal=True,
                expected_demo_id=demo_id,
            )
        with state.rwlock.read_lock():
            existing = _existing_session_is_valid(
                paths,
                expected_demo_id=demo_id,
                expected_camera_ids=camera_ids,
                marker=marker,
            )
        if existing is not None:
            return PublicDemoBootstrapResult(
                session=existing,
                output_dir=paths.output_dir,
                database_url=paths.database_url,
                session_path=paths.session_path,
                seeded=False,
            )

        with state.rwlock.write_lock():
            _safe_unlink_owned_file(paths.session_path)
            _safe_unlink_owned_file(paths.session_path.with_suffix(".json.tmp"))
            try:
                _clean_owned_demo_artifacts(
                    paths,
                    marker=marker,
                    camera_ids=camera_ids,
                )
                marker = _write_ownership_marker(
                    paths,
                    demo_id=demo_id,
                    camera_ids=camera_ids,
                    existing=marker,
                )
                _reset_public_repository(paths, expected_demo_id=demo_id)
                refreshed_marker = _read_ownership_marker(paths)
                if refreshed_marker is None:
                    raise _safe_error("public demo ownership marker missing after repository reset")
                seed_creator: Callable[[], sqlite3.Connection] | None = None
                staging_path = _validated_staging_path(paths, refreshed_marker)
                if staging_path is not None and staging_path.exists():
                    _, staging_identity = _verify_database_ownership_with_identity(
                        paths,
                        refreshed_marker,
                        allow_corrupt_owned_internal=False,
                        expected_demo_id=demo_id,
                        db_path_override=staging_path,
                    )
                    seed_creator = _make_verified_sqlite_creator(
                        paths,
                        refreshed_marker,
                        read_only=False,
                        expected_demo_id=demo_id,
                        expected_identity=staging_identity,
                        db_path_override=staging_path,
                    )
                elif paths.database_path.exists():
                    _, seed_identity = _verify_database_ownership_with_identity(
                        paths,
                        refreshed_marker,
                        allow_corrupt_owned_internal=False,
                        expected_demo_id=demo_id,
                    )
                    seed_creator = _make_verified_sqlite_creator(
                        paths,
                        refreshed_marker,
                        read_only=False,
                        expected_demo_id=demo_id,
                        expected_identity=seed_identity,
                    )
                with public_demo_seed_scope(resolved, sqlite_creator=seed_creator):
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
                    expected_demo_id=demo_id,
                    expected_camera_ids=camera_ids,
                    marker=refreshed_marker,
                )
                _write_session_marker(paths, session)
                state.generation += 1
            except Exception as exc:
                with suppress(PublicDemoError):
                    _safe_unlink_owned_file(paths.session_path)
                with suppress(PublicDemoError):
                    _safe_unlink_owned_file(paths.session_path.with_suffix(".json.tmp"))
                logger.exception(
                    "public demo bootstrap failed",
                    extra={"context": {"demo_id": demo_id}},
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
    "PublicDemoGenerationMismatchError",
    "PublicDemoOwnershipMarker",
    "ensure_public_demo",
    "open_verified_public_repository",
    "public_demo_generation",
    "public_demo_is_ready",
    "validate_public_demo_session",
]
