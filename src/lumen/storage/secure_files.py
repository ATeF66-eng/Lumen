"""Descriptor-backed secure file opening, streaming, and evidence publication.

Provides low-level filesystem primitives shared by Storage, API, and Dashboard
layers without introducing circular dependencies:

* Component-by-component directory traversal using ``O_DIRECTORY`` and
  ``O_NOFOLLOW`` on POSIX (walking from ``/`` on Linux with no mutable
  ``tempfile.gettempdir()`` shortcut; rejecting symlinks and ``..``).
* Handle-verified opening on Windows using ``handle_matches_path`` and
  non-inheritable binary descriptors.
* ``PrivateMediaResponse``: an ASGI response that serves bytes directly from an
  already opened, ``fstat``-verified regular file descriptor without reopening
  mutable filesystem paths and without enabling ``http.response.pathsend``.
* Anonymous ``O_TMPFILE`` staging (``stage_anonymous_file`` /
  ``open_anonymous_evidence_file`` / ``StagedFile``) inside a pinned root
  directory descriptor, plus ``verified_proc_fd_path`` for ``/proc/self/fd/N``.
* ``publish_files_at`` / ``PublishedEvidence``: descriptor-relative hardlink
  publication (``os.link('/proc/self/fd/N', dest, dst_dir_fd=...,
  follow_symlinks=True)``) without overwrite, and identity-checked LIFO
  rollback with explicit descriptor ownership across database transaction
  commit/rollback boundaries.

Threat model:
* Separates DB path identity from filesystem authority: stored absolute run
  paths identify the registered run row, while filesystem operations derive
  authority exclusively from pinned directory descriptors walked with
  ``O_DIRECTORY | O_NOFOLLOW``.
* Borrowed recovery on ``EEXIST`` (opt-in ``allow_reuse_identical=True`` with a
  caller-owned ``publication`` handle only, used by live ingestion under
  ``Repository.append_live_event``'s serialized write transaction after
  confirming no receipt exists): strictly opens the existing entry inside the
  pinned destination ``dir_fd`` with ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK``,
  verifies regular file, matching device, effective UID, exact mode ``0o600``,
  ``st_nlink == 1``, exact size (bounded by ``_BORROW_MAX_BYTES``), and
  chunk-by-chunk ``os.pread`` byte equality against the freshly validated
  anonymous ``O_TMPFILE`` descriptor, then re-checks ``(st_dev, st_ino,
  st_mode, st_nlink, st_size, st_mtime_ns, st_ctime_ns)`` on both ``fstat``
  and ``_lstat_at``. Never modifies, deletes, or enrolls a borrowed entry for
  rollback. Standalone default (``allow_reuse_identical=False``) always
  rejects ``EEXIST``. Residual POSIX limit: as with ``stat``/``unlink`` on
  rollback, a same-UID local attacker with write access inside the pinned
  destination directory could theoretically replace the entry after the final
  re-check.

Descriptor ownership:
* ``lumen.api.live._persist_event`` owns ``root_fd`` and every staged source
  descriptor inside an ``ExitStack`` until ``Repository.append_live_event``
  returns or raises (including any retries).
* ``publish_files_at`` borrows ``root_fd`` and staged source descriptors (never
  closes them). When ``publication`` is supplied (as in
  ``Repository.append_live_event``), it populates that caller-owned
  :class:`PublishedEvidence` handle in place before any link occurs so the
  caller retains continuous ownership through receipt reconciliation, rollback,
  and ``close()`` even on ``BaseException``. When called standalone
  (``publication=None``), it creates and owns the handle itself, rolling back
  and closing on any ``BaseException``. All opened destination directory
  descriptors are retained until ``PublishedEvidence.close()`` runs (no early
  close of unused descriptors).
* ``Repository.append_live_event`` creates an empty ``PublishedEvidence``
  handle after ``session.flush()``, passes it into ``publish_evidence``,
  reconciles commit outcome on ``BaseException``, and always calls
  ``PublishedEvidence.close()`` in ``finally`` (never retrying a released FD).
* ``PrivateMediaResponse.from_fd`` takes ownership of its opened regular-file
  descriptor and closes it on completion, cancellation, error, or finalization.

Platform limitations:
* Anonymous live staging and publication require Linux ``O_TMPFILE``,
  ``os.pread``, ``/proc/self/fd``, and ``dir_fd``/``follow_symlinks`` support
  for ``os.open``, ``os.mkdir``, ``os.unlink``, ``os.stat``, and ``os.link``.
  On Windows, non-Linux platforms, or filesystems lacking ``O_TMPFILE`` (e.g.,
  ``EOPNOTSUPP``/``ENOTSUP``/``EISDIR``/``EINVAL``), staging and
  ``publish_files_at`` fail closed with ``OSError(errno.ENOTSUP, ...)`` and
  never fall back to named temp files or path-based publication.
* CPython 3.11 on Linux can falsely report ``os.lstat in os.supports_dir_fd``
  as ``False``. This module therefore detects ``os.stat`` in both
  ``os.supports_dir_fd`` and ``os.supports_follow_symlinks`` and uses
  ``os.stat(name, dir_fd=fd, follow_symlinks=False)``.
* POSIX does not offer an atomic ``unlink_if_inode_matches`` syscall, so
  ``PublishedEvidence.rollback()`` performs
  ``os.stat(name, dir_fd=dir_fd, follow_symlinks=False)`` (checking
  ``S_ISREG``, ``st_dev``, ``st_ino``, and ``st_size``) immediately before
  ``os.unlink(name, dir_fd=dir_fd)`` against the pinned directory descriptor.
  This eliminates path/symlink redirection and skips known substitutions,
  leaving only the narrow theoretical intra-directory swap window between the
  stat and unlink inside the pinned destination directory itself.
* Windows media reads continue to use handle-verified opening
  (``handle_matches_path`` and ``pin_directory_tree``).
"""

from __future__ import annotations

import errno
import logging
import os
import re
import stat
import sys
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import anyio
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from lumen.config import (
    _SYSTEM_SYMLINK_STOP_PARENTS,
    _has_parent_traversal,
    _unnormalized_absolute,
)

logger = logging.getLogger(__name__)

PRIVATE_MEDIA_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}

API_PRIVATE_MEDIA_HEADERS: dict[str, str] = {
    "Cache-Control": "private, no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
}

_CHUNK_SIZE = 65536
_BORROW_MAX_BYTES = 32 * 1024 * 1024
_HAS_FILE_RESPONSE_OPEN_HOOK = hasattr(FileResponse, "_open_file")


class UnsafeEvidencePathError(ValueError):
    """Raised when an evidence root, directory, or entry violates confinement or symlink rules."""


def _has_symlink_component(candidate: Path) -> bool:
    """Return True if ``candidate`` or any ancestor is a symlink.

    On Linux, walks every component up to ``/`` without trusting
    ``tempfile.gettempdir()`` or any other stop-directory shortcut.
    """
    if sys.platform.startswith("linux"):
        root = Path(candidate.anchor or "/")
        for ancestor in (candidate, *candidate.parents):
            if ancestor == root:
                break
            if ancestor.is_symlink():
                return True
        return False
    for ancestor in (candidate, *candidate.parents):
        if ancestor in _SYSTEM_SYMLINK_STOP_PARENTS:
            break
        if ancestor.is_symlink():
            return True
    return False


def _lstat_at(name: str, dir_fd: int) -> os.stat_result:
    """Stat one directory entry relative to ``dir_fd`` without following symlinks."""
    return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)


def normalize_live_output_path(path: Path) -> Path:
    """Lexically normalize Linux double-leading slashes after rejecting ``..`` traversal.

    Does not touch the filesystem or follow symlinks. Ensures Linux ``//tmp/...``
    configs match baseline single-slash ``/tmp/...`` DB run identities.
    """
    if _has_parent_traversal(path):
        raise UnsafeEvidencePathError("output directory must not contain '..' traversal")
    if sys.platform.startswith("linux"):
        posix = path.as_posix()
        if posix.startswith("//"):
            return Path("/" + posix.lstrip("/"))
    return path


def validate_unnormalized_root(raw_root: str | Path) -> Path:
    """Validate an absolute directory path without resolving user-controlled symlinks."""
    raw_str = str(raw_root)
    if not raw_str.strip() or "\x00" in raw_str:
        raise UnsafeEvidencePathError("malformed output directory")
    candidate = Path(raw_str)
    if not candidate.is_absolute():
        raise UnsafeEvidencePathError("output directory must be absolute")
    candidate = normalize_live_output_path(candidate)
    if candidate.is_symlink() or _has_symlink_component(candidate):
        raise UnsafeEvidencePathError("output directory or ancestor must not be a symlink")
    return candidate


def validate_relative_evidence_path(relative_path: str) -> tuple[str, ...]:
    """Validate a relative POSIX evidence path and return its safe entry components."""
    if not isinstance(relative_path, str) or not relative_path or "\x00" in relative_path:
        raise UnsafeEvidencePathError("malformed or null-byte evidence path")
    if relative_path.startswith(("/", "\\")) or "\\" in relative_path or ":" in relative_path:
        raise UnsafeEvidencePathError("evidence path must be a relative POSIX path")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise UnsafeEvidencePathError("evidence path must be relative")
    parts = candidate.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise UnsafeEvidencePathError("evidence path contains unsafe traversal component")
    return parts


def _validate_single_entry_name(name: str, label: str = "entry") -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or ":" in name
        or Path(name).name != name
    ):
        raise UnsafeEvidencePathError(f"invalid {label} name")
    return name


def _detect_posix_dir_fd_support() -> bool:
    """Detect required POSIX ``dir_fd`` primitives from native ``os`` symbols.

    CPython 3.11 on Linux can falsely omit ``os.lstat`` from
    ``os.supports_dir_fd``. Checking ``os.stat`` in both ``os.supports_dir_fd``
    and ``os.supports_follow_symlinks`` matches ``_lstat_at`` and avoids that
    false negative while staying fail-closed.
    """
    if os.name == "nt":
        return False
    if not (hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW")):
        return False
    required = (os.open, os.mkdir, os.unlink, os.stat)
    if not all(func in os.supports_dir_fd for func in required):
        return False
    return os.stat in os.supports_follow_symlinks


def _detect_anonymous_staging_support() -> bool:
    """Detect Linux ``O_TMPFILE`` + ``os.pread`` + ``/proc/self/fd`` linking support."""
    if not _POSIX_DIR_FD_SUPPORTED:
        return False
    if not (
        sys.platform.startswith("linux")
        and hasattr(os, "O_TMPFILE")
        and hasattr(os, "pread")
    ):
        return False
    if os.link not in os.supports_dir_fd or os.link not in os.supports_follow_symlinks:
        return False
    return os.path.isdir("/proc/self/fd")


_POSIX_DIR_FD_SUPPORTED = _detect_posix_dir_fd_support()
_ANONYMOUS_STAGING_SUPPORTED = _detect_anonymous_staging_support()


def posix_dir_fd_supported() -> bool:
    """Return True when the platform exposes required POSIX ``dir_fd`` primitives."""
    return _POSIX_DIR_FD_SUPPORTED


def anonymous_staging_supported() -> bool:
    """Return True when anonymous ``O_TMPFILE`` staging and ``os.link`` publication are supported."""
    return posix_dir_fd_supported() and _ANONYMOUS_STAGING_SUPPORTED


def open_or_create_subdir_nofollow(parent_fd: int, name: str, *, mode: int = 0o750) -> int:
    """Open (optionally creating) one child directory relative to ``parent_fd`` without following links."""
    _validate_single_entry_name(name, "directory")
    if not posix_dir_fd_supported():
        raise OSError(errno.ENOTSUP, "descriptor-relative directory operations are unsupported")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        child_fd = os.open(name, flags, dir_fd=parent_fd)
    except FileNotFoundError:
        with suppress(FileExistsError):
            os.mkdir(name, mode, dir_fd=parent_fd)
        try:
            child_fd = os.open(name, flags, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise UnsafeEvidencePathError(
                    "evidence directory component must not be a symlink or non-directory"
                ) from exc
            raise
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise UnsafeEvidencePathError(
                "evidence directory component must not be a symlink or non-directory"
            ) from exc
        raise
    try:
        info = os.fstat(child_fd)
        if not stat.S_ISDIR(info.st_mode):
            raise UnsafeEvidencePathError("evidence directory descriptor is not a directory")
        return child_fd
    except BaseException:
        os.close(child_fd)
        raise


def open_dir_nofollow(directory: Path, *, create: bool = False, mode: int = 0o750) -> int:
    """Open an absolute directory by walking every component with ``O_DIRECTORY | O_NOFOLLOW``.

    On Linux, walks unconditionally from ``/`` with ``O_DIRECTORY | O_NOFOLLOW``
    on every component (no ``tempfile.gettempdir()`` or stop-directory shortcut).
    """
    if not posix_dir_fd_supported():
        raise OSError(errno.ENOTSUP, "descriptor-relative directory operations are unsupported")
    unnormalized = _unnormalized_absolute(directory)
    if _has_parent_traversal(unnormalized):
        raise UnsafeEvidencePathError("directory path must not contain '..' traversal")

    if sys.platform.startswith("linux"):
        anchor = Path("/")
        remaining_parts = [
            part for part in unnormalized.parts if part not in {"", unnormalized.anchor}
        ]
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    else:
        if unnormalized.is_symlink() or _has_symlink_component(unnormalized):
            raise UnsafeEvidencePathError("directory or ancestor must not be a symlink")
        stop_dirs = _SYSTEM_SYMLINK_STOP_PARENTS
        anchor = Path(unnormalized.anchor or "/")
        remaining_parts = [
            part for part in unnormalized.parts if part not in {"", unnormalized.anchor}
        ]
        for candidate in (unnormalized, *unnormalized.parents):
            if candidate in stop_dirs and candidate.exists():
                anchor = candidate
                remaining_parts = list(unnormalized.relative_to(anchor).parts)
                break
        dir_flags = os.O_RDONLY | os.O_DIRECTORY
        if anchor not in stop_dirs:
            dir_flags |= os.O_NOFOLLOW

    cur_fd = os.open(anchor, dir_flags)
    try:
        if not stat.S_ISDIR(os.fstat(cur_fd).st_mode):
            raise UnsafeEvidencePathError("directory anchor is not a directory")
        for part in remaining_parts:
            _validate_single_entry_name(part, "directory")
            if create:
                child_fd = open_or_create_subdir_nofollow(cur_fd, part, mode=mode)
            else:
                try:
                    child_fd = os.open(
                        part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd
                    )
                except OSError as exc:
                    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                        raise UnsafeEvidencePathError(
                            "evidence directory component must not be a symlink or non-directory"
                        ) from exc
                    raise
                try:
                    if not stat.S_ISDIR(os.fstat(child_fd).st_mode):
                        raise UnsafeEvidencePathError(
                            "evidence directory component is not a directory"
                        )
                except BaseException:
                    os.close(child_fd)
                    raise
            old_fd, cur_fd = cur_fd, child_fd
            with suppress(OSError):
                os.close(old_fd)
        return cur_fd
    except BaseException:
        with suppress(OSError):
            os.close(cur_fd)
        raise


def _open_windows_media(path: Path, *, reject_empty: bool = True) -> tuple[int, os.stat_result]:
    """Verify the opened Windows handle against ``path`` and return the same handle."""
    import msvcrt

    from lumen.storage.windows_paths import handle_matches_path

    if not path.is_absolute() or _has_parent_traversal(path) or "\x00" in str(path):
        raise FileNotFoundError(path)
    before = os.lstat(path)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if getattr(before, "st_file_attributes", 0) & reparse_flag:
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
    flags = os.O_RDONLY | os.O_BINARY | getattr(os, "O_NOINHERIT", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if (
            (getattr(info, "st_file_attributes", 0) & reparse_flag)
            or not handle_matches_path(msvcrt.get_osfhandle(fd), path)
            or not stat.S_ISREG(info.st_mode)
            or (reject_empty and info.st_size == 0)
        ):
            raise FileNotFoundError(path)
        return fd, info
    except BaseException:
        os.close(fd)
        raise


def _open_leaf_from_dir_fd(
    directory_fd: int, name: str, path_label: Path, *, reject_empty: bool
) -> tuple[int, os.stat_result]:
    _validate_single_entry_name(name, "file")
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (reject_empty and info.st_size == 0):
            raise FileNotFoundError(path_label)
        return fd, info
    except BaseException:
        os.close(fd)
        raise


def open_media_file(path: Path, *, reject_empty: bool = True) -> tuple[int, os.stat_result]:
    """Open an absolute regular file without following links at any user-controlled component."""
    if os.name == "nt":
        return _open_windows_media(path, reject_empty=reject_empty)
    raw_str = str(path)
    if not raw_str or "\x00" in raw_str or not path.is_absolute() or _has_parent_traversal(path):
        raise FileNotFoundError(path)
    if not path.name or path.name in {".", ".."}:
        raise FileNotFoundError(path)
    try:
        directory_fd = open_dir_nofollow(path.parent, create=False)
    except UnsafeEvidencePathError as exc:
        raise OSError(errno.ELOOP, str(exc), raw_str) from exc
    try:
        return _open_leaf_from_dir_fd(directory_fd, path.name, path, reject_empty=reject_empty)
    finally:
        os.close(directory_fd)


def open_confined_regular_file(
    raw_root: Path,
    relative_parts: tuple[str, ...],
    *,
    reject_empty: bool = True,
) -> tuple[int, os.stat_result]:
    """Open a regular file confined under ``raw_root`` without following symlinks."""
    validated_root = validate_unnormalized_root(raw_root)
    if not relative_parts:
        raise UnsafeEvidencePathError("evidence path must include a file name")
    for part in relative_parts:
        _validate_single_entry_name(part, "evidence path")

    if os.name == "nt":
        from lumen.storage.windows_paths import pin_directory_tree

        target = validated_root.joinpath(*relative_parts)
        try:
            with pin_directory_tree(target.parent, create=False):
                return _open_windows_media(target, reject_empty=reject_empty)
        except ValueError as exc:
            raise UnsafeEvidencePathError(str(exc)) from exc

    cur_fd = open_dir_nofollow(validated_root, create=False)
    try:
        for part in relative_parts[:-1]:
            try:
                child_fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd
                )
            except OSError as exc:
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    raise UnsafeEvidencePathError(
                        "evidence directory component must not be a symlink or non-directory"
                    ) from exc
                raise
            try:
                if not stat.S_ISDIR(os.fstat(child_fd).st_mode):
                    raise UnsafeEvidencePathError(
                        "evidence directory component is not a directory"
                    )
            except BaseException:
                os.close(child_fd)
                raise
            os.close(cur_fd)
            cur_fd = child_fd
        return _open_leaf_from_dir_fd(
            cur_fd,
            relative_parts[-1],
            validated_root.joinpath(*relative_parts),
            reject_empty=reject_empty,
        )
    finally:
        os.close(cur_fd)


def _strip_pathsend_extension(scope: Scope) -> Scope:
    extensions = scope.get("extensions")
    if not isinstance(extensions, dict) or "http.response.pathsend" not in extensions:
        return scope
    filtered = {k: v for k, v in extensions.items() if k != "http.response.pathsend"}
    return {**scope, "extensions": filtered}


class _DescriptorFileResponse(FileResponse):
    """Starlette ``FileResponse`` variant that streams directly from a pinned file descriptor."""

    def __init__(
        self,
        fd: int,
        *,
        stat_result: os.stat_result,
        media_type: str,
        headers: Mapping[str, str],
    ) -> None:
        self._fd = fd
        super().__init__(
            path="",
            stat_result=stat_result,
            media_type=media_type,
            headers=headers,
        )

    def close_fd(self) -> None:
        fd = self._fd
        if fd >= 0:
            self._fd = -1
            with suppress(OSError):
                os.close(fd)

    @asynccontextmanager
    async def _open_file(self) -> AsyncIterator[tuple[anyio.AsyncFile[bytes], os.stat_result]]:
        fd = self._fd
        if fd < 0:
            raise RuntimeError("media descriptor was already consumed")
        self._fd = -1
        try:
            file = await anyio.open_file(fd, mode="rb")
        except BaseException:
            with suppress(OSError):
                os.close(fd)
            raise
        try:
            assert self.stat_result is not None
            yield file, self.stat_result
        finally:
            with anyio.CancelScope(shield=True):
                await file.aclose()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(_strip_pathsend_extension(scope), receive, send)
        finally:
            self.close_fd()


def _read_chunk(fd: int, offset: int, size: int) -> bytes:
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


def _stream_descriptor_response(
    fd: int,
    size: int,
    scope: Scope,
    media_type: str,
    base_headers: Mapping[str, str],
) -> Response:
    """Fallback descriptor streaming response (Windows or older Starlette without ``_open_file``)."""
    request = Request(scope)
    headers = {**base_headers, "Accept-Ranges": "bytes"}
    range_header = request.headers.get("range")
    first, stop, status = 0, size, 200
    if range_header and not request.headers.get("if-range"):
        match = re.fullmatch(r"bytes=(\d{0,19})-(\d{0,19})", range_header)
        if match is None or not (match[1] or match[2]):
            return Response(status_code=400, headers=headers)
        if match[1]:
            first = int(match[1])
            stop = min(size, int(match[2]) + 1) if match[2] else size
        else:
            first = max(0, size - int(match[2]))
        if first >= stop:
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
        status = 206
        headers["Content-Range"] = f"bytes {first}-{stop - 1}/{size}"
    headers["Content-Length"] = str(stop - first)
    if request.method == "HEAD":
        return Response(status_code=status, headers=headers, media_type=media_type)

    async def blocks() -> AsyncIterator[bytes]:
        offset = first
        remaining = stop - first
        while remaining > 0:
            data = await anyio.to_thread.run_sync(_read_chunk, fd, offset, min(remaining, _CHUNK_SIZE))
            if not data:
                break
            yield data
            read_len = len(data)
            offset += read_len
            remaining -= read_len

    return StreamingResponse(blocks(), status_code=status, headers=headers, media_type=media_type)


class PrivateMediaResponse(Response):
    """ASGI response serving a regular file from a pinned descriptor with private headers.

    Supports both lazy opening from a ``Path`` (used by Dashboard media routes)
    and transferring an already-opened ``(fd, stat_result)`` pair via
    :meth:`from_fd` (used by ``GET /clips/{clip_id}``).
    """

    def __init__(
        self,
        path: Path,
        media_type: str,
        *,
        headers: Mapping[str, str] | None = None,
        reject_empty: bool = True,
    ) -> None:
        super().__init__()
        self.path: Path | None = path
        self.media_type = media_type
        self._response_headers = dict(PRIVATE_MEDIA_HEADERS if headers is None else headers)
        self._reject_empty = reject_empty
        self._fd: int | None = None
        self._stat_result: os.stat_result | None = None

    @classmethod
    def from_fd(
        cls,
        fd: int,
        stat_result: os.stat_result,
        media_type: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> PrivateMediaResponse:
        """Create a response taking ownership of an already-opened, verified descriptor."""
        instance = cls.__new__(cls)
        Response.__init__(instance)
        instance.path = None
        instance.media_type = media_type
        instance._response_headers = dict(PRIVATE_MEDIA_HEADERS if headers is None else headers)
        instance._reject_empty = False
        instance._fd = fd
        instance._stat_result = stat_result
        return instance

    def close(self) -> None:
        """Close any unconsumed descriptor owned by this response."""
        fd = self._fd
        if fd is not None and fd >= 0:
            self._fd = None
            self._stat_result = None
            with suppress(OSError):
                os.close(fd)

    def __del__(self) -> None:
        fd = getattr(self, "_fd", None)
        if fd is not None and fd >= 0:
            self._fd = None
            with suppress(OSError):
                os.close(fd)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._fd is not None:
            fd = self._fd
            info = self._stat_result
            self._fd = None
            self._stat_result = None
            if fd < 0 or info is None:
                await Response(status_code=404, headers=self._response_headers)(scope, receive, send)
                return
        elif self.path is not None:
            try:
                fd, info = await run_in_threadpool(
                    open_media_file, self.path, reject_empty=self._reject_empty
                )
            except OSError:
                await Response(status_code=404, headers=self._response_headers)(scope, receive, send)
                return
        else:
            await Response(status_code=404, headers=self._response_headers)(scope, receive, send)
            return

        if os.name != "nt" and _HAS_FILE_RESPONSE_OPEN_HOOK:
            try:
                response = _DescriptorFileResponse(
                    fd,
                    stat_result=info,
                    media_type=self.media_type,
                    headers=self._response_headers,
                )
            except BaseException:
                with suppress(OSError):
                    os.close(fd)
                raise
            try:
                await response(scope, receive, send)
            finally:
                response.close_fd()
            return

        try:
            fallback = _stream_descriptor_response(
                fd, info.st_size, scope, self.media_type, self._response_headers
            )
            await fallback(scope, receive, send)
        finally:
            with suppress(OSError):
                os.close(fd)


@dataclass(frozen=True, slots=True)
class PublishedEntry:
    """Identity of one file published relative to a pinned destination directory descriptor."""

    dir_fd: int
    name: str
    st_dev: int
    st_ino: int
    st_size: int


class PublishedEvidence:
    """Explicit handle owning pinned destination ``dir_fd``s for one publication.

    Callers MUST call :meth:`close` after the enclosing database transaction
    commits or rolls back. Calling :meth:`rollback` unlinks entries in LIFO
    order only when ``os.stat(name, dir_fd=dir_fd, follow_symlinks=False)`` is
    still a regular file matching the published ``(st_dev, st_ino, st_size)``.

    POSIX limitation: no atomic ``unlink_if_inode_matches`` syscall exists, so
    a narrow intra-directory race window remains between the stat check and
    ``os.unlink`` inside the pinned destination directory itself.
    """

    def __init__(
        self,
        entries: list[PublishedEntry],
        owned_dir_fds: list[int],
        *,
        _on_rollback: Callable[[], None] | None = None,
        _on_close: Callable[[], None] | None = None,
    ) -> None:
        self._entries = list(entries)
        # Preserve order while deduplicating owned descriptor numbers.
        self._owned_dir_fds = list(dict.fromkeys(owned_dir_fds))
        self._on_rollback = _on_rollback
        self._on_close = _on_close
        self._rolled_back = False
        self._closed = False

    @property
    def entries(self) -> tuple[PublishedEntry, ...]:
        return tuple(self._entries)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def rolled_back(self) -> bool:
        return self._rolled_back

    def rollback(self) -> None:
        """Roll back only regular files owned by this publication, via pinned ``dir_fd``s."""
        if self._rolled_back:
            return
        if self._closed:
            raise OSError(errno.EBADF, "publication handle is already closed")
        first_error: OSError | None = None
        for entry in reversed(self._entries):
            try:
                current = _lstat_at(entry.name, entry.dir_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if first_error is None:
                    first_error = exc
                continue
            if (
                not stat.S_ISREG(current.st_mode)
                or (current.st_dev, current.st_ino) != (entry.st_dev, entry.st_ino)
                or current.st_size != entry.st_size
            ):
                logger.warning(
                    "skipping evidence rollback for substituted entry %s", entry.name
                )
                continue
            try:
                os.unlink(entry.name, dir_fd=entry.dir_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if first_error is None:
                    first_error = exc
        if self._on_rollback is not None:
            try:
                self._on_rollback()
            except OSError as exc:
                if first_error is None:
                    first_error = exc
        self._rolled_back = True
        if first_error is not None:
            raise first_error

    def close(self) -> None:
        """Idempotently close all pinned directory descriptors owned by this handle.

        Marks each descriptor released before calling ``os.close`` so a
        ``BaseException`` raised after the kernel closes it never retries a
        reused FD number, and still attempts every remaining descriptor before
        re-raising the first ``BaseException``.
        """
        if self._closed:
            return
        self._closed = True
        self._entries.clear()
        fds = self._owned_dir_fds
        self._owned_dir_fds = []
        first_exc: BaseException | None = None
        for index, fd in enumerate(fds):
            if fd < 0:
                continue
            fds[index] = -1
            try:
                os.close(fd)
            except OSError:
                continue
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if self._on_close is not None:
            on_close = self._on_close
            self._on_close = None
            try:
                on_close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> PublishedEvidence:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            self.close()


def _close_fds_quietly(fds: list[int]) -> None:
    for fd in dict.fromkeys(fds):
        if fd >= 0:
            with suppress(OSError):
                os.close(fd)


def _register_owned_fd(owned_fds: list[int], fd: int) -> None:
    """Append ``fd`` to ``owned_fds`` if absent (caller owns closing if unregistered)."""
    if fd not in owned_fds:
        owned_fds.append(fd)


def _close_if_unowned(owned_fds: list[int] | None, fd: int) -> None:
    if fd < 0:
        return
    if owned_fds is not None:
        try:
            if fd in owned_fds:
                return
        except BaseException:
            return
    _close_fds_quietly([fd])


def _ensure_dst_dir_fd(
    target_fd: int,
    parent_parts: tuple[str, ...],
    cache: dict[tuple[str, ...], int],
    *,
    mode: int,
    owned_fds: list[int] | None = None,
) -> int:
    if not parent_parts:
        return target_fd
    cached = cache.get(parent_parts)
    if cached is not None:
        return cached
    cur_fd = target_fd
    prefix: tuple[str, ...] = ()
    for part in parent_parts:
        prefix = (*prefix, part)
        existing = cache.get(prefix)
        if existing is not None:
            cur_fd = existing
            continue
        child_fd = -1
        registered = False
        try:
            child_fd = open_or_create_subdir_nofollow(cur_fd, part, mode=mode)
            if owned_fds is not None:
                _register_owned_fd(owned_fds, child_fd)
            cache[prefix] = child_fd
            registered = True
        finally:
            if not registered:
                _close_if_unowned(owned_fds, child_fd)
        cur_fd = child_fd
    return cur_fd


@dataclass(frozen=True, slots=True)
class StagedFile:
    """Verified anonymous ``O_TMPFILE`` regular file staged inside a pinned root."""

    fd: int
    st_dev: int
    st_ino: int
    st_size: int


def _write_all_fd(fd: int, data: bytes | bytearray | memoryview) -> None:
    """Write every byte in ``data`` to ``fd``, handling short writes and EINTR."""
    view = memoryview(data).cast("B")
    total = len(view)
    written = 0
    while written < total:
        try:
            count = os.write(fd, view[written:])
        except InterruptedError:
            continue
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise
        if count <= 0:
            raise OSError(errno.EIO, "short write returned zero bytes")
        written += count


def stage_anonymous_file(
    root_fd: int,
    data: bytes | bytearray | memoryview,
    *,
    mode: int = 0o600,
) -> StagedFile:
    """Create and populate an anonymous ``O_TMPFILE`` inside pinned ``root_fd``.

    ``O_EXCL`` is intentionally omitted because Linux prohibits linking an
    ``O_TMPFILE | O_EXCL`` descriptor; the unlinked inode has no directory
    entry or name and is exclusive by construction until linked by
    :func:`publish_files_at`. Never falls back to named temp files.
    """
    if not anonymous_staging_supported():
        raise OSError(
            errno.ENOTSUP,
            "secure anonymous O_TMPFILE evidence staging is not supported on this platform",
        )
    if root_fd < 0:
        raise OSError(errno.EBADF, "pinned root descriptor is invalid")
    root_info = os.fstat(root_fd)
    if not stat.S_ISDIR(root_info.st_mode):
        raise UnsafeEvidencePathError("pinned root descriptor is not a directory")

    flags = os.O_TMPFILE | os.O_RDWR | os.O_NOFOLLOW
    fd = -1
    transferred = False
    try:
        try:
            fd = os.open(".", flags, mode, dir_fd=root_fd)
        except OSError as exc:
            if exc.errno in {errno.EOPNOTSUPP, errno.ENOTSUP, errno.EISDIR, errno.EINVAL}:
                raise OSError(
                    errno.ENOTSUP,
                    "filesystem does not support anonymous O_TMPFILE evidence staging",
                ) from exc
            raise

        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise UnsafeEvidencePathError("staged anonymous descriptor is not a regular file")
        if before.st_dev != root_info.st_dev:
            raise UnsafeEvidencePathError("staged anonymous descriptor device mismatch")
        if before.st_nlink != 0:
            raise UnsafeEvidencePathError("staged anonymous descriptor must be unlinked")

        view = memoryview(data).cast("B")
        expected_size = len(view)
        _write_all_fd(fd, view)
        os.lseek(fd, 0, os.SEEK_SET)

        after = os.fstat(fd)
        if (
            not stat.S_ISREG(after.st_mode)
            or (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino)
            or after.st_size != expected_size
            or after.st_nlink != 0
        ):
            raise UnsafeEvidencePathError("staged anonymous file identity verification failed")
        staged = StagedFile(
            fd=fd,
            st_dev=after.st_dev,
            st_ino=after.st_ino,
            st_size=after.st_size,
        )
        transferred = True
        return staged
    finally:
        if fd >= 0 and not transferred:
            _close_fds_quietly([fd])


@contextmanager
def open_anonymous_evidence_file(
    root_fd: int,
    data: bytes | bytearray | memoryview,
    *,
    mode: int = 0o600,
) -> Iterator[StagedFile]:
    """Context manager creating and owning an anonymous ``O_TMPFILE`` staged file."""
    staged: StagedFile | None = None
    try:
        staged = stage_anonymous_file(root_fd, data, mode=mode)
        yield staged
    finally:
        if staged is not None:
            _close_fds_quietly([staged.fd])


def verified_proc_fd_path(staged: StagedFile, *, require_unlinked: bool = False) -> str:
    """Return ``/proc/self/fd/<fd>`` after verifying it resolves to ``staged``."""
    if not anonymous_staging_supported():
        raise OSError(
            errno.ENOTSUP,
            "verified /proc/self/fd access is not supported on this platform",
        )
    if staged.fd < 0:
        raise OSError(errno.EBADF, "staged descriptor is closed")
    expected = (staged.st_dev, staged.st_ino)
    fd_stat = os.fstat(staged.fd)
    if (
        not stat.S_ISREG(fd_stat.st_mode)
        or (fd_stat.st_dev, fd_stat.st_ino) != expected
        or fd_stat.st_size != staged.st_size
        or (require_unlinked and fd_stat.st_nlink != 0)
    ):
        raise UnsafeEvidencePathError("staged file descriptor identity mismatch")

    proc_path = f"/proc/self/fd/{staged.fd}"
    link_stat = os.stat(proc_path, follow_symlinks=True)
    if (
        not stat.S_ISREG(link_stat.st_mode)
        or (link_stat.st_dev, link_stat.st_ino) != expected
        or link_stat.st_size != staged.st_size
        or (require_unlinked and link_stat.st_nlink != 0)
    ):
        raise UnsafeEvidencePathError("procfs descriptor link identity mismatch")
    return proc_path


def _pread_all(fd: int, offset: int, length: int) -> bytes:
    """Read up to ``length`` bytes at ``offset`` via ``os.pread``, retrying EINTR."""
    while True:
        try:
            return os.pread(fd, length, offset)
        except InterruptedError:
            continue
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            raise


def _verify_existing_stat(
    info: os.stat_result,
    *,
    expected_dev: int,
    expected_uid: int,
    expected_size: int,
    expected_mode: int = 0o600,
) -> bool:
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_dev == expected_dev
        and info.st_uid == expected_uid
        and stat.S_IMODE(info.st_mode) == expected_mode
        and info.st_nlink == 1
        and info.st_size == expected_size
    )


def _matches_existing_evidence_file(
    dst_dir_fd: int,
    dst_name: str,
    staged: StagedFile,
) -> bool:
    """Safely verify an existing entry inside ``dst_dir_fd`` matches ``staged``.

    Never modifies or unlinks the existing entry. Returns ``False`` on any
    mismatch, unsafe metadata, symlink/FIFO/hardlink, mutation during read, or
    ``OSError``.
    """
    _validate_single_entry_name(dst_name, "file")
    if staged.st_size < 0 or staged.st_size > _BORROW_MAX_BYTES:
        return False
    expected_dev = staged.st_dev
    expected_size = staged.st_size
    expected_uid = os.geteuid()
    existing_fd = -1
    try:
        verified_proc_fd_path(staged, require_unlinked=True)
        existing_fd = os.open(
            dst_name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=dst_dir_fd,
        )
        before = os.fstat(existing_fd)
        if (
            not _verify_existing_stat(
                before,
                expected_dev=expected_dev,
                expected_uid=expected_uid,
                expected_size=expected_size,
            )
            or (before.st_dev, before.st_ino) == (staged.st_dev, staged.st_ino)
        ):
            return False
        before_name = _lstat_at(dst_name, dst_dir_fd)
        if (
            not _verify_existing_stat(
                before_name,
                expected_dev=expected_dev,
                expected_uid=expected_uid,
                expected_size=expected_size,
            )
            or (before_name.st_dev, before_name.st_ino) != (before.st_dev, before.st_ino)
        ):
            return False

        offset = 0
        while offset < expected_size:
            want = min(_CHUNK_SIZE, expected_size - offset)
            existing_chunk = _pread_all(existing_fd, offset, want)
            staged_chunk = _pread_all(staged.fd, offset, want)
            if not existing_chunk or not staged_chunk or existing_chunk != staged_chunk:
                return False
            offset += len(existing_chunk)
        if _pread_all(existing_fd, expected_size, 1) or _pread_all(staged.fd, expected_size, 1):
            return False

        after = os.fstat(existing_fd)
        if (
            not _verify_existing_stat(
                after,
                expected_dev=expected_dev,
                expected_uid=expected_uid,
                expected_size=expected_size,
            )
            or (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino)
            or after.st_mtime_ns != before.st_mtime_ns
            or after.st_ctime_ns != before.st_ctime_ns
        ):
            return False
        after_name = _lstat_at(dst_name, dst_dir_fd)
        if (
            not _verify_existing_stat(
                after_name,
                expected_dev=expected_dev,
                expected_uid=expected_uid,
                expected_size=expected_size,
            )
            or (after_name.st_dev, after_name.st_ino) != (before.st_dev, before.st_ino)
            or after_name.st_mtime_ns != before.st_mtime_ns
            or after_name.st_ctime_ns != before.st_ctime_ns
        ):
            return False
        verified_proc_fd_path(staged, require_unlinked=True)
        return True
    except (OSError, UnsafeEvidencePathError):
        return False
    finally:
        if existing_fd >= 0:
            _close_fds_quietly([existing_fd])


def publish_files_at(
    *,
    root_fd: int,
    run_name: str,
    files: Mapping[str, StagedFile],
    dir_mode: int = 0o750,
    publication: PublishedEvidence | None = None,
    allow_reuse_identical: bool = False,
) -> PublishedEvidence:
    """Publish staged anonymous files relative to pinned ``root_fd`` via ``os.link``.

    Borrows ``root_fd`` and every ``StagedFile.fd`` (never closes them) so the
    caller's ``ExitStack`` retains ownership through transaction completion or
    retries prior to linking. (Once an ``O_TMPFILE`` inode is linked and later
    unlinked, Linux permanently rejects re-linking it with ``ENOENT``; retries
    after rollback must re-stage fresh anonymous files.) Links via
    ``os.link('/proc/self/fd/N', dst, dst_dir_fd=..., follow_symlinks=True)``
    which fails with ``FileExistsError`` rather than overwriting any existing
    entry (including dangling symlinks).

    If ``publication`` is provided, it must be an open handle owned by the
    caller (e.g. ``Repository.append_live_event``): this function populates it
    in place before opening directories or linking and leaves rollback and
    ``close()`` to the caller. If ``publication`` is ``None``, this function
    creates and owns the handle, rolling back only entries published by this
    call in LIFO order and closing every opened destination descriptor on any
    ``BaseException``.

    When ``allow_reuse_identical=True`` (requires a caller-owned ``publication``
    handle, used only for live recovery after confirming an absent receipt), an
    ``EEXIST`` entry is safely verified and borrowed without altering, deleting,
    or enrolling it for rollback. Standalone default (``False``) always rejects
    ``EEXIST``. All opened destination directory descriptors are retained until
    ``PublishedEvidence.close()`` runs. Fails closed with
    ``OSError(errno.ENOTSUP, ...)`` on unsupported platforms without any fallback.
    """
    if not anonymous_staging_supported():
        raise OSError(
            errno.ENOTSUP,
            "secure descriptor-relative anonymous evidence publication is not supported on this platform",
        )
    if allow_reuse_identical and publication is None:
        raise UnsafeEvidencePathError(
            "reusing an existing evidence file requires a caller-owned transaction publication handle"
        )
    if publication is not None:
        if publication.closed:
            raise OSError(errno.EBADF, "publication handle is already closed")
        if publication.rolled_back:
            raise OSError(errno.EBADF, "publication handle is already rolled back")
    _validate_single_entry_name(run_name, "run directory")
    if root_fd < 0:
        raise OSError(errno.EBADF, "pinned root descriptor is invalid")
    root_info = os.fstat(root_fd)
    if not stat.S_ISDIR(root_info.st_mode):
        raise UnsafeEvidencePathError("pinned root descriptor is not a directory")
    if not files:
        return PublishedEvidence([], []) if publication is None else publication

    planned: list[tuple[tuple[str, ...], str, StagedFile]] = []
    seen_inodes: set[tuple[int, int]] = set()
    for relative, staged in files.items():
        parts = validate_relative_evidence_path(relative)
        if not isinstance(staged, StagedFile):
            raise UnsafeEvidencePathError("staged evidence entry must be a StagedFile")
        verified_proc_fd_path(staged, require_unlinked=True)
        identity = (staged.st_dev, staged.st_ino)
        if staged.st_dev != root_info.st_dev:
            raise UnsafeEvidencePathError("staged evidence file device does not match pinned root")
        if identity in seen_inodes:
            raise UnsafeEvidencePathError("duplicate staged evidence inode in publication request")
        seen_inodes.add(identity)
        planned.append((parts[:-1], parts[-1], staged))

    # Construct empty standalone handle before opening any directory FDs, then
    # register every opened FD through the exact same _register_owned_fd path.
    owns_handle = publication is None
    handle = PublishedEvidence([], []) if owns_handle else publication

    dst_dir_fds: dict[tuple[str, ...], int] = {}
    try:
        target_fd = -1
        target_registered = False
        try:
            target_fd = open_or_create_subdir_nofollow(root_fd, run_name, mode=dir_mode)
            _register_owned_fd(handle._owned_dir_fds, target_fd)
            target_registered = True
        finally:
            if not target_registered:
                _close_if_unowned(handle._owned_dir_fds, target_fd)
        for parent_parts, dst_name, staged in planned:
            dst_dir_fd = _ensure_dst_dir_fd(
                target_fd,
                parent_parts,
                dst_dir_fds,
                mode=dir_mode,
                owned_fds=handle._owned_dir_fds,
            )
            proc_path = verified_proc_fd_path(staged, require_unlinked=True)
            expected = (staged.st_dev, staged.st_ino)
            # Pre-register the expected staged identity before os.link so partial
            # rollback cleans up even if a link succeeds and raises immediately
            # (e.g. KeyboardInterrupt) or the post-link _lstat_at raises OSError.
            handle._entries.append(
                PublishedEntry(
                    dir_fd=dst_dir_fd,
                    name=dst_name,
                    st_dev=staged.st_dev,
                    st_ino=staged.st_ino,
                    st_size=staged.st_size,
                )
            )
            try:
                os.link(proc_path, dst_name, dst_dir_fd=dst_dir_fd, follow_symlinks=True)
            except NotImplementedError as exc:
                handle._entries.pop()
                raise OSError(
                    errno.ENOTSUP, "descriptor-relative link is unavailable"
                ) from exc
            except FileExistsError:
                handle._entries.pop()
                if not allow_reuse_identical:
                    raise
                if not _matches_existing_evidence_file(dst_dir_fd, dst_name, staged):
                    raise
                # Borrow the verified existing file without enrolling it for rollback.
                continue
            dst_stat = _lstat_at(dst_name, dst_dir_fd)
            if (
                not stat.S_ISREG(dst_stat.st_mode)
                or (dst_stat.st_dev, dst_stat.st_ino) != expected
                or dst_stat.st_size != staged.st_size
            ):
                handle._entries.pop()
                raise OSError(errno.ELOOP, "published file identity changed during link")

        # Retain all opened destination directory descriptors until handle.close()
        # runs at transaction cleanup (avoids early close / FD-reuse races).
        return handle
    except BaseException:
        if owns_handle:
            try:
                if handle._entries:
                    try:
                        handle.rollback()
                    except OSError:
                        logger.exception("failed to roll back partial evidence publication")
            finally:
                handle.close()
        raise


__all__ = [
    "API_PRIVATE_MEDIA_HEADERS",
    "PRIVATE_MEDIA_HEADERS",
    "PrivateMediaResponse",
    "PublishedEntry",
    "PublishedEvidence",
    "StagedFile",
    "UnsafeEvidencePathError",
    "anonymous_staging_supported",
    "normalize_live_output_path",
    "open_anonymous_evidence_file",
    "open_confined_regular_file",
    "open_dir_nofollow",
    "open_media_file",
    "open_or_create_subdir_nofollow",
    "posix_dir_fd_supported",
    "publish_files_at",
    "stage_anonymous_file",
    "validate_relative_evidence_path",
    "validate_unnormalized_root",
    "verified_proc_fd_path",
]
