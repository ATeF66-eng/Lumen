"""Descriptor-backed secure file opening, streaming, and evidence publication.

Provides low-level filesystem primitives shared by Storage, API, and Dashboard
layers without introducing circular dependencies:

* Component-by-component directory traversal using ``O_DIRECTORY`` and
  ``O_NOFOLLOW`` on POSIX (rejecting user-controlled symlinks and ``..``).
* Handle-verified opening on Windows using ``handle_matches_path`` and
  non-inheritable binary descriptors.
* ``PrivateMediaResponse``: an ASGI response that serves bytes directly from an
  already opened, ``fstat``-verified regular file descriptor without reopening
  mutable filesystem paths and without enabling ``http.response.pathsend``.
* ``publish_files_relative`` / ``PublishedEvidence``: descriptor-relative atomic
  file publication and identity-checked rollback with explicit descriptor
  ownership across database transaction commit/rollback boundaries.

Platform limitations:
* Descriptor-relative live publication requires POSIX ``dir_fd`` primitives
  (``O_DIRECTORY``, ``O_NOFOLLOW``, and ``os.open``/``os.mkdir``/``os.unlink``/
  ``os.lstat``/``os.rename`` in ``os.supports_dir_fd``, plus working
  ``os.replace(..., src_dir_fd=..., dst_dir_fd=...)``). On Windows or any
  platform lacking these primitives, ``publish_files_relative`` fails closed
  with ``OSError(errno.ENOTSUP, ...)`` and never falls back to path-based
  publication.
* POSIX does not offer an atomic ``unlink_if_inode_matches`` syscall, so
  ``PublishedEvidence.rollback()`` performs ``os.lstat(..., dir_fd=...)`` then
  ``os.unlink(..., dir_fd=...)`` against the pinned directory descriptor. That
  eliminates path/symlink redirection, leaving only a theoretical local
  intra-directory swap window inside the pinned directory itself.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import stat
import tempfile
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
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
    _has_user_symlink_component,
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
_HAS_FILE_RESPONSE_OPEN_HOOK = hasattr(FileResponse, "_open_file")


class UnsafeEvidencePathError(ValueError):
    """Raised when an evidence root, directory, or entry violates confinement or symlink rules."""


def _stop_dirs() -> set[Path]:
    tempdir = Path(tempfile.gettempdir())
    return {*_SYSTEM_SYMLINK_STOP_PARENTS, tempdir, tempdir.resolve()}


def validate_unnormalized_root(raw_root: str | Path) -> Path:
    """Validate an absolute directory path without resolving user-controlled symlinks."""
    raw_str = str(raw_root)
    if not raw_str.strip() or "\x00" in raw_str:
        raise UnsafeEvidencePathError("malformed output directory")
    candidate = Path(raw_str)
    if not candidate.is_absolute():
        raise UnsafeEvidencePathError("output directory must be absolute")
    if _has_parent_traversal(candidate):
        raise UnsafeEvidencePathError("output directory must not contain '..' traversal")
    if candidate.is_symlink() or _has_user_symlink_component(candidate):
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

    Note: CPython reports ``os.replace in os.supports_dir_fd`` as ``False`` on
    Linux even when ``os.replace(..., src_dir_fd=..., dst_dir_fd=...)`` works
    via POSIX ``renameat``. We therefore check ``os.rename`` and the remaining
    required functions here and handle ``NotImplementedError`` from
    ``os.replace`` fail-closed at call time.
    """
    if os.name == "nt":
        return False
    if not (hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW")):
        return False
    required = (os.open, os.mkdir, os.unlink, os.lstat, os.rename)
    return all(func in os.supports_dir_fd for func in required)


_POSIX_DIR_FD_SUPPORTED = _detect_posix_dir_fd_support()


def posix_dir_fd_supported() -> bool:
    """Return True when the platform exposes required POSIX ``dir_fd`` primitives."""
    return _POSIX_DIR_FD_SUPPORTED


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
    """Open an absolute directory by walking every component with ``O_DIRECTORY | O_NOFOLLOW``."""
    if not posix_dir_fd_supported():
        raise OSError(errno.ENOTSUP, "descriptor-relative directory operations are unsupported")
    unnormalized = _unnormalized_absolute(directory)
    if _has_parent_traversal(unnormalized):
        raise UnsafeEvidencePathError("directory path must not contain '..' traversal")
    if unnormalized.is_symlink() or _has_user_symlink_component(unnormalized):
        raise UnsafeEvidencePathError("directory or ancestor must not be a symlink")

    stop_dirs = _stop_dirs()
    anchor = Path(unnormalized.anchor or "/")
    remaining_parts: list[str]
    for candidate in (unnormalized, *unnormalized.parents):
        if candidate in stop_dirs and candidate.exists():
            anchor = candidate
            remaining_parts = list(unnormalized.relative_to(anchor).parts)
            break
    else:
        remaining_parts = [
            part for part in unnormalized.parts if part not in {"", unnormalized.anchor}
        ]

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
            os.close(cur_fd)
            cur_fd = child_fd
        return cur_fd
    except BaseException:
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
    commits or rolls back. Calling :meth:`rollback` unlinks only entries whose
    current ``os.lstat(name, dir_fd=dir_fd)`` is still a regular file matching
    the published ``(st_dev, st_ino)``.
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
                current = os.lstat(entry.name, dir_fd=entry.dir_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if first_error is None:
                    first_error = exc
                continue
            if (
                not stat.S_ISREG(current.st_mode)
                or (current.st_dev, current.st_ino) != (entry.st_dev, entry.st_ino)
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
        """Idempotently close all pinned directory descriptors owned by this handle."""
        if self._closed:
            return
        self._closed = True
        self._entries.clear()
        fds = self._owned_dir_fds
        self._owned_dir_fds = []
        for fd in fds:
            if fd >= 0:
                with suppress(OSError):
                    os.close(fd)
        if self._on_close is not None:
            on_close = self._on_close
            self._on_close = None
            on_close()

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


def _ensure_dst_dir_fd(
    target_fd: int,
    parent_parts: tuple[str, ...],
    cache: dict[tuple[str, ...], int],
    *,
    mode: int,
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
        cur_fd = open_or_create_subdir_nofollow(cur_fd, part, mode=mode)
        cache[prefix] = cur_fd
    return cur_fd


def publish_files_relative(
    *,
    root_dir: Path,
    run_name: str,
    staging_dir: Path,
    files: Mapping[str, Path],
    dir_mode: int = 0o750,
) -> PublishedEvidence:
    """Publish staged files using pinned directory descriptors and relative ``os.replace``.

    Fails closed with ``OSError(errno.ENOTSUP, ...)`` on platforms without
    descriptor-relative POSIX operations (including Windows). On partial
    failure, rolls back only entries already published by this call and closes
    every descriptor opened before re-raising the original error.
    """
    if not posix_dir_fd_supported():
        raise OSError(
            errno.ENOTSUP,
            "secure descriptor-relative evidence publication is not supported on this platform",
        )
    _validate_single_entry_name(run_name, "run directory")
    if not files:
        return PublishedEvidence([], [])

    staging_abs = _unnormalized_absolute(staging_dir)
    planned: list[tuple[tuple[str, ...], str, str]] = []
    for relative, source in files.items():
        parts = validate_relative_evidence_path(relative)
        source_abs = _unnormalized_absolute(source)
        if source_abs.parent != staging_abs:
            raise UnsafeEvidencePathError("staged source file must reside inside staging directory")
        src_name = _validate_single_entry_name(source_abs.name, "source file")
        planned.append((parts[:-1], parts[-1], src_name))

    root_fd = open_dir_nofollow(root_dir, create=True, mode=dir_mode)
    target_fd = -1
    src_dir_fd = -1
    dst_dir_fds: dict[tuple[str, ...], int] = {}
    entries: list[PublishedEntry] = []
    try:
        target_fd = open_or_create_subdir_nofollow(root_fd, run_name, mode=dir_mode)
        os.close(root_fd)
        root_fd = -1
        src_dir_fd = open_dir_nofollow(staging_abs, create=False)

        for parent_parts, dst_name, src_name in planned:
            dst_dir_fd = _ensure_dst_dir_fd(target_fd, parent_parts, dst_dir_fds, mode=dir_mode)
            src_fd = os.open(
                src_name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=src_dir_fd
            )
            try:
                src_stat = os.fstat(src_fd)
            finally:
                os.close(src_fd)
            if not stat.S_ISREG(src_stat.st_mode):
                raise UnsafeEvidencePathError("staged source entry must be a regular file")
            expected = (src_stat.st_dev, src_stat.st_ino)
            try:
                os.replace(src_name, dst_name, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            except NotImplementedError as exc:
                raise OSError(
                    errno.ENOTSUP, "descriptor-relative replace is unavailable"
                ) from exc
            dst_stat = os.lstat(dst_name, dir_fd=dst_dir_fd)
            if (
                not stat.S_ISREG(dst_stat.st_mode)
                or (dst_stat.st_dev, dst_stat.st_ino) != expected
            ):
                raise OSError(errno.ELOOP, "published file identity changed during rename")
            entries.append(
                PublishedEntry(
                    dir_fd=dst_dir_fd,
                    name=dst_name,
                    st_dev=dst_stat.st_dev,
                    st_ino=dst_stat.st_ino,
                    st_size=dst_stat.st_size,
                )
            )
    except BaseException:
        try:
            if entries:
                partial_handle = PublishedEvidence(entries, [])
                try:
                    partial_handle.rollback()
                except OSError:
                    logger.exception("failed to roll back partial evidence publication")
        finally:
            _close_fds_quietly([root_fd, target_fd, src_dir_fd, *dst_dir_fds.values()])
        raise

    # Retain only destination directory descriptors referenced by published entries.
    retained_set = {entry.dir_fd for entry in entries}
    retained_fds = [fd for fd in dst_dir_fds.values() if fd in retained_set]
    unused_fds = [fd for fd in dst_dir_fds.values() if fd not in retained_set]
    if target_fd in retained_set:
        retained_fds.append(target_fd)
    else:
        unused_fds.append(target_fd)
    unused_fds.extend([root_fd, src_dir_fd])
    _close_fds_quietly(unused_fds)
    return PublishedEvidence(entries, retained_fds)


__all__ = [
    "API_PRIVATE_MEDIA_HEADERS",
    "PRIVATE_MEDIA_HEADERS",
    "PrivateMediaResponse",
    "PublishedEntry",
    "PublishedEvidence",
    "UnsafeEvidencePathError",
    "open_confined_regular_file",
    "open_dir_nofollow",
    "open_media_file",
    "open_or_create_subdir_nofollow",
    "posix_dir_fd_supported",
    "publish_files_relative",
    "validate_relative_evidence_path",
    "validate_unnormalized_root",
]
