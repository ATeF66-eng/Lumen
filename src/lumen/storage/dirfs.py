"""File operations relative to an already opened directory, without following links.

On POSIX these are the ``dir_fd`` calls of :mod:`os`. Windows has no ``dir_fd``, so a directory is
opened as a handle that does not share deletion: until it is closed, neither the directory nor any of
its parents can be renamed, removed, or replaced. Paths built from that handle therefore keep
pointing at the verified directory.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
from pathlib import Path

WINDOWS = sys.platform == "win32"

if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _FILE_LIST_DIRECTORY = 0x0001
    _FILE_READ_ATTRIBUTES = 0x0080
    _FILE_SHARE_READ_WRITE = 0x0001 | 0x0002
    _OPEN_EXISTING = 3
    _BACKUP_SEMANTICS_NO_REPARSE = 0x02000000 | 0x00200000
    _INVALID_HANDLE = ctypes.c_void_p(-1).value

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.GetFinalPathNameByHandleW.argtypes = (
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
    )
    _kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD

    def _is_link(st: os.stat_result) -> bool:
        """Include junctions and mount points, which are not reported as symbolic links."""
        return bool(st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)

    def _path_in(name: str | Path, dir_fd: int | None) -> str:
        if dir_fd is None:
            return str(name)
        if Path(name).name != str(name) or ":" in str(name):
            raise OSError(errno.EINVAL, "expected a plain entry name", str(name))
        handle = msvcrt.get_osfhandle(dir_fd)
        buffer = ctypes.create_unicode_buffer(32768)
        if not _kernel32.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0):
            raise ctypes.WinError(ctypes.get_last_error())
        return os.path.join(buffer.value, str(name))

    def _open_dir_windows(path: str) -> int:
        handle = _kernel32.CreateFileW(
            path, _FILE_LIST_DIRECTORY | _FILE_READ_ATTRIBUTES, _FILE_SHARE_READ_WRITE, None,
            _OPEN_EXISTING, _BACKUP_SEMANTICS_NO_REPARSE, None,
        )
        if handle in (None, _INVALID_HANDLE):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY)
        except OSError:
            _kernel32.CloseHandle(handle)
            raise
        st = os.fstat(fd)
        if _is_link(st) or not stat.S_ISDIR(st.st_mode):
            os.close(fd)
            code = errno.ELOOP if _is_link(st) else errno.ENOTDIR
            raise OSError(code, os.strerror(code), path)
        return fd

    def _open_file_windows(path: str, flags: int, mode: int) -> int:
        try:
            before = os.lstat(path)
        except FileNotFoundError:
            before = None
        if before is not None and _is_link(before):
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), path)
        fd = os.open(path, flags | os.O_BINARY | os.O_NOINHERIT, mode)
        try:
            after = os.lstat(path)
            opened = os.fstat(fd)
        except OSError:
            os.close(fd)
            raise
        if _is_link(after) or (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino):
            os.close(fd)
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), path)
        return fd


def open_dir(name: str | Path, *, dir_fd: int | None = None) -> int:
    """Open a directory for use as ``dir_fd``. Links raise ``ELOOP``."""
    if sys.platform == "win32":
        return _open_dir_windows(_path_in(name, dir_fd))
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)


def open_file(name: str, flags: int, mode: int = 0o777, *, dir_fd: int) -> int:
    """Open one entry of ``dir_fd`` without following a link at that name."""
    if sys.platform == "win32":
        return _open_file_windows(_path_in(name, dir_fd), flags, mode)
    return os.open(name, flags | os.O_NOFOLLOW, mode, dir_fd=dir_fd)


def lstat(name: str, *, dir_fd: int) -> os.stat_result:
    """Return the status of one entry, not of a link's target."""
    if sys.platform == "win32":
        return os.lstat(_path_in(name, dir_fd))
    return os.lstat(name, dir_fd=dir_fd)


def mkdir(name: str, mode: int = 0o777, *, dir_fd: int) -> None:
    """Create a directory inside ``dir_fd``."""
    if sys.platform == "win32":
        os.mkdir(_path_in(name, dir_fd), mode)
    else:
        os.mkdir(name, mode, dir_fd=dir_fd)


def unlink(name: str, *, dir_fd: int) -> None:
    """Remove a file inside ``dir_fd``."""
    if sys.platform == "win32":
        os.unlink(_path_in(name, dir_fd))
    else:
        os.unlink(name, dir_fd=dir_fd)


def rmdir(name: str, *, dir_fd: int) -> None:
    """Remove an empty directory inside ``dir_fd``."""
    if sys.platform == "win32":
        os.rmdir(_path_in(name, dir_fd))
    else:
        os.rmdir(name, dir_fd=dir_fd)


def replace(source: str, target: str, *, dir_fd: int) -> None:
    """Atomically rename within ``dir_fd``, replacing the target."""
    if sys.platform == "win32":
        os.replace(_path_in(source, dir_fd), _path_in(target, dir_fd))
    else:
        os.replace(source, target, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)


def link(source: str, target: str, *, dir_fd: int) -> None:
    """Create a hard link within ``dir_fd``; an existing target raises ``FileExistsError``."""
    if sys.platform == "win32":
        os.link(_path_in(source, dir_fd), _path_in(target, dir_fd))
    else:
        os.link(source, target, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
