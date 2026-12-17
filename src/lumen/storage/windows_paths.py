"""Validate and operate on a pinned Windows file handle."""

from __future__ import annotations

import ctypes
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from ctypes import wintypes
from pathlib import Path


def handle_matches_path(handle: int, path: Path) -> bool:
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    final_path = api.GetFinalPathNameByHandleW
    final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    final_path.restype = wintypes.DWORD
    name = ctypes.create_unicode_buffer(32768)
    size = final_path(handle, name, len(name), 0)
    value = str(path)
    if value.startswith(chr(92) * 2):
        expected = chr(92) * 2 + "?" + chr(92) + "UNC" + chr(92) + value[2:]
    else:
        expected = chr(92) * 2 + "?" + chr(92) + value
    return 0 < size < len(name) and os.path.normcase(name.value) == os.path.normcase(expected)


@contextmanager
def pin_directory_tree(path: Path, *, create: bool) -> Iterator[None]:
    """Keep Windows directory components open without delete sharing during an upload."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = api.CreateFileW
    open_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    open_file.restype = wintypes.HANDLE
    close = api.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    list_directory_and_read_attributes = 0x01 | 0x80
    share_read_write = 3
    open_existing = 3
    backup_semantics = 0x02000000
    open_reparse_point = 0x00200000

    with ExitStack() as handles:
        for directory in (*reversed(path.parents), path):
            try:
                info = directory.lstat()
            except FileNotFoundError:
                if not create or directory.parent == directory:
                    raise
                with suppress(FileExistsError):
                    directory.mkdir(mode=0o700)
                info = directory.lstat()
            if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("uploads directory or ancestor must not be a symlink or reparse point")
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("uploads path component is not a directory")
            handle = open_file(
                str(directory), list_directory_and_read_attributes, share_read_write, None, open_existing,
                backup_semantics | open_reparse_point, None,
            )
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            handles.callback(close, handle)
            if not handle_matches_path(handle, directory):
                raise ValueError("uploads directory or ancestor was replaced")
        yield


def unlink_regular_file(path: Path) -> None:
    """Delete only the verified, non-reparse regular file at the given absolute path."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = api.CreateFileW
    open_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    open_file.restype = wintypes.HANDLE
    close = api.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    info = api.GetFileInformationByHandleEx
    info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    set_info = api.SetFileInformationByHandle
    set_info.argtypes = info.argtypes

    delete_and_read_attributes = 0x10000 | 0x80
    share_all = 7
    open_existing = 3
    open_reparse_point = 0x200000
    handle = open_file(
        str(path), delete_and_read_attributes, share_all, None, open_existing,
        open_reparse_point, None,
    )
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attributes = (wintypes.DWORD * 2)()
        if not info(handle, 9, attributes, ctypes.sizeof(attributes)):
            raise ctypes.WinError(ctypes.get_last_error())
        directory_or_reparse_point = 0x10 | 0x400
        if attributes[0] & directory_or_reparse_point or not handle_matches_path(handle, path):
            raise ValueError("evidence handle is not the requested regular file")
        delete = ctypes.c_ubyte(1)
        if not set_info(handle, 4, ctypes.byref(delete), ctypes.sizeof(delete)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        close(handle)
