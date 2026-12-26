"""Decide who may use the models on this computer: live monitoring, then training, then visitors.

Two mechanisms work together:

* ``gate`` orders starts inside this dashboard process, so two of them cannot slip past each other's
  checks.
* Lock files order separate processes. Each process that holds visitor models keeps a lock until it is
  gone, and the operating system releases the lock even after a crash. Holding every lock therefore
  proves that no visitor model is in memory, whichever program started it.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from time import monotonic, sleep
from typing import IO, Protocol
from weakref import WeakSet

import psutil

from lumen.config import get_settings

#: The largest value of ``LUMEN_GUEST_CAMERAS``. Training waits for all of these.
MAX_GUEST_SLOTS = 4
gate = RLock()


class ResourceBusy(RuntimeError):
    """Something with a higher priority, or a visitor that has not left yet, uses the models."""


class _LiveSession(Protocol):
    running: bool

    def release_idle(self) -> None: ...


_live_sessions: WeakSet[_LiveSession] = WeakSet()


def register_live_session(session: _LiveSession) -> None:
    """Let the shared camera of this dashboard count as live monitoring."""
    _live_sessions.add(session)


def _locks_dir() -> Path:
    return get_settings().effective_output_dir.resolve() / "locks"


def _try_lock(name: str) -> IO[bytes] | None:
    path = _locks_dir() / f"{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _locked_elsewhere(name: str) -> bool:
    handle = _try_lock(name)
    if handle is None:
        return True
    handle.close()
    return False


def looks_locked(name: str) -> bool:
    """Whether another process holds a lock, without taking it for even a moment.

    Trying a lock can make a visitor's own try fail. Work of the lowest rank must not do that, so it only looks.
    """
    path = _locks_dir() / f"{name}.lock"
    try:
        if os.name == "nt":
            # Windows refuses to read a byte that another process has locked.
            with path.open("rb") as handle:
                os.read(handle.fileno(), 1)
            return False
        inode = f":{path.stat().st_ino} "
        return any(inode in line for line in Path("/proc/locks").read_text(encoding="ascii").splitlines())
    except FileNotFoundError:
        return False
    except OSError:
        return True


def hold_shadow_slot() -> IO[bytes] | None:
    """Mark the one model evaluation of the lowest rank. It never keeps anything else from starting."""
    return _try_lock("shadow")


def hold_live_slot() -> IO[bytes] | None:
    """Mark live monitoring as running until this process ends. Never blocks monitoring."""
    for _ in range(10):
        try:
            handle = _try_lock("live")
        except OSError:
            return None
        if handle is not None:
            return handle
        # Another process may be checking the lock at this very moment.
        sleep(0.02)
    return None


def hold_guest_slots(count: int, *, every: bool = False) -> list[IO[bytes]] | None:
    """Take one free visitor place, or all of them. None means another process has them."""
    held: list[IO[bytes]] = []
    for index in range(count):
        handle = _try_lock(f"guest-{index}")
        if handle is not None:
            held.append(handle)
            if not every:
                return held
        elif every:
            break
    if every and len(held) == count:
        return held
    for handle in held:
        handle.close()
    return None


def release_idle_live() -> None:
    """Unload live models that wait for a start nobody has asked for yet."""
    for session in list(_live_sessions):
        session.release_idle()


def live_running() -> bool:
    """Whether live monitoring runs, in this process or another one on this computer."""
    return any(session.running for session in list(_live_sessions)) or _locked_elsewhere("live")


@contextmanager
def training_slot(timeout: float = 25.0) -> Iterator[None]:
    """Keep visitors out for the whole training, after the last one is really gone."""
    if live_running():
        raise ResourceBusy("Live detection is running. Stop it before training.")
    deadline = monotonic() + timeout
    while (held := hold_guest_slots(MAX_GUEST_SLOTS, every=True)) is None:
        if monotonic() >= deadline:
            raise ResourceBusy("A visitor's detection did not stop in time. Try training again.")
        sleep(0.25)
    try:
        yield
    finally:
        for handle in held:
            handle.close()


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
        *((name, ctypes.c_ulonglong) for name in (
            "total", "available", "total_commit", "available_commit",
            "total_virtual", "available_virtual", "available_extended",
        )),
    ]


def free_memory_mb() -> float:
    """Memory a new process can still reserve. Windows counts this including the page file."""
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available_commit / 2**20
    return psutil.virtual_memory().available / 2**20


def gpu_status() -> dict[str, float | str] | None:
    """Memory and load of the first graphics card, or None when they cannot be measured."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            card = pynvml.nvmlDeviceGetHandleByIndex(0)
            memory = pynvml.nvmlDeviceGetMemoryInfo(card)
            name = pynvml.nvmlDeviceGetName(card)
            return {
                "name": name if isinstance(name, str) else name.decode(),
                "free_mb": memory.free / 2**20,
                "total_mb": memory.total / 2**20,
                "load": float(pynvml.nvmlDeviceGetUtilizationRates(card).gpu),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        # The measuring library is optional and fails in many ways without a supported card.
        return None


def missing_memory(memory_mb: int, gpu_mb: int) -> str | None:
    """Say, for administrators, which memory is too short for another set of models."""
    free = free_memory_mb()
    if memory_mb and free < memory_mb:
        return f"Free memory is {free:.0f} MB; a visitor needs {memory_mb} MB."
    card = gpu_status() if gpu_mb else None
    if card is not None and float(card["free_mb"]) < gpu_mb:
        return f"Free graphics memory is {card['free_mb']:.0f} MB; a visitor needs {gpu_mb} MB."
    return None
