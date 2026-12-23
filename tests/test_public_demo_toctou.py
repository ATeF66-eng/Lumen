"""Focused regression tests for Finding 02 V2 security architecture and lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import text

import lumen.dashboard.runtime as dashboard_runtime
import lumen.demo.public as public_demo
from lumen.config import Settings
from lumen.demo.public import (
    PUBLIC_DEMO_CAMERA_COUNT,
    PUBLIC_DEMO_DB_OWNER_TABLE,
    PublicDemoError,
    ensure_public_demo,
    open_verified_public_repository,
    public_demo_is_ready,
    validate_public_demo_session,
)
from lumen.demo.seed import DemoError, DemoManifest, seed_demo_manifest, validate_demo_id
from lumen.storage import ReadOnlyError


def _public_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "demo_mode": "public",
        "demo_auto_seed": True,
        "demo_output_dir": tmp_path / "demo_public",
        "database_url": f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        "output_dir": tmp_path / "operational_outputs",
    }
    base.update(overrides)
    return Settings(**base)


def _open_fd_set() -> set[int]:
    proc_fd = Path("/proc/self/fd")
    if not proc_fd.is_dir():
        pytest.skip("Linux /proc/self/fd is required for exact fd leak checks")
    return {int(name) for name in os.listdir(proc_fd) if name.isdigit()}


def _write_custom_manifest(tmp_path: Path, demo_id: str) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    base_yaml = (repo_root / "demo" / "demo.yaml").read_text(encoding="utf-8")
    updated_yaml = base_yaml.replace('demo_id: "demo-site-v1"', f'demo_id: "{demo_id}"', 1)
    manifest_path = tmp_path / f"manifest_{demo_id}.yaml"
    manifest_path.write_text(updated_yaml, encoding="utf-8")
    return manifest_path


def _install_sqlite_execution_tracker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    forbidden_paths: set[Path],
    wrap_connect: Any | None = None,
) -> tuple[list[tuple[str, str]], list[sqlite3.Connection]]:
    """Instrument ``sqlite3.connect`` to record every SQL statement and target DB file."""
    real_connect = sqlite3.connect
    forbidden_resolved = {p.resolve() for p in forbidden_paths}
    forbidden_traces: list[tuple[str, str]] = []
    opened_conns: list[sqlite3.Connection] = []

    def tracked_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = wrap_connect(real_connect, *args, **kwargs) if wrap_connect else real_connect(*args, **kwargs)
        opened_conns.append(conn)
        target_arg = str(args[0]) if args else ""

        def _trace(sql: str) -> None:
            try:
                db_rows = conn.execute("PRAGMA database_list").fetchall()
            except sqlite3.Error:
                db_rows = []
            for _seq, _name, db_file in db_rows:
                if db_file:
                    resolved = Path(db_file).resolve()
                    if resolved in forbidden_resolved:
                        forbidden_traces.append((str(resolved), sql))
                        return
            for fpath in forbidden_resolved:
                if fpath.name in target_arg and str(fpath) in target_arg:
                    forbidden_traces.append((target_arg, sql))

        conn.set_trace_callback(_trace)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)
    return forbidden_traces, opened_conns


# ---------------------------------------------------------------------------
# 1. Database entry replacement & 2. Symlinked database entry
# ---------------------------------------------------------------------------


def test_database_entry_replacement_before_open_and_around_connect_never_queries_attacker_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attacker DB (even with forged ownership rows) can never be queried."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    marker = public_demo._read_ownership_marker(paths)
    assert marker is not None

    status, identity = public_demo._verify_database_ownership_with_identity(
        paths,
        marker,
        expected_demo_id="demo-site-v1",
    )
    assert status == "verified"

    clone_db = tmp_path / "clone.db"
    shutil.copy2(paths.database_path, clone_db)
    with sqlite3.connect(clone_db) as conn:
        conn.execute("CREATE TABLE attacker_marker (tag TEXT)")
        conn.execute("INSERT INTO attacker_marker VALUES ('forged')")
        conn.commit()
    conn.close()
    clone_sha = hashlib.sha256(clone_db.read_bytes()).hexdigest()

    good_backup = tmp_path / "good_backup.db"
    shutil.copy2(paths.database_path, good_backup)

    # Case A: Swap-and-swap-back around sqlite3.connect during read-only open.
    # Because read-only DELETE-mode opens deserialize from the O_NOFOLLOW FD into :memory:,
    # sqlite3.connect never touches clone_db and zero SQL runs against clone_db.
    def _swap_around_connect(real_connect: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        target = str(args[0]) if args else ""
        if paths.database_path.name in target:
            os.replace(paths.database_path, good_backup)
            shutil.copy2(clone_db, paths.database_path)
            conn = real_connect(*args, **kwargs)
            os.replace(good_backup, paths.database_path)
            return conn
        return real_connect(*args, **kwargs)

    forbidden_traces, opened_conns = _install_sqlite_execution_tracker(
        monkeypatch,
        forbidden_paths={clone_db},
        wrap_connect=_swap_around_connect,
    )
    repo = public_demo._open_verified_public_repository(
        paths,
        marker,
        read_only=True,
        expected_demo_id="demo-site-v1",
        expected_identity=identity,
    )
    try:
        with repo.database.session() as session:
            attacker_tables = session.execute(
                text("SELECT name FROM sqlite_master WHERE name='attacker_marker'")
            ).fetchall()
        assert attacker_tables == []
        assert len(repo.list_runs(limit=10)) == PUBLIC_DEMO_CAMERA_COUNT
    finally:
        repo.dispose()
    assert forbidden_traces == []
    assert hashlib.sha256(clone_db.read_bytes()).hexdigest() == clone_sha

    # Case B: Swap between os.open (O_NOFOLLOW) and os.read / lstat inside read-only open.
    orig_read_all = public_demo._read_all_from_fd

    def _swap_during_read(fd: int, *, initial_stat: os.stat_result, **kwargs: Any) -> bytes:
        data = orig_read_all(fd, initial_stat=initial_stat, **kwargs)
        if os.name == "nt":
            # Windows refuses to move a file that is open, so the swap itself is impossible.
            with pytest.raises(PermissionError):
                os.replace(paths.database_path, good_backup)
            return data
        os.replace(paths.database_path, good_backup)
        shutil.copy2(clone_db, paths.database_path)
        return data

    monkeypatch.setattr(public_demo, "_read_all_from_fd", _swap_during_read)
    swap_refused = os.name == "nt"
    with nullcontext() if swap_refused else pytest.raises(PublicDemoError, match="replaced"):
        repo = public_demo._open_verified_public_repository(
            paths,
            marker,
            read_only=True,
            expected_demo_id="demo-site-v1",
            expected_identity=identity,
        )
        assert len(repo.list_runs(limit=10)) == PUBLIC_DEMO_CAMERA_COUNT
        repo.dispose()
    assert forbidden_traces == []
    monkeypatch.setattr(public_demo, "_read_all_from_fd", orig_read_all)

    # Case C: Replacement on disk before connect (even with cloned ownership rows) fails closed.
    os.replace(clone_db, paths.database_path)
    with pytest.raises(PublicDemoError, match="replaced"):
        public_demo._open_verified_public_repository(
            paths,
            marker,
            read_only=True,
            expected_demo_id="demo-site-v1",
            expected_identity=identity,
        )
    assert forbidden_traces == []


def test_symlinked_database_entry_and_swap_fails_closed_without_executing_sql(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symlinked database entries fail closed across verify, open, and readiness checks."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    marker = public_demo._read_ownership_marker(paths)
    assert marker is not None
    _, identity = public_demo._verify_database_ownership_with_identity(
        paths,
        marker,
        expected_demo_id="demo-site-v1",
    )

    victim = tmp_path / "victim_ops.db"
    with sqlite3.connect(victim) as conn:
        conn.execute("CREATE TABLE ops (secret TEXT)")
        conn.execute("INSERT INTO ops VALUES ('keep')")
        conn.commit()
    victim_sha = hashlib.sha256(victim.read_bytes()).hexdigest()

    forbidden_traces, _ = _install_sqlite_execution_tracker(
        monkeypatch,
        forbidden_paths={victim},
    )

    # 1. Replace DB with symlink before open_verified_public_repository / public_demo_is_ready.
    paths.database_path.unlink()
    paths.database_path.symlink_to(victim)
    assert public_demo_is_ready(settings) is False
    with pytest.raises(PublicDemoError, match="symlink"):
        open_verified_public_repository(settings, read_only=True)
    with pytest.raises(PublicDemoError, match="symlink"):
        public_demo._open_verified_public_repository(
            paths,
            marker,
            read_only=False,
            expected_demo_id="demo-site-v1",
            expected_identity=identity,
        )
    assert forbidden_traces == []
    assert hashlib.sha256(victim.read_bytes()).hexdigest() == victim_sha


# ---------------------------------------------------------------------------
# 3. Parent directory symlink / replacement & 4. Rename-aside replacement
# ---------------------------------------------------------------------------


def test_parent_directory_symlink_and_custom_db_parent_symlink_rejected(
    tmp_path: Path,
) -> None:
    """Symlinks in output_dir or custom demo_database_url parent directories fail closed."""
    real_dir = tmp_path / "real_parent"
    real_dir.mkdir(mode=0o700)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)

    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(tmp_path, demo_output_dir=sym_parent / "demo_public")

    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(
            tmp_path,
            demo_database_url=f"sqlite:///{(sym_parent / 'custom.db').as_posix()}",
        )

    # Also test direct open_verified_public_repository call with a symlinked parent dir.
    victim_db = real_dir / "victim.db"
    with sqlite3.connect(victim_db) as conn:
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.commit()
    with pytest.raises(PublicDemoError, match="symlink"):
        open_verified_public_repository(
            output_dir=tmp_path / "demo_public",
            database_url=f"sqlite:///{(sym_parent / 'victim.db').as_posix()}",
            read_only=True,
        )


def test_rename_aside_replacement_of_parent_directory_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rename-aside replacement of database parent directory during open fails closed."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    marker = public_demo._read_ownership_marker(paths)
    assert marker is not None
    _, identity = public_demo._verify_database_ownership_with_identity(
        paths,
        marker,
        expected_demo_id="demo-site-v1",
    )

    # Prepare an attacker-controlled directory with a cloned DB at the same leaf name.
    attacker_dir = tmp_path / "attacker_dir"
    attacker_dir.mkdir(mode=0o700)
    attacker_db = attacker_dir / paths.database_path.name
    shutil.copy2(paths.database_path, attacker_db)
    with sqlite3.connect(attacker_db) as conn:
        conn.execute("CREATE TABLE attacker_marker (tag TEXT)")
        conn.commit()

    forbidden_traces, _ = _install_sqlite_execution_tracker(
        monkeypatch,
        forbidden_paths={attacker_db},
    )

    # Simulate rename-aside of database parent directory right after initial _open_dir_nofollow.
    orig_verify_dir = public_demo._verify_dir_fd_matches_path
    aside_dir = tmp_path / "aside_dir"
    raced = {"done": False}

    def _rename_aside_on_second_check(dir_fd: int, directory: Path, **kwargs: Any) -> tuple[int, int]:
        res = orig_verify_dir(dir_fd, directory, **kwargs)
        if directory == paths.database_path.parent and not raced["done"]:
            raced["done"] = True
            if os.name == "nt":
                # Windows refuses to move a directory that is held open.
                with pytest.raises(PermissionError):
                    os.rename(paths.output_dir, aside_dir)
                return res
            os.rename(paths.output_dir, aside_dir)
            os.rename(attacker_dir, paths.output_dir)
        return res

    monkeypatch.setattr(public_demo, "_verify_dir_fd_matches_path", _rename_aside_on_second_check)
    try:
        refused = os.name == "nt"
        with nullcontext() if refused else pytest.raises(PublicDemoError, match="changed"):
            repo = public_demo._open_verified_public_repository(
                paths,
                marker,
                read_only=True,
                expected_demo_id="demo-site-v1",
                expected_identity=identity,
            )
            repo.dispose()
        assert raced["done"]
    finally:
        if aside_dir.exists():
            if paths.output_dir.exists():
                os.rename(paths.output_dir, attacker_dir)
            os.rename(aside_dir, paths.output_dir)
    assert forbidden_traces == []


# ---------------------------------------------------------------------------
# 5. Concurrent operations & descriptor reuse
# ---------------------------------------------------------------------------


def test_concurrent_unrelated_fd_opens_and_pooled_connections_remain_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent unrelated FD opens/closes never break or bypass verified connections."""
    import threading

    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    decoy_file = tmp_path / "decoy.txt"
    decoy_file.write_text("decoy", encoding="utf-8")
    stop = threading.Event()
    errors: list[BaseException] = []

    def _churn_fds() -> None:
        try:
            while not stop.is_set():
                fd = os.open(decoy_file, os.O_RDONLY)
                os.close(fd)
        except BaseException as exc:
            errors.append(exc)

    churn_thread = threading.Thread(target=_churn_fds, daemon=True)
    churn_thread.start()
    try:
        repo = open_verified_public_repository(settings, read_only=True)
        try:
            with (
                repo.database.engine.connect() as conn1,
                repo.database.engine.connect() as conn2,
            ):
                assert (
                    conn1.execute(text("SELECT COUNT(*) FROM runs")).scalar_one()
                    == PUBLIC_DEMO_CAMERA_COUNT
                )
                assert (
                    conn2.execute(text("SELECT COUNT(*) FROM runs")).scalar_one()
                    == PUBLIC_DEMO_CAMERA_COUNT
                )

            with pytest.raises(ReadOnlyError):
                repo.clear_all()

            clone = tmp_path / "pool_clone.db"
            shutil.copy2(paths.database_path, clone)
            with sqlite3.connect(clone) as c:
                c.execute("CREATE TABLE attacker_marker (tag TEXT)")
                c.commit()
            c.close()
            forbidden_traces, _ = _install_sqlite_execution_tracker(
                monkeypatch,
                forbidden_paths={clone},
            )
            with (
                repo.database.engine.connect() as conn1,
                repo.database.engine.connect() as conn2,
            ):
                assert conn2.execute(text("SELECT 1")).scalar_one() == 1
                os.replace(clone, paths.database_path)
                with pytest.raises(PublicDemoError, match="replaced"):
                    repo.database.engine.connect()
                assert conn1.execute(text("SELECT 1")).scalar_one() == 1
            assert forbidden_traces == []
        finally:
            repo.dispose()
    finally:
        stop.set()
        churn_thread.join(timeout=5)
    assert errors == []


# ---------------------------------------------------------------------------
# 6. FIFO, socket, and device entries (FIFO tested in strict-timeout subprocess)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_kind", ["db_fifo", "wal_fifo"])
def test_fifo_database_or_sidecar_fails_closed_in_subprocess_without_blocking(
    tmp_path: Path,
    target_kind: str,
) -> None:
    """FIFOs at the DB or sidecar path must fail closed immediately without blocking."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo is required to test POSIX FIFO rejection")

    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    if target_kind == "db_fifo":
        paths.database_path.unlink()
        os.mkfifo(paths.database_path)
    else:
        wal_path = Path(f"{paths.database_path}-wal")
        wal_path.unlink(missing_ok=True)
        os.mkfifo(wal_path)

    script = "\n".join(
        [
            "import json",
            "from pathlib import Path",
            "from lumen.config import Settings",
            "from lumen.demo.public import PublicDemoError, open_verified_public_repository, public_demo_is_ready",
            f"s = Settings(demo_mode='public', demo_auto_seed=True, demo_output_dir=Path({str(paths.output_dir)!r}), database_url={settings.database_url!r}, output_dir=Path({str(settings.output_dir)!r}))",
            "ready = public_demo_is_ready(s)",
            "err = None",
            "try:",
            "    open_verified_public_repository(s, read_only=True)",
            "except PublicDemoError as exc:",
            "    err = str(exc)",
            "print(json.dumps({'ready': ready, 'err': err}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload["ready"] is False
    assert payload["err"] is not None
    assert "regular file" in payload["err"]


def test_socket_directory_and_device_entries_rejected_before_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unix sockets, directories, and character/block devices are rejected before os.open."""
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("AF_UNIX sockets required for socket entry test")

    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    # 1. Directory at DB path.
    paths.database_path.unlink()
    paths.database_path.mkdir()
    with pytest.raises(PublicDemoError, match="directory|regular file"):
        open_verified_public_repository(settings, read_only=True)
    paths.database_path.rmdir()

    # 2. Unix domain socket at DB path.
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(str(paths.database_path))
        with pytest.raises(PublicDemoError, match="regular file"):
            open_verified_public_repository(settings, read_only=True)
    finally:
        sock.close()
        paths.database_path.unlink(missing_ok=True)

    # 3. Simulated character & block devices (mknod requires CAP_MKNOD on Linux);
    # verify os.open is NEVER called when lstat reports S_ISCHR or S_ISBLK.
    paths.database_path.write_bytes(b"placeholder")
    orig_lstat = os.lstat
    orig_open = os.open
    opened_names: list[str] = []

    def _track_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        opened_names.append(str(path))
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _track_open)

    for dev_mode in (stat.S_IFCHR | 0o600, stat.S_IFBLK | 0o600):
        def _fake_dev_lstat(path: Any, *, dir_fd: int | None = None, _mode: int = dev_mode) -> os.stat_result:
            st = orig_lstat(path, dir_fd=dir_fd)
            if str(path) == paths.database_path.name and dir_fd is not None:
                vals = list(st)
                vals[0] = _mode
                return os.stat_result(vals)
            return st

        monkeypatch.setattr(os, "lstat", _fake_dev_lstat)
        opened_names.clear()
        with pytest.raises(PublicDemoError, match="regular file"):
            open_verified_public_repository(settings, read_only=True)
        assert paths.database_path.name not in opened_names


# ---------------------------------------------------------------------------
# 7. Unsafe parent/ancestor permissions & 8. Safe trusted system-root ancestry
# ---------------------------------------------------------------------------


def test_unsafe_parent_and_ancestor_permissions_and_ownership_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Group/world-writable directories, non-root sticky dirs, and foreign owners fail closed."""
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("POSIX non-root UID required for chmod write-permission rejection checks")

    # 1. World-writable (0o777) and group-writable (0o775) DB parent directory.
    for bad_mode in (0o777, 0o775, 0o1777):
        case_dir = tmp_path / f"bad_leaf_{oct(bad_mode)}"
        case_dir.mkdir(mode=0o700)
        case_dir.chmod(bad_mode)
        try:
            s = _public_settings(tmp_path / f"s_{oct(bad_mode)}", demo_output_dir=case_dir)
            with pytest.raises(PublicDemoError, match="permissions"):
                ensure_public_demo(s)
        finally:
            case_dir.chmod(0o700)

    # 2. Group/world-writable intermediate ancestor (non-sticky or non-root sticky).
    for anc_mode in (0o777, 0o775, 0o1777):
        anc_dir = tmp_path / f"bad_anc_{oct(anc_mode)}"
        anc_dir.mkdir(mode=0o700)
        leaf_dir = anc_dir / "leaf"
        leaf_dir.mkdir(mode=0o700)
        anc_dir.chmod(anc_mode)
        try:
            s = _public_settings(tmp_path / f"anc_{oct(anc_mode)}", demo_output_dir=leaf_dir)
            with pytest.raises(PublicDemoError, match="permissions"):
                ensure_public_demo(s)
        finally:
            anc_dir.chmod(0o700)

    # 3. Group/world-writable DB file itself is rejected.
    s_file = _public_settings(tmp_path / "bad_db_file")
    ensure_public_demo(s_file)
    s_file.public_demo_paths.database_path.chmod(0o664)
    try:
        assert public_demo_is_ready(s_file) is False
        with pytest.raises(PublicDemoError, match="permissions"):
            open_verified_public_repository(s_file, read_only=True)
    finally:
        s_file.public_demo_paths.database_path.chmod(0o600)

    # 4. Foreign UID owner on leaf or ancestor is rejected.
    real_fstat = os.fstat
    fake_uid = os.geteuid() + 1

    def _foreign_owner_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            vals = list(st)
            vals[4] = fake_uid
            return os.stat_result(vals)
        return st

    monkeypatch.setattr(os, "fstat", _foreign_owner_fstat)
    with pytest.raises(PublicDemoError, match="owner"):
        open_verified_public_repository(s_file, read_only=True)


def test_trusted_root_owned_ancestors_and_sticky_tmp_child_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner-private directories directly under sticky /tmp and root-owned non-writable ancestors succeed."""
    if not hasattr(os, "geteuid"):
        pytest.skip("POSIX UID/mode semantics required")

    # 1. Direct owner-private child under system sticky /tmp.
    tmp_root = Path(tempfile.gettempdir())
    if not tmp_root.exists() or os.lstat(tmp_root).st_uid != 0:
        pytest.skip("Root-owned system tempdir required to verify sticky /tmp child rule")
    leaf = tmp_root / f"lumen-sticky-child-{uuid4().hex[:10]}"
    try:
        s = _public_settings(tmp_path, demo_output_dir=leaf)
        res = ensure_public_demo(s)
        assert res.seeded is True
        assert public_demo_is_ready(s) is True
    finally:
        shutil.rmtree(leaf, ignore_errors=True)

    # 2. Simulated root-owned (uid 0, 0o755) intermediate ancestor above pre-created owner-private (0o700) leaf.
    anc = tmp_path / "root_like_anc"
    anc.mkdir(mode=0o755)
    anc.chmod(0o755)
    private_leaf = anc / "owner_leaf"
    private_leaf.mkdir(mode=0o700)
    anc_stat = os.lstat(anc)
    anc_id = (anc_stat.st_dev, anc_stat.st_ino)
    real_fstat = os.fstat

    def _root_ancestor_fstat(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if (st.st_dev, st.st_ino) == anc_id:
            vals = list(st)
            vals[4] = 0
            return os.stat_result(vals)
        return st

    monkeypatch.setattr(os, "fstat", _root_ancestor_fstat)
    s2 = _public_settings(tmp_path / "root_case", demo_output_dir=private_leaf)
    res2 = ensure_public_demo(s2)
    assert res2.seeded is True
    assert public_demo_is_ready(s2) is True


# ---------------------------------------------------------------------------
# 9. Custom database URL paths
# ---------------------------------------------------------------------------


def test_custom_database_url_enforces_confinement_and_never_silently_rewrites(
    tmp_path: Path,
) -> None:
    """Custom LUMEN_DEMO_DATABASE_URL uses exact confinement policy and fails closed."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("POSIX non-root UID required for chmod write-permission checks")

    unsafe_parent = tmp_path / "unsafe_custom_parent"
    unsafe_parent.mkdir(mode=0o700)
    unsafe_parent.chmod(0o777)
    custom_db = unsafe_parent / "nested" / "custom.sqlite"
    try:
        settings = _public_settings(
            tmp_path / "demo_out",
            demo_database_url=f"sqlite:///{custom_db.as_posix()}",
        )
        if hasattr(os, "geteuid"):  # Windows has no group/world permission bits to reject.
            with pytest.raises(PublicDemoError, match="permissions"):
                ensure_public_demo(settings)
            # Never silently falls back to default internal DB path.
            assert not (settings.public_demo_paths.output_dir / "lumen_demo.db").exists()
            assert not custom_db.exists()
    finally:
        unsafe_parent.chmod(0o700)

    # Safe owner-private custom DB directory works end-to-end.
    safe_parent = tmp_path / "safe_custom_parent"
    safe_parent.mkdir(mode=0o700)
    safe_db = safe_parent / "custom_demo.sqlite"
    safe_settings = _public_settings(
        tmp_path / "demo_out_ok",
        demo_database_url=f"sqlite:///{safe_db.as_posix()}",
    )
    result = ensure_public_demo(safe_settings)
    assert result.seeded is True
    assert safe_db.is_file()
    assert not (safe_settings.public_demo_paths.output_dir / "lumen_demo.db").exists()


# ---------------------------------------------------------------------------
# 10. Hot rollback journal & 11. Immutable WAL stale snapshot scenario
# ---------------------------------------------------------------------------


def test_hot_rollback_journal_fails_closed_without_ignoring_or_mutating(
    tmp_path: Path,
) -> None:
    """A hot -journal file must fail closed on read-only open without reading torn pages."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    journal_path = Path(f"{paths.database_path}-journal")
    # Write a synthetic hot rollback journal header and payload.
    journal_path.write_bytes(b"\xd9\xd5\x05\xf9\x20\xa1\x63\xd7" + b"\x00" * 504)
    db_sha = hashlib.sha256(paths.database_path.read_bytes()).hexdigest()
    journal_sha = hashlib.sha256(journal_path.read_bytes()).hexdigest()

    assert public_demo_is_ready(settings) is False
    with pytest.raises(PublicDemoError, match="rollback journal"):
        open_verified_public_repository(settings, read_only=True)

    assert hashlib.sha256(paths.database_path.read_bytes()).hexdigest() == db_sha
    assert hashlib.sha256(journal_path.read_bytes()).hexdigest() == journal_sha


def test_finalized_db_is_delete_mode_and_wal_without_shm_fails_closed_no_immutable_stale_read(
    tmp_path: Path,
) -> None:
    """ensure_public_demo finalizes to DELETE mode; cleanly-closed WAL DBs never use immutable=1."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    # 1. Finalized DB must be in DELETE mode with zero sidecars and header version (1, 1).
    assert not Path(f"{paths.database_path}-wal").exists()
    assert not Path(f"{paths.database_path}-shm").exists()
    assert not Path(f"{paths.database_path}-journal").exists()
    header = paths.database_path.read_bytes()[:100]
    assert (header[18], header[19]) == (1, 1)

    # 2. Switch DB to WAL mode, write row 1, close cleanly (no -wal/-shm on disk).
    writer = sqlite3.connect(paths.database_path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE wal_probe (val TEXT NOT NULL)")
    writer.execute("INSERT INTO wal_probe VALUES ('row-1')")
    writer.commit()
    writer.close()
    assert not Path(f"{paths.database_path}-wal").exists()
    assert not Path(f"{paths.database_path}-shm").exists()

    # Must fail closed rather than opening with immutable=1 (which would miss later WAL commits).
    with pytest.raises(PublicDemoError, match="without active SHM"):
        open_verified_public_repository(settings, read_only=True)

    # If a writer later commits row-2 to WAL, no immutable stale connection was ever created.
    writer2 = sqlite3.connect(paths.database_path)
    try:
        writer2.execute("INSERT INTO wal_probe VALUES ('row-2')")
        writer2.commit()
        ro_repo = open_verified_public_repository(settings, read_only=True)
        try:
            with ro_repo.database.session() as db_session:
                rows = db_session.execute(text("SELECT val FROM wal_probe ORDER BY val")).fetchall()
            assert rows == [("row-1",), ("row-2",)]
        finally:
            ro_repo.dispose()
    finally:
        writer2.close()


# ---------------------------------------------------------------------------
# 12. Active WAL and SHM behavior & 13. Read-only side-effect verification
# ---------------------------------------------------------------------------


def test_wal_with_active_shm_missing_shm_and_zero_byte_shm_readonly_behavior(
    tmp_path: Path,
) -> None:
    """Active WAL+SHM reads live WAL commits; missing or 0-byte SHM fails closed without mutating SHM."""
    # Case 1: Active WAL writer with valid SHM present and concurrent commit visibility.
    settings_active = _public_settings(tmp_path / "active_wal")
    ensure_public_demo(settings_active)
    paths_active = settings_active.public_demo_paths

    writer = sqlite3.connect(paths_active.database_path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE wal_probe (val TEXT NOT NULL)")
        writer.execute("INSERT INTO wal_probe VALUES ('uncheckpointed-wal-row')")
        writer.commit()

        wal_file = Path(f"{paths_active.database_path}-wal")
        shm_file = Path(f"{paths_active.database_path}-shm")
        assert wal_file.is_file() and wal_file.stat().st_size > 0
        assert shm_file.is_file() and shm_file.stat().st_size >= 32768
        db_sha_before = hashlib.sha256(paths_active.database_path.read_bytes()).hexdigest()
        wal_sha_before = hashlib.sha256(wal_file.read_bytes()).hexdigest()

        ro_repo = open_verified_public_repository(settings_active, read_only=True)
        try:
            with ro_repo.database.session() as db_session:
                rows = db_session.execute(text("SELECT val FROM wal_probe")).fetchall()
            assert rows == [("uncheckpointed-wal-row",)]

            assert hashlib.sha256(paths_active.database_path.read_bytes()).hexdigest() == db_sha_before
            assert hashlib.sha256(wal_file.read_bytes()).hexdigest() == wal_sha_before

            # Concurrent writer commits another WAL frame; read-only repo sees it.
            writer.execute("INSERT INTO wal_probe VALUES ('second-wal-row')")
            writer.commit()
            with ro_repo.database.session() as db_session:
                rows2 = db_session.execute(text("SELECT val FROM wal_probe ORDER BY val")).fetchall()
            assert rows2 == [("second-wal-row",), ("uncheckpointed-wal-row",)]
        finally:
            ro_repo.dispose()
    finally:
        writer.close()

    # Case 2: Active WAL with read-only 0o444 files in 0o555 directory (closed writer).
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        settings_ro_wal = _public_settings(tmp_path / "ro_wal")
        ensure_public_demo(settings_ro_wal)
        paths_ro_wal = settings_ro_wal.public_demo_paths
        w_ro = sqlite3.connect(paths_ro_wal.database_path)
        w_ro.execute("PRAGMA journal_mode=WAL")
        w_ro.execute("CREATE TABLE wal_ro (val TEXT NOT NULL)")
        w_ro.execute("INSERT INTO wal_ro VALUES ('ro-wal-val')")
        w_ro.commit()
        db_b = paths_ro_wal.database_path.read_bytes()
        wal_b = Path(f"{paths_ro_wal.database_path}-wal").read_bytes()
        shm_b = Path(f"{paths_ro_wal.database_path}-shm").read_bytes()
        w_ro.close()

        wal_p = Path(f"{paths_ro_wal.database_path}-wal")
        shm_p = Path(f"{paths_ro_wal.database_path}-shm")
        paths_ro_wal.database_path.write_bytes(db_b)
        wal_p.write_bytes(wal_b)
        shm_p.write_bytes(shm_b)
        shm_sha0 = hashlib.sha256(shm_b).hexdigest()
        wal_p.chmod(0o444)
        shm_p.chmod(0o444)
        paths_ro_wal.database_path.chmod(0o444)
        paths_ro_wal.output_dir.chmod(0o555)
        try:
            ro_wal_repo = open_verified_public_repository(settings_ro_wal, read_only=True)
            try:
                with ro_wal_repo.database.session() as s:
                    assert s.execute(text("SELECT val FROM wal_ro")).fetchall() == [("ro-wal-val",)]
            finally:
                ro_wal_repo.dispose()
            assert hashlib.sha256(shm_p.read_bytes()).hexdigest() == shm_sha0
        finally:
            paths_ro_wal.output_dir.chmod(0o700)
            paths_ro_wal.database_path.chmod(0o600)
            wal_p.chmod(0o600)
            shm_p.chmod(0o600)

    # Case 3: Active non-empty WAL with MISSING SHM or 0-BYTE SHM must fail closed without creating/extending SHM.
    settings_missing_shm = _public_settings(tmp_path / "missing_shm")
    ensure_public_demo(settings_missing_shm)
    paths_missing = settings_missing_shm.public_demo_paths

    writer2 = sqlite3.connect(paths_missing.database_path)
    writer2.execute("PRAGMA journal_mode=WAL")
    writer2.execute("CREATE TABLE wal_only (val TEXT NOT NULL)")
    writer2.execute("INSERT INTO wal_only VALUES ('committed-in-wal')")
    writer2.commit()
    saved_db = paths_missing.database_path.read_bytes()
    saved_wal = Path(f"{paths_missing.database_path}-wal").read_bytes()
    writer2.close()

    paths_missing.database_path.write_bytes(saved_db)
    wal_missing_shm = Path(f"{paths_missing.database_path}-wal")
    wal_missing_shm.write_bytes(saved_wal)
    shm_missing = Path(f"{paths_missing.database_path}-shm")
    shm_missing.unlink(missing_ok=True)

    with pytest.raises(PublicDemoError, match="without SHM"):
        open_verified_public_repository(settings_missing_shm, read_only=True)
    assert not shm_missing.exists()

    # Zero-byte SHM must NOT be extended to 32768 bytes by SQLite.
    shm_missing.write_bytes(b"")
    with pytest.raises(PublicDemoError, match="without active SHM"):
        open_verified_public_repository(settings_missing_shm, read_only=True)
    assert shm_missing.stat().st_size == 0
    assert public_demo_is_ready(settings_missing_shm) is False
    assert shm_missing.stat().st_size == 0


def test_readonly_access_in_readonly_directory_mutates_nothing(
    tmp_path: Path,
) -> None:
    """Cleanly closed public demo DB in a read-only 0o555 directory opens read-only cleanly."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    wal_path = Path(f"{paths.database_path}-wal")
    shm_path = Path(f"{paths.database_path}-shm")
    assert not wal_path.exists()
    assert not shm_path.exists()
    db_sha = hashlib.sha256(paths.database_path.read_bytes()).hexdigest()

    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        paths.database_path.chmod(0o444)
        paths.output_dir.chmod(0o555)
    try:
        assert public_demo_is_ready(settings) is True
        ro_repo = open_verified_public_repository(settings, read_only=True)
        try:
            assert len(ro_repo.list_runs(limit=10)) == PUBLIC_DEMO_CAMERA_COUNT
            with pytest.raises(ReadOnlyError):
                ro_repo.clear_all()
        finally:
            ro_repo.dispose()
        assert not wal_path.exists()
        assert not shm_path.exists()
        assert hashlib.sha256(paths.database_path.read_bytes()).hexdigest() == db_sha
    finally:
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            paths.output_dir.chmod(0o700)
            paths.database_path.chmod(0o600)


# ---------------------------------------------------------------------------
# 14. Repository cache disposal
# ---------------------------------------------------------------------------


def test_streamlit_repository_cache_disposal_and_rebuild_clears_stale_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clearing or rebuilding cached Streamlit repositories disposes pooled SQLAlchemy engines."""
    settings = _public_settings(tmp_path)
    dashboard_runtime.clear_cached_repositories()

    dispose_calls: list[int] = []
    orig_dispose = dashboard_runtime.Repository.dispose

    def _tracked_dispose(self: dashboard_runtime.Repository) -> None:
        dispose_calls.append(id(self))
        orig_dispose(self)

    monkeypatch.setattr(dashboard_runtime.Repository, "dispose", _tracked_dispose)

    try:
        repo1 = dashboard_runtime._prepare_public_repository(settings)
        assert len(repo1.list_runs(limit=10)) == PUBLIC_DEMO_CAMERA_COUNT
        first_run_ids = {r.manifest.run_id for r in repo1.list_runs(limit=10)}

        # Direct _open_repository.clear() must dispose repo1 via on_release.
        dashboard_runtime._open_repository.clear()
        assert id(repo1) in dispose_calls

        # Re-open into cache, then invalidate session marker and rebuild via _prepare_public_repository.
        repo2 = dashboard_runtime._prepare_public_repository(settings)
        assert repo2 is not repo1
        settings.public_demo_session_path.write_text("{broken", encoding="utf-8")

        repo3 = dashboard_runtime._prepare_public_repository(settings)
        assert id(repo2) in dispose_calls
        assert repo3 is not repo2
        second_run_ids = {r.manifest.run_id for r in repo3.list_runs(limit=10)}
        assert second_run_ids != first_run_ids
        assert len(second_run_ids) == PUBLIC_DEMO_CAMERA_COUNT
    finally:
        dashboard_runtime.clear_cached_repositories()


# ---------------------------------------------------------------------------
# 15. Failure cleanup and FD lifetime + preserved Finding 02 requirements
# ---------------------------------------------------------------------------


def test_failed_verified_connections_never_leak_file_descriptors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated failed connection attempts leave process open file descriptors unchanged."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    marker = public_demo._read_ownership_marker(paths)
    assert marker is not None
    _, identity = public_demo._verify_database_ownership_with_identity(
        paths,
        marker,
        expected_demo_id="demo-site-v1",
    )

    repo = open_verified_public_repository(settings, read_only=True)
    repo.dispose()
    baseline_fds = _open_fd_set()

    # 1. Wrong expected_identity failure.
    wrong_identity = (identity[0], identity[1] + 999999)
    for _ in range(3):
        with pytest.raises(PublicDemoError):
            public_demo._open_verified_public_repository(
                paths,
                marker,
                read_only=True,
                expected_demo_id="demo-site-v1",
                expected_identity=wrong_identity,
            )
    assert _open_fd_set() == baseline_fds

    # 2. Failure after deserializing (mismatched ownership row).
    bad_marker = marker.model_copy(update={"instance_id": "forged-instance"})
    for _ in range(3):
        with pytest.raises(PublicDemoError):
            public_demo._open_verified_public_repository(
                paths,
                bad_marker,
                read_only=True,
                expected_demo_id="demo-site-v1",
                expected_identity=identity,
            )
    assert _open_fd_set() == baseline_fds

    # 3. Failure due to hot rollback journal.
    journal = Path(f"{paths.database_path}-journal")
    journal.write_bytes(b"hot-journal")
    for _ in range(3):
        with pytest.raises(PublicDemoError):
            open_verified_public_repository(settings, read_only=True)
    journal.unlink()
    assert _open_fd_set() == baseline_fds


def test_wrong_demo_id_during_reset_and_rebuild_fails_closed(
    tmp_path: Path,
) -> None:
    """Resetting or rebuilding with a mismatched demo_id fails closed and preserves data."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    with pytest.raises(PublicDemoError, match="demo_id mismatch"):
        public_demo._reset_public_repository(paths, expected_demo_id="other-demo-v2")

    paths.session_path.unlink()
    other_manifest = _write_custom_manifest(tmp_path, "other-demo-v2")
    with pytest.raises(PublicDemoError, match="demo_id"):
        ensure_public_demo(settings, manifest_path=other_manifest)

    with sqlite3.connect(paths.database_path) as conn:
        row = conn.execute(
            f"SELECT demo_id FROM {PUBLIC_DEMO_DB_OWNER_TABLE}"
        ).fetchone()
        assert row == ("demo-site-v1",)


@pytest.mark.parametrize(
    "bad_demo_id",
    [
        "",
        "   ",
        ".",
        "..",
        "../escape",
        "demo/sub",
        "demo\\sub",
        "demo\x00id",
        " demo-site-v1",
        "demo-site-v1 ",
        "-leading-hyphen",
        "demo.with.dot",
        "demo:colon",
        "a" * 65,
    ],
)
def test_invalid_demo_ids_are_rejected_across_manifest_seed_and_public_helpers(
    tmp_path: Path,
    bad_demo_id: str,
) -> None:
    """Malformed, traversal, null-byte, or separator-containing demo_ids fail closed."""
    with pytest.raises(ValueError):
        validate_demo_id(bad_demo_id)

    with pytest.raises(ValidationError):
        DemoManifest.model_validate(
            {
                "demo_id": bad_demo_id,
                "cameras": [
                    {
                        "id": "cam01",
                        "display_name": "Cam 1",
                        "area": "Line A",
                        "video_path": "unused.mp4",
                        "loop_length_s": 10.0,
                    }
                ],
            }
        )

    settings = _public_settings(tmp_path)
    with pytest.raises(PublicDemoError, match="invalid demo_id"):
        public_demo._reset_public_repository(
            settings.public_demo_paths,
            expected_demo_id=bad_demo_id,
        )

    bad_manifest = _write_custom_manifest(tmp_path, "valid-temp")
    raw_text = bad_manifest.read_text(encoding="utf-8")
    bad_manifest.write_text(
        raw_text.replace('"valid-temp"', json.dumps(bad_demo_id), 1),
        encoding="utf-8",
    )
    with pytest.raises((PublicDemoError, DemoError)):
        ensure_public_demo(settings, manifest_path=bad_manifest)
    with pytest.raises(DemoError):
        seed_demo_manifest(
            manifest_path=bad_manifest,
            output_dir=tmp_path / "seed_bad_demo",
            force_synthetic=True,
        )


def test_session_marker_rejects_symlink_parent_and_replacement_during_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_public_demo_session uses O_NOFOLLOW + fstat and resists symlink/swap attacks."""
    settings = _public_settings(tmp_path)
    result = ensure_public_demo(settings)
    paths = settings.public_demo_paths
    real_session_bytes = paths.session_path.read_bytes()

    external_session = tmp_path / "external_session.json"
    external_session.write_bytes(real_session_bytes)
    paths.session_path.unlink()
    paths.session_path.symlink_to(external_session)
    with pytest.raises(PublicDemoError, match="symlink"):
        validate_public_demo_session(
            paths.session_path,
            output_dir=paths.output_dir,
            expected_demo_id="demo-site-v1",
        )
    paths.session_path.unlink()

    paths.session_path.mkdir()
    with pytest.raises(PublicDemoError, match="missing"):
        validate_public_demo_session(
            paths.session_path,
            output_dir=paths.output_dir,
            expected_demo_id="demo-site-v1",
        )
    paths.session_path.rmdir()

    paths.session_path.write_bytes(real_session_bytes)
    orig_lstat = public_demo.dirfs.lstat

    def swap_session_after_lstat(name: str, *, dir_fd: int) -> os.stat_result:
        st = orig_lstat(name, dir_fd=dir_fd)
        if name == paths.session_path.name:
            os.replace(external_session, paths.session_path)
        return st

    monkeypatch.setattr(public_demo.dirfs, "lstat", swap_session_after_lstat)
    with pytest.raises(PublicDemoError, match="changed during validation"):
        validate_public_demo_session(
            paths.session_path,
            output_dir=paths.output_dir,
            expected_demo_id="demo-site-v1",
        )
    monkeypatch.undo()

    validated = validate_public_demo_session(
        paths.session_path,
        output_dir=paths.output_dir,
        expected_demo_id="demo-site-v1",
    )
    assert validated.demo_id == result.session.demo_id
