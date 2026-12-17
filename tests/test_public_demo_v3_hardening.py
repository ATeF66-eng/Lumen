"""Adversarial regression tests for Phase A2 V3 hardening (Findings 1-4)."""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import event, inspect, text
from sqlalchemy.exc import SQLAlchemyError

import lumen.dashboard.runtime as dashboard_runtime
import lumen.demo.public as public_demo
from lumen.config import ConfigError, Settings, get_settings, validate_demo_database_url
from lumen.demo.public import (
    PUBLIC_DEMO_CAMERA_COUNT,
    PublicDemoError,
    ensure_public_demo,
    open_verified_public_repository,
    public_demo_generation,
    public_demo_is_ready,
)
from lumen.storage import Repository, StorageError
from lumen.storage.migrations import get_migration_status
from tests.helpers import make_event, seed_run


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


# ---------------------------------------------------------------------------
# Finding 1 — Enforce Read-only SQLite Connections (Authorizer + Pool)
# ---------------------------------------------------------------------------


def test_public_readonly_authorizer_blocks_pragma_bypass_ddl_dml_attach_and_vacuum(
    tmp_path: Path,
) -> None:
    """Raw SQLAlchemy connections cannot disable query_only, write, or touch external files."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)

    external_target = tmp_path / "external_attach.db"
    existing_external = tmp_path / "existing_external.db"
    with sqlite3.connect(existing_external) as ext_conn:
        ext_conn.execute("CREATE TABLE keep (v TEXT NOT NULL)")
        ext_conn.execute("INSERT INTO keep VALUES ('intact')")
        ext_conn.commit()
    existing_sha = hashlib.sha256(existing_external.read_bytes()).hexdigest()

    repo = open_verified_public_repository(settings, read_only=True)
    try:
        engine = repo.database.engine
        denied_statements = [
            "PRAGMA query_only=OFF",
            "PRAGMA main.QUERY_ONLY = off",
            "PRAGMA query_only = 0",
            "PRAGMA query_only = false",
            "PRAGMA writable_schema = ON",
            "PRAGMA writable_schema = 1",
            "PRAGMA journal_mode = WAL",
            f"ATTACH DATABASE '{external_target.as_posix()}' AS evil",
            f"ATTACH DATABASE '{existing_external.as_posix()}' AS ext",
            "DETACH DATABASE main",
            "CREATE TABLE evil_table (id INTEGER PRIMARY KEY)",
            "CREATE TEMP TABLE evil_temp (id INTEGER PRIMARY KEY)",
            "DROP TABLE runs",
            "ALTER TABLE runs ADD COLUMN evil TEXT",
            "INSERT INTO runs (run_id, camera_id, config_hash, status, timestamp_source, started_at, finished_at, processed_frames, duration_s, output_dir, manifest_json, created_at) VALUES ('x', 'c', 'h', 'completed', 'synthetic', '2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z', 1, 1.0, '/tmp', '{}', '2026-01-01T00:00:00Z')",
            "UPDATE runs SET status = 'tampered'",
            "DELETE FROM runs",
            "VACUUM",
            f"VACUUM INTO '{external_target.as_posix()}'",
            "REINDEX",
            "ANALYZE",
            "SAVEPOINT sp1",
            "SELECT load_extension('/tmp/nonexistent.so')",
        ]

        for sql in denied_statements:
            with engine.connect() as conn:
                with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                    conn.execute(text(sql))
                # Connection must not remain in a weaker state after a rejected statement.
                assert int(conn.execute(text("PRAGMA query_only")).scalar_one()) == 1
                assert conn.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == PUBLIC_DEMO_CAMERA_COUNT

        # Repeated pooled checkouts after rejected statements remain enforced and readable.
        for _ in range(5):
            with engine.connect() as conn:
                with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                    conn.execute(text("PRAGMA query_only=OFF"))
                with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                    conn.execute(text("DELETE FROM events"))
                assert int(conn.execute(text("PRAGMA query_only")).scalar_one()) == 1
                assert len(conn.execute(text("SELECT run_id FROM runs")).fetchall()) == PUBLIC_DEMO_CAMERA_COUNT

        # Existing dashboard & repository read queries succeed.
        assert len(repo.list_runs(limit=10)) == PUBLIC_DEMO_CAMERA_COUNT
        events, total = repo.list_events()
        assert total == len(events)
        repo.list_machine_states()
        repo.ping()
        status_info = get_migration_status(engine)
        assert status_info.pending == ()
        assert len(status_info.applied) >= 1
        assert "runs" in inspect(engine).get_table_names()
        with engine.connect() as conn:
            cte_rows = conn.execute(
                text(
                    "WITH r AS (SELECT run_id, json_extract(manifest_json, '$.camera_id') AS cam FROM runs) "
                    "SELECT run_id, cam FROM r ORDER BY run_id"
                )
            ).fetchall()
            assert len(cte_rows) == PUBLIC_DEMO_CAMERA_COUNT

        assert not external_target.exists()
        assert hashlib.sha256(existing_external.read_bytes()).hexdigest() == existing_sha
    finally:
        repo.dispose()


def test_pooled_connections_and_standard_readonly_db_enforce_authorizer_before_exposure(
    tmp_path: Path,
) -> None:
    """Multiple simultaneous pooled connections and standard read-only DBs enforce the authorizer."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)

    # 1. Public demo QueuePool with multiple concurrent checked-out connections,
    # verifying authorizer is already active before SQLAlchemy "connect" listeners run.
    paths = settings.public_demo_paths
    marker = public_demo._read_ownership_marker(paths)
    assert marker is not None
    _, identity = public_demo._verify_database_ownership_with_identity(
        paths,
        marker,
        expected_demo_id=marker.demo_id,
    )
    creator = public_demo._make_verified_sqlite_creator(
        paths,
        marker,
        read_only=True,
        expected_demo_id=marker.demo_id,
        expected_identity=identity,
    )
    probe_repo = Repository.from_url(paths.database_url, read_only=True, sqlite_creator=creator)
    connect_saw_authorizer: list[bool] = []

    @event.listens_for(probe_repo.database.engine, "connect")
    def _verify_on_connect(dbapi_conn: object, _: object) -> None:
        cur = dbapi_conn.cursor()  # type: ignore[attr-defined]
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                cur.execute("PRAGMA query_only=OFF")
            connect_saw_authorizer.append(True)
        finally:
            cur.close()

    try:
        with probe_repo.database.engine.connect() as conn1, probe_repo.database.engine.connect() as conn2:
            assert conn1.connection.driver_connection is not conn2.connection.driver_connection
            for conn in (conn1, conn2):
                with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                    conn.execute(text("PRAGMA query_only=OFF"))
                with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                    conn.execute(text("CREATE TABLE pool_evil (x INT)"))
                assert int(conn.execute(text("PRAGMA query_only")).scalar_one()) == 1
                assert conn.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == PUBLIC_DEMO_CAMERA_COUNT
        assert len(connect_saw_authorizer) >= 2
        assert all(connect_saw_authorizer)
    finally:
        probe_repo.dispose()

    # 2. Standard Repository(..., read_only=True) without sqlite_creator also enforces authorizer.
    op_db = tmp_path / "op_ro.db"
    rw_repo = Repository.from_url(f"sqlite:///{op_db.as_posix()}")
    rw_repo.initialize()
    seed_run(rw_repo, tmp_path / "run_op", [make_event(event_id="ev-1", run_id="run-op")], run_id="run-op")
    rw_repo.dispose()

    ro_repo = Repository.from_url(f"sqlite:///{op_db.as_posix()}", read_only=True)
    try:
        with ro_repo.database.engine.connect() as conn:
            with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                conn.execute(text("PRAGMA query_only=OFF"))
            with pytest.raises((SQLAlchemyError, sqlite3.Error)):
                conn.execute(text("DELETE FROM events"))
            assert conn.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == 1
    finally:
        ro_repo.dispose()

    # 3. Normal writable operational database still works with DDL, DML, and WAL.
    rw_repo2 = Repository.from_url(f"sqlite:///{op_db.as_posix()}", read_only=False)
    try:
        with rw_repo2.database.write_session() as session:
            session.execute(text("CREATE TABLE IF NOT EXISTS rw_probe (v TEXT)"))
            session.execute(text("INSERT INTO rw_probe VALUES ('ok')"))
        with rw_repo2.database.session() as session:
            assert session.execute(text("SELECT v FROM rw_probe")).scalar_one() == "ok"
            assert str(session.execute(text("PRAGMA journal_mode")).scalar_one()).lower() == "wal"
    finally:
        rw_repo2.dispose()


# ---------------------------------------------------------------------------
# Finding 2 — Rebuild and Connection Lifecycle Synchronization
# ---------------------------------------------------------------------------


def test_disposed_repository_cannot_reopen_pool_while_checked_out_connection_completes(
    tmp_path: Path,
) -> None:
    """Disposing a repository prevents pool reopening while finishing checked-out reads cleanly."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)

    repo = open_verified_public_repository(settings, read_only=True)
    with repo.database.engine.connect() as active_conn:
        assert active_conn.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == PUBLIC_DEMO_CAMERA_COUNT
        repo.dispose()
        assert repo.database.is_disposed is True
        # Already checked-out :memory: snapshot finishes its read cleanly.
        assert active_conn.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == PUBLIC_DEMO_CAMERA_COUNT

    # Subsequent acquisition attempts on the disposed Repository must fail closed, never reopen.
    with pytest.raises(StorageError, match="disposed"):
        repo.ping()
    with pytest.raises(StorageError, match="disposed"):
        repo.list_runs(limit=5)
    with pytest.raises(StorageError, match="disposed"), repo.database.session():
        pass
    with pytest.raises(StorageError, match="disposed"), repo.database.engine.connect():
        pass


def test_atomic_inode_publication_and_stale_generation_rejection_on_rebuild(
    tmp_path: Path,
) -> None:
    """Rebuilds publish a new inode atomically and invalidate obsolete repository generations."""
    settings = _public_settings(tmp_path)
    dashboard_runtime.clear_cached_repositories()
    try:
        repo1 = dashboard_runtime._prepare_public_repository(settings)
        paths = settings.public_demo_paths
        inode1 = paths.database_path.stat().st_ino
        gen1 = public_demo_generation(settings)
        run_ids_1 = {r.manifest.run_id for r in repo1.list_runs(limit=10)}
        assert len(run_ids_1) == PUBLIC_DEMO_CAMERA_COUNT

        # Open an un-disposed direct repository with its pool pinned to gen1,
        # and also keep an already checked-out connection active across rebuild.
        direct_old_repo = open_verified_public_repository(settings, read_only=True)
        with direct_old_repo.database.engine.connect() as in_flight_conn:
            assert in_flight_conn.execute(text("SELECT COUNT(*) FROM runs")).scalar_one() == PUBLIC_DEMO_CAMERA_COUNT

            # Force rebuild while in_flight_conn is open.
            paths.session_path.unlink()
            rebuilt = ensure_public_demo(settings)
            assert rebuilt.seeded is True

            # Active checked-out connection still holds complete old snapshot.
            old_rows = in_flight_conn.execute(text("SELECT run_id FROM runs")).fetchall()
            assert {row[0] for row in old_rows} == run_ids_1

        inode2 = paths.database_path.stat().st_ino
        gen2 = public_demo_generation(settings)
        assert inode2 != inode1
        assert gen2 > gen1

        # Requesting a new connection on direct_old_repo after rebuild fails closed.
        with (
            pytest.raises(PublicDemoError),
            direct_old_repo.database.engine.connect() as c_extra,
            direct_old_repo.database.engine.connect() as c_extra2,
        ):
            _ = (c_extra, c_extra2)
        direct_old_repo.dispose()

        # Runtime preparation cannot return the obsolete gen1 repo1 even without manual clear.
        repo2 = dashboard_runtime._prepare_public_repository(settings)
        assert repo2 is not repo1
        assert repo1.database.is_disposed is True
        run_ids_2 = {r.manifest.run_id for r in repo2.list_runs(limit=10)}
        assert len(run_ids_2) == PUBLIC_DEMO_CAMERA_COUNT
        assert run_ids_2 != run_ids_1
    finally:
        dashboard_runtime.clear_cached_repositories()


def test_concurrent_readers_readiness_and_cache_clears_during_rebuild_never_see_partial_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent acquisitions, readiness checks, and cache clears serialize safely around rebuild."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_AUTO_SEED", "true")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(paths.output_dir))
    monkeypatch.setenv("LUMEN_DATABASE_URL", settings.database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(settings.output_dir))
    get_settings.cache_clear()
    dashboard_runtime.clear_cached_repositories()

    # Slow down seeding slightly so concurrent readers/readiness checks overlap the rebuild window.
    orig_seed = public_demo.seed_demo_manifest

    def _slow_seed(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.15)
        return orig_seed(*args, **kwargs)

    monkeypatch.setattr(public_demo, "seed_demo_manifest", _slow_seed)

    paths.session_path.write_text("{broken", encoding="utf-8")
    barrier = threading.Barrier(6)
    errors: list[BaseException] = []
    observed_run_counts: list[int] = []
    readiness_results: list[bool] = []
    lock = threading.Lock()

    def _rebuilder() -> None:
        try:
            barrier.wait(timeout=10)
            res = ensure_public_demo(settings)
            assert res.seeded is True
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            barrier.wait(timeout=10)
            repo = open_verified_public_repository(settings, read_only=True)
            try:
                runs = repo.list_runs(limit=10)
                with lock:
                    observed_run_counts.append(len(runs))
            finally:
                repo.dispose()
        except BaseException as exc:
            errors.append(exc)

    def _readiness_checker() -> None:
        try:
            barrier.wait(timeout=10)
            ready = public_demo_is_ready(settings)
            with lock:
                readiness_results.append(ready)
        except BaseException as exc:
            errors.append(exc)

    def _dashboard_loader() -> None:
        try:
            barrier.wait(timeout=10)
            for _ in range(2):
                repo = dashboard_runtime.load_repository()
                runs = repo.list_runs(limit=10)
                with lock:
                    observed_run_counts.append(len(runs))
                dashboard_runtime.clear_cached_repositories()
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_rebuilder),
        threading.Thread(target=_reader),
        threading.Thread(target=_reader),
        threading.Thread(target=_readiness_checker),
        threading.Thread(target=_dashboard_loader),
        threading.Thread(target=_dashboard_loader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
        assert not t.is_alive(), "concurrent lifecycle thread deadlocked"

    try:
        assert errors == []
        assert all(count == PUBLIC_DEMO_CAMERA_COUNT for count in observed_run_counts)
        assert public_demo_is_ready(settings) is True
        assert all(isinstance(r, bool) for r in readiness_results)
    finally:
        dashboard_runtime.clear_cached_repositories()
        get_settings.cache_clear()


def test_simultaneous_repository_acquisitions_return_valid_snapshots(
    tmp_path: Path,
) -> None:
    """Simultaneous repository acquisitions across threads succeed without contention errors."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    dashboard_runtime.clear_cached_repositories()

    def _acquire(_: int) -> int:
        repo = open_verified_public_repository(settings, read_only=True)
        try:
            return len(repo.list_runs(limit=10))
        finally:
            repo.dispose()

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(_acquire, range(16)))
    assert counts == [PUBLIC_DEMO_CAMERA_COUNT] * 16


# ---------------------------------------------------------------------------
# Finding 3 — Owned Database Crash Recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fault_mode",
    [
        "hot_rollback_journal",
        "wal_without_shm",
        "zero_byte_wal_without_shm",
        "zero_byte_shm",
        "corrupt_shm_header",
        "shm_without_wal",
        "corrupt_wal_header",
        "zero_byte_db",
        "corrupt_db_header",
    ],
)
def test_owned_internal_database_recovers_safely_from_crash_and_sidecar_states(
    tmp_path: Path,
    fault_mode: str,
) -> None:
    """Owned internal DBs with unrecovered journals/WAL/corrupt sidecars recover via ensure_public_demo."""
    settings = _public_settings(tmp_path / fault_mode)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    wal_path = Path(f"{paths.database_path}-wal")
    shm_path = Path(f"{paths.database_path}-shm")
    journal_path = Path(f"{paths.database_path}-journal")

    if fault_mode == "hot_rollback_journal":
        journal_path.write_bytes(b"\xd9\xd5\x05\xf9\x20\xa1\x63\xd7" + b"\x00" * 504)
    elif fault_mode == "wal_without_shm":
        conn = sqlite3.connect(paths.database_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE crash_wal (v TEXT)")
        conn.execute("INSERT INTO crash_wal VALUES ('uncheckpointed')")
        conn.commit()
        db_bytes = paths.database_path.read_bytes()
        wal_bytes = wal_path.read_bytes()
        conn.close()
        paths.database_path.write_bytes(db_bytes)
        wal_path.write_bytes(wal_bytes)
        shm_path.unlink(missing_ok=True)
    elif fault_mode == "zero_byte_wal_without_shm":
        conn = sqlite3.connect(paths.database_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
        conn.close()
        wal_path.write_bytes(b"")
        shm_path.unlink(missing_ok=True)
    elif fault_mode == "zero_byte_shm":
        conn = sqlite3.connect(paths.database_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE crash_shm (v TEXT)")
        conn.execute("INSERT INTO crash_shm VALUES ('x')")
        conn.commit()
        db_bytes = paths.database_path.read_bytes()
        wal_bytes = wal_path.read_bytes()
        conn.close()
        paths.database_path.write_bytes(db_bytes)
        wal_path.write_bytes(wal_bytes)
        shm_path.write_bytes(b"")
    elif fault_mode == "corrupt_shm_header":
        conn = sqlite3.connect(paths.database_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE crash_shm2 (v TEXT)")
        conn.execute("INSERT INTO crash_shm2 VALUES ('x')")
        conn.commit()
        db_bytes = paths.database_path.read_bytes()
        wal_bytes = wal_path.read_bytes()
        conn.close()
        paths.database_path.write_bytes(db_bytes)
        wal_path.write_bytes(wal_bytes)
        shm_path.write_bytes(b"\xff\xff\xff\xff" + b"\x00" * 32764)
    elif fault_mode == "shm_without_wal":
        shm_path.write_bytes(b"\x00" * 32768)
        wal_path.unlink(missing_ok=True)
    elif fault_mode == "corrupt_wal_header":
        wal_path.write_bytes(b"BADWAL!!" + b"\x00" * 64)
        shm_path.write_bytes(b"\xdf\xe2\x2d\x00" + b"\x00" * 32764)
    elif fault_mode == "zero_byte_db":
        paths.database_path.write_bytes(b"")
    elif fault_mode == "corrupt_db_header":
        paths.database_path.write_bytes(b"NOT_A_VALID_SQLITE_HEADER" + b"\x00" * 200)

    # Read-only inspection must still fail closed and never mutate anything.
    assert public_demo_is_ready(settings) is False
    with pytest.raises(PublicDemoError):
        open_verified_public_repository(settings, read_only=True)

    # Bootstrapping under the exclusive lock must recover cleanly.
    recovered = ensure_public_demo(settings)
    assert recovered.seeded is True
    assert public_demo_is_ready(settings) is True
    assert not wal_path.exists()
    assert not shm_path.exists()
    assert not journal_path.exists()

    ro = open_verified_public_repository(settings, read_only=True)
    try:
        assert len(ro.list_runs(limit=10)) == PUBLIC_DEMO_CAMERA_COUNT
    finally:
        ro.dispose()


def test_crash_recovery_refuses_external_db_and_foreign_inode_with_hot_journal_or_wal(
    tmp_path: Path,
) -> None:
    """External DBs and foreign-inode DBs with hot journals or missing SHM must fail closed untouched."""
    # 1. External custom database with hot rollback journal must never be touched.
    ext_db = tmp_path / "external" / "ext.db"
    ext_db.parent.mkdir(parents=True)
    with sqlite3.connect(ext_db) as conn:
        conn.execute("CREATE TABLE ops (v TEXT NOT NULL)")
        conn.execute("INSERT INTO ops VALUES ('keep')")
        conn.commit()
    ext_journal = Path(f"{ext_db}-journal")
    ext_journal.write_bytes(b"external-hot-journal")
    ext_db_sha = hashlib.sha256(ext_db.read_bytes()).hexdigest()
    ext_j_sha = hashlib.sha256(ext_journal.read_bytes()).hexdigest()

    ext_settings = _public_settings(
        tmp_path / "ext_demo",
        demo_database_url=f"sqlite:///{ext_db.as_posix()}",
    )
    with pytest.raises(PublicDemoError):
        ensure_public_demo(ext_settings)
    assert hashlib.sha256(ext_db.read_bytes()).hexdigest() == ext_db_sha
    assert hashlib.sha256(ext_journal.read_bytes()).hexdigest() == ext_j_sha

    # 2. Foreign-inode DB planted into demo_public/lumen_demo.db with hot journal fails closed.
    settings = _public_settings(tmp_path / "foreign_inode")
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    foreign_db = tmp_path / "foreign_src.db"
    shutil.copy2(paths.database_path, foreign_db)
    os.replace(foreign_db, paths.database_path)
    planted_journal = Path(f"{paths.database_path}-journal")
    planted_journal.write_bytes(b"foreign-hot-journal")
    planted_sha = hashlib.sha256(paths.database_path.read_bytes()).hexdigest()

    with pytest.raises(PublicDemoError, match="inode"):
        ensure_public_demo(settings)
    assert hashlib.sha256(paths.database_path.read_bytes()).hexdigest() == planted_sha
    assert planted_journal.read_bytes() == b"foreign-hot-journal"


def test_session_marker_remains_absent_until_recovery_finalization_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash recovery removes session marker before reset and publishes it only after finalization."""
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    # Plant a hot journal while session marker still exists.
    Path(f"{paths.database_path}-journal").write_bytes(b"\xd9\xd5\x05\xf9" + b"\x00" * 100)

    class _AbortAtFinalize(RuntimeError):
        pass

    orig_finalize = public_demo._finalize_public_database

    def _fail_in_finalize(*args: Any, **kwargs: Any) -> Any:
        # Session marker must already be absent while finalization has not completed.
        assert not paths.session_path.exists()
        raise _AbortAtFinalize("simulated crash before finalization")

    monkeypatch.setattr(public_demo, "_finalize_public_database", _fail_in_finalize)
    with pytest.raises(PublicDemoError):
        ensure_public_demo(settings)
    assert not paths.session_path.exists()
    assert public_demo_is_ready(settings) is False

    monkeypatch.setattr(public_demo, "_finalize_public_database", orig_finalize)
    recovered = ensure_public_demo(settings)
    assert recovered.seeded is True
    assert paths.session_path.is_file()
    assert public_demo_is_ready(settings) is True


# ---------------------------------------------------------------------------
# Finding 4 — Custom Database URL Restrictions
# ---------------------------------------------------------------------------


def test_custom_database_url_and_open_verified_enforce_all_protected_directories(
    tmp_path: Path,
) -> None:
    """Settings and open_verified_public_repository enforce identical protected-path checks."""
    repo_root = Path(__file__).resolve().parents[1]
    safe_out = tmp_path / "safe_demo_out"
    safe_out.mkdir(mode=0o700)

    unsafe_urls = [
        f"sqlite:///{(repo_root / '.git' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / '.github' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / '.streamlit' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / '.venv' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'deploy' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'docs' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'landing' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'tests' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'outputs' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'lumen.db').as_posix()}",
        f"sqlite:///{(repo_root / 'lumen.db-wal').as_posix()}",
        f"sqlite:///{(repo_root.parent / 'parent_of_workspace.db').as_posix()}",
        f"sqlite:///{(Path.home() / 'home_demo.db').as_posix()}",
        f"sqlite:///{(tmp_path / 'valid.db').as_posix()}?mode=ro",
        f"sqlite:///{(tmp_path / 'valid.db').as_posix()}?uri=true",
        "sqlite:///file:/etc/passwd?uri=true",
        f"sqlite:///{(tmp_path / 'sub' / '..' / 'trav.db').as_posix()}",
        "sqlite:////etc/evil.db",
        "sqlite:////tmp/shared.db",
    ]

    for bad_url in unsafe_urls:
        with pytest.raises(ValidationError):
            _public_settings(tmp_path, demo_database_url=bad_url)
        with pytest.raises(ConfigError):
            validate_demo_database_url(bad_url)
        with pytest.raises(PublicDemoError):
            open_verified_public_repository(output_dir=safe_out, database_url=bad_url, read_only=True)

    # Also verify auth_database_url collision detection in validate_public_demo_paths_against_active_settings.
    active_auth_db = tmp_path / "active_auth.db"
    demo_dir = tmp_path / "demo_dir"
    demo_dir.mkdir(mode=0o700)
    with pytest.raises(ValidationError, match="read-only public demo database"):
        _public_settings(
            tmp_path,
            demo_output_dir=demo_dir,
            demo_database_url=f"sqlite:///{active_auth_db.as_posix()}",
            auth_database_url=f"sqlite:///{active_auth_db.as_posix()}",
        )
