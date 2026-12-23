"""Regression tests for Finding 02: public demo database ownership and safe reset."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from lumen.config import Settings
from lumen.demo.public import (
    PUBLIC_DEMO_CAMERA_COUNT,
    PUBLIC_DEMO_DB_OWNER_TABLE,
    PUBLIC_DEMO_OWNER_MARKER,
    PublicDemoError,
    ensure_public_demo,
    public_demo_is_ready,
)
from lumen.storage import Repository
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


def _create_unrelated_sqlite_db(db_path: Path, *, rows: list[tuple[int, str]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE unrelated_records (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
        )
        conn.executemany(
            "INSERT INTO unrelated_records (id, payload) VALUES (?, ?)",
            rows,
        )
        conn.commit()
    conn.close()


def _read_unrelated_sqlite_rows(db_path: Path) -> list[tuple[int, str]]:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT id, payload FROM unrelated_records ORDER BY id"
        ).fetchall()


def _sqlite_table_names(db_path: Path) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }


def test_preexisting_unrelated_sqlite_db_with_records_fails_closed_and_is_preserved(
    tmp_path: Path,
) -> None:
    external_db = tmp_path / "external" / "existing_app.sqlite"
    expected_rows = [(1, "shift-alpha"), (2, "audit-critical")]
    _create_unrelated_sqlite_db(external_db, rows=expected_rows)

    settings = _public_settings(
        tmp_path,
        demo_database_url=f"sqlite:///{external_db.as_posix()}",
    )

    with pytest.raises(PublicDemoError, match="ownership|not owned"):
        ensure_public_demo(settings)

    assert external_db.is_file()
    assert _read_unrelated_sqlite_rows(external_db) == expected_rows
    # Must not initialize Lumen tables onto an unrelated DB.
    assert _sqlite_table_names(external_db) == {"unrelated_records"}
    assert public_demo_is_ready(settings) is False


def test_external_db_path_is_not_owned_merely_because_output_dir_is_owned(
    tmp_path: Path,
) -> None:
    # First provision an owned output directory with its default internal DB.
    initial_settings = _public_settings(tmp_path)
    ensure_public_demo(initial_settings)
    assert (initial_settings.public_demo_paths.output_dir / PUBLIC_DEMO_OWNER_MARKER).is_file()

    # Now point LUMEN_DEMO_DATABASE_URL at an existing external operational Lumen DB.
    external_op_db = tmp_path / "other_service" / "ops.db"
    op_repo = Repository.from_url(f"sqlite:///{external_op_db.as_posix()}")
    op_repo.initialize()
    seed_run(
        op_repo,
        tmp_path / "op-run-1",
        [make_event(event_id="op-ev-1", run_id="op-run-1")],
        run_id="op-run-1",
    )
    op_repo.dispose()

    reconfigured = _public_settings(
        tmp_path,
        demo_database_url=f"sqlite:///{external_op_db.as_posix()}",
    )
    # Force rebuild path if session file were missing/present.
    with pytest.raises(PublicDemoError, match="not owned|ownership"):
        ensure_public_demo(reconfigured)

    # All operational runs and events in the external DB must survive intact.
    verify_repo = Repository.from_url(f"sqlite:///{external_op_db.as_posix()}", read_only=True)
    try:
        assert [r.manifest.run_id for r in verify_repo.list_runs()] == ["op-run-1"]
        assert verify_repo.get_event("op-ev-1") is not None
    finally:
        verify_repo.dispose()
    assert public_demo_is_ready(reconfigured) is False


def test_existing_database_inside_demo_dir_without_ownership_marker_fails_closed(
    tmp_path: Path,
) -> None:
    demo_dir = tmp_path / "demo_public"
    demo_dir.mkdir(parents=True)
    internal_db = demo_dir / "lumen_demo.db"
    expected_rows = [(10, "precious-data")]
    _create_unrelated_sqlite_db(internal_db, rows=expected_rows)

    # Even if an attacker or script leaves the output dir empty except for the DB,
    # or even if a valid output dir marker exists without DB ownership, fail closed.
    settings = _public_settings(tmp_path, demo_output_dir=demo_dir)
    with pytest.raises(PublicDemoError, match="ownership"):
        ensure_public_demo(settings)

    assert _read_unrelated_sqlite_rows(internal_db) == expected_rows

    # Also test: output dir has valid marker from instance A, DB has another instance's table or none.
    other_settings = _public_settings(tmp_path / "other_instance")
    ensure_public_demo(other_settings)
    other_db = other_settings.public_demo_paths.database_path

    # Point settings3 at an empty output_dir and copy other_db (owned by a different instance_id).
    settings3 = _public_settings(
        tmp_path / "instance3",
        demo_database_url=f"sqlite:///{other_db.as_posix()}",
    )
    with pytest.raises(PublicDemoError, match="does not belong|not owned|ownership"):
        ensure_public_demo(settings3)


def test_valid_previously_provisioned_public_demo_database_rebuilds_cleanly(
    tmp_path: Path,
) -> None:
    ext_db = tmp_path / "custom_demo" / "public_demo.sqlite"
    settings = _public_settings(
        tmp_path,
        demo_database_url=f"sqlite:///{ext_db.as_posix()}",
    )
    first = ensure_public_demo(settings)
    assert first.seeded is True
    assert PUBLIC_DEMO_DB_OWNER_TABLE in _sqlite_table_names(ext_db)

    # Invalidate session marker to force a full rebuild of the owned DB.
    settings.public_demo_session_path.write_text("{invalid", encoding="utf-8")
    rebuilt = ensure_public_demo(settings)
    assert rebuilt.seeded is True
    assert len(rebuilt.session.cameras) == PUBLIC_DEMO_CAMERA_COUNT
    assert public_demo_is_ready(settings) is True


def test_sqlite_busy_during_reset_fails_closed_without_unlinking_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    paths.session_path.write_text("{broken", encoding="utf-8")

    # Hold an exclusive SQLite write lock from another connection so reset encounters SQLITE_BUSY,
    # and also test simulated SQLITE_BUSY during clear_all.
    busy_err = sqlite3.OperationalError("database is locked")
    busy_err.sqlite_errorcode = sqlite3.SQLITE_BUSY  # type: ignore[attr-defined]

    def fail_clear_busy(self: Repository, *_: Any, **__: Any) -> int:
        raise busy_err

    monkeypatch.setattr(Repository, "clear_all", fail_clear_busy)

    with pytest.raises(PublicDemoError, match="could not be reset|locked"):
        ensure_public_demo(settings)

    # Database and its ownership/run rows must NOT be unlinked.
    assert paths.database_path.is_file()
    assert PUBLIC_DEMO_DB_OWNER_TABLE in _sqlite_table_names(paths.database_path)
    repo = Repository.from_url(paths.database_url, read_only=True)
    try:
        assert len(repo.list_runs()) == PUBLIC_DEMO_CAMERA_COUNT
    finally:
        repo.dispose()


def test_sqlite_exclusive_lock_from_peer_connection_does_not_unlink_db(
    tmp_path: Path,
) -> None:
    settings = _public_settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    paths.session_path.write_text("{broken", encoding="utf-8")

    # Acquire an exclusive lock on the DB so read/write queries hit SQLITE_BUSY.
    lock_conn = sqlite3.connect(paths.database_path, isolation_level=None)
    try:
        lock_conn.execute("BEGIN EXCLUSIVE")
        with pytest.raises(PublicDemoError):
            ensure_public_demo(settings)
    finally:
        lock_conn.execute("ROLLBACK")
        lock_conn.close()

    assert paths.database_path.is_file()
    assert PUBLIC_DEMO_DB_OWNER_TABLE in _sqlite_table_names(paths.database_path)


def test_permission_and_disk_full_failures_do_not_unlink_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Disk-full (SQLITE_FULL) during reset must fail closed and keep DB intact.
    settings_full = _public_settings(tmp_path / "full")
    ensure_public_demo(settings_full)
    paths_full = settings_full.public_demo_paths
    paths_full.session_path.write_text("{broken", encoding="utf-8")

    full_err = sqlite3.OperationalError("database or disk is full")
    full_err.sqlite_errorcode = sqlite3.SQLITE_FULL  # type: ignore[attr-defined]

    def fail_clear_full(self: Repository, *_: Any, **__: Any) -> int:
        raise full_err

    monkeypatch.setattr(Repository, "clear_all", fail_clear_full)
    with pytest.raises(PublicDemoError, match="could not be reset"):
        ensure_public_demo(settings_full)
    assert paths_full.database_path.is_file()

    # 2. Permission failure (read-only DB file / simulated EACCES) must not unlink DB.
    monkeypatch.undo()
    settings_perm = _public_settings(tmp_path / "perm")
    ensure_public_demo(settings_perm)
    paths_perm = settings_perm.public_demo_paths
    paths_perm.session_path.write_text("{broken", encoding="utf-8")

    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        paths_perm.database_path.chmod(0o444)
        try:
            with pytest.raises(PublicDemoError):
                ensure_public_demo(settings_perm)
            assert paths_perm.database_path.is_file()
        finally:
            paths_perm.database_path.chmod(0o600)
    else:
        def fail_perm(*_: Any, **__: Any) -> int:
            raise PermissionError("permission denied")

        monkeypatch.setattr(Repository, "clear_all", fail_perm)
        with pytest.raises(PublicDemoError):
            ensure_public_demo(settings_perm)
        assert paths_perm.database_path.is_file()


def test_symlink_and_sidecar_edge_cases_and_corrupt_recovery(
    tmp_path: Path,
) -> None:
    # 1. Symlinked WAL sidecar must fail closed without touching target.
    settings_wal = _public_settings(tmp_path / "wal_sym")
    ensure_public_demo(settings_wal)
    paths_wal = settings_wal.public_demo_paths
    victim = tmp_path / "victim_wal.txt"
    victim.write_text("keep-victim", encoding="utf-8")
    wal_path = Path(f"{paths_wal.database_path}-wal")
    wal_path.unlink(missing_ok=True)
    wal_path.symlink_to(victim)
    paths_wal.session_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(PublicDemoError, match="symlink"):
        ensure_public_demo(settings_wal)
    assert victim.read_text(encoding="utf-8") == "keep-victim"

    # 2. Orphan sidecar without a database file must fail closed.
    settings_orphan = _public_settings(tmp_path / "orphan")
    orphan_paths = settings_orphan.public_demo_paths
    orphan_paths.output_dir.mkdir(parents=True, exist_ok=True)
    orphan_journal = Path(f"{orphan_paths.database_path}-journal")
    orphan_journal.write_bytes(b"orphan-journal-data")
    with pytest.raises(PublicDemoError, match="sidecar"):
        ensure_public_demo(settings_orphan)
    assert orphan_journal.read_bytes() == b"orphan-journal-data"

    # 3. Corrupt external unowned file at LUMEN_DEMO_DATABASE_URL must NEVER be unlinked.
    corrupt_external = tmp_path / "ext_corrupt" / "mystery.db"
    corrupt_external.parent.mkdir(parents=True)
    corrupt_external.write_bytes(b"NOT_SQLITE_ENCRYPTED_OR_OTHER_FORMAT")
    settings_ext_corrupt = _public_settings(
        tmp_path / "ext_case",
        demo_database_url=f"sqlite:///{corrupt_external.as_posix()}",
    )
    with pytest.raises(PublicDemoError, match="ownership"):
        ensure_public_demo(settings_ext_corrupt)
    assert corrupt_external.read_bytes() == b"NOT_SQLITE_ENCRYPTED_OR_OTHER_FORMAT"

    # 4. Corrupt *owned* internal DB (previously provisioned by this instance) recovers cleanly.
    settings_owned_corrupt = _public_settings(tmp_path / "owned_corrupt")
    ensure_public_demo(settings_owned_corrupt)
    owned_paths = settings_owned_corrupt.public_demo_paths
    owned_paths.database_path.write_bytes(b"corrupted-after-crash")
    owned_paths.session_path.write_text("{broken", encoding="utf-8")
    recovered = ensure_public_demo(settings_owned_corrupt)
    assert recovered.seeded is True
    assert public_demo_is_ready(settings_owned_corrupt) is True


@pytest.mark.parametrize(
    "mismatch_kind",
    [
        "owner",
        "instance_id",
        "demo_id",
        "output_dir",
        "database_path",
        "null_demo_id",
        "empty_owner_table",
        "duplicate_owner_rows",
    ],
)
def test_ownership_mismatches_and_malformed_metadata_fail_closed_independently(
    tmp_path: Path,
    mismatch_kind: str,
) -> None:
    import shutil

    import lumen.demo.public as public_demo

    # Provision a valid baseline instance first to obtain a valid marker and DB.
    src_settings = _public_settings(tmp_path / "src")
    ensure_public_demo(src_settings)
    src_paths = src_settings.public_demo_paths
    src_marker = public_demo._read_ownership_marker(src_paths)
    assert src_marker is not None

    # Copy DB to an isolated target directory with its own marker.
    case_root = tmp_path / f"case_{mismatch_kind}"
    case_settings = _public_settings(case_root)
    case_paths = case_settings.public_demo_paths
    case_paths.output_dir.mkdir(parents=True)
    shutil.copy2(src_paths.database_path, case_paths.database_path)
    shutil.copy2(src_paths.session_path, case_paths.session_path)

    # Align DB ownership columns to case_paths first, then mutate exactly one field.
    with sqlite3.connect(case_paths.database_path) as conn:
        conn.execute("CREATE TABLE sentinel_data (k TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO sentinel_data (k) VALUES ('keep-intact')")
        conn.execute(
            f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET output_dir = ?, database_path = ?",
            (str(case_paths.output_dir.resolve()), str(case_paths.database_path.resolve())),
        )
        if mismatch_kind == "owner":
            conn.execute(f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET owner = 'other-owner'")
        elif mismatch_kind == "instance_id":
            conn.execute(f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET instance_id = 'wrong-instance'")
        elif mismatch_kind == "demo_id":
            conn.execute(f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET demo_id = 'other-demo-v9'")
        elif mismatch_kind == "output_dir":
            conn.execute(f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET output_dir = '/tmp/other_out'")
        elif mismatch_kind == "database_path":
            conn.execute(f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET database_path = '/tmp/other.db'")
        elif mismatch_kind == "null_demo_id":
            conn.execute(f"UPDATE {PUBLIC_DEMO_DB_OWNER_TABLE} SET demo_id = ''")
        elif mismatch_kind == "empty_owner_table":
            conn.execute(f"DELETE FROM {PUBLIC_DEMO_DB_OWNER_TABLE}")
        elif mismatch_kind == "duplicate_owner_rows":
            conn.execute(f"DROP TABLE {PUBLIC_DEMO_DB_OWNER_TABLE}")
            conn.execute(
                f"""
                CREATE TABLE {PUBLIC_DEMO_DB_OWNER_TABLE} (
                    id INTEGER PRIMARY KEY,
                    owner TEXT NOT NULL,
                    instance_id TEXT NOT NULL,
                    demo_id TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    database_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            for row_id in (1, 2):
                conn.execute(
                    f"""
                    INSERT INTO {PUBLIC_DEMO_DB_OWNER_TABLE} (
                        id, owner, instance_id, demo_id, output_dir, database_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row_id,
                        "lumen-public-demo",
                        src_marker.instance_id,
                        src_marker.demo_id,
                        str(case_paths.output_dir.resolve()),
                        str(case_paths.database_path.resolve()),
                        "2026-01-01T00:00:00+00:00",
                    ),
                )
        conn.commit()

    case_marker = src_marker.model_copy(
        update={
            "output_dir": str(case_paths.output_dir.resolve()),
            "database_path": str(case_paths.database_path.resolve()),
        }
    )
    public_demo._write_marker_payload(case_paths, case_marker)

    # Also drop session_path in case rebuild is attempted; DB must remain untouched and fail closed.
    case_paths.session_path.unlink()
    assert public_demo_is_ready(case_settings) is False
    with pytest.raises(PublicDemoError):
        ensure_public_demo(case_settings)

    assert case_paths.database_path.is_file()
    with sqlite3.connect(case_paths.database_path) as conn:
        assert conn.execute("SELECT k FROM sentinel_data").fetchall() == [("keep-intact",)]


@pytest.mark.parametrize(
    "crash_stage",
    [
        "before_db_create",
        "after_exclusive_create",
        "after_ownership_commit",
        "during_schema_migration",
        "after_schema_init_before_marker",
        "after_provisioned_before_session",
    ],
)
def test_crash_injection_during_all_six_provisioning_stages_recovers_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crash_stage: str,
) -> None:
    import lumen.demo.public as public_demo
    from lumen.storage import migrations

    class SimulatedCrash(BaseException):
        pass

    settings = _public_settings(tmp_path / f"crash_{crash_stage}")
    paths = settings.public_demo_paths

    if crash_stage == "before_db_create":
        monkeypatch.setattr(
            public_demo,
            "_create_staging_database_file",
            lambda *_, **__: (_ for _ in ()).throw(SimulatedCrash("crash 1")),
        )
    elif crash_stage == "after_exclusive_create":
        orig_create = public_demo._create_staging_database_file

        def crash_after_create(*args: Any, **kwargs: Any) -> None:
            orig_create(*args, **kwargs)
            raise SimulatedCrash("crash 2")

        monkeypatch.setattr(public_demo, "_create_staging_database_file", crash_after_create)
    elif crash_stage == "after_ownership_commit":
        orig_rec = public_demo._record_database_ownership

        def crash_after_rec(*args: Any, **kwargs: Any) -> None:
            orig_rec(*args, **kwargs)
            raise SimulatedCrash("crash 3")

        monkeypatch.setattr(public_demo, "_record_database_ownership", crash_after_rec)
    elif crash_stage == "during_schema_migration":
        def crash_migrations(*_: Any, **__: Any) -> list[str]:
            raise SimulatedCrash("crash 4")

        monkeypatch.setattr(migrations, "apply_migrations", crash_migrations)
        monkeypatch.setattr("lumen.storage.db.apply_migrations", crash_migrations)
    elif crash_stage == "after_schema_init_before_marker":
        monkeypatch.setattr(
            public_demo,
            "_mark_database_provisioned",
            lambda *_, **__: (_ for _ in ()).throw(SimulatedCrash("crash 5")),
        )
    elif crash_stage == "after_provisioned_before_session":
        monkeypatch.setattr(
            public_demo,
            "_write_session_marker",
            lambda *_, **__: (_ for _ in ()).throw(SimulatedCrash("crash 6")),
        )

    with pytest.raises(SimulatedCrash):
        ensure_public_demo(settings)

    assert public_demo_is_ready(settings) is False
    if crash_stage in {"before_db_create", "after_exclusive_create", "after_ownership_commit", "during_schema_migration"}:
        # Target DB was not even published yet before schema completion.
        assert not paths.database_path.exists()
    else:
        assert paths.database_path.is_file()

    # Clear injected fault and restart: recovery must be deterministic and idempotent.
    monkeypatch.undo()
    recovered = ensure_public_demo(settings)
    assert recovered.seeded is True
    assert public_demo_is_ready(settings) is True
    second = ensure_public_demo(settings)
    assert second.seeded is False


def test_symlink_and_lexical_traversal_paths_rejected_before_normalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import ValidationError

    import lumen.demo.public as public_demo

    target = tmp_path / "target_dir"
    target.mkdir()
    symlink = tmp_path / "symlink"
    symlink.symlink_to(target)

    # 1. Absolute symlink/../leaf for demo_output_dir and demo_database_url.
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(tmp_path, demo_output_dir=symlink / ".." / "leaf_out")
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(
            tmp_path,
            demo_database_url=f"sqlite:///{(symlink / '..' / 'leaf.db').as_posix()}",
        )

    # 2. Relative symlink/../leaf from tmp_path cwd.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(tmp_path, demo_output_dir=Path("symlink/../rel_leaf_out"))
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(
            tmp_path,
            demo_database_url="sqlite:///symlink/../rel_leaf.db",
        )

    # 3. Relative path without '..' and without symlinks works; plain '..' traversal is rejected.
    with pytest.raises(ValidationError, match="traversal"):
        _public_settings(tmp_path, demo_output_dir=Path("target_dir/../plain_traversal_out"))
    with pytest.raises(ValidationError, match="traversal"):
        _public_settings(tmp_path, demo_database_url="sqlite:///target_dir/../plain_traversal.db")

    # 4. Symlinked DB file and symlinked -shm/-journal sidecars.
    settings_sym = _public_settings(tmp_path / "sidecar_test")
    ensure_public_demo(settings_sym)
    p_sym = settings_sym.public_demo_paths
    victim = tmp_path / "victim_sidecar.txt"
    victim.write_text("do-not-touch", encoding="utf-8")
    for suffix in ("-shm", "-journal"):
        sc = Path(f"{p_sym.database_path}{suffix}")
        sc.unlink(missing_ok=True)
        sc.symlink_to(victim)
        with pytest.raises(PublicDemoError, match="symlink"):
            ensure_public_demo(settings_sym)
        sc.unlink()
    assert victim.read_text(encoding="utf-8") == "do-not-touch"

    # 5. Path replaced between validation and use.
    settings_race = _public_settings(tmp_path / "race_replace")
    victim_dir = tmp_path / "victim_race_dir"
    victim_dir.mkdir()
    orig_validate = public_demo._validate_output_dir_safety

    def swap_output_after_validate(s: Settings, p: Any) -> None:
        orig_validate(s, p)
        p.output_dir.parent.mkdir(parents=True, exist_ok=True)
        if not p.output_dir.exists() and not p.output_dir.is_symlink():
            p.output_dir.symlink_to(victim_dir)

    monkeypatch.setattr(public_demo, "_validate_output_dir_safety", swap_output_after_validate)
    with pytest.raises(PublicDemoError, match="symlink"):
        ensure_public_demo(settings_race)
    assert list(victim_dir.iterdir()) == []


def test_sqlite_error_classification_ignores_misleading_filenames_and_inspects_chain(
    tmp_path: Path,
) -> None:
    from sqlalchemy.exc import OperationalError

    import lumen.demo.public as public_demo

    # 1. Real SQLite SQLITE_ERROR on misleading filename 'corrupt-production.db' -> NOT corruption.
    corrupt_named_db = tmp_path / "corrupt-production.db"
    _create_unrelated_sqlite_db(corrupt_named_db, rows=[(1, "real-prod")])
    with sqlite3.connect(corrupt_named_db) as conn:
        try:
            conn.execute(f'SELECT * FROM "{corrupt_named_db.name}"')
        except sqlite3.Error as sq_err:
            wrapped = OperationalError("SELECT ...", {}, sq_err)
            assert public_demo._classify_sqlite_error(sq_err) == "other"
            assert public_demo._classify_sqlite_error(wrapped) == "other"

    # 2. Misleading filename 'not-corrupt-but-busy.db' with SQLITE_BUSY and unknown error -> never corruption.
    busy_err = sqlite3.OperationalError(
        f"unable to open /var/data/{tmp_path.name}/not-corrupt-but-busy.db: database is locked"
    )
    busy_err.sqlite_errorcode = sqlite3.SQLITE_BUSY  # type: ignore[attr-defined]
    assert public_demo._classify_sqlite_error(OperationalError("stmt", {}, busy_err)) == "transient"

    generic_err = sqlite3.OperationalError("no such column: not-corrupt-but-busy.db")
    generic_err.sqlite_errorcode = sqlite3.SQLITE_ERROR  # type: ignore[attr-defined]
    assert public_demo._classify_sqlite_error(OperationalError("stmt", {}, generic_err)) == "other"

    # 3. Genuine SQLITE_CORRUPT wrapped by SQLAlchemy -> corruption.
    real_corrupt = sqlite3.DatabaseError("database disk image is malformed")
    real_corrupt.sqlite_errorcode = sqlite3.SQLITE_CORRUPT  # type: ignore[attr-defined]
    assert public_demo._classify_sqlite_error(OperationalError("stmt", {}, real_corrupt)) == "corruption"

    # 4. Ensure ensure_public_demo never unlinks 'corrupt-production.db'.
    settings = _public_settings(
        tmp_path / "misleading_case",
        demo_database_url=f"sqlite:///{corrupt_named_db.as_posix()}",
    )
    with pytest.raises(PublicDemoError):
        ensure_public_demo(settings)
    assert _read_unrelated_sqlite_rows(corrupt_named_db) == [(1, "real-prod")]


def test_bootstrap_lock_private_dir_rejects_symlinks_bad_perms_ownership_and_serializes_processes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import stat
    import subprocess
    import sys

    import lumen.demo.public as public_demo

    # 1. Default lock directory is an owner-private subdirectory, not shared /tmp root.
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    lock_dir = public_demo._bootstrap_lock_dir()
    assert lock_dir != Path("/tmp")
    assert lock_dir.parent == Path(os.path.realpath(lock_dir.parent)) or "lumen-public-demo-locks" in lock_dir.name

    # 2. Pre-created symlink lock file fails closed.
    priv_dir = tmp_path / "priv_locks"
    priv_dir.mkdir(mode=0o700)
    victim = tmp_path / "lock_victim.txt"
    victim.write_text("keep", encoding="utf-8")
    sym_lock = priv_dir / "demo.bootstrap.lock"
    sym_lock.symlink_to(victim)
    with pytest.raises(PublicDemoError, match="symlink"), public_demo._exclusive_bootstrap_lock(sym_lock):
        pass
    assert victim.read_text(encoding="utf-8") == "keep"

    # 3. Unexpected permissions on lock directory or lock file fail closed.
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        bad_dir = tmp_path / "bad_perm_dir"
        bad_dir.mkdir(mode=0o755)
        bad_dir.chmod(0o755)
        with pytest.raises(PublicDemoError, match="permissions"), public_demo._exclusive_bootstrap_lock(bad_dir / "x.lock"):
            pass

        good_dir = tmp_path / "good_perm_dir"
        good_dir.mkdir(mode=0o700)
        bad_file = good_dir / "bad.lock"
        bad_file.write_text("", encoding="utf-8")
        bad_file.chmod(0o644)
        with pytest.raises(PublicDemoError, match="permissions"), public_demo._exclusive_bootstrap_lock(bad_file):
            pass

    # 4. Unexpected ownership (simulated st_uid mismatch) fails closed.
    if hasattr(os, "geteuid"):
        real_fstat = os.fstat
        fake_uid = os.geteuid() + 1

        def fake_fstat_other_owner(fd: int) -> os.stat_result:
            st = real_fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                vals = list(st)
                vals[4] = fake_uid
                return os.stat_result(vals)
            return st

        monkeypatch.setattr(os, "fstat", fake_fstat_other_owner)
        with pytest.raises(PublicDemoError, match="owner"), public_demo._exclusive_bootstrap_lock(
            tmp_path / "owner_dir" / "o.lock"
        ):
            pass
        monkeypatch.undo()

    # 5. Real cross-process simultaneous bootstrap using two subprocesses.
    demo_out = tmp_path / "proc_demo"
    xdg_dir = tmp_path / "xdg_runtime"
    xdg_dir.mkdir(mode=0o700)
    env = {
        **os.environ,
        "LUMEN_DEMO_MODE": "public",
        "LUMEN_DEMO_OUTPUT_DIR": str(demo_out),
        "LUMEN_OUTPUT_DIR": str(tmp_path / "op_out"),
        "LUMEN_DATABASE_URL": f"sqlite:///{(tmp_path / 'op.db').as_posix()}",
        "XDG_RUNTIME_DIR": str(xdg_dir),
    }
    script = (
        "import json; from lumen.config import Settings; from lumen.demo.public import ensure_public_demo; "
        "res = ensure_public_demo(Settings()); print(json.dumps({'seeded': res.seeded}))"
    )
    p1 = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out1, err1 = p1.communicate(timeout=120)
    out2, err2 = p2.communicate(timeout=120)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2
    import json

    seeded_flags = {json.loads(out1.strip())["seeded"], json.loads(out2.strip())["seeded"]}
    assert seeded_flags == {True, False}


def test_toctou_database_replacement_between_verify_and_sqlalchemy_open_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    import lumen.demo.public as public_demo

    settings = _public_settings(tmp_path / "toctou_case")
    ensure_public_demo(settings)
    paths = settings.public_demo_paths
    paths.session_path.write_text("{broken", encoding="utf-8")

    unrelated_db = tmp_path / "swapped_unrelated.db"
    _create_unrelated_sqlite_db(unrelated_db, rows=[(99, "precious-op")])
    unrelated_bytes = unrelated_db.read_bytes()
    unrelated_sha = hashlib.sha256(unrelated_bytes).hexdigest()

    orig_verify = public_demo._verify_database_ownership_with_identity
    swapped = {"done": False}

    def swap_db_after_verify(*args: Any, **kwargs: Any) -> Any:
        res = orig_verify(*args, **kwargs)
        if not swapped["done"]:
            swapped["done"] = True
            os.replace(unrelated_db, paths.database_path)
        return res

    monkeypatch.setattr(public_demo, "_verify_database_ownership_with_identity", swap_db_after_verify)
    with pytest.raises(PublicDemoError):
        ensure_public_demo(settings)

    # Swapped unrelated DB must remain completely unmodified (not even WAL header change).
    assert hashlib.sha256(paths.database_path.read_bytes()).hexdigest() == unrelated_sha
    assert _read_unrelated_sqlite_rows(paths.database_path) == [(99, "precious-op")]


def test_readonly_wal_inspection_preserves_operational_data_and_sidecars(
    tmp_path: Path,
) -> None:
    import hashlib

    import lumen.demo.public as public_demo

    # Case A: Cleanly closed WAL-mode unrelated DB (no -wal/-shm files on disk).
    closed_wal = tmp_path / "closed_wal" / "op.db"
    closed_wal.parent.mkdir(parents=True)
    c1 = sqlite3.connect(closed_wal)
    c1.execute("PRAGMA journal_mode=WAL")
    c1.execute("CREATE TABLE ops (id INTEGER PRIMARY KEY, val TEXT NOT NULL)")
    c1.execute("INSERT INTO ops VALUES (1, 'alpha')")
    c1.commit()
    c1.close()
    assert not Path(f"{closed_wal}-wal").exists()
    assert not Path(f"{closed_wal}-shm").exists()
    closed_sha = hashlib.sha256(closed_wal.read_bytes()).hexdigest()

    settings_a = _public_settings(
        tmp_path / "demo_a",
        demo_database_url=f"sqlite:///{closed_wal.as_posix()}",
    )
    with pytest.raises(PublicDemoError):
        ensure_public_demo(settings_a)

    # Zero sidecars created and .db untouched.
    assert not Path(f"{closed_wal}-wal").exists()
    assert not Path(f"{closed_wal}-shm").exists()
    assert hashlib.sha256(closed_wal.read_bytes()).hexdigest() == closed_sha

    # Case B: Active WAL-mode unrelated DB with -wal and -shm present.
    active_wal = tmp_path / "active_wal" / "op.db"
    active_wal.parent.mkdir(parents=True)
    c2 = sqlite3.connect(active_wal)
    c2.execute("PRAGMA journal_mode=WAL")
    c2.execute("CREATE TABLE ops (id INTEGER PRIMARY KEY, val TEXT NOT NULL)")
    c2.execute("INSERT INTO ops VALUES (1, 'beta')")
    c2.commit()
    try:
        wal_file = Path(f"{active_wal}-wal")
        shm_file = Path(f"{active_wal}-shm")
        assert wal_file.is_file() and shm_file.is_file()
        db_sha_before = hashlib.sha256(active_wal.read_bytes()).hexdigest()
        wal_sha_before = hashlib.sha256(wal_file.read_bytes()).hexdigest()

        settings_b = _public_settings(
            tmp_path / "demo_b",
            demo_database_url=f"sqlite:///{active_wal.as_posix()}",
        )
        with pytest.raises(PublicDemoError):
            ensure_public_demo(settings_b)

        # Persistent .db and -wal contents and operational rows remain completely unaltered;
        # only SQLite's -shm coordination index may be mapped by SQLite WAL reader protocol.
        assert hashlib.sha256(active_wal.read_bytes()).hexdigest() == db_sha_before
        assert hashlib.sha256(wal_file.read_bytes()).hexdigest() == wal_sha_before
        assert c2.execute("SELECT id, val FROM ops").fetchall() == [(1, "beta")]
        assert public_demo.PUBLIC_DEMO_DB_OWNER_TABLE not in _sqlite_table_names(active_wal)
    finally:
        c2.close()
