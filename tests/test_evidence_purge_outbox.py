"""Fault-injection tests for Finding 07: transactional evidence purge outbox."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import get_settings
from lumen.schemas import ReviewStatus
from lumen.storage import Repository
from lumen.storage import repository as repository_module
from tests.helpers import make_event, seed_run


def test_purge_commits_event_deletion_and_audit_when_second_file_unlink_fails(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-1"
    old_event = make_event(
        event_id="ev-old",
        start_timestamp=now - timedelta(days=60),
        clip_path="clips/ev-old.mp4",
        keyframe_paths=("keyframes/kf1.jpg", "keyframes/kf2.jpg"),
    )
    seed_run(repository, run_dir, [old_event])
    repository.review_event("ev-old", ReviewStatus.DISMISSED, note="checked", actor="local")

    clip_file = (run_dir / "clips" / "ev-old.mp4").resolve()
    kf1_file = (run_dir / "keyframes" / "kf1.jpg").resolve()
    kf2_file = (run_dir / "keyframes" / "kf2.jpg").resolve()

    unlink_evidence = repository_module._safe_unlink_evidence
    fail_once = {"triggered": False}

    def fault_unlink(run_output_dir: str, relative_path: str) -> str:
        if relative_path == "keyframes/kf1.jpg" and not fail_once["triggered"]:
            fail_once["triggered"] = True
            raise PermissionError("injected fault deleting second file")
        return unlink_evidence(run_output_dir, relative_path)

    monkeypatch.setattr(repository_module, "_safe_unlink_evidence", fault_unlink)

    result = repository.purge(30, dry_run=False, now=now, actor="admin")
    assert result.events == 1

    # DB deletion and audit trail MUST survive the post-commit unlink failure.
    assert repository.get_event("ev-old") is None
    assert repository.get_clip("ev-old") is None
    audits = repository.list_recent_audit()
    assert [a.action for a in audits] == ["purge", "review"]

    # File 1 (clip) and file 3 (kf2) were deleted; file 2 (kf1) failed and was preserved for retry.
    assert not clip_file.exists()
    assert kf1_file.exists()
    assert not kf2_file.exists()

    outbox = repository.list_evidence_deletions()
    by_rel = {entry.relative_path: entry for entry in outbox}
    assert by_rel["clips/ev-old.mp4"].status == "completed"
    assert by_rel["keyframes/kf1.jpg"].status == "failed"
    assert by_rel["keyframes/kf1.jpg"].attempts == 1
    assert "injected fault" in (by_rel["keyframes/kf1.jpg"].last_error or "")
    assert by_rel["keyframes/kf2.jpg"].status == "completed"

    # Retry reconciliation after fault clears.
    monkeypatch.undo()
    reconciled = repository.reconcile_evidence_deletions(now=now + timedelta(minutes=1))
    assert reconciled.processed == 1
    assert reconciled.deleted == 1
    assert reconciled.failed == 0
    assert not kf1_file.exists()

    outbox_after = repository.list_evidence_deletions()
    assert all(entry.status == "completed" for entry in outbox_after)


def test_process_interruption_after_commit_recovers_after_restart_and_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'crash.db').as_posix()}"
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-crash"
    old_event = make_event(
        event_id="ev-crash",
        start_timestamp=now - timedelta(days=45),
        clip_path="clips/ev-crash.mp4",
        keyframe_paths=("keyframes/crash-kf.jpg",),
    )

    repo1 = Repository.from_url(db_url)
    repo1.initialize()
    seed_run(repo1, run_dir, [old_event])

    class SimulatedCrash(BaseException):
        pass

    def crash_after_commit(*_: Any, **__: Any) -> Any:
        raise SimulatedCrash("SIGKILL right after DB commit")

    monkeypatch.setattr(repo1, "reconcile_evidence_deletions", crash_after_commit)

    with pytest.raises(SimulatedCrash):
        repo1.purge(30, dry_run=False, now=now, actor="local")
    repo1.dispose()

    # Files still exist on disk because the process died immediately after DB commit.
    assert (run_dir / "clips" / "ev-crash.mp4").is_file()
    assert (run_dir / "keyframes" / "crash-kf.jpg").is_file()

    # Simulate process restart with a brand new Repository instance.
    repo2 = Repository.from_url(db_url)
    try:
        assert repo2.get_event("ev-crash") is None
        pending = repo2.list_evidence_deletions(status="pending")
        assert len(pending) == 2

        first_rec = repo2.reconcile_evidence_deletions(now=now + timedelta(minutes=5))
        assert first_rec.processed == 2
        assert first_rec.deleted == 2
        assert first_rec.failed == 0
        assert not (run_dir / "clips" / "ev-crash.mp4").exists()
        assert not (run_dir / "keyframes" / "crash-kf.jpg").exists()

        # Repeated reconciliation is an idempotent no-op.
        second_rec = repo2.reconcile_evidence_deletions(now=now + timedelta(minutes=6))
        assert second_rec.processed == 0
        assert second_rec.deleted == 0
        assert second_rec.failed == 0
    finally:
        repo2.dispose()


def test_reconciliation_handles_missing_files_idempotently(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-missing"
    old_event = make_event(
        event_id="ev-missing",
        start_timestamp=now - timedelta(days=45),
        clip_path="clips/ev-missing.mp4",
    )
    seed_run(repository, run_dir, [old_event])

    # Interrupt post-commit deletion, manually remove the file, then reconcile.
    monkeypatch.setattr(
        repository,
        "reconcile_evidence_deletions",
        lambda **_: None,  # type: ignore[arg-type,return-value]
    )
    repository.purge(30, dry_run=False, now=now)
    monkeypatch.undo()

    (run_dir / "clips" / "ev-missing.mp4").unlink()

    rec = repository.reconcile_evidence_deletions(now=now + timedelta(seconds=30))
    assert rec.processed == 1
    assert rec.deleted == 0
    assert rec.missing_files == 1
    assert rec.failed == 0
    entries = repository.list_evidence_deletions()
    assert entries[0].status == "completed"


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX directory permissions")
def test_reconciliation_preserves_failed_permission_errors_and_retries_via_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root bypasses POSIX directory write permissions")

    db_url = f"sqlite:///{(tmp_path / 'perm.db').as_posix()}"
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-perm"
    old_event = make_event(
        event_id="ev-perm",
        start_timestamp=now - timedelta(days=45),
        clip_path="clips/ev-perm.mp4",
    )
    repo = Repository.from_url(db_url)
    repo.initialize()
    seed_run(repo, run_dir, [old_event])

    clips_dir = run_dir / "clips"
    clip_file = clips_dir / "ev-perm.mp4"
    clips_dir.chmod(0o555)
    try:
        repo.purge(30, dry_run=False, now=now, actor="local")
        assert repo.get_event("ev-perm") is None
        assert clip_file.is_file()
        failed_entries = repo.list_evidence_deletions(status="failed")
        assert len(failed_entries) == 1
        assert failed_entries[0].attempts == 1
        assert failed_entries[0].last_error is not None
    finally:
        clips_dir.chmod(0o755)
        repo.dispose()

    # Recover via `lumen purge --reconcile-only` CLI after permissions are restored.
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", db_url)
    get_settings.cache_clear()
    try:
        runner = CliRunner()
        res = runner.invoke(app, ["purge", "--reconcile-only"])
        assert res.exit_code == 0, res.output
        assert "deleted=1" in res.output
        assert not clip_file.exists()
    finally:
        get_settings.cache_clear()


def test_reconciliation_never_deletes_evidence_still_referenced_by_valid_event(
    repository: Repository,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-shared"
    shared_clip = "clips/shared.mp4"
    old_event = make_event(
        event_id="ev-old-shared",
        start_timestamp=now - timedelta(days=60),
        clip_path=shared_clip,
    )
    active_event = make_event(
        event_id="ev-active-shared",
        start_timestamp=now - timedelta(days=1),
        clip_path=shared_clip,
    )
    seed_run(repository, run_dir, [old_event, active_event])

    # Defer reconciliation until after purge commits to test reconcile_evidence_deletions directly,
    # and also verify purge itself never deletes shared evidence.
    repository.purge(30, dry_run=False, now=now)

    assert repository.get_event("ev-old-shared") is None
    assert repository.get_event("ev-active-shared") is not None
    assert (run_dir / shared_clip).is_file()

    entries = repository.list_evidence_deletions()
    assert len(entries) == 1
    assert entries[0].status == "skipped_referenced"
    assert entries[0].completed_at is None

    # Calling reconcile again while referenced re-evaluates safely without deleting.
    rec = repository.reconcile_evidence_deletions()
    assert rec.processed == 1
    assert rec.deleted == 0
    assert rec.skipped_referenced == 1
    assert (run_dir / shared_clip).is_file()


def test_purge_rollback_leaves_no_outbox_entries_and_deletes_no_files(
    repository: Repository,
    tmp_path: Path,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-rollback"
    old_event = make_event(
        event_id="ev-rb",
        start_timestamp=now - timedelta(days=60),
        clip_path="clips/ev-rb.mp4",
    )
    seed_run(repository, run_dir, [old_event])

    def abort_hook(_: Any) -> None:
        raise RuntimeError("audit failure triggers rollback")

    with pytest.raises(RuntimeError, match="audit failure"):
        repository.purge(30, dry_run=False, now=now, session_hook=abort_hook)

    assert repository.get_event("ev-rb") is not None
    assert (run_dir / "clips" / "ev-rb.mp4").is_file()
    assert repository.list_evidence_deletions() == []


def test_skipped_referenced_becomes_eligible_and_deleted_when_last_reference_disappears(
    repository: Repository,
    tmp_path: Path,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-reeval"
    shared_clip = "clips/shared.mp4"
    old_event = make_event(
        event_id="ev-old",
        run_id="run-old",
        start_timestamp=now - timedelta(days=60),
        clip_path=shared_clip,
    )
    active_event = make_event(
        event_id="ev-active",
        run_id="run-active",
        start_timestamp=now - timedelta(days=1),
        clip_path=shared_clip,
    )
    seed_run(repository, run_dir, [old_event], run_id="run-old")
    seed_run(repository, run_dir, [active_event], run_id="run-active")

    repository.purge(30, dry_run=False, now=now)
    entries = repository.list_evidence_deletions()
    assert len(entries) == 1
    assert entries[0].status == "skipped_referenced"
    assert entries[0].completed_at is None
    assert (run_dir / shared_clip).is_file()

    # Remove the remaining reference by replacing run-active without ev-active.
    from tests.helpers import make_manifest

    repository.save_run(
        make_manifest(run_id="run-active", started_at=now - timedelta(days=1)),
        run_dir,
        events=[],
        replace=True,
    )
    assert repository.get_event("ev-active") is None

    rec = repository.reconcile_evidence_deletions(now=now + timedelta(minutes=1))
    assert rec.processed == 1
    assert rec.deleted == 1
    assert rec.skipped_referenced == 0
    assert not (run_dir / shared_clip).exists()

    entries_after = repository.list_evidence_deletions()
    assert len(entries_after) == 1
    assert entries_after[0].status == "completed"
    assert entries_after[0].completed_at is not None

    # Repeated reconciliation is an idempotent no-op.
    rec_repeat = repository.reconcile_evidence_deletions(now=now + timedelta(minutes=2))
    assert rec_repeat.processed == 0
    assert rec_repeat.deleted == 0
    assert rec_repeat.failed == 0


def test_concurrent_writer_and_reconciler_never_commit_dangling_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from lumen.storage.db import StorageError
    from tests.helpers import make_manifest

    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    for iteration in range(12):
        db_url = f"sqlite:///{(tmp_path / f'race_{iteration}.db').as_posix()}"
        run_dir = tmp_path / f"run-race-{iteration}"
        shared_clip = "clips/shared.mp4"

        repo_setup = Repository.from_url(db_url)
        repo_setup.initialize()
        old_ev = make_event(
            event_id=f"ev-old-{iteration}",
            run_id="run-old",
            start_timestamp=now - timedelta(days=60),
            clip_path=shared_clip,
        )
        seed_run(repo_setup, run_dir, [old_ev], run_id="run-old")
        # Defer reconciliation so outbox holds a pending entry for shared_clip.
        monkeypatch.setattr(repo_setup, "reconcile_evidence_deletions", lambda **_: None)
        repo_setup.purge(30, dry_run=False, now=now)
        monkeypatch.undo()
        repo_setup.dispose()

        assert (run_dir / shared_clip).is_file()

        repo_writer = Repository.from_url(db_url)
        repo_reconciler = Repository.from_url(db_url)
        barrier = threading.Barrier(2)
        writer_outcome: dict[str, Any] = {"ok": False, "error": None}
        reconcile_outcome: dict[str, Any] = {"res": None, "error": None}

        new_ev = make_event(
            event_id=f"ev-new-{iteration}",
            run_id="run-new",
            start_timestamp=now,
            clip_path=shared_clip,
        )

        def run_writer(
            b: threading.Barrier = barrier,
            writer: Repository = repo_writer,
            r_dir: Path = run_dir,
            ev: Any = new_ev,
            out: dict[str, Any] = writer_outcome,
        ) -> None:
            b.wait(timeout=10)
            try:
                writer.save_run(
                    make_manifest(run_id="run-new", started_at=now),
                    r_dir,
                    events=[ev],
                )
                out["ok"] = True
            except StorageError as exc:
                out["error"] = exc
            except BaseException as exc:  # pragma: no cover
                out["error"] = exc

        def run_reconciler(
            b: threading.Barrier = barrier,
            reconciler: Repository = repo_reconciler,
            out: dict[str, Any] = reconcile_outcome,
        ) -> None:
            b.wait(timeout=10)
            try:
                out["res"] = reconciler.reconcile_evidence_deletions(now=now)
            except BaseException as exc:  # pragma: no cover
                out["error"] = exc

        t_w = threading.Thread(target=run_writer)
        t_r = threading.Thread(target=run_reconciler)
        t_w.start()
        t_r.start()
        t_w.join(timeout=15)
        t_r.join(timeout=15)
        repo_writer.dispose()
        repo_reconciler.dispose()

        assert reconcile_outcome["error"] is None
        verify = Repository.from_url(db_url, read_only=True)
        try:
            saved_ev = verify.get_event(f"ev-new-{iteration}")
            saved_clip = verify.get_clip(f"ev-new-{iteration}")
            file_exists = (run_dir / shared_clip).is_file()
            # Core invariant: NEVER have a committed EventRow or ClipRow pointing to a missing file.
            if saved_ev is not None or saved_clip is not None:
                assert file_exists is True
                assert saved_ev is not None and saved_clip is not None
            else:
                assert isinstance(writer_outcome["error"], StorageError)
        finally:
            verify.dispose()


def test_crash_after_unlink_before_outbox_commit_prevents_dangling_save_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.orm import Session

    from lumen.storage.db import StorageError
    from tests.helpers import make_manifest

    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    db_url = f"sqlite:///{(tmp_path / 'crash_unlink.db').as_posix()}"
    run_dir = tmp_path / "run-crash-unlink"
    shared_clip = "clips/shared.mp4"

    repo = Repository.from_url(db_url)
    repo.initialize()
    seed_run(
        repo,
        run_dir,
        [make_event(event_id="ev-old", run_id="run-old", start_timestamp=now - timedelta(days=60), clip_path=shared_clip)],
        run_id="run-old",
    )
    monkeypatch.setattr(repo, "reconcile_evidence_deletions", lambda **_: None)
    repo.purge(30, dry_run=False, now=now)
    monkeypatch.undo()

    class SimulatedCrash(BaseException):
        pass

    orig_commit = Session.commit
    crash_next = {"armed": False}

    unlink_evidence = repository_module._safe_unlink_evidence

    def crash_on_outbox_commit(self: Session) -> None:
        if crash_next["armed"]:
            crash_next["armed"] = False
            raise SimulatedCrash("crash after unlink before outbox commit")
        orig_commit(self)

    def arm_crash_on_unlink(run_output_dir: str, relative_path: str) -> str:
        outcome = unlink_evidence(run_output_dir, relative_path)
        if relative_path == shared_clip and outcome == "deleted":
            crash_next["armed"] = True
        return outcome

    monkeypatch.setattr(repository_module, "_safe_unlink_evidence", arm_crash_on_unlink)
    monkeypatch.setattr(Session, "commit", crash_on_outbox_commit)

    with pytest.raises(SimulatedCrash):
        repo.reconcile_evidence_deletions(now=now)
    monkeypatch.undo()

    # Physical file was unlinked, but outbox commit rolled back to pending.
    assert not (run_dir / shared_clip).exists()
    assert repo.list_evidence_deletions(status="pending")[0].outbox_id == 1

    # A writer attempting to save a new event referencing the deleted file is blocked.
    with pytest.raises(StorageError, match="already deleted|missing"):
        repo.save_run(
            make_manifest(run_id="run-new", started_at=now),
            run_dir,
            events=[make_event(event_id="ev-new", run_id="run-new", start_timestamp=now, clip_path=shared_clip)],
        )
    assert repo.get_event("ev-new") is None

    # Recovery reconciliation sees the file is already missing and completes idempotently.
    rec = repo.reconcile_evidence_deletions(now=now + timedelta(minutes=1))
    assert rec.processed == 1
    assert rec.missing_files == 1
    assert rec.failed == 0
    assert repo.list_evidence_deletions(status="completed")[0].completed_at is not None
    repo.dispose()


def test_postgresql_write_session_acquires_advisory_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from lumen.storage.db import Database

    db = Database("sqlite:///:memory:")
    db._memory_write_lock = None
    executed: list[str] = []
    fake_session = MagicMock()
    fake_session.execute.side_effect = lambda stmt: executed.append(str(stmt))
    monkeypatch.setattr(db.engine.dialect, "name", "postgresql")
    monkeypatch.setattr(db, "_session_factory", lambda: fake_session)

    with db.write_session():
        pass

    assert any("pg_advisory_xact_lock" in sql for sql in executed)
    fake_session.commit.assert_called_once()
    fake_session.close.assert_called_once()
    db.dispose()


def test_symlinked_run_output_dir_leaves_external_sentinel_untouched(
    repository: Repository,
    tmp_path: Path,
) -> None:
    from lumen.storage.models import EvidenceDeletionOutboxRow

    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    external_dir = tmp_path / "external_victim"
    (external_dir / "clips").mkdir(parents=True)
    sentinel = external_dir / "clips" / "sentinel.mp4"
    sentinel.write_bytes(b"DO-NOT-DELETE")

    symlink_root = tmp_path / "symlink_run_dir"
    symlink_root.symlink_to(external_dir)

    with repository.database.write_session() as session:
        session.add(
            EvidenceDeletionOutboxRow(
                event_id="ev-sym",
                run_id="run-sym",
                run_output_dir=str(symlink_root),
                relative_path="clips/sentinel.mp4",
                status="pending",
                attempts=0,
                last_error=None,
                created_at=now.isoformat(),
                updated_at=now.isoformat(),
                completed_at=None,
            )
        )

    rec = repository.reconcile_evidence_deletions(now=now)
    assert rec.processed == 1
    assert rec.deleted == 0
    assert rec.skipped_unsafe == 1
    assert sentinel.read_bytes() == b"DO-NOT-DELETE"
    entries = repository.list_evidence_deletions()
    assert entries[0].status == "skipped_unsafe"


def test_mixed_outbox_batch_with_null_byte_traversal_valid_and_missing(
    repository: Repository,
    tmp_path: Path,
) -> None:
    from lumen.storage.models import EvidenceDeletionOutboxRow

    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-mixed"
    (run_dir / "clips").mkdir(parents=True)
    valid_file = run_dir / "clips" / "valid.mp4"
    valid_file.write_bytes(b"valid-video-bytes")
    outside_secret = tmp_path / "escape.mp4"
    outside_secret.write_bytes(b"keep-outside")

    with repository.database.write_session() as session:
        for idx, rel in enumerate(
            (
                "clips/bad\x00.mp4",
                "../escape.mp4",
                "clips/valid.mp4",
                "clips/missing.mp4",
            ),
            start=1,
        ):
            session.add(
                EvidenceDeletionOutboxRow(
                    event_id=f"ev-{idx}",
                    run_id="run-mixed",
                    run_output_dir=str(run_dir),
                    relative_path=rel,
                    status="pending",
                    attempts=0,
                    last_error=None,
                    created_at=now.isoformat(),
                    updated_at=now.isoformat(),
                    completed_at=None,
                )
            )

    rec = repository.reconcile_evidence_deletions(now=now)
    assert rec.processed == 4
    assert rec.deleted == 1
    assert rec.missing_files == 1
    assert rec.skipped_unsafe == 2
    assert rec.failed == 0
    assert not valid_file.exists()
    assert outside_secret.read_bytes() == b"keep-outside"

    by_rel = {entry.relative_path: entry for entry in repository.list_evidence_deletions()}
    assert by_rel["clips/bad\x00.mp4"].status == "skipped_unsafe"
    assert by_rel["../escape.mp4"].status == "skipped_unsafe"
    assert by_rel["clips/valid.mp4"].status == "completed"
    assert by_rel["clips/missing.mp4"].status == "completed"


def test_multiple_outbox_rows_duplicate_refs_and_migration_idempotency(
    tmp_path: Path,
) -> None:
    from lumen.storage import apply_migrations

    db_url = f"sqlite:///{(tmp_path / 'multi_ob.db').as_posix()}"
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_dir = tmp_path / "run-multi"
    shared_clip = "clips/shared.mp4"

    repo = Repository.from_url(db_url)
    repo.initialize()
    # Repeated initialize / apply_migrations is idempotent.
    assert apply_migrations(repo.database.engine) == []
    repo.initialize()

    ev1 = make_event(event_id="ev-1", run_id="run-1", start_timestamp=now - timedelta(days=60), clip_path=shared_clip)
    ev2 = make_event(event_id="ev-2", run_id="run-1", start_timestamp=now - timedelta(days=60), clip_path=shared_clip)
    ev3 = make_event(event_id="ev-3", run_id="run-2", start_timestamp=now - timedelta(days=1), clip_path=shared_clip)
    seed_run(repo, run_dir, [ev1, ev2], run_id="run-1")
    seed_run(repo, run_dir, [ev3], run_id="run-2")

    # Purge creates two outbox rows for the same path, both blocked by ev-3 (and its ClipRow).
    repo.purge(30, dry_run=False, now=now)
    entries = repo.list_evidence_deletions()
    assert len(entries) == 2
    assert all(e.status == "skipped_referenced" for e in entries)
    assert (run_dir / shared_clip).is_file()

    # Now purge ev-3 too; all outbox rows complete cleanly (1 deleted + 2 missing_files).
    repo.purge(0, dry_run=False, now=now + timedelta(days=1))
    assert not (run_dir / shared_clip).exists()
    final_entries = repo.list_evidence_deletions()
    assert len(final_entries) == 3
    assert all(e.status == "completed" for e in final_entries)

    # Migration re-run preserves completed outbox rows.
    assert apply_migrations(repo.database.engine) == []
    assert len(repo.list_evidence_deletions()) == 3
    repo.dispose()
