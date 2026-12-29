"""Repository tests: filters, review/audit, clip safety, replacement, and purge."""

from __future__ import annotations

import sqlite3
import traceback
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import StatementError

from lumen.schemas import EventType, MachineState, MachineStateRecord, ReviewStatus
from lumen.storage import (
    Database,
    DuplicateRunError,
    EventFilter,
    EventNotFoundError,
    InvalidReviewError,
    ReadOnlyError,
    Repository,
    StorageError,
)
from lumen.storage import db as storage_db
from lumen.storage.db import redact_database_url
from lumen.storage.models import AuditRow, ClipRow
from tests.helpers import UTC_START, make_event, make_manifest, seed_run


def test_redact_database_url_removes_user_info_and_query() -> None:
    url = (
        "postgresql+psycopg://sentinel_user:sentinel%40password@[::1]:5432/lumen"
        "?sslmode=require&token=sentinel_token&password=sentinel_query_password"
        "#sentinel_fragment"
    )
    assert redact_database_url(url) == "postgresql+psycopg://[::1]:5432/lumen"
    assert redact_database_url("sqlite:////tmp/lumen.db?token=sentinel") == "sqlite:////tmp/lumen.db"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("sqlite:///./lumen.db", "sqlite:///./lumen.db"),
        ("sqlite:////tmp/lumen.db", "sqlite:////tmp/lumen.db"),
        (r"sqlite:///C:\data\lumen.db", r"sqlite:///C:\data\lumen.db"),
        ("sqlite+pysqlite:///lumen.db", "sqlite+pysqlite:///lumen.db"),
        ("postgresql://user:pass@db:5432/lumen", "postgresql://db:5432/lumen"),
        ("postgresql://user:pass@[::1]:5432/lumen", "postgresql://[::1]:5432/lumen"),
        ("sqlite:///path/with@sign.db", "sqlite:///path/with@sign.db"),
    ],
)
def test_redact_database_url_preserves_valid_locations(url: str, expected: str) -> None:
    assert redact_database_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "sentinel_credentials_without_a_url",
        "postgresql://user:sentinel_password@localhost:sentinel_port/lumen",
        "postgresql://user:sentinel_password@[invalid-ip/lumen",
        "postgresql://user:unescaped@sentinel_password@localhost/lumen",
        "postgresql+psycopg://user:pass@SENTINEL/suffix@db.local/lumen",
        "postgresql+psycopg://user:pass/SENTINEL@db.local/lumen",
        "postgresql+psycopg://prefix/SENTINEL@db.local/lumen",
        "postgresql+psycopg://user:p%40ss/SENTINEL@db.local/lumen",
    ],
)
def test_redact_database_url_handles_malformed_urls(url: str) -> None:
    assert redact_database_url(url) == "<invalid database URL>"


@pytest.mark.parametrize("separator", ["%3b", "%3B", "%40", "%2F", "%3f", "%23", "%20", "%00"])
def test_redact_database_url_rejects_encoded_host_delimiters(separator: str) -> None:
    url = f"postgresql://user:pass@db.local{separator}password=sentinel/lumen"
    assert redact_database_url(url) == "<invalid database URL>"


@pytest.mark.parametrize(
    ("url", "expected", "secret"),
    [
        (
            "postgresql://sentinel_user:sentinel_pass@localhost:5432/lumen;password=secret",
            "postgresql://localhost:5432/lumen",
            "secret",
        ),
        (
            "mysql://sentinel_user:sentinel_pass@localhost:3306/lumen;pwd=secret",
            "mysql://localhost:3306/lumen",
            "secret",
        ),
        (
            "mssql+pyodbc://sentinel_user:sentinel_pass@localhost:1433/lumen;PWD=sentinel",
            "mssql+pyodbc://localhost:1433/lumen",
            "sentinel",
        ),
        (
            "sqlite:////tmp/lumen.db;mode=ro;password=secret",
            "sqlite:////tmp/lumen.db",
            "secret",
        ),
        (
            "postgresql://sentinel_user:sentinel_pass@localhost/lumen%3Bpassword=secret",
            "<invalid database URL>",
            "secret",
        ),
        (
            "postgresql://sentinel_user:sentinel_pass@localhost;password=secret/lumen",
            "<invalid database URL>",
            "secret",
        ),
    ],
)
def test_redact_database_url_hides_semicolon_parameters(
    url: str, expected: str, secret: str
) -> None:
    redacted = redact_database_url(url)
    assert redacted == expected
    assert secret not in redacted
    assert ";" not in redacted


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://user:sentinel_password@localhost/lumen\x00extra",
        "postgresql://user:sentinel_password@localhost/lumen\x1b[31m",
        "postgresql://user:sentinel_password@localhost/lumen\t",
        "postgresql://user:sentinel_password@localhost/lumen\r\n",
        "postgresql://user:sentinel_password@localhost/lumen\x7f",
        "postgresql://user:sentinel_password@localhost/lumen\x9b31m",
        "postgresql://user:sentinel_password@localhost/lumen%00secret",
        "postgresql://user:sentinel_password@localhost/lumen%1b[31m",
    ],
)
def test_redact_database_url_rejects_control_characters(url: str) -> None:
    assert redact_database_url(url) == "<invalid database URL>"


@pytest.mark.parametrize(
    "value",
    [
        None,
        123,
        b"postgresql://user:sentinel_password@localhost/lumen",
        URL.create(
            "postgresql",
            username="sentinel_user",
            password="sentinel_password",
            host="localhost",
            database="lumen",
        ),
        object(),
    ],
)
def test_redact_database_url_rejects_non_string_inputs(value: object) -> None:
    assert redact_database_url(value) == "<invalid database URL>"


def test_redact_database_url_rejects_password_presence_mismatch(monkeypatch) -> None:
    url = "postgresql://sentinel_user@localhost/lumen"
    mismatched = URL.create(
        "postgresql",
        username="sentinel_user",
        password="sentinel_password",
        host="localhost",
        database="lumen",
    )
    monkeypatch.setattr(storage_db, "make_url", lambda _: mismatched)
    assert redact_database_url(url) == "<invalid database URL>"


def test_database_open_error_redacts_url_and_drops_driver_error(monkeypatch) -> None:
    url = "postgresql://sentinel_user:sentinel_password@localhost/lumen?token=sentinel_token"

    def fail_engine(database_url, **kwargs):
        raise RuntimeError(f"driver could not open {database_url}")

    monkeypatch.setattr(storage_db, "create_engine", fail_engine)
    with pytest.raises(StorageError) as error:
        Database(url)
    assert str(error.value) == "cannot open database postgresql://localhost/lumen (RuntimeError)"
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    assert "sentinel" not in "".join(traceback.format_exception(error.value))


def test_database_open_error_for_malformed_url_is_safe() -> None:
    url = "postgresql://user:sentinel_password@localhost:sentinel_port/lumen"
    with pytest.raises(StorageError) as error:
        Database(url)
    assert str(error.value) == "cannot open database <invalid database URL> (ValueError)"
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    assert "sentinel" not in "".join(traceback.format_exception(error.value))


def test_database_initialization_error_drops_driver_error(tmp_path: Path) -> None:
    path = tmp_path / "startup.db"
    url = f"sqlite:///{path}"

    def fail_connection():
        raise sqlite3.OperationalError(f"driver could not open {url}?token=sentinel_token")

    database = Database(url, sqlite_creator=fail_connection)
    try:
        with pytest.raises(StorageError) as error:
            database.create_all()
        assert str(error.value) == f"cannot initialize database sqlite:///{path} (OperationalError)"
        assert error.value.__cause__ is None
        assert error.value.__context__ is None
        assert "sentinel_token" not in "".join(traceback.format_exception(error.value))
    finally:
        database.dispose()


def test_database_errors_hide_bind_parameters(repository: Repository) -> None:
    with repository.database.session() as session, pytest.raises(StatementError) as error:
        session.execute(text("SELECT :value FROM nonexistent_table"), {"value": "sentinel_bind"})
    assert "sentinel_bind" not in str(error.value)


def test_save_run_drops_driver_error(repository: Repository, tmp_path: Path, monkeypatch) -> None:
    def fail_write():
        raise StatementError("write failed", "INSERT", {"value": "sentinel_bind"}, None)

    monkeypatch.setattr(repository.database, "write_session", fail_write)
    with pytest.raises(StorageError) as error:
        repository.save_run(make_manifest(), tmp_path)
    assert str(error.value) == "cannot persist run run-1 (StatementError)"
    assert error.value.__cause__ is None
    assert "sentinel_bind" not in "".join(traceback.format_exception(error.value))


def test_sqlite_uses_wal_and_enforces_foreign_keys(repository: Repository) -> None:
    with repository._database.session() as session:
        journal_mode = session.execute(text("PRAGMA journal_mode")).scalar_one()
        foreign_keys = session.execute(text("PRAGMA foreign_keys")).scalar_one()
    assert str(journal_mode).lower() == "wal"
    assert int(foreign_keys) == 1


def test_event_filters_and_pagination(repository: Repository, tmp_path: Path) -> None:
    events = [
        make_event(event_id="e1", start_timestamp=UTC_START, zone_id="zone-a"),
        make_event(
            event_id="e2",
            run_id="run-2",
            camera_id="cam02",
            start_timestamp=UTC_START + timedelta(hours=1),
            zone_id="zone-a",
        ),
        make_event(
            event_id="e3",
            start_timestamp=UTC_START + timedelta(days=1),
            zone_id="zone-b",
        ),
        make_event(
            event_id="e4",
            event_type=EventType.INACTIVITY_CANDIDATE,
            zone_id="zone-a",
            track_id=None,
            start_timestamp=None,
        ),
    ]
    seed_run(repository, tmp_path / "run-1", [events[0], events[2], events[3]])
    seed_run(
        repository,
        tmp_path / "run-2",
        [events[1]],
        run_id="run-2",
        camera_id="cam02",
    )
    repository.review_event("e1", ReviewStatus.CONFIRMED, note="Checked the evidence.", actor="local")

    by_date, total = repository.list_events(EventFilter(date=date(2026, 5, 1)))
    assert total == 2
    assert {event.event_id for event in by_date} == {"e1", "e2"}

    by_camera, total = repository.list_events(EventFilter(camera_id="cam01"))
    assert total == 3
    assert {event.event_id for event in by_camera} == {"e1", "e3", "e4"}

    by_zone, total = repository.list_events(EventFilter(zone_id="zone-b"))
    assert total == 1
    assert by_zone[0].event_id == "e3"

    by_type, total = repository.list_events(
        EventFilter(event_type=EventType.INACTIVITY_CANDIDATE)
    )
    assert total == 1
    assert by_type[0].event_id == "e4"
    assert by_type[0].start_timestamp is None

    by_review, total = repository.list_events(
        EventFilter(review_status=ReviewStatus.CONFIRMED)
    )
    assert total == 1
    assert by_review[0].event_id == "e1"

    first_page, total = repository.list_events(EventFilter(limit=2, offset=0))
    second_page, _ = repository.list_events(EventFilter(limit=2, offset=2))
    assert total == 4
    assert len(first_page) == 2
    assert len(second_page) == 2
    assert {event.event_id for event in first_page + second_page} == {"e1", "e2", "e3", "e4"}


def test_review_transitions_write_audit_history(repository: Repository, tmp_path: Path) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])

    confirmed, first_audit = repository.review_event(
        "event-1",
        ReviewStatus.CONFIRMED,
        note="Worker entered the assembly zone.",
        actor="api",
    )
    assert confirmed.review_status is ReviewStatus.CONFIRMED
    assert confirmed.review_note == "Worker entered the assembly zone."
    assert confirmed.reviewed_at is not None
    assert first_audit.action == "review"
    assert first_audit.actor == "api"
    assert first_audit.previous_value == {
        "review_status": "pending",
        "review_note": None,
        "dismissal_reason": None,
        "reviewed_at": None,
    }
    assert first_audit.new_value is not None
    assert first_audit.new_value["review_status"] == "confirmed"

    dismissed, second_audit = repository.review_event(
        "event-1",
        ReviewStatus.DISMISSED,
        note="Corrected after a second look.",
        actor="local",
    )
    assert dismissed.review_status is ReviewStatus.DISMISSED
    assert dismissed.reviewed_at is not None
    assert second_audit.previous_value is not None
    assert second_audit.previous_value["review_status"] == "confirmed"
    assert second_audit.new_value is not None
    assert second_audit.new_value["review_status"] == "dismissed"

    history = repository.list_audit("event-1")
    assert [entry.action for entry in history] == ["review", "review"]
    assert [entry.actor for entry in history] == ["api", "local"]
    assert history[0].audit_id < history[1].audit_id
    assert history[0].created_at <= history[1].created_at

    with pytest.raises(InvalidReviewError):
        repository.review_event("event-1", ReviewStatus.PENDING, note="Checked the evidence.", actor="local")
    with pytest.raises(EventNotFoundError):
        repository.review_event("missing", ReviewStatus.CONFIRMED, note="Checked the evidence.", actor="local")
    with pytest.raises(EventNotFoundError):
        repository.list_audit("missing")


@pytest.mark.parametrize(
    "status", [ReviewStatus.CONFIRMED, ReviewStatus.DISMISSED, ReviewStatus.UNCERTAIN]
)
def test_review_rationale_is_required_for_every_repository_decision(
    repository: Repository, tmp_path: Path, status: ReviewStatus
) -> None:
    original = make_event()
    seed_run(repository, tmp_path / "run-1", [original])

    with pytest.raises(InvalidReviewError, match="rationale"):
        repository.review_event(original.event_id, status)
    for note in (None, "", " \t\n ", " " + "x" * 2001 + " ", 123):
        with pytest.raises(InvalidReviewError, match="rationale"):
            repository.review_event(original.event_id, status, note=note)  # type: ignore[arg-type]
    assert repository.get_event(original.event_id) == original
    assert repository.list_audit(original.event_id) == []

    rationale = "x" * 2000
    reviewed, audit = repository.review_event(
        original.event_id, status, note=f" \n{rationale}\t ", actor="user:operator"
    )
    assert reviewed.review_status is status
    assert reviewed.review_note == rationale
    assert audit.note == rationale
    assert audit.action == "review"
    assert audit.actor == "user:operator"
    assert audit.new_value is not None
    assert audit.new_value["review_status"] == status.value
    assert audit.new_value["review_note"] == rationale
    assert repository.get_event(original.event_id) == reviewed
    assert repository.list_audit(original.event_id) == [audit]

    with pytest.raises(InvalidReviewError, match="rationale"):
        repository.review_event(original.event_id, ReviewStatus.DISMISSED, note=" ")
    assert repository.get_event(original.event_id) == reviewed
    assert repository.list_audit(original.event_id) == [audit]


def test_review_rolls_back_event_and_audit_on_hook_failure(
    repository: Repository, tmp_path: Path
) -> None:
    original = make_event()
    seed_run(repository, tmp_path / "run-1", [original])

    def fail_audit_hook(session) -> None:
        session.flush()
        raise RuntimeError("audit hook failed")

    with pytest.raises(RuntimeError, match="audit hook failed"):
        repository.review_event(
            original.event_id,
            ReviewStatus.CONFIRMED,
            note="Evidence checked.",
            session_hook=fail_audit_hook,
        )
    assert repository.get_event(original.event_id) == original
    assert repository.list_audit(original.event_id) == []


def test_clip_paths_are_confined_to_the_run_directory(
    repository: Repository, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    seed_run(
        repository,
        run_dir,
        [make_event(clip_path="clips/event-1.mp4", keyframe_paths=("keyframes/first.jpg",))],
    )

    stored = repository.get_clip("event-1")
    assert stored is not None
    assert repository.resolve_clip_path(stored) == (run_dir / "clips" / "event-1.mp4").resolve()

    with repository._database.session() as session:
        row = session.get(ClipRow, "event-1")
        assert row is not None
        row.path = "../escape.mp4"
    stored = repository.get_clip("event-1")
    assert stored is not None
    assert repository.resolve_clip_path(stored) is None

    with repository._database.session() as session:
        row = session.get(ClipRow, "event-1")
        assert row is not None
        row.path = str(tmp_path / "escape.mp4")
    stored = repository.get_clip("event-1")
    assert stored is not None
    assert repository.resolve_clip_path(stored) is None


def test_duplicate_run_requires_explicit_replacement(
    repository: Repository, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    seed_run(repository, run_dir, [make_event(event_id="e1")])

    with pytest.raises(DuplicateRunError):
        repository.save_run(make_manifest(), run_dir, events=[make_event(event_id="e2")])

    repository.save_run(
        make_manifest(),
        run_dir,
        events=[make_event(event_id="e2")],
        replace=True,
    )
    assert repository.get_event("e1") is None
    assert repository.get_event("e2") is not None
    assert repository.get_run("run-1") is not None


def test_purge_dry_run_then_delete_with_audit_summary(
    repository: Repository, tmp_path: Path
) -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    old_start = now - timedelta(days=60)
    run_dir = tmp_path / "run-1"
    old_event = make_event(
        event_id="old",
        start_timestamp=old_start,
        clip_path="clips/old.mp4",
        keyframe_paths=("keyframes/old-first.jpg", "keyframes/old-last.jpg"),
    )
    new_event = make_event(
        event_id="new",
        start_timestamp=now - timedelta(days=1),
        clip_path="clips/new.mp4",
    )
    seed_run(repository, run_dir, [old_event, new_event])
    repository.review_event("old", ReviewStatus.DISMISSED, note="tested", actor="local")

    dry = repository.purge(30, dry_run=True, now=now)
    assert dry.dry_run is True
    assert (dry.events, dry.clips, dry.keyframes) == (1, 1, 2)
    assert dry.cutoff == now - timedelta(days=30)
    assert (run_dir / "clips" / "old.mp4").exists()
    assert repository.get_event("old") is not None

    real = repository.purge(30, now=now, actor="local")
    assert real.dry_run is False
    assert (real.events, real.clips, real.keyframes) == (1, 1, 2)
    assert not (run_dir / "clips" / "old.mp4").exists()
    assert not (run_dir / "keyframes" / "old-first.jpg").exists()
    assert not (run_dir / "keyframes" / "old-last.jpg").exists()
    assert (run_dir / "clips" / "new.mp4").exists()
    assert repository.get_event("old") is None
    assert repository.get_clip("old") is None
    assert repository.get_event("new") is not None
    assert repository.get_run("run-1") is not None

    with repository._database.session() as session:
        rows = session.scalars(select(AuditRow).order_by(AuditRow.audit_id)).all()
    assert [row.action for row in rows] == ["review", "purge"]
    assert rows[0].event_id is None  # review history survives the purge
    assert rows[1].event_id is None
    assert rows[1].actor == "local"
    assert rows[1].new_value is not None
    assert '"events":1' in rows[1].new_value

    with pytest.raises(ValueError):
        repository.purge(-1, now=now)


def test_read_only_repository_blocks_every_mutation(
    repository: Repository, tmp_path: Path
) -> None:
    seed_run(repository, tmp_path / "run-1", [make_event()])
    read_only = Repository.from_url(repository.database_url, read_only=True)
    try:
        assert read_only.read_only is True
        assert read_only.ping() is None
        assert [run.manifest.run_id for run in read_only.list_runs()] == ["run-1"]
        assert read_only.get_event("event-1") is not None

        with read_only._database.session() as session:
            assert session.execute(text("PRAGMA query_only")).scalar_one() == 1

        with pytest.raises(ReadOnlyError):
            read_only.initialize()
        with pytest.raises(ReadOnlyError):
            read_only.save_run(make_manifest(), tmp_path / "run-1")
        with pytest.raises(ReadOnlyError):
            read_only.review_event("event-1", ReviewStatus.CONFIRMED, note="blocked")
        with pytest.raises(ReadOnlyError):
            read_only.purge(30)
        with pytest.raises(ReadOnlyError):
            read_only.save_machine_state(
                MachineStateRecord(
                    workstation_id="press-1",
                    camera_id="cam01",
                    state=MachineState.RUNNING,
                    timestamp=UTC_START,
                    source="test",
                )
            )
        with pytest.raises(ReadOnlyError):
            read_only.clear_all()
    finally:
        read_only.dispose()

    # The writable repository is unaffected by read-only access.
    assert len(repository.list_runs()) == 1
    assert repository.get_event("event-1").review_status is ReviewStatus.PENDING


def test_read_only_repository_requires_existing_sqlite_file(tmp_path: Path) -> None:
    with pytest.raises(StorageError):
        Repository.from_url(
            f"sqlite:///{(tmp_path / 'missing.db').as_posix()}",
            read_only=True,
        )


def test_read_only_repository_does_not_switch_sqlite_to_wal(
    repository: Repository,
) -> None:
    read_only = Repository.from_url(repository.database_url, read_only=True)
    try:
        with read_only._database.session() as session:
            journal_mode = session.execute(text("PRAGMA journal_mode")).scalar_one()
            query_only = session.execute(text("PRAGMA query_only")).scalar_one()
        assert str(journal_mode).lower() == "wal"
        assert int(query_only) == 1
    finally:
        read_only.dispose()
