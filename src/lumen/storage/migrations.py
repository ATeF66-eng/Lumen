"""Non-destructive database schema migrations for SQLite and PostgreSQL."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Column, Engine, MetaData, String, Table, inspect, select, text
from sqlalchemy.engine import Connection

from lumen.storage.models import Base

_MIGRATIONS_TABLE_NAME = "schema_migrations"

_migration_metadata = MetaData()
_schema_migrations_table = Table(
    _MIGRATIONS_TABLE_NAME,
    _migration_metadata,
    Column("version", String(64), primary_key=True),
    Column("description", String(255), nullable=False),
    Column("applied_at", String(40), nullable=False),
)


@dataclass(frozen=True, slots=True)
class Migration:
    """One forward-only, non-destructive schema migration step."""

    version: str
    description: str
    upgrade: Callable[[Connection], None]


def _create_tables_and_indexes(connection: Connection, table_names: tuple[str, ...]) -> None:
    existing_inspector = inspect(connection)
    for name in table_names:
        table = Base.metadata.tables[name]
        table.create(bind=connection, checkfirst=True)
        existing_indexes = {
            idx["name"]
            for idx in existing_inspector.get_indexes(name)
            if idx.get("name")
        }
        for index in table.indexes:
            if index.name and index.name not in existing_indexes:
                index.create(bind=connection, checkfirst=True)


def _upgrade_0001_core_tables(connection: Connection) -> None:
    _create_tables_and_indexes(
        connection,
        ("runs", "events", "clips", "audit_log", "machine_states"),
    )


def _upgrade_0002_auth_rbac_audit(connection: Connection) -> None:
    _create_tables_and_indexes(
        connection,
        ("users", "auth_sessions", "api_keys", "security_audit_log"),
    )


def _upgrade_0003_evidence_deletion_outbox(connection: Connection) -> None:
    _create_tables_and_indexes(
        connection,
        ("evidence_deletion_outbox",),
    )


def _upgrade_0004_live_and_camera_scope(connection: Connection) -> None:
    _create_tables_and_indexes(
        connection, ("live_runs", "live_event_receipts", "camera_grants", "worker_alias_bindings"),
    )


def _upgrade_0005_worker_identity(connection: Connection) -> None:
    _create_tables_and_indexes(connection, ("workers", "worker_tags", "event_workers"))


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version="0001_core_tables",
        description="Core pipeline runs, events, clips, review audit log, and machine telemetry tables",
        upgrade=_upgrade_0001_core_tables,
    ),
    Migration(
        version="0002_auth_rbac_audit",
        description="User identity, server-side sessions, hashed API keys, and security audit log",
        upgrade=_upgrade_0002_auth_rbac_audit,
    ),
    Migration(
        version="0003_evidence_deletion_outbox",
        description="Transactional outbox for idempotent physical evidence file deletion",
        upgrade=_upgrade_0003_evidence_deletion_outbox,
    ),
    Migration(
        version="0004_live_and_camera_scope",
        description="Live run receipts, camera grants, and legacy worker alias bindings",
        upgrade=_upgrade_0004_live_and_camera_scope,
    ),
    Migration(
        version="0005_worker_identity",
        description="Registered workers, printed tag codes, and event identity links",
        upgrade=_upgrade_0005_worker_identity,
    ),
)


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def apply_migrations(engine: Engine) -> list[str]:
    """Apply all pending migrations safely in order. Returns applied version IDs."""
    applied_now: list[str] = []
    with engine.begin() as connection:
        if engine.dialect.name == "sqlite":
            connection.execute(text("BEGIN IMMEDIATE"))
        elif engine.dialect.name in {"postgresql", "postgres"}:
            connection.execute(text("SELECT pg_advisory_xact_lock(76128491)"))
        _schema_migrations_table.create(bind=connection, checkfirst=True)
        existing = {
            str(row[0])
            for row in connection.execute(select(_schema_migrations_table.c.version)).all()
        }
        for migration in MIGRATIONS:
            if migration.version in existing:
                continue
            migration.upgrade(connection)
            connection.execute(
                _schema_migrations_table.insert().values(
                    version=migration.version,
                    description=migration.description,
                    applied_at=_utc_iso(),
                )
            )
            applied_now.append(migration.version)
    return applied_now


@dataclass(frozen=True, slots=True)
class MigrationStatus:
    """Applied and pending migrations for a database."""

    applied: tuple[str, ...]
    pending: tuple[str, ...]


def get_migration_status(engine: Engine) -> MigrationStatus:
    """Inspect applied and pending migrations without modifying the database."""
    inspector = inspect(engine)
    if not inspector.has_table(_MIGRATIONS_TABLE_NAME):
        return MigrationStatus(
            applied=(),
            pending=tuple(m.version for m in MIGRATIONS),
        )
    with engine.connect() as connection:
        rows = connection.execute(
            text(f"SELECT version FROM {_MIGRATIONS_TABLE_NAME} ORDER BY version")
        ).all()
    applied = tuple(str(row[0]) for row in rows)
    applied_set = set(applied)
    pending = tuple(m.version for m in MIGRATIONS if m.version not in applied_set)
    return MigrationStatus(applied=applied, pending=pending)
