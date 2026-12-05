"""Database engine and session management for SQLite and PostgreSQL."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from lumen.storage.models import Base

logger = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """Raised when the database cannot be opened or written."""


class ReadOnlyError(StorageError):
    """Raised when a write is attempted through a read-only repository."""


def _sqlite_path(database: str) -> Path | None:
    if database in {"", ":memory:"}:
        return None
    path = Path(database).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _create_engine(database_url: str, *, read_only: bool = False) -> Engine:
    url = make_url(database_url)
    backend = url.get_backend_name()
    kwargs: dict[str, object] = {"pool_pre_ping": True}
    is_memory = False
    if backend == "sqlite":
        database = url.database or ""
        is_memory = database in {"", ":memory:"}
        if is_memory:
            if read_only:
                raise StorageError("an in-memory SQLite database cannot be read-only")
            kwargs["poolclass"] = StaticPool
        elif read_only:
            path = _sqlite_path(database)
            if path is not None and not path.is_file():
                raise StorageError("read-only SQLite database does not exist")
        else:
            path = _sqlite_path(database)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(database_url, **kwargs)

    if backend == "sqlite":

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection: object, connection_record: object) -> None:
            del connection_record
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA busy_timeout=5000")
                if not is_memory and not read_only:
                    cursor.execute("PRAGMA journal_mode=WAL")
                if read_only:
                    # Database-level guard in addition to repository method guards.
                    cursor.execute("PRAGMA query_only=ON")
            finally:
                cursor.close()

    elif backend in {"postgresql", "postgres"} and read_only:

        @event.listens_for(engine, "connect")
        def _postgres_read_only(dbapi_connection: object, connection_record: object) -> None:
            del connection_record
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            finally:
                cursor.close()

    return engine


class Database:
    """Own one SQLAlchemy engine and session factory."""

    def __init__(self, database_url: str, *, read_only: bool = False) -> None:
        """Create an engine for ``database_url``. Tables are created by :meth:`create_all`."""
        self.database_url = database_url
        self.read_only = bool(read_only)
        try:
            self.engine = _create_engine(database_url, read_only=self.read_only)
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(f"cannot open database {database_url}: {exc}") from exc
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        """Create missing tables. Safe to call on every startup."""
        if self.read_only:
            raise ReadOnlyError("cannot initialize a read-only database")
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a session, commit on success, roll back on failure, and always close."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """Dispose of the engine and its connections."""
        self.engine.dispose()
