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


def _sqlite_path(database: str) -> Path | None:
    if database in {"", ":memory:"}:
        return None
    path = Path(database).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _create_engine(database_url: str) -> Engine:
    url = make_url(database_url)
    backend = url.get_backend_name()
    kwargs: dict[str, object] = {"pool_pre_ping": True}
    is_memory = False
    if backend == "sqlite":
        database = url.database or ""
        is_memory = database in {"", ":memory:"}
        if is_memory:
            kwargs["poolclass"] = StaticPool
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
                if not is_memory:
                    cursor.execute("PRAGMA journal_mode=WAL")
            finally:
                cursor.close()

    return engine


class Database:
    """Own one SQLAlchemy engine and session factory."""

    def __init__(self, database_url: str) -> None:
        """Create an engine for ``database_url``. Tables are created by :meth:`create_all`."""
        self.database_url = database_url
        try:
            self.engine = _create_engine(database_url)
        except Exception as exc:
            raise StorageError(f"cannot open database {database_url}: {exc}") from exc
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        """Create missing tables. Safe to call on every startup."""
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
