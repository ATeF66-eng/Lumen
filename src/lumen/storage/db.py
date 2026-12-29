"""Database engine and session management for SQLite and PostgreSQL."""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from lumen.storage.migrations import apply_migrations
from lumen.storage.models import Base

logger = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """Raised when the database cannot be opened or written."""


class ReadOnlyError(StorageError):
    """Raised when a write is attempted through a read-only repository."""


class _DatabaseConfigurationError(StorageError):
    """A database configuration error with a safe application-defined message."""


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def redact_database_url(database_url: object) -> str:
    """Return a diagnostic URL without user information, parameters, queries, or fragments."""
    invalid = "<invalid database URL>"
    if not isinstance(database_url, str) or _CONTROL_CHARS_RE.search(database_url):
        return invalid
    try:
        url = make_url(database_url)
        parts = urlsplit(database_url)
        # Reject ambiguous URLs that place credentials in different fields across parsers.
        if (
            parts.scheme != url.drivername
            # An unescaped slash in a password can move the real @ into the path.
            or ("@" in parts.netloc and database_url.count("@") > 1)
            or (parts.username is None) != (url.username is None)
            or (parts.password is None) != (url.password is None)
            or parts.hostname != (url.host.lower() if url.host is not None else None)
            or parts.port != url.port
        ):
            return invalid
    except (ArgumentError, ValueError):
        return invalid
    host_and_port = parts.netloc.rsplit("@", 1)[-1]
    decoded_host = unquote(host_and_port)
    if re.search(r"[;@/?#\s]", decoded_host) or _CONTROL_CHARS_RE.search(decoded_host):
        return invalid
    path = parts.path.split(";", 1)[0]
    unquoted_path = unquote(path)
    if ";" in unquoted_path or _CONTROL_CHARS_RE.search(unquoted_path):
        return invalid
    if url.get_backend_name() != "sqlite" and "@" in unquoted_path:
        return invalid
    return f"{parts.scheme}://{host_and_port}{path}"


_SQLITE_READ_ONLY_DENIED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "edit",
        "fts3_tokenizer",
        "load_extension",
        "readfile",
        "sqlite_log",
        "writefile",
    }
)
_SQLITE_READ_ONLY_INSPECTION_PRAGMAS: frozenset[str] = frozenset(
    {
        "foreign_key_list",
        "index_info",
        "index_list",
        "index_xinfo",
        "table_info",
        "table_xinfo",
    }
)
_SQLITE_READ_ONLY_QUERY_PRAGMAS: frozenset[str] = frozenset(
    {
        "database_list",
        "journal_mode",
        "read_uncommitted",
    }
)
_SQLITE_READ_ONLY_CHECK_PRAGMAS: frozenset[str] = frozenset(
    {
        "integrity_check",
        "quick_check",
    }
)
_SQLITE_READ_ONLY_ENABLE_PRAGMAS: frozenset[str] = frozenset(
    {
        "foreign_keys",
        "query_only",
    }
)


def _sqlite_read_only_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger: str | None,
) -> int:
    """Allowlist-only SQLite authorizer for read-only connections."""
    del trigger
    if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        if db_name in (None, "main"):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        func_name = (arg2 or "").strip().lower()
        if func_name in _SQLITE_READ_ONLY_DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_TRANSACTION:
        op = (arg1 or "").strip().upper()
        if op in {"BEGIN", "COMMIT", "ROLLBACK"}:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_PRAGMA:
        pragma = (arg1 or "").strip().lower()
        value = arg2.strip().lower() if isinstance(arg2, str) else None
        if pragma in _SQLITE_READ_ONLY_INSPECTION_PRAGMAS:
            if db_name in (None, "main", "temp"):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if db_name not in (None, "main"):
            return sqlite3.SQLITE_DENY
        if pragma in _SQLITE_READ_ONLY_QUERY_PRAGMAS:
            return sqlite3.SQLITE_OK if value is None else sqlite3.SQLITE_DENY
        if pragma in _SQLITE_READ_ONLY_CHECK_PRAGMAS:
            return (
                sqlite3.SQLITE_OK
                if (value is None or value.isdigit())
                else sqlite3.SQLITE_DENY
            )
        if pragma in _SQLITE_READ_ONLY_ENABLE_PRAGMAS:
            return (
                sqlite3.SQLITE_OK
                if (value is None or value in {"1", "on", "true", "yes"})
                else sqlite3.SQLITE_DENY
            )
        if pragma == "busy_timeout":
            return (
                sqlite3.SQLITE_OK
                if (value is None or value.isdigit())
                else sqlite3.SQLITE_DENY
            )
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def install_sqlite_read_only_guard(dbapi_connection: object) -> None:
    """Enforce read-only PRAGMA, dbconfig hardening, and SQLite authorizer on ``dbapi_connection``."""
    if not isinstance(dbapi_connection, sqlite3.Connection):
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA query_only=ON")
    finally:
        cursor.close()
    if hasattr(dbapi_connection, "setconfig"):
        for option, value in (
            ("SQLITE_DBCONFIG_DEFENSIVE", True),
            ("SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION", False),
            ("SQLITE_DBCONFIG_WRITABLE_SCHEMA", False),
            ("SQLITE_DBCONFIG_TRUSTED_SCHEMA", False),
        ):
            const = getattr(sqlite3, option, None)
            if isinstance(const, int):
                with suppress(sqlite3.Error, AttributeError):
                    dbapi_connection.setconfig(const, value)
    dbapi_connection.set_authorizer(_sqlite_read_only_authorizer)


def _sqlite_path(database: str) -> Path | None:
    if database in {"", ":memory:"}:
        return None
    path = Path(database).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _create_engine(
    database_url: str,
    *,
    read_only: bool = False,
    sqlite_creator: Callable[[], object] | None = None,
    sqlite_journal_mode: Literal["WAL", "DELETE"] | None = None,
    disposed_check: Callable[[], bool] | None = None,
) -> Engine:
    url = make_url(database_url)
    backend = url.get_backend_name()
    kwargs: dict[str, object] = {"pool_pre_ping": True, "hide_parameters": True}
    is_memory = False
    if backend == "sqlite":
        database = url.database or ""
        is_memory = database in {"", ":memory:"}
        if is_memory:
            if read_only:
                raise _DatabaseConfigurationError("an in-memory SQLite database cannot be read-only")
            if sqlite_creator is not None:
                raise _DatabaseConfigurationError(
                    "sqlite_creator is not supported for in-memory SQLite databases"
                )
            kwargs["poolclass"] = StaticPool
        elif sqlite_creator is not None:
            if disposed_check is not None:
                raw_creator = sqlite_creator

                def _guarded_creator() -> object:
                    if disposed_check():
                        raise StorageError("database has been disposed")
                    return raw_creator()

                kwargs["creator"] = _guarded_creator
            else:
                kwargs["creator"] = sqlite_creator
        elif read_only:
            path = _sqlite_path(database)
            if path is not None and not path.is_file():
                raise _DatabaseConfigurationError("read-only SQLite database does not exist")
        else:
            path = _sqlite_path(database)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        if sqlite_creator is None:
            kwargs["connect_args"] = {"check_same_thread": False}
    elif sqlite_creator is not None:
        raise _DatabaseConfigurationError("sqlite_creator is only supported for SQLite databases")
    engine = create_engine(database_url, **kwargs)

    if disposed_check is not None:

        @event.listens_for(engine, "do_connect")
        def _reject_disposed_do_connect(
            dialect: object, conn_rec: object, cargs: object, cparams: object
        ) -> None:
            del dialect, conn_rec, cargs, cparams
            if disposed_check():
                raise StorageError("database has been disposed")

        @event.listens_for(engine, "checkout")
        def _reject_disposed_checkout(
            dbapi_connection: object, connection_record: object, connection_proxy: object
        ) -> None:
            del dbapi_connection, connection_record, connection_proxy
            if disposed_check():
                raise StorageError("database has been disposed")

    if backend == "sqlite":
        effective_journal_mode: Literal["WAL", "DELETE"] | None = sqlite_journal_mode
        if effective_journal_mode is None and not is_memory and not read_only:
            # Never silently switch a custom creator connection to WAL after it returns.
            effective_journal_mode = "DELETE" if sqlite_creator is not None else "WAL"

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection: object, connection_record: object) -> None:
            del connection_record
            if disposed_check is not None and disposed_check():
                raise StorageError("database has been disposed")
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA busy_timeout=5000")
                if not is_memory and not read_only and effective_journal_mode is not None:
                    mode_row = cursor.execute(
                        f"PRAGMA journal_mode={effective_journal_mode}"
                    ).fetchone()
                    if (
                        mode_row is None
                        or str(mode_row[0]).lower() != effective_journal_mode.lower()
                    ):
                        raise StorageError(
                            f"SQLite journal_mode did not switch to {effective_journal_mode}"
                        )
                if read_only:
                    # Database-level guard in addition to repository method guards.
                    cursor.execute("PRAGMA query_only=ON")
            finally:
                cursor.close()
            if read_only:
                install_sqlite_read_only_guard(dbapi_connection)

    elif backend in {"postgresql", "postgres"} and read_only:

        @event.listens_for(engine, "connect")
        def _postgres_read_only(dbapi_connection: object, connection_record: object) -> None:
            del connection_record
            if disposed_check is not None and disposed_check():
                raise StorageError("database has been disposed")
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            finally:
                cursor.close()

    elif disposed_check is not None:

        @event.listens_for(engine, "connect")
        def _reject_disposed_connect(dbapi_connection: object, connection_record: object) -> None:
            del dbapi_connection, connection_record
            if disposed_check():
                raise StorageError("database has been disposed")

    return engine


class Database:
    """Own one SQLAlchemy engine and session factory."""

    def __init__(
        self,
        database_url: str,
        *,
        read_only: bool = False,
        sqlite_creator: Callable[[], object] | None = None,
        sqlite_journal_mode: Literal["WAL", "DELETE"] | None = None,
    ) -> None:
        """Create an engine for ``database_url``. Tables are created by :meth:`create_all`."""
        self.database_url = database_url
        self.read_only = bool(read_only)
        self._dispose_lock = threading.Lock()
        self._disposed = False
        try:
            self.engine = _create_engine(
                database_url,
                read_only=self.read_only,
                sqlite_creator=sqlite_creator,
                sqlite_journal_mode=sqlite_journal_mode,
                disposed_check=lambda: self._disposed,
            )
        except _DatabaseConfigurationError:
            raise
        except Exception as exc:
            error_type = type(exc).__name__
        else:
            self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
            self._memory_write_lock = (
                threading.Lock() if isinstance(self.engine.pool, StaticPool) else None
            )
            return
        raise StorageError(
            f"cannot open database {redact_database_url(database_url)} ({error_type})"
        ) from None

    @property
    def is_disposed(self) -> bool:
        """Return true once :meth:`dispose` has been called."""
        return self._disposed

    def _ensure_active(self) -> None:
        if self._disposed:
            raise StorageError("database has been disposed")

    def create_all(self) -> None:
        """Apply pending migrations and ensure missing tables exist. Safe on every startup."""
        self._ensure_active()
        if self.read_only:
            raise ReadOnlyError("cannot initialize a read-only database")
        try:
            apply_migrations(self.engine)
            Base.metadata.create_all(self.engine)
        except Exception as exc:
            error_type = type(exc).__name__
        else:
            return
        raise StorageError(
            f"cannot initialize database {redact_database_url(self.database_url)} ({error_type})"
        ) from None

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a session, commit on success, roll back on failure, and always close."""
        self._ensure_active()
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    @contextmanager
    def write_session(self, *, read_committed: bool = False) -> Iterator[Session]:
        """Yield a serialized write transaction (``BEGIN IMMEDIATE`` on SQLite, advisory lock on PostgreSQL).

        When ``read_committed=True``, PostgreSQL sets ``READ COMMITTED`` before
        acquiring the advisory lock so a caller reconciling an ambiguous commit
        does not snapshot under ``REPEATABLE READ``/``SERIALIZABLE`` before
        waiting on the lock.
        """
        self._ensure_active()
        if self.read_only:
            raise ReadOnlyError("cannot open a write transaction on a read-only database")
        lock = self._memory_write_lock
        if lock is not None:
            lock.acquire()
        try:
            self._ensure_active()
            session = self._session_factory()
            try:
                if self.engine.dialect.name == "sqlite":
                    session.execute(text("BEGIN IMMEDIATE"))
                elif self.engine.dialect.name in {"postgresql", "postgres"}:
                    if read_committed:
                        session.execute(text("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"))
                    session.execute(text("SELECT pg_advisory_xact_lock(76128492)"))
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()
        finally:
            if lock is not None:
                lock.release()

    def dispose(self) -> None:
        """Dispose of the engine and prevent future connection acquisition."""
        with self._dispose_lock:
            if self._disposed:
                return
            self._disposed = True
        self.engine.dispose()
