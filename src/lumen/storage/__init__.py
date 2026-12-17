"""Shared persistence layer for runs, events, clips, reviews, and purge."""

from lumen.storage.db import Database, ReadOnlyError, StorageError
from lumen.storage.migrations import MigrationStatus, apply_migrations, get_migration_status
from lumen.storage.repository import (
    DuplicateRunError,
    EventFilter,
    EventNotFoundError,
    EvidenceDeletionOutboxEntry,
    EvidenceReconciliationResult,
    InvalidReviewError,
    PurgeResult,
    Repository,
    StoredClip,
    StoredRun,
)

__all__ = [
    "Database",
    "DuplicateRunError",
    "EventFilter",
    "EventNotFoundError",
    "EvidenceDeletionOutboxEntry",
    "EvidenceReconciliationResult",
    "InvalidReviewError",
    "MigrationStatus",
    "PurgeResult",
    "ReadOnlyError",
    "Repository",
    "StorageError",
    "StoredClip",
    "StoredRun",
    "apply_migrations",
    "get_migration_status",
]
