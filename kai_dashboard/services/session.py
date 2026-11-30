"""Session-scoped repository access.

The in-memory Mock Data repository is created once per browser session and kept
in ``st.session_state``. That is the only persistence in this milestone: a
recorded decision survives reruns in the same session and is gone when the
session ends. Nothing is written to disk, a database, or object storage.
"""

from __future__ import annotations

from typing import Final

import streamlit as st

from kai_dashboard.services.mock_repository import InMemoryMockRepository
from kai_dashboard.services.repository import DashboardRepository

__all__ = ["SESSION_KEY", "get_repository", "reset_repository"]

#: Session-state key holding the repository instance.
SESSION_KEY: Final[str] = "kai_mock_repository"


def get_repository() -> DashboardRepository:
    """Return the session's repository, creating the mock one on first use."""

    existing = st.session_state.get(SESSION_KEY)
    if isinstance(existing, DashboardRepository):
        return existing

    repository = InMemoryMockRepository()
    st.session_state[SESSION_KEY] = repository
    return repository


def reset_repository() -> None:
    """Drop the session repository so the next call reseeds Mock Data.

    Used by tests and by an explicit blank-slate review. Decisions recorded in
    this session are discarded.
    """

    st.session_state.pop(SESSION_KEY, None)
