"""Service layer: repository contract, Mock Data implementation, session access.

Pages depend on the interface in :mod:`kai_dashboard.services.repository`. The
only implementation in this milestone is in-memory and Mock Data only.
"""

from __future__ import annotations

from kai_dashboard.services.mock_repository import InMemoryMockRepository
from kai_dashboard.services.repository import (
    DECISIONS,
    CandidateNotFoundError,
    DashboardRepository,
    Decision,
    DecisionValidationError,
    RepositoryError,
    validate_decision_input,
)
from kai_dashboard.services.session import SESSION_KEY, get_repository, reset_repository

__all__ = [
    "DECISIONS",
    "SESSION_KEY",
    "CandidateNotFoundError",
    "DashboardRepository",
    "Decision",
    "DecisionValidationError",
    "InMemoryMockRepository",
    "RepositoryError",
    "get_repository",
    "reset_repository",
    "validate_decision_input",
]
