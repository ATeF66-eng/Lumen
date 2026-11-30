"""Repository contract for dashboard records.

Pages depend on this interface, never on a concrete data module. The M1
implementation is in-memory and Mock Data only; a later milestone can add a
FastAPI-backed adapter without changing a page.

Domain rules encoded here:

- A candidate is a suggestion until a named reviewer records a decision.
- A decision always carries a reviewer, a rationale, and an automatic
  decision time.
- Recording a decision never overwrites an earlier decision.
"""

from __future__ import annotations

from typing import Final, Literal, Protocol, runtime_checkable

from kai_dashboard.data.mock_dataset import Camera, EventCandidate, Zone

__all__ = [
    "DECISIONS",
    "CandidateNotFoundError",
    "DashboardRepository",
    "Decision",
    "RepositoryError",
    "DecisionValidationError",
    "validate_decision_input",
]

#: The only decisions an operator can record.
Decision = Literal["confirmed", "dismissed"]

DECISIONS: Final[tuple[Decision, ...]] = ("confirmed", "dismissed")

#: Empty reviewer and empty rationale messages, reused by the page and tests.
REVIEWER_REQUIRED_MESSAGE: Final[str] = (
    "A reviewer name is required before a decision can be recorded."
)
RATIONALE_REQUIRED_MESSAGE: Final[str] = (
    "A rationale is required before a decision can be recorded."
)


class RepositoryError(Exception):
    """Base class for repository failures."""


class DecisionValidationError(RepositoryError, ValueError):
    """A decision was rejected because its input is incomplete or invalid."""


class CandidateNotFoundError(RepositoryError, LookupError):
    """The requested event candidate does not exist in this repository."""


def validate_decision_input(reviewer: str, rationale: str) -> tuple[str, ...]:
    """Return problems with a proposed decision; empty means acceptable.

    Args:
        reviewer: Reviewer name supplied by the operator.
        rationale: Decision rationale supplied by the operator.

    Returns:
        A tuple of human-readable problems. Empty when both fields carry text.
    """

    problems: list[str] = []
    if not reviewer or not reviewer.strip():
        problems.append(REVIEWER_REQUIRED_MESSAGE)
    if not rationale or not rationale.strip():
        problems.append(RATIONALE_REQUIRED_MESSAGE)
    return tuple(problems)


@runtime_checkable
class DashboardRepository(Protocol):
    """Read and review access to dashboard records."""

    def list_cameras(self) -> tuple[Camera, ...]:
        """Return every camera record, in stable order."""

    def list_zones(self) -> tuple[Zone, ...]:
        """Return every zone profile, in stable order."""

    def list_candidates(self) -> tuple[EventCandidate, ...]:
        """Return every event candidate, oldest first, in stable order."""

    def get_candidate(self, event_id: str) -> EventCandidate | None:
        """Return one candidate by identifier, or ``None`` when absent."""

    def record_decision(
        self,
        event_id: str,
        *,
        decision: Decision,
        reviewer: str,
        rationale: str,
    ) -> EventCandidate:
        """Record a named human decision and return the updated candidate.

        Raises:
            DecisionValidationError: if the reviewer or rationale is blank, the
                decision value is unknown, or the candidate already carries a
                decision.
            CandidateNotFoundError: if ``event_id`` is unknown.
        """
