"""In-memory Mock Data repository.

The store is a plain dictionary: nothing is persisted, nothing is written to
disk, and a new instance always starts from the deterministic mock dataset.

The decision clock is injected so tests can assert an exact decision time
without patching global state. Pages keep the instance in ``st.session_state``
(see :mod:`kai_dashboard.services.session`), so a decision survives a rerun in
one browser session and disappears when the session ends.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable, Final

from kai_dashboard.data.mock_dataset import (
    Camera,
    EventCandidate,
    MockDataset,
    Zone,
    build_mock_dataset,
)
from kai_dashboard.services.repository import (
    DECISIONS,
    CandidateNotFoundError,
    Decision,
    DecisionValidationError,
    validate_decision_input,
)

__all__ = ["InMemoryMockRepository"]

#: Explicit message for a candidate that already carries a decision.
ALREADY_REVIEWED_MESSAGE: Final[str] = (
    "that candidate already has a recorded decision"
)


def _utc_now_iso() -> str:
    """Return the current UTC time as a second-precision ISO-8601 string."""

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class InMemoryMockRepository:
    """Mock repository backed by one in-memory copy of the dataset."""

    def __init__(
        self,
        dataset: MockDataset | None = None,
        *,
        clock: Callable[[], str] | None = None,
    ) -> None:
        """Create a repository.

        Args:
            dataset: Dataset to copy. Defaults to the deterministic mock
                dataset. An empty dataset exercises the no-data page state.
            clock: Callable returning the decision timestamp. Injected so tests
                can pin the recorded time.
        """

        self._dataset = dataset if dataset is not None else build_mock_dataset()
        self._order = tuple(candidate.event_id for candidate in self._dataset.candidates)
        self._candidates = {
            candidate.event_id: candidate for candidate in self._dataset.candidates
        }
        self._clock = clock or _utc_now_iso

    def list_cameras(self) -> tuple[Camera, ...]:
        """Return every camera record, in dataset order."""

        return self._dataset.cameras

    def list_zones(self) -> tuple[Zone, ...]:
        """Return every zone profile, in dataset order."""

        return self._dataset.zones

    def list_candidates(self) -> tuple[EventCandidate, ...]:
        """Return every candidate, oldest first, in dataset order."""

        return tuple(self._candidates[event_id] for event_id in self._order)

    def get_candidate(self, event_id: str) -> EventCandidate | None:
        """Return one candidate by identifier, or ``None`` when absent."""

        return self._candidates.get(event_id)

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
            DecisionValidationError: for blank reviewer or rationale, an
                unknown decision value, or a candidate that is already reviewed.
            CandidateNotFoundError: when ``event_id`` is unknown.
        """

        problems = validate_decision_input(reviewer, rationale)
        if problems:
            raise DecisionValidationError(" ".join(problems))

        if decision not in DECISIONS:
            raise DecisionValidationError(
                f"Unknown decision {decision!r}. Expected one of: "
                f"{', '.join(DECISIONS)}."
            )

        candidate = self._candidates.get(event_id)
        if candidate is None:
            raise CandidateNotFoundError(f"Unknown event candidate {event_id!r}.")

        if candidate.status != "pending":
            raise DecisionValidationError(
                f"Candidate {event_id!r} cannot be reviewed again: "
                f"{ALREADY_REVIEWED_MESSAGE}."
            )

        updated = replace(
            candidate,
            status=decision,
            reviewer=reviewer.strip(),
            rationale=rationale.strip(),
            decision_time=self._clock(),
        )
        self._candidates[event_id] = updated
        return updated
