"""Review-based precision from confirmed and dismissed candidates.

``uncertain`` reviews are reported but excluded from the precision denominator: they are neither
a confirmation nor a dismissal. Pending events are also excluded from the denominator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lumen.schemas import EventType, ReviewStatus
from lumen.storage import Repository


@dataclass(frozen=True)
class RuleReviewMetrics:
    """Review counts and precision for one event type (rule)."""

    rule_id: str
    pending: int
    confirmed: int
    dismissed: int
    uncertain: int
    decided: int
    precision: float | None


@dataclass(frozen=True)
class ReviewEvaluation:
    """Review-based precision for one run or the whole repository."""

    run_id: str | None
    rules: tuple[RuleReviewMetrics, ...]
    overall: RuleReviewMetrics


def _metrics(rule_id: str, counts: dict[ReviewStatus, int]) -> RuleReviewMetrics:
    pending = counts.get(ReviewStatus.PENDING, 0)
    confirmed = counts.get(ReviewStatus.CONFIRMED, 0)
    dismissed = counts.get(ReviewStatus.DISMISSED, 0)
    uncertain = counts.get(ReviewStatus.UNCERTAIN, 0)
    decided = confirmed + dismissed
    return RuleReviewMetrics(
        rule_id=rule_id,
        pending=pending,
        confirmed=confirmed,
        dismissed=dismissed,
        uncertain=uncertain,
        decided=decided,
        precision=confirmed / decided if decided else None,
    )


def evaluate_reviews(
    repository: Repository,
    *,
    run_id: str | None = None,
    run_ids: Sequence[str] | None = None,
) -> ReviewEvaluation:
    """Compute per-rule precision from the repository's current review states."""
    if run_ids is None:
        counts = repository.review_counts_by_type(run_id=run_id)
    else:
        counts = {}
        for selected_id in dict.fromkeys(run_ids):
            for rule, statuses in repository.review_counts_by_type(run_id=selected_id).items():
                merged = counts.setdefault(rule, {})
                for status, total in statuses.items():
                    merged[status] = merged.get(status, 0) + total
    rules = [
        _metrics(event_type.value, counts.get(event_type.value, {}))
        for event_type in EventType
    ]
    totals: dict[ReviewStatus, int] = {}
    for rule in rules:
        totals[ReviewStatus.PENDING] = totals.get(ReviewStatus.PENDING, 0) + rule.pending
        totals[ReviewStatus.CONFIRMED] = totals.get(ReviewStatus.CONFIRMED, 0) + rule.confirmed
        totals[ReviewStatus.DISMISSED] = totals.get(ReviewStatus.DISMISSED, 0) + rule.dismissed
        totals[ReviewStatus.UNCERTAIN] = totals.get(ReviewStatus.UNCERTAIN, 0) + rule.uncertain
    return ReviewEvaluation(
        run_id=run_id,
        rules=tuple(rules),
        overall=_metrics("all", totals),
    )
