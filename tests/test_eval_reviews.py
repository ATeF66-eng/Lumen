"""Review-based precision tests against repository review state."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumen.eval import evaluate_reviews
from lumen.schemas import EventType, ReviewStatus
from lumen.storage import Repository
from tests.helpers import make_event, seed_run


def _seed_reviews(repository: Repository, run_dir: Path) -> None:
    events = [
        make_event(event_id="zone-1", event_type=EventType.ZONE_ENTRY),
        make_event(event_id="zone-2", event_type=EventType.ZONE_ENTRY),
        make_event(event_id="zone-3", event_type=EventType.ZONE_ENTRY),
        make_event(event_id="zone-4", event_type=EventType.ZONE_ENTRY),
        make_event(event_id="zone-5", event_type=EventType.ZONE_ENTRY),
        make_event(event_id="phone-1", event_type=EventType.POSSIBLE_PHONE_USE),
        make_event(event_id="phone-2", event_type=EventType.POSSIBLE_PHONE_USE),
        make_event(event_id="absence-1", event_type=EventType.UNEXPECTED_ABSENCE),
        make_event(event_id="inactivity-1", event_type=EventType.INACTIVITY_CANDIDATE),
    ]
    seed_run(repository, run_dir, events)
    repository.review_event("zone-1", ReviewStatus.CONFIRMED, note="Checked the evidence.")
    repository.review_event("zone-2", ReviewStatus.CONFIRMED, note="Checked the evidence.")
    repository.review_event("zone-3", ReviewStatus.DISMISSED, note="Checked the evidence.")
    repository.review_event("zone-4", ReviewStatus.UNCERTAIN, note="Checked the evidence.")
    repository.review_event("phone-1", ReviewStatus.CONFIRMED, note="Checked the evidence.")
    repository.review_event("phone-2", ReviewStatus.DISMISSED, note="Checked the evidence.")


def test_review_precision_uses_confirmed_and_dismissed(
    repository: Repository,
    tmp_path: Path,
) -> None:
    _seed_reviews(repository, tmp_path / "run-1")

    result = evaluate_reviews(repository, run_id="run-1")

    zone = next(rule for rule in result.rules if rule.rule_id == "zone_entry")
    assert zone.pending == 1
    assert zone.confirmed == 2
    assert zone.dismissed == 1
    assert zone.uncertain == 1
    assert zone.decided == 3
    assert zone.precision == pytest.approx(2.0 / 3.0)

    phone = next(rule for rule in result.rules if rule.rule_id == "possible_phone_use")
    assert phone.pending == 0
    assert phone.confirmed == 1
    assert phone.dismissed == 1
    assert phone.precision == pytest.approx(0.5)

    absence = next(rule for rule in result.rules if rule.rule_id == "unexpected_absence")
    assert absence.pending == 1
    assert absence.decided == 0
    assert absence.precision is None

    assert result.overall.pending == 3
    assert result.overall.confirmed == 3
    assert result.overall.dismissed == 2
    assert result.overall.uncertain == 1
    assert result.overall.decided == 5
    assert result.overall.precision == pytest.approx(3.0 / 5.0)


def test_review_precision_filters_by_run_and_ignores_unknown_runs(
    repository: Repository,
    tmp_path: Path,
) -> None:
    _seed_reviews(repository, tmp_path / "run-1")

    result = evaluate_reviews(repository, run_id="missing-run")

    assert all(rule.decided == 0 for rule in result.rules)
    assert result.overall.decided == 0
    assert result.overall.precision is None
