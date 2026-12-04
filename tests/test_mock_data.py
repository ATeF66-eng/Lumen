"""Deterministic Mock Data and in-memory repository tests.

Covers the dataset contract (fixed values, no clock or randomness, resolvable
references), the domain rules on a candidate decision, and the repository
behavior that the pages rely on.
"""

from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path

import pytest

from kai_dashboard.data.mock_dataset import (
    CANDIDATE_STATUSES,
    EventCandidate,
    MockDataset,
    build_mock_dataset,
)
from kai_dashboard.services.mock_repository import InMemoryMockRepository
from kai_dashboard.services.repository import (
    RATIONALE_REQUIRED_MESSAGE,
    REVIEWER_REQUIRED_MESSAGE,
    CandidateNotFoundError,
    DashboardRepository,
    DecisionValidationError,
    validate_decision_input,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "kai_dashboard" / "data"

EMPTY_DATASET = MockDataset(cameras=(), zones=(), candidates=())

#: Imports that would make the dataset non-deterministic.
NON_DETERMINISTIC_IMPORTS = {"random", "time", "datetime", "uuid", "os", "secrets"}


def _fixed_clock() -> str:
    return "2026-11-30T10:00:00Z"


# --------------------------------------------------------------------------- #
# Dataset determinism and shape
# --------------------------------------------------------------------------- #
def test_dataset_is_deterministic() -> None:
    first = build_mock_dataset()
    second = build_mock_dataset()

    assert first == second
    assert first.cameras == second.cameras
    assert first.zones == second.zones
    assert first.candidates == second.candidates


def test_each_call_returns_a_fresh_dataset() -> None:
    first = build_mock_dataset()
    second = build_mock_dataset()

    assert first is not second
    assert first.cameras is not second.cameras
    assert first.candidates is not second.candidates


def test_data_modules_do_not_import_clocks_or_randomness() -> None:
    for source in sorted(DATA_DIR.glob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])

        assert not (imported & NON_DETERMINISTIC_IMPORTS), (
            f"{source.name} imports non-deterministic modules: "
            f"{imported & NON_DETERMINISTIC_IMPORTS}"
        )


def test_dataset_shape_matches_the_milestone_brief() -> None:
    dataset = build_mock_dataset()

    assert 4 <= len(dataset.cameras) <= 6
    assert 3 <= len(dataset.zones) <= 5
    assert 8 <= len(dataset.candidates) <= 12


def test_identifiers_are_unique() -> None:
    dataset = build_mock_dataset()

    assert len({camera.camera_id for camera in dataset.cameras}) == len(dataset.cameras)
    assert len({zone.zone_id for zone in dataset.zones}) == len(dataset.zones)
    assert len({candidate.event_id for candidate in dataset.candidates}) == len(
        dataset.candidates
    )


def test_every_reference_resolves() -> None:
    dataset = build_mock_dataset()
    camera_ids = {camera.camera_id for camera in dataset.cameras}
    zone_ids = {zone.zone_id for zone in dataset.zones}

    assert {camera.zone_ref for camera in dataset.cameras} <= zone_ids
    for candidate in dataset.candidates:
        assert candidate.camera_ref in camera_ids, candidate.event_id
        assert candidate.zone_ref in zone_ids, candidate.event_id


def test_track_references_are_temporary_detection_ids() -> None:
    dataset = build_mock_dataset()
    camera_ids = {camera.camera_id for camera in dataset.cameras}
    zone_ids = {zone.zone_id for zone in dataset.zones}

    for candidate in dataset.candidates:
        assert candidate.track_ref.startswith("T-")
        assert candidate.track_ref[2:].isdigit()
        assert len(candidate.track_ref) == 6
        # A track reference is never a camera, zone, event, or employee id.
        assert candidate.track_ref not in camera_ids
        assert candidate.track_ref not in zone_ids
        assert candidate.track_ref != candidate.event_id


def test_confidences_and_timestamps_are_fixed_and_valid() -> None:
    dataset = build_mock_dataset()

    for candidate in dataset.candidates:
        assert 0.0 <= candidate.confidence <= 1.0
        # Parses as a fixed UTC ISO-8601 timestamp.
        assert datetime.strptime(candidate.timestamp, "%Y-%m-%dT%H:%M:%SZ")


def test_candidates_are_ordered_oldest_first() -> None:
    timestamps = [candidate.timestamp for candidate in build_mock_dataset().candidates]

    assert timestamps == sorted(timestamps)


def test_most_candidates_are_pending_and_at_most_two_are_reviewed() -> None:
    candidates = build_mock_dataset().candidates
    pending = [c for c in candidates if c.status == "pending"]
    reviewed = [c for c in candidates if c.status != "pending"]

    assert len(pending) > len(reviewed)
    assert len(reviewed) <= 2
    assert all(candidate.status in CANDIDATE_STATUSES for candidate in candidates)


def test_every_reviewed_candidate_names_its_reviewer() -> None:
    for candidate in build_mock_dataset().candidates:
        if candidate.status == "pending":
            assert candidate.reviewer is None
            assert candidate.decision_time is None
            assert candidate.rationale is None
            continue

        assert candidate.reviewer and candidate.reviewer.strip()
        assert candidate.rationale and candidate.rationale.strip()
        assert datetime.strptime(candidate.decision_time or "", "%Y-%m-%dT%H:%M:%SZ")
        # The decision cannot predate the observation it reviews.
        assert candidate.decision_time > candidate.timestamp


def test_evidence_references_are_placeholders_only() -> None:
    for candidate in build_mock_dataset().candidates:
        assert "unavailable" in candidate.evidence_ref.lower()
        assert candidate.evidence_ref.startswith(
            "Evidence clip unavailable (object storage not connected)"
        )
        assert candidate.event_id in candidate.evidence_ref


# --------------------------------------------------------------------------- #
# Candidate domain validation
# --------------------------------------------------------------------------- #
def _candidate(**overrides: object) -> EventCandidate:
    base: dict[str, object] = {
        "event_id": "EV-9000",
        "rule_name": "Restricted zone entry",
        "camera_ref": "CAM-01",
        "zone_ref": "Z-01",
        "timestamp": "2026-11-29T06:00:00Z",
        "confidence": 0.5,
        "track_ref": "T-0001",
        "evidence_ref": "Evidence clip unavailable (object storage not connected) — EV-9000",
    }
    base.update(overrides)
    return EventCandidate(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_candidate_rejects_out_of_range_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        _candidate(confidence=confidence)


def test_candidate_rejects_unknown_status() -> None:
    with pytest.raises(ValueError, match="status"):
        _candidate(status="archived")


def test_pending_candidate_rejects_a_decision() -> None:
    with pytest.raises(ValueError, match="cannot carry a reviewer decision"):
        _candidate(reviewer="A. Reviewer")


def test_reviewed_candidate_requires_every_decision_field() -> None:
    with pytest.raises(ValueError, match="requires reviewer"):
        _candidate(status="confirmed", reviewer="A. Reviewer")


def test_reviewed_candidate_rejects_blank_decision_text() -> None:
    with pytest.raises(ValueError, match="blank decision field"):
        _candidate(
            status="dismissed",
            reviewer="   ",
            decision_time="2026-11-29T07:00:00Z",
            rationale="Looked twice.",
        )


# --------------------------------------------------------------------------- #
# Repository behavior
# --------------------------------------------------------------------------- #
def test_repository_satisfies_the_interface() -> None:
    assert isinstance(InMemoryMockRepository(), DashboardRepository)


def test_repository_lists_the_dataset_in_order() -> None:
    dataset = build_mock_dataset()
    repository = InMemoryMockRepository(dataset)

    assert repository.list_cameras() == dataset.cameras
    assert repository.list_zones() == dataset.zones
    assert repository.list_candidates() == dataset.candidates


def test_repository_returns_a_known_candidate_and_none_for_unknown() -> None:
    repository = InMemoryMockRepository()

    assert repository.get_candidate("EV-1001") is not None
    assert repository.get_candidate("EV-9999") is None


def test_record_decision_updates_only_the_reviewed_candidate() -> None:
    repository = InMemoryMockRepository(clock=_fixed_clock)

    updated = repository.record_decision(
        "EV-1001",
        decision="confirmed",
        reviewer="  A. Reviewer  ",
        rationale="  Confirmed against the clip.  ",
    )

    assert updated.status == "confirmed"
    assert updated.reviewer == "A. Reviewer"
    assert updated.rationale == "Confirmed against the clip."
    assert updated.decision_time == "2026-11-30T10:00:00Z"
    assert repository.get_candidate("EV-1001") == updated
    assert repository.get_candidate("EV-1002") == build_mock_dataset().candidates[1]


def test_record_decision_does_not_mutate_the_source_dataset() -> None:
    dataset = build_mock_dataset()
    repository = InMemoryMockRepository(dataset, clock=_fixed_clock)

    repository.record_decision(
        "EV-1001",
        decision="dismissed",
        reviewer="A. Reviewer",
        rationale="Not a real crossing.",
    )

    assert dataset.candidates[0].status == "pending"
    assert build_mock_dataset().candidates[0].status == "pending"


@pytest.mark.parametrize("reviewer", ["", "   "])
def test_record_decision_rejects_a_blank_reviewer(reviewer: str) -> None:
    repository = InMemoryMockRepository(clock=_fixed_clock)

    with pytest.raises(DecisionValidationError) as error:
        repository.record_decision(
            "EV-1001",
            decision="confirmed",
            reviewer=reviewer,
            rationale="Checked.",
        )

    assert REVIEWER_REQUIRED_MESSAGE in str(error.value)
    assert repository.get_candidate("EV-1001").status == "pending"


@pytest.mark.parametrize("rationale", ["", "   "])
def test_record_decision_rejects_a_blank_rationale(rationale: str) -> None:
    repository = InMemoryMockRepository(clock=_fixed_clock)

    with pytest.raises(DecisionValidationError) as error:
        repository.record_decision(
            "EV-1001",
            decision="confirmed",
            reviewer="A. Reviewer",
            rationale=rationale,
        )

    assert RATIONALE_REQUIRED_MESSAGE in str(error.value)
    assert repository.get_candidate("EV-1001").status == "pending"


def test_record_decision_rejects_an_unknown_decision() -> None:
    repository = InMemoryMockRepository(clock=_fixed_clock)

    with pytest.raises(DecisionValidationError, match="Unknown decision"):
        repository.record_decision(
            "EV-1001",
            decision="approved",  # type: ignore[arg-type]
            reviewer="A. Reviewer",
            rationale="Checked.",
        )


def test_record_decision_rejects_an_unknown_candidate() -> None:
    repository = InMemoryMockRepository(clock=_fixed_clock)

    with pytest.raises(CandidateNotFoundError):
        repository.record_decision(
            "EV-9999",
            decision="confirmed",
            reviewer="A. Reviewer",
            rationale="Checked.",
        )


def test_record_decision_refuses_to_overwrite_a_decision() -> None:
    repository = InMemoryMockRepository(clock=_fixed_clock)

    with pytest.raises(DecisionValidationError, match="cannot be reviewed again"):
        repository.record_decision(
            "EV-1007",
            decision="dismissed",
            reviewer="A. Reviewer",
            rationale="Changed my mind.",
        )

    assert repository.get_candidate("EV-1007").reviewer == "Reviewer A"


def test_decisions_do_not_leak_between_repository_instances() -> None:
    first = InMemoryMockRepository(clock=_fixed_clock)
    first.record_decision(
        "EV-1001",
        decision="confirmed",
        reviewer="A. Reviewer",
        rationale="Checked.",
    )

    second = InMemoryMockRepository()

    assert second.get_candidate("EV-1001").status == "pending"


def test_empty_dataset_reports_no_records() -> None:
    repository = InMemoryMockRepository(EMPTY_DATASET)

    assert repository.list_cameras() == ()
    assert repository.list_zones() == ()
    assert repository.list_candidates() == ()


# --------------------------------------------------------------------------- #
# Decision input validation
# --------------------------------------------------------------------------- #
def test_validate_decision_input_accepts_complete_input() -> None:
    assert validate_decision_input("A. Reviewer", "Checked the clip.") == ()


def test_validate_decision_input_reports_both_missing_fields() -> None:
    problems = validate_decision_input("  ", "")

    assert problems == (REVIEWER_REQUIRED_MESSAGE, RATIONALE_REQUIRED_MESSAGE)
