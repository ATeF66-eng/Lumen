"""Deterministic Mock Data layer.

The modules here are the only place in the repository that may fabricate
operational records. Every record is labeled Mock Data wherever it is rendered,
and nothing in this package reads a clock, a network, a camera, or a file.
"""

from __future__ import annotations

from kai_dashboard.data.mock_dataset import (
    CANDIDATE_STATUSES,
    MOCK_DATA_ORIGIN,
    CandidateStatus,
    Camera,
    ConnectionState,
    EventCandidate,
    MockDataset,
    Zone,
    build_mock_dataset,
)

__all__ = [
    "CANDIDATE_STATUSES",
    "MOCK_DATA_ORIGIN",
    "CandidateStatus",
    "Camera",
    "ConnectionState",
    "EventCandidate",
    "MockDataset",
    "Zone",
    "build_mock_dataset",
]
