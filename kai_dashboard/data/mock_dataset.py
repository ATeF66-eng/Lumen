"""Deterministic Mock Data for the KAI dashboard.

Every record in this module is **fabricated for interface development**. None of
it is a camera observation, a factory measurement, or a connected service. Pages
that render these records must label them as Mock Data.

Determinism rules:

- Fixed identifiers, fixed timestamps, and fixed confidence values.
- No randomness, no clock reads, no environment lookups.
- :func:`build_mock_dataset` returns an equal dataset on every call, so tests
  and screenshots are reproducible.

A track reference such as ``"T-0412"`` is a temporary, camera-scoped detection
reference. It is never an employee identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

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

#: How the records in this module must be described wherever they are shown.
MOCK_DATA_ORIGIN: Final[str] = "Simulated records for interface development"

ConnectionState = Literal["online", "offline", "degraded"]

CandidateStatus = Literal["pending", "confirmed", "dismissed"]

#: Every legal candidate status, in review-workflow order.
CANDIDATE_STATUSES: Final[tuple[CandidateStatus, ...]] = (
    "pending",
    "confirmed",
    "dismissed",
)


@dataclass(frozen=True, slots=True)
class Camera:
    """One mock camera record.

    Attributes:
        camera_id: Stable mock identifier, for example ``"CAM-01"``.
        name: Operator-facing location name.
        zone_ref: Zone this camera covers.
        connection_state: Mock connection state. Nothing is really connected.
    """

    camera_id: str
    name: str
    zone_ref: str
    connection_state: ConnectionState

    def __post_init__(self) -> None:
        if not self.camera_id.strip():
            raise ValueError("Camera.camera_id must not be empty")
        if self.connection_state not in ("online", "offline", "degraded"):
            raise ValueError(
                f"Unknown camera connection state {self.connection_state!r}"
            )


@dataclass(frozen=True, slots=True)
class Zone:
    """One mock zone profile.

    Attributes:
        zone_id: Stable mock identifier, for example ``"Z-01"``.
        name: Operator-facing zone name.
        description: One sentence describing the mock zone.
    """

    zone_id: str
    name: str
    description: str

    def __post_init__(self) -> None:
        if not self.zone_id.strip():
            raise ValueError("Zone.zone_id must not be empty")
        if not self.name.strip():
            raise ValueError(f"Zone {self.zone_id!r} requires a name")


@dataclass(frozen=True, slots=True)
class EventCandidate:
    """One mock event candidate.

    A candidate is a rule-generated suggestion. It is never a confirmed
    violation: it only carries a decision once a named reviewer records one.

    Attributes:
        event_id: Stable mock identifier, for example ``"EV-1001"``.
        rule_name: Name of the rule that produced the candidate.
        camera_ref: Camera the candidate refers to.
        zone_ref: Zone the candidate refers to.
        timestamp: Fixed ISO-8601 UTC observation time.
        confidence: Rule confidence between 0.0 and 1.0.
        track_ref: Temporary detection reference, never an employee identity.
        evidence_ref: Placeholder text only. No media is stored.
        status: Review status: pending, confirmed, or dismissed.
        reviewer: Named reviewer for a recorded decision, else ``None``.
        decision_time: Fixed ISO-8601 UTC decision time, else ``None``.
        rationale: Reviewer rationale for a recorded decision, else ``None``.
    """

    event_id: str
    rule_name: str
    camera_ref: str
    zone_ref: str
    timestamp: str
    confidence: float
    track_ref: str
    evidence_ref: str
    status: CandidateStatus = "pending"
    reviewer: str | None = None
    decision_time: str | None = None
    rationale: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("EventCandidate.event_id must not be empty")
        if self.status not in CANDIDATE_STATUSES:
            raise ValueError(
                f"Unknown candidate status {self.status!r}. "
                f"Expected one of: {', '.join(CANDIDATE_STATUSES)}."
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"Candidate {self.event_id!r} confidence must be between 0 and 1"
            )

        decision_fields = (self.reviewer, self.decision_time, self.rationale)
        has_decision = any(field is not None for field in decision_fields)
        if self.status == "pending" and has_decision:
            raise ValueError(
                f"Pending candidate {self.event_id!r} cannot carry a reviewer decision"
            )
        if self.status != "pending" and not all(decision_fields):
            raise ValueError(
                f"Reviewed candidate {self.event_id!r} requires reviewer, "
                "decision_time, and rationale"
            )
        if self.status != "pending" and any(not field.strip() for field in decision_fields):
            raise ValueError(
                f"Reviewed candidate {self.event_id!r} has a blank decision field"
            )


@dataclass(frozen=True, slots=True)
class MockDataset:
    """The complete deterministic mock dataset.

    Attributes:
        cameras: Mock camera records.
        zones: Mock zone profiles.
        candidates: Mock event candidates, oldest first.
    """

    cameras: tuple[Camera, ...]
    zones: tuple[Zone, ...]
    candidates: tuple[EventCandidate, ...]


def build_mock_dataset() -> MockDataset:
    """Return a fresh copy of the deterministic mock dataset.

    The values are constants, so two calls are equal. A fresh copy prevents a
    repository from mutating a shared module-level instance.
    """

    cameras: tuple[Camera, ...] = (
        Camera("CAM-01", "Assembly line entrance", "Z-01", "online"),
        Camera("CAM-02", "Assembly line exit", "Z-01", "online"),
        Camera("CAM-03", "Packaging station", "Z-02", "online"),
        Camera("CAM-04", "Loading dock gate", "Z-03", "offline"),
        Camera("CAM-05", "Maintenance bay door", "Z-04", "degraded"),
    )

    zones: tuple[Zone, ...] = (
        Zone("Z-01", "Assembly line", "Primary assembly line, two camera views."),
        Zone("Z-02", "Packaging", "Packaging and labelling station."),
        Zone("Z-03", "Loading dock", "Inbound and outbound goods area."),
        Zone("Z-04", "Maintenance bay", "Tool and maintenance storage area."),
    )

    candidates: tuple[EventCandidate, ...] = (
        EventCandidate(
            event_id="EV-1001",
            rule_name="Restricted zone entry",
            camera_ref="CAM-01",
            zone_ref="Z-01",
            timestamp="2026-11-29T06:42:18Z",
            confidence=0.94,
            track_ref="T-0412",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1001",
        ),
        EventCandidate(
            event_id="EV-1002",
            rule_name="Walkway boundary crossing",
            camera_ref="CAM-02",
            zone_ref="Z-01",
            timestamp="2026-11-29T06:58:03Z",
            confidence=0.88,
            track_ref="T-0418",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1002",
        ),
        EventCandidate(
            event_id="EV-1003",
            rule_name="Zone occupancy beyond threshold",
            camera_ref="CAM-03",
            zone_ref="Z-02",
            timestamp="2026-11-29T07:05:41Z",
            confidence=0.81,
            track_ref="T-0431",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1003",
        ),
        EventCandidate(
            event_id="EV-1004",
            rule_name="Door held open beyond threshold",
            camera_ref="CAM-05",
            zone_ref="Z-04",
            timestamp="2026-11-29T07:19:56Z",
            confidence=0.76,
            track_ref="T-0447",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1004",
        ),
        EventCandidate(
            event_id="EV-1005",
            rule_name="Restricted zone entry",
            camera_ref="CAM-04",
            zone_ref="Z-03",
            timestamp="2026-11-29T07:33:12Z",
            confidence=0.69,
            track_ref="T-0452",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1005",
        ),
        EventCandidate(
            event_id="EV-1006",
            rule_name="Zone occupancy beyond threshold",
            camera_ref="CAM-01",
            zone_ref="Z-01",
            timestamp="2026-11-29T07:48:30Z",
            confidence=0.92,
            track_ref="T-0463",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1006",
        ),
        EventCandidate(
            event_id="EV-1007",
            rule_name="Walkway boundary crossing",
            camera_ref="CAM-02",
            zone_ref="Z-01",
            timestamp="2026-11-29T08:02:47Z",
            confidence=0.87,
            track_ref="T-0471",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1007",
            status="confirmed",
            reviewer="Reviewer A",
            decision_time="2026-11-29T08:14:05Z",
            rationale=(
                "Reviewer matched the clip to a scheduled maintenance escort and "
                "confirmed the boundary crossing."
            ),
        ),
        EventCandidate(
            event_id="EV-1008",
            rule_name="Door held open beyond threshold",
            camera_ref="CAM-05",
            zone_ref="Z-04",
            timestamp="2026-11-29T08:21:09Z",
            confidence=0.73,
            track_ref="T-0485",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1008",
        ),
        EventCandidate(
            event_id="EV-1009",
            rule_name="Restricted zone entry",
            camera_ref="CAM-03",
            zone_ref="Z-02",
            timestamp="2026-11-29T08:37:55Z",
            confidence=0.85,
            track_ref="T-0490",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1009",
        ),
        EventCandidate(
            event_id="EV-1010",
            rule_name="Zone occupancy beyond threshold",
            camera_ref="CAM-04",
            zone_ref="Z-03",
            timestamp="2026-11-29T08:52:26Z",
            confidence=0.64,
            track_ref="T-0502",
            evidence_ref="Evidence clip unavailable (object storage not connected) — EV-1010",
            status="dismissed",
            reviewer="Reviewer B",
            decision_time="2026-11-29T09:03:10Z",
            rationale=(
                "A passing pallet truck triggered the occupancy rule; the reviewer "
                "found no person inside the zone in the recorded clip."
            ),
        ),
    )

    return MockDataset(cameras=cameras, zones=zones, candidates=candidates)
