"""Questions and answers of the spatial service. Answers hold no person, track, worker, name, or path."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from lumen.schemas import EventType, LumenModel, ensure_utc

SPATIAL_SCHEMA_VERSION = "1.0"
MAX_CELLS_PER_SIDE = 128
MAX_RUNS = 300
MAX_INTERVALS = 1000


class SpatialMode(StrEnum):
    """What a map shows."""

    DWELL = "dwell"
    MOVEMENT = "movement"
    CONGESTION = "congestion"
    CONFIRMED_EVENTS = "confirmed_events"
    #: Pending or uncertain. Possible, not established.
    UNREVIEWED_EVENTS = "unreviewed_events"
    EVENT_RATE = "event_rate"
    #: Lumen has no source that establishes near misses, so this is never available.
    NEAR_MISSES = "near_misses"


UNITS: dict[SpatialMode, str] = {
    SpatialMode.DWELL: "person_seconds",
    SpatialMode.MOVEMENT: "track_entries",
    SpatialMode.CONGESTION: "seconds",
    SpatialMode.CONFIRMED_EVENTS: "events",
    SpatialMode.UNREVIEWED_EVENTS: "events",
    SpatialMode.EVENT_RATE: "events_per_100_person_hours",
    SpatialMode.NEAR_MISSES: "events",
}


class _SpatialModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SpatialQuery(_SpatialModel):
    """One question about one camera.

    ``run_ids`` with more than one entry are only combined when camera health proves that the view stayed the
    same. Use ``elapsed_s`` for a part of one recording, or ``since`` and ``until`` for real time. Without a
    trustworthy clock only ``elapsed_s`` works.
    """

    camera_id: str = Field(min_length=1)
    run_ids: tuple[str, ...] = Field(min_length=1, max_length=MAX_RUNS)
    columns: int = Field(default=32, ge=4, le=MAX_CELLS_PER_SIDE)
    #: Crowded means at least this many people in one cell or zone at the same time.
    occupancy_threshold: int = Field(default=2, ge=1, le=100)
    event_type: EventType | None = None
    elapsed_s: tuple[float, float] | None = None
    since: datetime | None = None
    until: datetime | None = None
    #: Rates need at least this much observed time of people, in total and for each cell or zone.
    min_person_hours: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    #: Two pictures further apart than this have an unobserved gap between them.
    gap_cap_s: float = Field(default=1.0, gt=0, le=10, allow_inf_nan=False)
    include_synthetic: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> SpatialQuery:
        if len(set(self.run_ids)) != len(self.run_ids):
            raise ValueError("run_ids must be unique")
        if (self.since is None) != (self.until is None):
            raise ValueError("since and until belong together")
        if self.since is not None and self.until is not None:
            first, last = ensure_utc(self.since), ensure_utc(self.until)
            if first is None or last is None or first >= last:
                raise ValueError("since must be before until")
            if self.elapsed_s is not None:
                raise ValueError("choose elapsed time or clock time, not both")
        if self.elapsed_s is not None:
            if not 0 <= self.elapsed_s[0] < self.elapsed_s[1]:
                raise ValueError("elapsed_s must be an increasing pair of non-negative seconds")
            if len(self.run_ids) > 1:
                raise ValueError("elapsed time belongs to one run")
        return self


class Quantity(_SpatialModel):
    value: float = Field(allow_inf_nan=False)
    unit: str


class GridInfo(_SpatialModel):
    """The cells, in the native pixels of the camera. Row 0 is the top."""

    columns: int
    rows: int
    width: int
    height: int


class ZoneValue(_SpatialModel):
    zone_id: str
    name: str
    value: float | None


class ZoneShape(_SpatialModel):
    """The outline of a zone in native pixels, in the order of :attr:`SpatialResult.zones`."""

    zone_id: str
    name: str
    polygon: tuple[tuple[float, float], ...]


class ValidInterval(_SpatialModel):
    """Observed time. Seconds count from the start of the run."""

    run_id: str
    start_s: float
    end_s: float
    start: datetime | None = None
    end: datetime | None = None


class Exclusion(_SpatialModel):
    """Something that was left out, and how much of it."""

    reason: str
    amount: float
    unit: Literal["seconds", "pictures", "positions", "events", "runs"]


class Coverage(_SpatialModel):
    """How much of the asked time was observed."""

    observed_s: float
    person_s: float
    #: Asked time inside the runs that was not observed or not trusted.
    missing_s: float
    pictures: int
    rule_evaluated_ratio: float | None = None


class GeometryReference(_SpatialModel):
    """Which view the cells belong to. Never compare maps with different ``id`` cell by cell."""

    kind: Literal["single_run", "watched_view"]
    id: str
    zones: Literal["proven", "none", "not_proven"]
    #: The approved position of the camera at the time of the recording, if there was one and the time is known.
    position: int | None = None


class SpatialResult(_SpatialModel):
    """One map. ``cells`` is ``None`` when it is not available; ``reasons`` says why."""

    schema_version: Literal["1.0"] = SPATIAL_SCHEMA_VERSION
    mode: SpatialMode
    unit: str
    available: bool
    reasons: tuple[str, ...] = ()
    camera_id: str
    run_ids: tuple[str, ...]
    synthetic: bool = False
    occupancy_threshold: int
    gap_cap_s: float
    grid: GridInfo | None = None
    cells: tuple[tuple[float | None, ...], ...] | None = None
    zones: tuple[ZoneValue, ...] = ()
    total: float | None = None
    numerator: Quantity | None = None
    denominator: Quantity | None = None
    coverage: Coverage | None = None
    valid_intervals: tuple[ValidInterval, ...] = ()
    valid_interval_count: int = 0
    exclusions: tuple[Exclusion, ...] = ()
    geometry: GeometryReference | None = None


class SpatialSummary(_SpatialModel):
    """The numbers of all maps without their cells, for reports."""

    schema_version: Literal["1.0"] = SPATIAL_SCHEMA_VERSION
    camera_id: str
    run_ids: tuple[str, ...]
    synthetic: bool
    available: bool
    reasons: tuple[str, ...]
    observed_hours: float | None
    person_hours: float | None
    #: Per mode: the total, or the reasons for missing it.
    totals: dict[SpatialMode, float | None]
    unavailable: dict[SpatialMode, tuple[str, ...]]
    units: dict[SpatialMode, str]
    zones: dict[SpatialMode, tuple[ZoneValue, ...]]
    exclusions: tuple[Exclusion, ...]
    geometry: GeometryReference | None


class RunCapabilities(_SpatialModel):
    """What one run can answer. An empty tuple means the mode is possible."""

    run_id: str
    camera_id: str
    width: int
    height: int
    synthetic: bool
    #: Whether real time filters work.
    clock: bool
    zones: Literal["proven", "none", "not_proven"]
    modes: dict[SpatialMode, tuple[str, ...]]
