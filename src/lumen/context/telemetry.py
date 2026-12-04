"""KAI machine-state telemetry index for workstation context synchronization.

Machine telemetry records describe timestamped machine states (``running``, ``waiting``,
``idle``, ``maintenance``, ``fault``, ``off``). Inactivity rules consult this index so pauses in
machine cycles dynamically behave like ``allowed_wait`` without fabricating conclusions.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import yaml

from lumen.schemas import (
    WAIT_MACHINE_STATES,
    MachineStateRecord,
    MachineTelemetryFile,
    ensure_utc,
)


class TelemetryError(ValueError):
    """Raised when a machine telemetry file cannot be read or validated."""


class MachineStateIndex:
    """Fast timestamp-ordered lookup of machine state per workstation."""

    def __init__(self, records: Iterable[MachineStateRecord] | MachineTelemetryFile = ()) -> None:
        raw = records.states if isinstance(records, MachineTelemetryFile) else list(records)
        by_station: dict[str, list[tuple[datetime, int, MachineStateRecord]]] = {}
        for index, record in enumerate(raw):
            by_station.setdefault(record.workstation_id, []).append(
                (record.timestamp, index, record)
            )
        self._timelines: dict[str, list[datetime]] = {}
        self._records: dict[str, list[MachineStateRecord]] = {}
        for workstation_id, entries in by_station.items():
            entries.sort(key=lambda item: (item[0], item[1]))
            self._timelines[workstation_id] = [item[0] for item in entries]
            self._records[workstation_id] = [item[2] for item in entries]

    def state_at(
        self, workstation_id: str, timestamp: datetime | None
    ) -> MachineStateRecord | None:
        """Return the active machine-state record at or before ``timestamp``, if any."""
        if timestamp is None:
            return None
        utc_ts = ensure_utc(timestamp)
        if utc_ts is None:
            return None
        timeline = self._timelines.get(workstation_id)
        if not timeline:
            return None
        position = bisect_right(timeline, utc_ts)
        if position == 0:
            return None
        return self._records[workstation_id][position - 1]

    def is_wait_state(self, workstation_id: str, timestamp: datetime | None) -> bool:
        """Return true when the workstation is in a machine wait, idle, or down state."""
        record = self.state_at(workstation_id, timestamp)
        return record is not None and record.state in WAIT_MACHINE_STATES


def read_machine_telemetry_file(path: Path) -> MachineTelemetryFile:
    """Read and validate a YAML or JSON machine-telemetry feed file."""
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TelemetryError(f"cannot read machine telemetry file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise TelemetryError(f"invalid telemetry file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TelemetryError(f"machine telemetry root must be a mapping: {path}")
    try:
        return MachineTelemetryFile.model_validate(payload)
    except Exception as exc:
        raise TelemetryError(f"invalid machine telemetry file {path}: {exc}") from exc
