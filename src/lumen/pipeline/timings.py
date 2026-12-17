"""Bounded-memory summaries for run-time timings."""

from __future__ import annotations

import math
from random import Random

from lumen.schemas import RunTimings, TimingDistribution

_RESERVOIR_SIZE = 4096


class TimingSeries:
    """Collect exact totals and bounded nearest-rank percentiles."""

    def __init__(self) -> None:
        self._samples: list[float] = []
        self._total = 0.0
        self._count = 0
        self._random = Random(0)

    def record(self, milliseconds: float) -> None:
        """Keep all short-run samples and a uniform reservoir for longer runs."""
        self._total += milliseconds
        self._count += 1
        if len(self._samples) < _RESERVOIR_SIZE:
            self._samples.append(milliseconds)
        else:
            index = self._random.randrange(self._count)
            if index < _RESERVOIR_SIZE:
                self._samples[index] = milliseconds

    def summary(self) -> TimingDistribution:
        """Summarize the current measurements without changing the reservoir."""
        ordered = sorted(self._samples)
        count = len(ordered)
        return TimingDistribution(
            count=self._count,
            total_ms=self._total,
            p50_ms=ordered[math.ceil(0.5 * count) - 1] if count else None,
            p95_ms=ordered[math.ceil(0.95 * count) - 1] if count else None,
        )


class RunProfiler:
    """Track perception and disjoint measured pipeline stages."""

    def __init__(self) -> None:
        self.perception = TimingSeries()
        self._stages: dict[str, TimingSeries] = {}

    def record_stage(self, stage: str, milliseconds: float) -> None:
        """Add a stage observation, creating the series on first use."""
        series = self._stages.get(stage)
        if series is None:
            series = self._stages[stage] = TimingSeries()
        series.record(milliseconds)

    def summary(self) -> RunTimings:
        """Build the serializable run summary."""
        return RunTimings(
            perception=self.perception.summary(),
            stages={name: series.summary() for name, series in sorted(self._stages.items())},
        )
