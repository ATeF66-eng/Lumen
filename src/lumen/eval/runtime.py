"""Runtime metrics derived from a run manifest and ``frames.jsonl``.

Wall-clock throughput includes model loading and evidence encoding, while per-frame processing
latency covers perception work only. The report keeps those two views separate instead of
presenting one number as the whole pipeline cost.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from lumen.schemas import RunManifest, TimingDistribution


@dataclass(frozen=True)
class LatencyStats:
    """Percentile latency for one timing series."""

    count: int
    p50_ms: float | None
    p95_ms: float | None
    total_ms: float = 0.0

    @classmethod
    def from_distribution(cls, stats: TimingDistribution) -> LatencyStats:
        """Read the stats from a persisted run summary."""
        return cls(stats.count, stats.p50_ms, stats.p95_ms, stats.total_ms)


@dataclass(frozen=True)
class RuntimeEvaluation:
    """Runtime and memory metrics for one run."""

    processed_frames: int
    wall_clock_s: float | None
    processing_fps: float | None
    frame_latency: LatencyStats
    stage_latency: dict[str, LatencyStats]
    peak_rss_mb: float | None

    @property
    def stage_percentages(self) -> dict[str, float]:
        """Share of total measured stage time, excluding unmeasured work."""
        total = sum(stage.total_ms for stage in self.stage_latency.values())
        if total <= 0:
            return {}
        return {
            name: stage.total_ms / total * 100 for name, stage in self.stage_latency.items()
        }


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _stats(values: list[float]) -> LatencyStats:
    return LatencyStats(
        count=len(values),
        p50_ms=_percentile(values, 0.50),
        p95_ms=_percentile(values, 0.95),
        total_ms=sum(values),
    )


def evaluate_runtime(manifest: RunManifest, frames_path: Path | None) -> RuntimeEvaluation:
    """Read frame timings and combine them with manifest wall-clock and RSS fields."""
    frame_values: list[float] = []
    stage_values: dict[str, list[float]] = {}
    if manifest.timings is None and frames_path is not None and frames_path.is_file():
        try:
            with frames_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    processing_ms = record.get("processing_ms")
                    if (
                        not isinstance(processing_ms, bool)
                        and isinstance(processing_ms, (int, float))
                    ):
                        numeric = float(processing_ms)
                        if math.isfinite(numeric) and numeric >= 0.0:
                            frame_values.append(numeric)
                    stage_timings = record.get("stage_timings_ms")
                    if not isinstance(stage_timings, dict):
                        continue
                    for stage, value in stage_timings.items():
                        if not isinstance(stage, str) or not stage:
                            continue
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            continue
                        numeric = float(value)
                        if math.isfinite(numeric) and numeric >= 0.0:
                            stage_values.setdefault(stage, []).append(numeric)
        except OSError:
            frame_values = []
            stage_values = {}

    elapsed = (manifest.finished_at - manifest.started_at).total_seconds()
    wall_clock_s = elapsed if elapsed > 0.0 else None
    processing_fps = (
        manifest.processed_frames / elapsed
        if elapsed > 0.0 and manifest.processed_frames > 0
        else None
    )
    timings = manifest.timings
    frame_latency = (
        _stats(frame_values) if timings is None else LatencyStats.from_distribution(timings.perception)
    )
    stage_latency = (
        {stage: _stats(values) for stage, values in sorted(stage_values.items())}
        if timings is None else {
            stage: LatencyStats.from_distribution(stats) for stage, stats in timings.stages.items()
        }
    )
    return RuntimeEvaluation(
        processed_frames=manifest.processed_frames,
        wall_clock_s=wall_clock_s,
        processing_fps=processing_fps,
        frame_latency=frame_latency,
        stage_latency=stage_latency,
        peak_rss_mb=manifest.peak_rss_mb,
    )
