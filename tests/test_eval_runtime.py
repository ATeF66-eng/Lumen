"""Runtime metric tests with hand-computed percentiles."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from lumen.eval import evaluate_runtime
from tests.helpers import UTC_START, make_manifest


def test_runtime_reads_latency_stages_and_peak_rss(tmp_path: Path) -> None:
    manifest = make_manifest().model_copy(
        update={
            "processed_frames": 100,
            "finished_at": UTC_START + timedelta(seconds=10),
            "peak_rss_mb": 123.4,
        }
    )
    frames = tmp_path / "frames.jsonl"
    frames.write_text(
        "\n".join(
            [
                '{"processing_ms": 1, "stage_timings_ms": {"detector": 0.5, "tracker": 0.5}}',
                '{"processing_ms": 2, "stage_timings_ms": {"detector": 1.0, "tracker": 1.0}}',
                '{"processing_ms": 3, "stage_timings_ms": {"detector": 1.5, "tracker": 1.5}}',
                '{"processing_ms": 4, "stage_timings_ms": {"detector": 2.0, "tracker": 2.0}}',
                '{"processing_ms": 5, "stage_timings_ms": {"detector": 2.5, "tracker": 2.5}}',
                "not json",
                '{"processing_ms": null}',
                '{"processing_ms": true}',
                '{"processing_ms": -1}',
                '{"processing_ms": 6, "stage_timings_ms": {"detector": null}}',
            ]
        ),
        encoding="utf-8",
    )

    result = evaluate_runtime(manifest, frames)

    assert result.processed_frames == 100
    assert result.wall_clock_s == pytest.approx(10.0)
    assert result.processing_fps == pytest.approx(10.0)
    assert result.frame_latency.count == 6
    assert result.frame_latency.p50_ms == pytest.approx(3.0)
    assert result.frame_latency.p95_ms == pytest.approx(6.0)
    assert result.stage_latency["detector"].p50_ms == pytest.approx(1.5)
    assert result.stage_latency["detector"].p95_ms == pytest.approx(2.5)
    assert result.stage_latency["tracker"].count == 5
    assert result.peak_rss_mb == pytest.approx(123.4)


def test_runtime_without_frames_still_reports_manifest_metrics(tmp_path: Path) -> None:
    manifest = make_manifest().model_copy(
        update={
            "processed_frames": 10,
            "finished_at": UTC_START + timedelta(seconds=2),
        }
    )

    result = evaluate_runtime(manifest, tmp_path / "missing.jsonl")

    assert result.frame_latency.count == 0
    assert result.frame_latency.p50_ms is None
    assert result.frame_latency.p95_ms is None
    assert result.stage_latency == {}
    assert result.processing_fps == pytest.approx(5.0)
    assert result.peak_rss_mb is None
