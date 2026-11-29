"""Target-FPS sampling schedule tests."""

from __future__ import annotations

import pytest

from lumen.ingestion.sampling import SamplingSchedule


def test_samples_at_requested_interval() -> None:
    schedule = SamplingSchedule(source_fps=10.0, target_fps=5.0)
    accepted = [time for time in (0.0, 0.1, 0.2, 0.3, 0.4) if schedule.accept(time)]
    assert accepted == [0.0, 0.2, 0.4]


def test_target_above_source_accepts_every_frame() -> None:
    schedule = SamplingSchedule(source_fps=10.0, target_fps=20.0)
    accepted = [time for time in (0.0, 0.1, 0.2, 0.3) if schedule.accept(time)]
    assert accepted == [0.0, 0.1, 0.2, 0.3]
    assert schedule.effective_fps == 10.0


def test_effective_fps_is_capped_by_source() -> None:
    schedule = SamplingSchedule(source_fps=30.0, target_fps=5.0)
    assert schedule.effective_fps == 5.0
    assert schedule.interval_s == pytest.approx(0.2)


def test_invalid_rates_are_rejected() -> None:
    with pytest.raises(ValueError):
        SamplingSchedule(source_fps=0.0, target_fps=5.0)
    with pytest.raises(ValueError):
        SamplingSchedule(source_fps=10.0, target_fps=0.0)


def test_negative_time_is_rejected() -> None:
    schedule = SamplingSchedule(source_fps=10.0, target_fps=5.0)
    with pytest.raises(ValueError):
        schedule.accept(-0.1)
