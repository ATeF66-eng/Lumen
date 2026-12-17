"""Replay calibrated work-pause observations sampled from a real assembly recording."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lumen.eval.work_pauses import BenchPauseLabels, score_bench_pauses
from lumen.features.work_pauses import WorkState, find_work_pauses

FIXTURES = Path(__file__).parent / "fixtures" / "phase2"


def session_samples() -> list[tuple[float, WorkState]]:
    trace = json.loads((FIXTURES / "assembly_pause_02_trace.json").read_bytes())
    return [
        (trace["first_s"] + index / trace["fps"], state)
        for index, state in enumerate(trace["states"])
    ]


def test_pause_replay_scores_real_held_out_session() -> None:
    labels = BenchPauseLabels.model_validate_json(
        (FIXTURES / "assembly_pause_02_holdout_labels.json").read_bytes()
    )
    pauses = find_work_pauses(
        session_samples(), minimum_pause_s=2.0, maximum_unknown_s=0.5, sample_period_s=1 / 6
    )
    score = score_bench_pauses(pauses, labels)

    assert len(pauses) == 8
    assert score["true_positives"] == 1
    assert score["false_positives"] == 7
    assert score["false_negatives"] == 0
    matched = pauses[score["matches"][0]["prediction_index"]]
    assert (matched.start_s, matched.end_s, matched.detected_at_s) == pytest.approx((662, 667, 664))


@pytest.mark.parametrize("excluded_state", ["allowed_wait", "unknown"])
def test_pause_replay_resets_across_waits_or_occlusions(excluded_state: WorkState) -> None:
    samples = [
        (time_s, excluded_state if 663 <= time_s < 666 else state)
        for time_s, state in session_samples()
        if 661 <= time_s <= 668
    ]

    assert (
        find_work_pauses(samples, minimum_pause_s=2.0, maximum_unknown_s=0.5, sample_period_s=1 / 6)
        == []
    )
