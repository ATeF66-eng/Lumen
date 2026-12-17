"""Replay observations annotated from a real wooden-box assembly recording."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from lumen.eval.pick_and_place import (
    AssemblyObservations,
    evaluate_component_track,
    evaluate_pick_and_place,
)
from lumen.features.pick_and_place import ActivityInterval, replay_pick_and_place

FIXTURES = Path(__file__).parent / "fixtures" / "phase2"
OBSERVATIONS = FIXTURES / "assembly_observations.json"
LABELS = FIXTURES / "assembly_labels.json"


def test_replay_matches_actions_on_a_real_assembly_recording() -> None:
    report = evaluate_pick_and_place(OBSERVATIONS, LABELS, min_iou=0.30)

    assert report["sample_count"] == 24
    assert report["predicted"] == [
        {"action": "pick", "start_video_time_s": 46.6, "end_video_time_s": 47.0},
        {"action": "place", "start_video_time_s": 48.4, "end_video_time_s": 50.0},
    ]
    for action in ("pick", "place"):
        metrics = report["metrics"][action]
        assert metrics["true_positives"] == 1
        assert metrics["false_positives"] == metrics["false_negatives"] == 0
        assert metrics["mean_absolute_end_error_s"] == pytest.approx(0.1)


@pytest.mark.parametrize("occluded_at", [47.4, 50.2])
def test_replay_keeps_the_pick_when_contact_evidence_goes_missing(occluded_at: float) -> None:
    samples = AssemblyObservations.model_validate_json(OBSERVATIONS.read_bytes()).samples
    obscured = [
        replace(sample, hand_contact=None) if sample.video_time_s == occluded_at else sample
        for sample in samples
    ]
    assert replay_pick_and_place(obscured) == [ActivityInterval("pick", 46.6, 47.0)]


def test_replay_rejects_duplicate_sample_times() -> None:
    sample = AssemblyObservations.model_validate_json(OBSERVATIONS.read_bytes()).samples[0]
    with pytest.raises(ValueError, match="strictly increasing"):
        replay_pick_and_place([sample, sample])


@pytest.mark.parametrize(
    ("track_file", "labels_file", "destination", "sample_count", "place_matches"),
    [
        ("assembly_03_track.json", "assembly_labels.json", (390, 640, 620, 720), 47, 1),
        (
            "assembly_01_holdout_track.json",
            "assembly_01_holdout_labels.json",
            (670, 615, 955, 720),
            51,
            0,
        ),
    ],
)
def test_automatic_panel_transfer_on_real_video_tracks(
    track_file: str,
    labels_file: str,
    destination: tuple[int, int, int, int],
    sample_count: int,
    place_matches: int,
) -> None:
    report = evaluate_component_track(
        FIXTURES / track_file, destination, FIXTURES / labels_file, 0.30
    )

    assert report["sample_count"] == sample_count
    assert report["metrics"]["pick"]["true_positives"] == 1
    assert report["metrics"]["place"]["true_positives"] == place_matches
    assert report["metrics"]["place"]["false_negatives"] == 1 - place_matches


@pytest.mark.parametrize(("absolute_release", "place_matches"), [(True, 0), (False, 1)])
def test_relative_wrist_distance_recovers_release_on_session_09(
    absolute_release: bool, place_matches: int
) -> None:
    report = evaluate_component_track(
        FIXTURES / "assembly_09_detector_track.json",
        (640, 400, 820, 520),
        FIXTURES / "assembly_09_holdout_labels.json",
        0.30,
        absolute_release=absolute_release,
    )

    assert report["sample_count"] == 45
    assert report["metrics"]["pick"]["true_positives"] == 1
    assert report["metrics"]["place"]["true_positives"] == place_matches
    assert report["metrics"]["place"]["false_negatives"] == 1 - place_matches
