"""Hand-computed event interval evaluation fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumen.eval import (
    EvalError,
    EventAnnotationFile,
    EventInterval,
    evaluate_events,
    load_event_annotations,
    temporal_iou,
)
from lumen.schemas import Event, EventType, TimestampSource


def _event(
    event_id: str,
    event_type: EventType,
    start: float,
    end: float,
    *,
    zone_id: str | None = None,
    workstation_id: str | None = None,
    track_id: int | None = None,
) -> Event:
    return Event(
        event_id=event_id,
        run_id="run-1",
        camera_id="cam01",
        event_type=event_type,
        track_id=track_id,
        zone_id=zone_id,
        workstation_id=workstation_id,
        start_video_time_s=start,
        end_video_time_s=end,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        confidence=0.9,
        confidence_basis="test",
        rule_id=event_type.value,
        rule_version="1.0",
        explanation="test event",
    )


def _annotations(events: list[EventInterval]) -> EventAnnotationFile:
    return EventAnnotationFile(
        schema_version="1.0",
        camera_id="cam01",
        events=events,
    )


def test_temporal_iou_is_interval_overlap_over_union() -> None:
    assert temporal_iou(0.0, 10.0, 5.0, 15.0) == pytest.approx(1.0 / 3.0)
    assert temporal_iou(0.0, 10.0, 10.0, 20.0) == pytest.approx(0.0)
    assert temporal_iou(2.0, 2.0, 2.0, 2.0) == pytest.approx(1.0)


def test_event_metrics_match_by_type_and_report_false_alerts() -> None:
    annotations = _annotations(
        [
            EventInterval(
                event_type=EventType.ZONE_ENTRY,
                start_video_time_s=0.0,
                end_video_time_s=10.0,
                zone_id="zone-a",
            ),
            EventInterval(
                event_type=EventType.POSSIBLE_PHONE_USE,
                start_video_time_s=20.0,
                end_video_time_s=30.0,
            ),
            EventInterval(
                event_type=EventType.UNEXPECTED_ABSENCE,
                start_video_time_s=60.0,
                end_video_time_s=70.0,
                workstation_id="station-a",
            ),
        ]
    )
    predictions = [
        _event(
            "pred-zone",
            EventType.ZONE_ENTRY,
            1.0,
            11.0,
            zone_id="zone-a",
        ),
        _event("pred-phone", EventType.POSSIBLE_PHONE_USE, 21.0, 32.0),
        _event("pred-inactivity", EventType.INACTIVITY_CANDIDATE, 40.0, 50.0),
    ]

    result = evaluate_events(
        predictions,
        annotations,
        camera_id="cam01",
        duration_s=3600.0,
    )

    zone = next(item for item in result.types if item.event_type is EventType.ZONE_ENTRY)
    phone = next(item for item in result.types if item.event_type is EventType.POSSIBLE_PHONE_USE)
    absence = next(
        item for item in result.types if item.event_type is EventType.UNEXPECTED_ABSENCE
    )
    inactivity = next(
        item for item in result.types if item.event_type is EventType.INACTIVITY_CANDIDATE
    )

    assert (zone.true_positives, zone.false_positives, zone.false_negatives) == (1, 0, 0)
    assert zone.mean_delay_s == pytest.approx(1.0)
    assert zone.max_delay_s == pytest.approx(1.0)
    assert phone.true_positives == 1
    assert phone.mean_delay_s == pytest.approx(1.0)
    assert phone.mean_absolute_duration_error_s == pytest.approx(1.0)
    assert phone.matched_clip_reference_rate == 0.0
    assert (absence.true_positives, absence.false_negatives) == (0, 1)
    assert absence.precision is None
    assert absence.recall == pytest.approx(0.0)
    assert absence.f1 == 0.0
    assert absence.mean_absolute_duration_error_s is None
    assert absence.matched_clip_reference_rate is None
    assert (inactivity.true_positives, inactivity.false_positives) == (0, 1)
    assert inactivity.precision == pytest.approx(0.0)
    assert inactivity.recall is None
    assert inactivity.false_alerts_per_camera_hour == pytest.approx(1.0)

    assert result.overall.ground_truth == 3
    assert result.overall.predictions == 3
    assert result.overall.true_positives == 2
    assert result.overall.false_positives == 1
    assert result.overall.false_negatives == 1
    assert result.overall.precision == pytest.approx(2.0 / 3.0)
    assert result.overall.recall == pytest.approx(2.0 / 3.0)
    assert result.overall.f1 == pytest.approx(2.0 / 3.0)
    assert result.overall.false_alerts_per_camera_hour == pytest.approx(1.0)
    assert result.overall.mean_delay_s == pytest.approx(1.0)
    assert result.overall.unmatched_predictions == (2,)
    assert result.overall.unmatched_ground_truth == (2,)


def test_scope_mismatch_prevents_a_match() -> None:
    annotations = _annotations(
        [
            EventInterval(
                event_type=EventType.ZONE_ENTRY,
                start_video_time_s=0.0,
                end_video_time_s=10.0,
                zone_id="zone-a",
            ),
            EventInterval(
                event_type=EventType.UNEXPECTED_ABSENCE,
                start_video_time_s=20.0,
                end_video_time_s=30.0,
                workstation_id="station-a",
            ),
        ]
    )
    predictions = [
        _event("pred-zone", EventType.ZONE_ENTRY, 0.0, 10.0, zone_id="zone-b"),
        _event(
            "pred-absence",
            EventType.UNEXPECTED_ABSENCE,
            20.0,
            30.0,
            workstation_id="station-b",
        ),
    ]

    result = evaluate_events(
        predictions,
        annotations,
        camera_id="cam01",
        duration_s=3600.0,
    )

    assert result.overall.true_positives == 0
    assert result.overall.false_positives == 2
    assert result.overall.false_negatives == 2


def test_track_id_is_not_required_for_event_matching() -> None:
    annotations = _annotations(
        [
            EventInterval(
                event_type=EventType.ZONE_ENTRY,
                start_video_time_s=0.0,
                end_video_time_s=10.0,
                track_id=1,
            )
        ]
    )
    predictions = [
        _event(
            "pred-zone",
            EventType.ZONE_ENTRY,
            0.0,
            10.0,
            track_id=99,
        )
    ]

    result = evaluate_events(
        predictions,
        annotations,
        camera_id="cam01",
        duration_s=60.0,
    )

    assert result.overall.true_positives == 1


def test_temporal_iou_threshold_controls_matching() -> None:
    annotations = _annotations(
        [
            EventInterval(
                event_type=EventType.ZONE_ENTRY,
                start_video_time_s=0.0,
                end_video_time_s=10.0,
            )
        ]
    )

    weak = evaluate_events(
        [_event("weak", EventType.ZONE_ENTRY, 8.0, 18.0)],
        annotations,
        camera_id="cam01",
        duration_s=60.0,
    )
    strong = evaluate_events(
        [_event("strong", EventType.ZONE_ENTRY, 5.0, 15.0)],
        annotations,
        camera_id="cam01",
        duration_s=60.0,
    )

    assert weak.overall.true_positives == 0
    assert strong.overall.true_positives == 1


def test_event_annotations_load_and_reject_camera_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "events.json"
    path.write_text(
        """
        {
          "schema_version": "1.0",
          "camera_id": "cam01",
          "events": [
            {
              "event_type": "zone_entry",
              "start_video_time_s": 0.0,
              "end_video_time_s": 10.0,
              "zone_id": "zone-a"
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    annotations = load_event_annotations(path)
    assert annotations.events[0].event_type is EventType.ZONE_ENTRY

    with pytest.raises(EvalError, match="camera"):
        evaluate_events(
            [],
            annotations,
            camera_id="other-camera",
            duration_s=60.0,
        )
