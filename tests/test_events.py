"""Event lifecycle tests: debounce, hysteresis, cooldown, merge, and export."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from lumen.events import EventEngine, EventKey, LifecyclePolicy, Observation
from lumen.ingestion.camera import TimestampAnchor, TimestampMapper
from lumen.schemas import EventStatus, EventType, ReviewStatus, TimestampSource

START = datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
BBOX = (40.0, 20.0, 80.0, 90.0)


def mapper() -> TimestampMapper:
    return TimestampMapper(TimestampAnchor(wall_clock=START, source=TimestampSource.CLI))


def policy(
    *,
    debounce_frames: int = 3,
    hysteresis_frames: int = 2,
    cooldown_s: float = 10.0,
) -> LifecyclePolicy:
    return LifecyclePolicy(
        debounce_frames=debounce_frames,
        hysteresis_frames=hysteresis_frames,
        cooldown_s=cooldown_s,
    )


def observation(
    *,
    track_id: int = 1,
    zone_id: str = "assembly",
    lifecycle: LifecyclePolicy | None = None,
    confidence: float | None = 0.9,
    confidence_basis: str = "mean_person_detection_confidence",
) -> Observation:
    return Observation(
        key=EventKey(rule_id="zone_entry", zone_id=zone_id, track_id=track_id),
        event_type=EventType.ZONE_ENTRY,
        policy=lifecycle or policy(),
        confidence=confidence,
        confidence_basis=confidence_basis,
        params={"zone_id": zone_id, "zone_name": "Assembly"},
        context_label=f"Person track {track_id} was observed inside zone {zone_id!r}.",
        bbox=BBOX,
    )


def engine() -> EventEngine:
    return EventEngine(
        run_id="run-test",
        camera_id="cam01",
        timestamp_mapper=mapper(),
    )


def test_debounce_opens_after_consecutive_active_frames() -> None:
    event_engine = engine()
    active = observation()

    first = event_engine.update([active], 0.0)
    second = event_engine.update([active], 0.2)
    third = event_engine.update([active], 0.4)

    assert first.opened == ()
    assert second.opened == ()
    assert len(third.opened) == 1
    opened = third.opened[0]
    assert opened.start_video_time_s == 0.0
    assert third.active == (opened.event_id,)


def test_consecutive_hits_merge_into_one_event() -> None:
    event_engine = engine()
    active = observation()
    for time_s in (0.0, 0.2, 0.4):
        event_engine.update([active], time_s)
    for time_s in (0.6, 0.8):
        update = event_engine.update([active], time_s)
        assert update.opened == ()

    events = event_engine.finalize()
    assert len(events) == 1
    event = events[0]
    assert event.event_status is EventStatus.OPEN_AT_END
    assert event.start_video_time_s == 0.0
    assert event.end_video_time_s == 0.8
    assert event.review_status is ReviewStatus.PENDING
    assert event.track_id == 1
    assert event.zone_id == "assembly"
    assert event.confidence == 0.9
    assert event.params["debounce_frames"] == 3
    assert event.start_timestamp == START
    assert event.end_timestamp is not None


def test_hysteresis_closes_after_inactive_frames() -> None:
    event_engine = engine()
    active = observation()
    for time_s in (0.0, 0.2, 0.4):
        event_engine.update([active], time_s)

    first_miss = event_engine.update([], 0.6)
    assert first_miss.closed == ()
    second_miss = event_engine.update([], 0.8)

    assert len(second_miss.closed) == 1
    event = second_miss.closed[0]
    assert event.event_status is EventStatus.CLOSED
    assert event.start_video_time_s == 0.0
    assert event.end_video_time_s == 0.4


def test_cooldown_suppresses_a_new_event_for_the_same_key() -> None:
    event_engine = engine()
    active = observation()
    for time_s in (0.0, 0.2, 0.4):
        event_engine.update([active], time_s)
    event_engine.update([], 0.6)
    closed = event_engine.update([], 0.8).closed
    assert len(closed) == 1

    for time_s in (1.0, 1.2, 1.4):
        update = event_engine.update([active], time_s)
        assert update.opened == ()

    for time_s in (10.8, 11.0, 11.2):
        update = event_engine.update([active], time_s)
    assert len(update.opened) == 1
    assert update.opened[0].start_video_time_s == 10.8


def test_zero_cooldown_allows_immediate_reentry() -> None:
    event_engine = engine()
    active = observation(lifecycle=policy(debounce_frames=1, hysteresis_frames=1, cooldown_s=0.0))

    first = event_engine.update([active], 0.0)
    assert len(first.opened) == 1
    closed = event_engine.update([], 0.2).closed
    assert len(closed) == 1

    second = event_engine.update([active], 0.4)
    assert len(second.opened) == 1
    assert second.opened[0].event_id != first.opened[0].event_id


def test_keys_are_independent() -> None:
    event_engine = engine()
    first = observation(track_id=1, zone_id="assembly")
    second = observation(track_id=2, zone_id="assembly")

    update = event_engine.update([first, second], 0.0)
    assert update.opened == ()
    update = event_engine.update([first, second], 0.2)
    assert update.opened == ()
    update = event_engine.update([first, second], 0.4)
    assert len(update.opened) == 2
    update = event_engine.update([first], 0.6)
    assert len(update.active) == 1

    closed = event_engine.finalize()
    assert {event.track_id for event in closed} == {1, 2}


def test_relative_time_events_have_null_wall_clock() -> None:
    event_engine = EventEngine(
        run_id="run-relative",
        camera_id="cam01",
        timestamp_mapper=TimestampMapper(
            TimestampAnchor(wall_clock=None, source=TimestampSource.VIDEO_RELATIVE)
        ),
    )
    active = observation(lifecycle=policy(debounce_frames=1, hysteresis_frames=1, cooldown_s=0.0))
    event_engine.update([active], 0.0)
    event = event_engine.finalize()[0]

    assert event.timestamp_source is TimestampSource.VIDEO_RELATIVE
    assert event.start_timestamp is None
    assert event.end_timestamp is None


def test_missing_confidence_is_explicitly_not_applicable() -> None:
    event_engine = engine()
    active = observation(
        lifecycle=policy(debounce_frames=1, hysteresis_frames=1, cooldown_s=0.0),
        confidence=None,
        confidence_basis="not_applicable",
    )
    event_engine.update([active], 0.0)
    event = event_engine.finalize()[0]

    assert event.confidence is None
    assert event.confidence_basis == "not_applicable"


def test_open_at_end_and_schema_round_trip() -> None:
    event_engine = engine()
    active = observation(lifecycle=policy(debounce_frames=1, hysteresis_frames=1, cooldown_s=0.0))
    event_engine.update([active], 0.0)
    event = event_engine.finalize()[0]

    assert event.event_status is EventStatus.OPEN_AT_END
    restored = event.__class__.model_validate_json(event.model_dump_json())
    assert restored == event


def test_debounce_gap_frames_tolerates_brief_flicker_before_resetting() -> None:
    event_engine = engine()
    active = observation(
        lifecycle=LifecyclePolicy(
            debounce_frames=3,
            hysteresis_frames=1,
            cooldown_s=0.0,
            debounce_gap_frames=1,
        )
    )

    assert event_engine.update([active], 0.0).opened == ()
    assert event_engine.update([], 0.2).opened == ()  # 1-frame gap tolerated
    assert event_engine.update([active], 0.4).opened == ()
    opened = event_engine.update([active], 0.6).opened
    assert len(opened) == 1
    assert opened[0].start_video_time_s == pytest.approx(0.0)

    closed = event_engine.update([], 0.8).closed
    assert len(closed) == 1

    # A 2-frame gap exceeds debounce_gap_frames=1 and resets the streak.
    assert event_engine.update([active], 1.0).opened == ()
    assert event_engine.update([], 1.2).opened == ()
    assert event_engine.update([], 1.4).opened == ()
    assert event_engine.update([active], 1.6).opened == ()
    assert event_engine.update([active], 1.8).opened == ()
    assert len(event_engine.update([active], 2.0).opened) == 1


def test_live_engine_measures_persistence_in_time_when_sampling_slows():
    """At 15 FPS a 1.5-second rule needs 23 frames; slower samples cover the same time."""
    policy = LifecyclePolicy(debounce_frames=23, hysteresis_frames=16, debounce_gap_frames=15)
    observation = Observation(
        key=EventKey(rule_id="possible_phone_use", track_id=1),
        event_type=EventType.POSSIBLE_PHONE_USE, policy=policy,
    )

    def opened_at(rate, live_fps):
        engine = EventEngine(
            run_id="r", camera_id="c", live_fps=live_fps,
            timestamp_mapper=TimestampMapper(
                TimestampAnchor(None, TimestampSource.VIDEO_RELATIVE)
            ),
        )
        for index in range(60):
            if engine.update([observation], index / rate).opened:
                return index / rate
        return None

    assert opened_at(15, 15) == opened_at(15, None) == pytest.approx(22 / 15)
    assert opened_at(8, 15) == pytest.approx(1.5, abs=1 / 8)
    assert opened_at(8, None) == pytest.approx(22 / 8)
    assert opened_at(0.5, 15) > 5, "stalls are not counted as observed time"


def test_open_alerts_list_only_people_with_an_open_event() -> None:
    engine = EventEngine(run_id="r", camera_id="c", timestamp_mapper=mapper())
    observation = Observation(
        key=EventKey(rule_id="possible_phone_use", track_id=7),
        event_type=EventType.POSSIBLE_PHONE_USE,
        policy=policy(debounce_frames=2, hysteresis_frames=2),
    )
    seen = []
    for index, visible in enumerate([True, True, False, False]):
        engine.update([observation] if visible else [], index * 0.2)
        seen.append(engine.open_alerts())
    active = {7: frozenset({EventType.POSSIBLE_PHONE_USE})}
    assert seen == [{}, active, active, {}]
