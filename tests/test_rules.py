"""Deterministic unit tests for the phone, absence, and inactivity rules."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import pytest

from lumen.config import AbsenceConfig, EventsConfig, InactivityConfig, PhoneUseConfig
from lumen.context.zones import ZoneIndex
from lumen.events import (
    AbsenceRule,
    EventEngine,
    InactivityRule,
    PhoneUseRule,
    build_rules,
)
from lumen.events.rules.absence import occupancy_window_active
from lumen.ingestion.camera import TimestampAnchor, TimestampMapper
from lumen.perception.fake import FAKE_DETECTOR_MODEL, fake_keypoints
from lumen.schemas import (
    Detection,
    EventStatus,
    EventType,
    FrameResult,
    Keypoints,
    OccupancyWindow,
    PhoneConfirmation,
    ReviewStatus,
    TimestampSource,
    WorkstationProfile,
    Zone,
    ZoneKind,
    ZonesFile,
)
from tests.helpers import UTC_START

ZONE_POLYGON = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
PERSON_BBOX = (10.0, 10.0, 50.0, 60.0)


def make_zones(*, zone_id: str = "station") -> ZoneIndex:
    return ZoneIndex(
        ZonesFile(
            camera_id="cam01",
            resolution=(100, 100),
            zones=[
                Zone(
                    id=zone_id,
                    name="Station",
                    camera_id="cam01",
                    resolution=(100, 100),
                    polygon=ZONE_POLYGON,
                    kind=ZoneKind.STATION,
                )
            ],
        )
    )


def make_person(
    *,
    track_id: int = 1,
    bbox: tuple[float, float, float, float] = PERSON_BBOX,
    confidence: float = 0.9,
) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=confidence,
        track_id=track_id,
        model=FAKE_DETECTOR_MODEL,
    )


def make_phone(
    *,
    bbox: tuple[float, float, float, float] = (42.0, 32.0, 52.0, 42.0),
    confidence: float = 0.8,
    confirmed: bool = True,
    mode: str = "full_frame",
    person_track_id: int = 1,
    wrist: str = "right",
    hits: int = 3,
    window: int = 5,
) -> Detection:
    confirmation = (
        PhoneConfirmation(
            mode=mode,  # type: ignore[arg-type]
            person_track_id=person_track_id,
            wrist=wrist,  # type: ignore[arg-type]
            hits=hits,
            window=window,
        )
        if confirmed
        else None
    )
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=bbox,
        confidence=confidence,
        track_id=None,
        model=FAKE_DETECTOR_MODEL,
        phone_confirmation=confirmation,
    )


def make_pose(
    *,
    track_id: int = 1,
    bbox: tuple[float, float, float, float] = PERSON_BBOX,
    hidden: Sequence[str] = (),
) -> Keypoints:
    keypoints = fake_keypoints(bbox, track_id=track_id)
    points = [
        point.model_copy(update={"visibility": 0.0}) if point.name in hidden else point
        for point in keypoints.points
    ]
    return keypoints.model_copy(update={"points": points})


def make_frame(
    *,
    frame_index: int = 0,
    video_time_s: float = 0.0,
    timestamp: datetime | None = UTC_START,
    timestamp_source: TimestampSource = TimestampSource.SYNTHETIC,
    detections: Sequence[Detection] = (),
    keypoints: Sequence[Keypoints] = (),
) -> FrameResult:
    return FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=frame_index,
        video_time_s=video_time_s,
        timestamp=timestamp,
        timestamp_source=timestamp_source,
        detections=list(detections),
        keypoints=list(keypoints),
    )


def make_workstation(**overrides: object) -> WorkstationProfile:
    payload: dict[str, object] = {
        "id": "station_a",
        "name": "Assembly station A",
        "camera_id": "cam01",
        "zone_ids": ["station"],
        "expected_occupancy": [
            OccupancyWindow(
                days=["fri"],
                start_time="08:00",
                end_time="17:00",
                timezone="UTC",
            )
        ],
        "stationary_task": False,
        "allowed_wait": False,
    }
    payload.update(overrides)
    return WorkstationProfile(**payload)


def make_engine() -> EventEngine:
    mapper = TimestampMapper(
        TimestampAnchor(wall_clock=UTC_START, source=TimestampSource.SYNTHETIC)
    )
    return EventEngine(run_id="run-1", camera_id="cam01", timestamp_mapper=mapper)


def test_phone_rule_associates_phone_near_visible_wrist() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(
        detections=[make_person(), make_phone()],
        keypoints=[make_pose()],
    )

    observations = rule.observe(frame)

    assert len(observations) == 1
    observation = observations[0]
    assert observation.event_type is EventType.POSSIBLE_PHONE_USE
    assert observation.key.track_id == 1
    assert observation.confidence == pytest.approx(0.8)
    assert observation.confidence_basis == "mean_min_person_phone_detection_confidence"
    assert observation.params["normalized_distance"] < 0.35
    assert observation.params["anchor_keypoint"] in {"left_wrist", "right_wrist"}
    assert observation.params["detection_mode"] == "full_frame"
    assert observation.params["confirmation_hits"] == 3
    assert observation.params["confirmation_window"] == 5
    assert observation.params["confirmation_wrist"] == "right"
    assert observation.params["phone_height_px"] == pytest.approx(10.0)
    assert observation.params["phone_height_person_ratio"] == pytest.approx(0.2)
    assert "confirmed cell-phone" in observation.context_label
    assert "phone height" in observation.context_label
    assert "3/5" in observation.context_label
    assert "full_frame" in observation.context_label
    assert "person-heights" in observation.context_label


def test_phone_rule_ignores_unconfirmed_phones() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(
        detections=[make_person(), make_phone(confirmed=False)],
        keypoints=[make_pose()],
    )

    assert rule.observe(frame) == []


def test_phone_rule_ignores_confirmation_for_another_track() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(
        detections=[make_person(track_id=1), make_phone(person_track_id=2)],
        keypoints=[make_pose(track_id=1)],
    )

    assert rule.observe(frame) == []


def test_phone_rule_ignores_phone_far_from_person() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(
        detections=[make_person(), make_phone(bbox=(80.0, 32.0, 90.0, 42.0))],
        keypoints=[make_pose()],
    )

    assert rule.observe(frame) == []


def test_phone_rule_requires_visible_wrists() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(
        detections=[make_person(), make_phone()],
        keypoints=[make_pose(hidden=("left_wrist", "right_wrist"))],
    )

    assert rule.observe(frame) == []


def test_phone_rule_rejects_phone_outside_upper_body_band() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(
        detections=[make_person(), make_phone(bbox=(30.0, 55.0, 40.0, 65.0))],
        keypoints=[make_pose()],
    )

    assert rule.observe(frame) == []


def test_phone_rule_needs_pose_keypoints() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    frame = make_frame(detections=[make_person(), make_phone()])

    assert rule.observe(frame) == []


def test_phone_persistence_opens_and_closes_an_event() -> None:
    rule = PhoneUseRule(
        PhoneUseConfig(persistence_s=1.0, cooldown_s=0.0, gap_tolerance_s=0.0), fps=5.0
    )
    engine = make_engine()
    frame = make_frame(detections=[make_person(), make_phone()], keypoints=[make_pose()])

    closed = []
    for index in range(6):
        update = engine.update(rule.observe(frame), index * 0.2)
        closed.extend(update.closed)
    assert closed == []

    update = engine.update(rule.observe(frame), 1.2)
    assert len(update.active) == 1

    update = engine.update([], 1.4)
    closed.extend(update.closed)
    assert len(closed) == 1
    event = closed[0]
    assert event.event_type is EventType.POSSIBLE_PHONE_USE
    assert event.event_status is EventStatus.CLOSED
    assert event.review_status is ReviewStatus.PENDING
    assert event.start_video_time_s == pytest.approx(0.0)
    assert event.end_video_time_s == pytest.approx(1.2)
    assert event.confidence == pytest.approx(0.8)
    assert event.evidence.clip_path is None


def test_phone_rule_bridges_gaps_up_to_the_default_tolerance() -> None:
    rule = PhoneUseRule(PhoneUseConfig(persistence_s=1.0, cooldown_s=0.0), fps=5.0)
    engine = make_engine()
    frame = make_frame(detections=[make_person(), make_phone()], keypoints=[make_pose()])

    # Five missed frames (1 s) neither restart persistence nor close the open event.
    pattern = [True] * 3 + [False] * 5 + [True] * 3 + [False] * 5 + [True] + [False] * 5
    opened, closed = [], []
    for index, seen in enumerate(pattern):
        update = engine.update(rule.observe(frame) if seen else [], index * 0.2)
        opened.extend(update.opened)
        closed.extend(update.closed)
    assert len(opened) == 1
    assert closed == []

    closed = list(engine.update([], len(pattern) * 0.2).closed)
    assert len(closed) == 1
    assert closed[0].start_video_time_s == pytest.approx(0.0)
    assert closed[0].end_video_time_s == pytest.approx(3.2)


def test_phone_rule_restarts_persistence_after_a_longer_gap() -> None:
    rule = PhoneUseRule(PhoneUseConfig(persistence_s=1.0, cooldown_s=0.0), fps=5.0)
    engine = make_engine()
    frame = make_frame(detections=[make_person(), make_phone()], keypoints=[make_pose()])

    for index, seen in enumerate([True] * 4 + [False] * 6 + [True] * 4):
        assert engine.update(rule.observe(frame) if seen else [], index * 0.2).opened == ()


def test_phone_rule_supports_gap_tolerance_and_ear_level_band() -> None:
    rule = PhoneUseRule(
        PhoneUseConfig(
            persistence_s=0.6,
            cooldown_s=0.0,
            debounce_gap_frames=1,
            hysteresis_frames=2,
            upper_body_min_fraction=0.05,
            upper_body_max_fraction=0.80,
        ),
        fps=5.0,
    )
    engine = make_engine()
    # Phone held near ear/head: center y = 24 inside person y=[20, 70] -> 0.08 height
    ear_phone = make_phone(bbox=(30.0, 20.0, 38.0, 28.0))
    frame = make_frame(detections=[make_person(), ear_phone], keypoints=[make_pose()])

    assert engine.update(rule.observe(frame), 0.0).opened == ()
    assert engine.update([], 0.2).opened == ()  # 1-frame debounce gap tolerated
    assert engine.update(rule.observe(frame), 0.4).opened == ()
    assert engine.update(rule.observe(frame), 0.6).opened == ()
    opened = engine.update(rule.observe(frame), 0.8).opened
    assert len(opened) == 1

    # hysteresis_frames=2 keeps event open through 1 missed frame, closes on 2nd.
    assert engine.update([], 1.0).closed == ()
    closed = engine.update([], 1.2).closed
    assert len(closed) == 1
    assert closed[0].params["debounce_gap_frames"] == 1
    assert closed[0].params["upper_body_min_fraction"] == pytest.approx(0.05)


def test_absence_rule_reports_empty_station_during_expected_occupancy() -> None:
    rule = AbsenceRule(
        AbsenceConfig(threshold_s=2.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    observations = rule.observe(make_frame())

    assert len(observations) == 1
    observation = observations[0]
    assert observation.event_type is EventType.UNEXPECTED_ABSENCE
    assert observation.key.workstation_id == "station_a"
    assert observation.confidence is None
    assert observation.confidence_basis == "not_applicable"


def test_absence_rule_ignores_occupied_station() -> None:
    rule = AbsenceRule(
        AbsenceConfig(threshold_s=2.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    assert rule.observe(make_frame(detections=[make_person()])) == []


def test_occupancy_window_uses_the_profile_timezone_and_end_is_exclusive() -> None:
    window = OccupancyWindow(
        days=["fri"],
        start_time="00:00",
        end_time="08:00",
        timezone="Asia/Tokyo",
    )
    thursday_utc = UTC_START - timedelta(days=1)

    assert occupancy_window_active(window, thursday_utc.replace(hour=15, minute=0))
    assert occupancy_window_active(window, thursday_utc.replace(hour=22, minute=59))
    assert not occupancy_window_active(window, thursday_utc.replace(hour=23, minute=0))
    assert not occupancy_window_active(window, thursday_utc.replace(hour=14, minute=59))
    assert not occupancy_window_active(window, UTC_START.replace(hour=15, minute=0))


def test_absence_rule_ignores_time_outside_expected_occupancy() -> None:
    rule = AbsenceRule(
        AbsenceConfig(threshold_s=2.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )
    outside = UTC_START.replace(hour=18)

    assert rule.observe(make_frame(timestamp=outside)) == []


def test_absence_rule_requires_a_trusted_clock() -> None:
    rule = AbsenceRule(
        AbsenceConfig(threshold_s=2.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )
    frame = make_frame(timestamp=None, timestamp_source=TimestampSource.VIDEO_RELATIVE)

    assert rule.observe(frame) == []


def test_absence_rule_ignores_profiles_without_expected_occupancy() -> None:
    rule = AbsenceRule(
        AbsenceConfig(threshold_s=2.0),
        make_zones(),
        [make_workstation(expected_occupancy=[])],
        fps=5.0,
    )

    assert rule.observe(make_frame()) == []


def test_absence_debounce_opens_at_the_first_empty_frame() -> None:
    rule = AbsenceRule(
        AbsenceConfig(threshold_s=2.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )
    engine = make_engine()

    closed = []
    for index in range(11):
        update = engine.update(rule.observe(make_frame()), index * 0.2)
        assert not update.closed
    update = engine.update(rule.observe(make_frame(detections=[make_person()])), 2.2)
    closed.extend(update.closed)

    assert len(closed) == 1
    event = closed[0]
    assert event.event_type is EventType.UNEXPECTED_ABSENCE
    assert event.start_video_time_s == pytest.approx(0.0)
    assert event.end_video_time_s == pytest.approx(2.0)
    assert event.workstation_id == "station_a"
    assert event.confidence is None
    assert event.confidence_basis == "not_applicable"


def test_inactivity_rule_reports_still_person_in_station() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    observations = []
    for index in range(6):
        observations = rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person()],
                keypoints=[make_pose()],
            )
        )

    assert len(observations) == 1
    observation = observations[0]
    assert observation.event_type is EventType.INACTIVITY_CANDIDATE
    assert observation.key.workstation_id == "station_a"
    assert observation.key.track_id == 1
    assert observation.confidence is None
    assert observation.params["observed_normalized_speed"] == pytest.approx(0.0)


def test_inactivity_rule_ignores_moving_person() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    observations = []
    for index in range(6):
        center = 30.0 + index * 8.0
        bbox = (center - 20.0, 10.0, center + 20.0, 60.0)
        observations = rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person(bbox=bbox)],
                keypoints=[make_pose(bbox=bbox)],
            )
        )

    assert observations == []


def test_inactivity_rule_honors_stationary_task_allowed_wait_and_rule_override() -> None:
    for overrides in (
        {"stationary_task": True},
        {"allowed_wait": True},
        {"rule_overrides": {"inactivity_candidate": {"enabled": False}}},
    ):
        rule = InactivityRule(
            InactivityConfig(enabled=True, threshold_s=1.0),
            make_zones(),
            [make_workstation(**overrides)],
            fps=5.0,
        )
        observations = []
        for index in range(6):
            observations = rule.observe(
                make_frame(
                    frame_index=index,
                    video_time_s=index * 0.2,
                    detections=[make_person()],
                    keypoints=[make_pose()],
                )
            )
        assert observations == []


def test_inactivity_rule_requires_pose_when_configured() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0, require_pose=True),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    observations = []
    for index in range(6):
        observations = rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person()],
            )
        )

    assert observations == []


def test_inactivity_rule_can_run_without_pose_when_configured() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0, require_pose=False),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    observations = []
    for index in range(6):
        observations = rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person()],
            )
        )

    assert len(observations) == 1
    assert observations[0].event_type is EventType.INACTIVITY_CANDIDATE


def test_inactivity_rule_is_disabled_by_default() -> None:
    rule = InactivityRule(
        InactivityConfig(),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    assert rule.observe(
        make_frame(detections=[make_person()], keypoints=[make_pose()])
    ) == []


def test_inactivity_event_has_no_confidence_and_is_pending() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )
    engine = make_engine()

    closed = []
    for index in range(6):
        update = engine.update(
            rule.observe(
                make_frame(
                    frame_index=index,
                    video_time_s=index * 0.2,
                    detections=[make_person()],
                    keypoints=[make_pose()],
                )
            ),
            index * 0.2,
        )
        closed.extend(update.closed)
    update = engine.update([], 1.2)
    closed.extend(update.closed)

    assert len(closed) == 1
    event = closed[0]
    assert event.event_type is EventType.INACTIVITY_CANDIDATE
    assert event.review_status is ReviewStatus.PENDING
    assert event.confidence is None
    assert event.confidence_basis == "not_applicable"
    assert event.workstation_id == "station_a"
    assert event.end_video_time_s == pytest.approx(1.0)


def test_inactivity_rule_restarts_after_a_detection_gap() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    for index in range(6):
        rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person()],
                keypoints=[make_pose()],
            )
        )
    observations = rule.observe(
        make_frame(
            frame_index=11,
            video_time_s=2.2,
            detections=[make_person()],
            keypoints=[make_pose()],
        )
    )

    assert observations == []


def test_inactivity_rule_restarts_when_the_person_leaves_the_station() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )
    outside_bbox = (150.0, 10.0, 190.0, 60.0)

    for index in range(6):
        rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person()],
                keypoints=[make_pose()],
            )
        )
    rule.observe(
        make_frame(
            frame_index=6,
            video_time_s=1.2,
            detections=[make_person(bbox=outside_bbox)],
            keypoints=[make_pose(bbox=outside_bbox)],
        )
    )
    observations = rule.observe(
        make_frame(
            frame_index=7,
            video_time_s=1.4,
            detections=[make_person()],
            keypoints=[make_pose()],
        )
    )

    assert observations == []


def test_inactivity_rule_requires_pose_visibility_across_the_window() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0, require_pose=True),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )

    observations = []
    for index in range(6):
        keypoints = [make_pose()] if index < 2 else []
        observations = rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person()],
                keypoints=keypoints,
            )
        )

    assert observations == []


def test_rule_factory_omits_rules_without_the_required_context() -> None:
    assert (
        build_rules(
            config=EventsConfig(),
            zones=None,
            workstations=[],
            fps=5.0,
            pose_enabled=False,
        )
        == []
    )
    assert [
        rule.rule_id
        for rule in build_rules(
            config=EventsConfig(),
            zones=None,
            workstations=[],
            fps=5.0,
            pose_enabled=True,
        )
    ] == ["possible_phone_use"]
    assert (
        build_rules(
            config=EventsConfig(),
            zones=None,
            workstations=[],
            fps=5.0,
            pose_enabled=True,
            phone_classes=(),
        )
        == []
    )


def test_rule_factory_skips_inactivity_for_excluded_profiles() -> None:
    config = EventsConfig(inactivity_candidate=InactivityConfig(enabled=True))
    rules = build_rules(
        config=config,
        zones=make_zones(),
        workstations=[make_workstation(stationary_task=True)],
        fps=5.0,
        pose_enabled=True,
    )

    assert "inactivity_candidate" not in {rule.rule_id for rule in rules}

    rules = build_rules(
        config=config,
        zones=make_zones(),
        workstations=[
            make_workstation(
                rule_overrides={"inactivity_candidate": {"enabled": False}}
            )
        ],
        fps=5.0,
        pose_enabled=True,
    )
    assert "inactivity_candidate" not in {rule.rule_id for rule in rules}

    rules = build_rules(
        config=config,
        zones=make_zones(),
        workstations=[make_workstation()],
        fps=5.0,
        pose_enabled=True,
    )
    assert "inactivity_candidate" in {rule.rule_id for rule in rules}


def test_inactivity_rule_ignores_person_outside_station() -> None:
    rule = InactivityRule(
        InactivityConfig(enabled=True, threshold_s=1.0),
        make_zones(),
        [make_workstation()],
        fps=5.0,
    )
    outside_bbox = (150.0, 10.0, 190.0, 60.0)

    observations = []
    for index in range(6):
        observations = rule.observe(
            make_frame(
                frame_index=index,
                video_time_s=index * 0.2,
                detections=[make_person(bbox=outside_bbox)],
                keypoints=[make_pose(bbox=outside_bbox)],
            )
        )

    assert observations == []


def test_phone_rule_requires_a_visible_wrist_even_when_an_elbow_is_visible() -> None:
    rule = PhoneUseRule(PhoneUseConfig(), fps=5.0)
    pose = make_pose(hidden=("left_wrist", "right_wrist"))
    right_elbow = next(point for point in pose.points if point.name == "right_elbow")
    assert right_elbow.x is not None and right_elbow.y is not None
    phone = make_phone(
        bbox=(
            right_elbow.x - 2.0,
            right_elbow.y - 2.0,
            right_elbow.x + 8.0,
            right_elbow.y + 8.0,
        )
    )

    assert rule.observe(make_frame(detections=[make_person(), phone], keypoints=[pose])) == []
