"""Workers are recognized only by certain tag readings; doubt always means unknown."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from lumen.config import WorkerIdConfig
from lumen.dashboard.worker_tags import tag_sheet_page, tag_sheet_pdf
from lumen.perception.phone import _Association, phone_is_contested
from lumen.perception.worker_id import TagReader, TagReading, WorkerIdentifier, WorkerIdStage
from lumen.schemas import (
    Detection,
    EventType,
    ModelInfo,
    PhoneConfirmation,
    WorkerIdentity,
)
from lumen.storage import EventNotFoundError, WorkerError
from tests.helpers import make_event, make_manifest

MODEL = ModelInfo(name="test", version="1", backend="test", device="cpu")
TAGS = {1: "W-001", 2: "W-002"}
LEFT, RIGHT = (100.0, 100.0, 200.0, 400.0), (600.0, 100.0, 700.0, 400.0)
STEP = 1 / 15


def tag(code: int, box) -> TagReading:
    return TagReading(code, ((box[0] + box[2]) / 2, box[1] + 100), 24.0)


def identifier() -> WorkerIdentifier:
    return WorkerIdentifier(WorkerIdConfig(enabled=True), TAGS)


def run(subject: WorkerIdentifier, start: int, frames: int, persons, readings=()) -> list[dict]:
    return [
        subject.update(persons, readings, (start + index) * STEP) for index in range(frames)
    ]


def test_worker_is_confirmed_after_three_readings_and_kept_when_turned_away() -> None:
    subject = identifier()
    shown = run(subject, 0, 4, {7: LEFT}, [tag(1, LEFT)])
    assert shown == [{}, {}, {7: "W-001"}, {7: "W-001"}]
    assert run(subject, 4, 60, {7: LEFT})[-1] == {7: "W-001"}


def test_unregistered_tag_and_two_tags_on_one_person_stay_unknown() -> None:
    assert run(identifier(), 0, 20, {7: LEFT}, [tag(99, LEFT)])[-1] == {}
    assert run(identifier(), 0, 20, {7: LEFT}, [tag(1, LEFT), tag(2, LEFT)])[-1] == {}


def test_a_short_overlap_makes_both_workers_unknown_until_read_again() -> None:
    subject = identifier()
    persons = {7: LEFT, 8: RIGHT}
    run(subject, 0, 5, persons, [tag(1, LEFT), tag(2, RIGHT)])
    crossing = {7: LEFT, 8: (120.0, 100.0, 220.0, 400.0)}
    assert run(subject, 5, 3, crossing) == [{}, {}, {}]
    # The tracker swapped the two people while they overlapped.
    swapped = {7: RIGHT, 8: LEFT}
    assert all(frame == {} for frame in run(subject, 8, 40, swapped))
    shown = run(subject, 48, 4, swapped, [tag(2, RIGHT), tag(1, LEFT)])
    assert shown[-1] == {7: "W-002", 8: "W-001"}


def test_a_hidden_person_crossing_also_causes_doubt() -> None:
    subject = identifier()
    run(subject, 0, 5, {7: LEFT}, [tag(1, LEFT)])
    assert subject.update({7: LEFT}, [], 5 * STEP, nearby={7: LEFT, 9: LEFT}) == {}


def test_the_same_tag_read_after_an_overlap_continues_the_worker() -> None:
    subject = identifier()
    run(subject, 0, 5, {7: LEFT}, [tag(1, LEFT)])
    run(subject, 5, 3, {7: LEFT, 8: (120.0, 100.0, 220.0, 400.0)})
    assert run(subject, 8, 1, {7: LEFT}, [tag(1, LEFT)]) == [{7: "W-001"}]


def test_gap_jump_and_other_tag_make_the_worker_unknown() -> None:
    gap = identifier()
    run(gap, 0, 5, {7: LEFT}, [tag(1, LEFT)])
    assert run(gap, 20, 1, {7: LEFT}) == [{}]

    jump = identifier()
    run(jump, 0, 5, {7: LEFT}, [tag(1, LEFT)])
    assert run(jump, 5, 1, {7: RIGHT}) == [{}]

    other = identifier()
    run(other, 0, 5, {7: LEFT}, [tag(1, LEFT)])
    assert run(other, 5, 3, {7: LEFT}, [tag(2, LEFT)]) == [{}, {}, {7: "W-002"}]


def test_one_worker_is_never_shown_twice() -> None:
    subject = identifier()
    both = {7: LEFT, 8: RIGHT}
    for frame in run(subject, 0, 60, both, [tag(1, LEFT), tag(1, RIGHT)]):
        assert len(frame) <= 1
    # A stale holder loses the ID to a person whose tag is being read now.
    stale = identifier()
    run(stale, 0, 5, both, [tag(1, LEFT)])
    run(stale, 5, 30, both)
    assert run(stale, 35, 3, both, [tag(1, RIGHT)])[-1] == {8: "W-001"}


def test_events_are_named_only_when_the_worker_was_certain_throughout() -> None:
    subject = identifier()
    # The tag becomes visible late, but the track was never in doubt before that.
    run(subject, 0, 30, {7: LEFT})
    run(subject, 30, 5, {7: LEFT}, [tag(1, LEFT)])
    named = subject.resolve(7, 0.2, 2.2)
    assert named == WorkerIdentity(worker_id="W-001", tag_code=1, tag_reads=5)
    crossing = {7: LEFT, 8: (120.0, 100.0, 220.0, 400.0)}
    run(subject, 35, 30, crossing)
    run(subject, 65, 30, {7: LEFT})
    assert subject.resolve(7, 0.2, 2.2) == named
    assert subject.resolve(7, 1.0, 6.0) is None
    assert subject.resolve(7, 5.0, 6.0) is None
    assert subject.resolve(99, 0.0, 1.0) is None


def test_no_wrong_worker_when_crossing_people_swap_track_numbers() -> None:
    """Random walks, hidden tags, dropouts, and swapped tracks: never a wrong name."""
    rng = random.Random(4)
    checks = named = 0
    for _ in range(60):
        subject = WorkerIdentifier(WorkerIdConfig(enabled=True), {n: f"W-{n:03d}" for n in range(6)})
        place = [rng.uniform(0, 1500) for _ in range(6)]
        speed = [rng.uniform(-9, 9) for _ in range(6)]
        holder = list(range(6))  # holder[track] is the real person on that track.
        facing = [rng.random() < 0.6 for _ in range(6)]
        for frame in range(450):
            for person in range(6):
                place[person] += speed[person]
                if not 0 < place[person] < 1500:
                    speed[person] *= -1
                if rng.random() < 0.02:
                    speed[person], facing[person] = rng.uniform(-9, 9), rng.random() < 0.6
            boxes = {
                track: (place[p], 100.0, place[p] + 100, 400.0) for track, p in enumerate(holder)
            }
            for a in range(6):
                for b in range(a + 1, 6):
                    if abs(place[holder[a]] - place[holder[b]]) < 45 and rng.random() < 0.15:
                        holder[a], holder[b] = holder[b], holder[a]
                        boxes[a], boxes[b] = boxes[b], boxes[a]
            seen = {track: box for track, box in boxes.items() if rng.random() > 0.03}
            readings = [
                tag(holder[track], box) for track, box in seen.items()
                if facing[holder[track]] and rng.random() < 0.7
            ]
            known = subject.update(seen, readings, frame * STEP)
            checks += len(seen)
            named += len(known)
            for track, worker_id in known.items():
                assert worker_id == f"W-{holder[track]:03d}", (frame, track)
    assert checks > 100_000
    assert named / checks > 0.3


def test_a_contested_phone_never_names_a_worker() -> None:
    person = Detection(
        class_name="person", bbox=LEFT, confidence=0.9, track_id=7, model=MODEL, worker_id="W-001",
    )
    phone = Detection(
        class_name="phone", bbox=(140.0, 200.0, 160.0, 220.0), confidence=0.8, model=MODEL,
        phone_confirmation=PhoneConfirmation(
            mode="person_upper", person_track_id=7, wrist="left", hits=8, window=15, contested=True,
        ),
    )
    stage = WorkerIdStage(WorkerIdConfig(enabled=True), TAGS)
    run(stage.identifier, 0, 60, {7: LEFT}, [tag(1, LEFT)])
    event = make_event().model_copy(update={
        "event_type": EventType.POSSIBLE_PHONE_USE, "track_id": 7,
        "start_video_time_s": 1.0, "end_video_time_s": 3.0,
    })
    assert stage.worker_for(event).worker_id == "W-001"
    assert [item.worker_id for item in stage.withhold_contested([person, phone], 2.0)] == [None, None]
    assert stage.worker_for(event) is None
    vest = event.model_copy(update={"event_type": EventType.POSSIBLE_MISSING_PPE})
    assert stage.worker_for(vest).worker_id == "W-001"


def test_missing_ppe_in_a_crowd_stays_unnamed() -> None:
    stage = WorkerIdStage(WorkerIdConfig(enabled=True), TAGS)
    run(stage.identifier, 0, 60, {7: LEFT, 8: (120.0, 100.0, 220.0, 400.0)},
        [TagReading(1, (105.0, 200.0), 24.0)])
    event = make_event().model_copy(update={
        "event_type": EventType.POSSIBLE_MISSING_PPE, "track_id": 7,
        "start_video_time_s": 1.0, "end_video_time_s": 3.0,
    })
    assert stage.identifier.resolve(7, 1.0, 3.0).worker_id == "W-001"
    assert stage.worker_for(event) is None


def paste(frame: np.ndarray, page: np.ndarray, x: int, y: int, width: int) -> None:
    small = cv2.resize(page, (width, round(width * page.shape[0] / page.shape[1])),
                       interpolation=cv2.INTER_AREA)
    frame[y : y + small.shape[0], x : x + width] = small[..., None]


def test_printed_sheet_is_read_from_a_person_box_only() -> None:
    frame = np.full((720, 1280, 3), 90, np.uint8)
    paste(frame, tag_sheet_page("W-007", 7, "FRONT"), 300, 250, 34)
    assert [reading.code for reading in TagReader().read(frame, [(250.0, 180.0, 390.0, 520.0)])] == [7]
    assert TagReader().read(frame, [(700.0, 180.0, 840.0, 520.0)]) == []
    assert tag_sheet_pdf("W-007", 7).startswith(b"%PDF")


def test_stage_labels_the_person_and_leaves_other_detections_alone() -> None:
    frame = np.full((720, 1280, 3), 90, np.uint8)
    paste(frame, tag_sheet_page("W-001", 1, "FRONT"), 300, 250, 40)
    person = Detection(
        class_name="person", bbox=(250.0, 180.0, 390.0, 520.0), confidence=0.9, track_id=3, model=MODEL,
    )
    phone = person.model_copy(update={"class_name": "phone"})
    stage = WorkerIdStage(WorkerIdConfig(enabled=True), TAGS)
    for index in range(3):
        result = stage.process(frame, [person, phone], index * STEP)
    assert [item.worker_id for item in result] == ["W-001", None]


def saved_event(repository, tmp_path, worker_id: str | None = "W-001"):
    worker = WorkerIdentity(worker_id=worker_id, tag_code=0, tag_reads=9) if worker_id else None
    event = make_event().model_copy(update={"worker": worker})
    repository.save_run(make_manifest(), tmp_path, events=[event])
    return event


def test_register_issues_ids_and_tags_once(repository) -> None:
    register = repository.workers
    first = register.add("  Sara   Ali ", employee_number="17", actor="admin")
    second = register.add("Omar", actor="admin")
    assert (first.worker_id, first.name, first.tag_code) == ("W-001", "Sara Ali", 0)
    assert (second.worker_id, second.tag_code) == ("W-002", 1)
    assert register.replace_tag("W-001", actor="admin") == 2
    assert register.active_tags() == {1: "W-002", 2: "W-001"}
    register.set_active("W-002", False, actor="admin")
    assert register.active_tags() == {2: "W-001"}
    with pytest.raises(WorkerError, match="employee number"):
        register.add("Someone", employee_number="17", actor="admin")
    with pytest.raises(WorkerError, match="name is required"):
        register.add("   ", actor="admin")


def test_erasing_a_worker_removes_the_identity_and_never_reuses_the_id(repository, tmp_path) -> None:
    register = repository.workers
    register.add("Private Name", employee_number="PN-55", actor="admin")
    event = saved_event(repository, tmp_path)
    assert repository.get_event_worker(event.event_id).name == "Private Name"
    assert register.erase("W-001", actor="admin") == 1
    assert repository.get_event_worker(event.event_id) is None
    assert register.list() == [] and register.active_tags() == {}
    assert register.add("Next", actor="admin").worker_id == "W-002"
    with repository.database.session() as session:
        for table in ("workers", "worker_tags", "event_workers", "audit_log", "events"):
            rows = str(session.execute(text(f"SELECT * FROM {table}")).all())
            assert "Private Name" not in rows and "PN-55" not in rows


def test_event_identity_is_stored_corrected_and_audited(repository, tmp_path) -> None:
    repository.workers.add("Sara", actor="admin")
    repository.workers.add("Omar", actor="admin")
    event = saved_event(repository, tmp_path)
    assert repository.get_event_worker(event.event_id).source == "tag"
    with pytest.raises(WorkerError, match="reason"):
        repository.correct_event_worker(event.event_id, "W-002", note=" ", actor="reviewer")
    repository.correct_event_worker(event.event_id, "W-002", note="wrong tag worn", actor="reviewer")
    linked = repository.get_event_worker(event.event_id)
    assert (linked.worker_id, linked.source, linked.updated_by) == ("W-002", "reviewer", "reviewer")
    assert repository.get_event(event.event_id).worker.worker_id == "W-001"
    repository.correct_event_worker(event.event_id, None, note="not visible", actor="reviewer")
    assert repository.get_event_worker(event.event_id) is None
    values = [entry.new_value for entry in repository.list_audit(event.event_id)]
    assert values == [{"worker_id": "W-002"}, {"worker_id": None}]
    hidden = repository.scoped_to(frozenset())
    assert hidden.get_event_worker(event.event_id) is None
    with pytest.raises(EventNotFoundError):
        hidden.correct_event_worker(event.event_id, "W-001", note="x", actor="other")


def test_unregistered_identity_is_not_linked_and_clearing_runs_keeps_workers(repository, tmp_path) -> None:
    event = saved_event(repository, tmp_path)
    assert repository.get_event_worker(event.event_id) is None
    repository.workers.add("Sara", actor="admin")
    repository.correct_event_worker(event.event_id, "W-001", note="seen", actor="reviewer")
    repository.clear_all()
    assert [worker.name for worker in repository.workers.list()] == ["Sara"]


def test_phone_is_contested_when_another_hand_is_as_close_or_hidden() -> None:
    def someone(track_id: int, box) -> Detection:
        return Detection(
            class_name="person", bbox=box, confidence=0.9, track_id=track_id, model=MODEL,
        )

    def reach(person: Detection, distance: float) -> _Association:
        return _Association(person, "left", 0.0, 0.0, distance)

    phone = (190.0, 250.0, 200.0, 265.0)
    holder, neighbor = someone(1, LEFT), someone(2, (180.0, 100.0, 280.0, 400.0))
    away = someone(3, RIGHT)
    held = reach(holder, 0.05)
    assert not phone_is_contested(phone, held, [held], [holder, away])
    assert phone_is_contested(phone, held, [held, reach(neighbor, 0.12)], [holder, neighbor])
    assert not phone_is_contested(phone, held, [held, reach(neighbor, 0.30)], [holder, neighbor])
    # The neighbor's hands are out of sight and the phone is inside their box.
    assert phone_is_contested(phone, held, [held], [holder, neighbor])
