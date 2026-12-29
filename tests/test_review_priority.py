"""The suggested review list, and which reviewed images may be used for training."""

from __future__ import annotations

import csv
import json
import random
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.needs_review import build_list
from lumen.dashboard.runtime import _open_repository
from lumen.eval import review_learning
from lumen.eval.comparison_run import review_set
from lumen.eval.review_eligibility import export_for_training
from lumen.eval.review_learning import Score, learn_from_reviews
from lumen.eval.review_priority import Condition, Knowledge, choose, incidents
from lumen.schemas import (
    DismissalReason,
    EventType,
    ModelInfo,
    ReviewStatus,
    TrainingFrame,
    WorkerIdentity,
)
from tests.helpers import UTC_START, make_event, make_manifest
from tests.test_model_comparison import noise, reviewed
from tests.test_review_training import PHONE_FRAME

PAGE = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages/events_review.py"
PASSWORD = "A long password for tests only"
PHONE, PPE, ZONE = EventType.POSSIBLE_PHONE_USE, EventType.POSSIBLE_MISSING_PPE, EventType.ZONE_ENTRY


def seen(name, start=0.0, *, kind=PHONE, run="run-1", camera="cam01", track=1, box=(100, 100, 200, 400),
         status=ReviewStatus.PENDING, reason=None, confidence=0.9, zone=None, **params):
    """Return one stored observation. ``start`` is in seconds of the video."""
    item = make_event(
        event_id=name, event_type=kind, run_id=run, camera_id=camera, zone_id=zone, track_id=track,
        start_timestamp=UTC_START + timedelta(seconds=start), confidence=confidence, review_status=status,
        reviewed_at=None if status is ReviewStatus.PENDING else UTC_START)
    return item.model_copy(update={
        "start_video_time_s": start, "end_video_time_s": start + 2, "params": params, "dismissal_reason": reason,
        "evidence": item.evidence.model_copy(update={"bbox": box}),
    })


def codes(result, name):
    return {reason.code for item in result.items if item.event.event_id == name for reason in item.reasons}


# ---------- One incident, one item ----------


def test_several_records_of_one_incident_are_one_item() -> None:
    events = [
        seen("a", 0), seen("b", 5), seen("c", 20),
        # The track was lost and came back with a new number at the same place.
        seen("d", 24, track=9),
        # Another person, another kind, and much later.
        seen("e", 6, track=2, box=(600, 100, 700, 400)), seen("f", 5, kind=PPE), seen("g", 300),
    ]
    groups = sorted(sorted(event.event_id for event in group) for group in incidents(events))
    assert groups == [["a", "b", "c", "d"], ["e"], ["f"], ["g"]]
    result = choose(events)
    assert result.waiting == 4 == len(result.items)
    assert sorted(item.records for item in result.items) == [1, 1, 1, 4]


def test_an_incident_that_was_decided_is_not_offered_again() -> None:
    result = choose([seen("b", 5), seen("z", 500)], Knowledge(decided=[seen("a", status=ReviewStatus.CONFIRMED)]))
    assert [item.event.event_id for item in result.items] == ["z"]
    assert result.left_out == {"another record of the same incident was decided already": 1}


# ---------- Reasons ----------


def wrong(index, reason=DismissalReason.TABLET, **more):
    return seen(f"old{index}", 1000 + 100 * index, status=ReviewStatus.DISMISSED, reason=reason, run="old", **more)


def test_every_finding_is_explained_and_missing_ones_stay_unknown() -> None:
    decided = [*(wrong(index) for index in range(4)), wrong(5, DismissalReason.NOTHING_THERE),
               seen("ok", 9000, run="old", status=ReviewStatus.CONFIRMED)]
    event = seen("x", 700, confidence=0.5, confirmation_hits=3, confirmation_window=6, phone_bbox=[10, 10, 28, 40])
    others = [seen(f"n{index}", 2000 + index * 100, track=index + 5) for index in range(8)]
    known = Knowledge(
        decided=decided, heights={"run-1": 1080}, disagreed=frozenset({"x"}),
        conditions=[Condition("cam01", UTC_START + timedelta(seconds=600), "dark"),
                    Condition("cam02", UTC_START + timedelta(seconds=600), "geometry")],
        watched=[("cam01", UTC_START, UTC_START + timedelta(hours=1))])
    result = choose([event, *others], known)
    item = next(item for item in result.items if item.event.event_id == "x")
    assert [reason.code for reason in item.reasons] == [
        "models_disagree", "close_call", "often_wrong", "barely_confirmed", "conditions_changed", "hard_to_see"]
    text = " ".join(reason.text for reason in item.reasons)
    assert "dismissed 5 of 6" in text and "mostly because it was a tablet" in text
    assert "3 of 6 pictures" in text and "18 pixels wide" in text and "dark or bright" in text
    assert item.unknown == ()
    bare = choose([seen("y", confidence=None, box=None)]).items[0]
    assert bare.unknown == (
        "whether two models disagree", "how sure the model was", "whether the light or the camera changed",
        "how large the person is in the picture")
    assert {reason.code for reason in bare.reasons} == {"new_here"}
    # Nobody watched the camera at that time, so nothing is known about the light.
    later = choose([seen("z", 8000)], known).items[0]
    assert "whether the light or the camera changed" in later.unknown


def test_two_answers_at_once_are_a_close_call() -> None:
    close = seen("a", kind=PPE, observed_ppe={"helmet": 0.42, "no_helmet": 0.47})
    clear = seen("b", 200, kind=PPE, observed_ppe={"helmet": 0.1, "no_helmet": 0.9})
    result = choose([close, clear])
    assert "close_call" in codes(result, "a") and "close_call" not in codes(result, "b")
    # Scores of different kinds are never compared with each other.
    few = [seen(f"p{index}", index * 100, confidence=0.9 - index / 100) for index in range(5)]
    assert not any("close_call" in codes(choose(few), event.event_id) for event in few)


# ---------- Mix, chance, and order ----------


def many(count=120):
    chance = random.Random(5)
    return [
        seen(f"e{index}", index * 60, run=f"run-{index % 9}", camera=f"cam{chance.choice([1, 1, 1, 1, 2, 3])}",
             kind=chance.choice([PHONE, PHONE, PHONE, PPE, ZONE]), confidence=chance.random(), track=index)
        for index in range(count)
    ]


def test_the_list_is_mixed_and_partly_drawn_by_chance() -> None:
    events = many()
    result = choose(events)
    assert len(result.items) == 20 and sum(item.random for item in result.items) == 4
    suggested = [item.event for item in result.items if not item.random]
    alike = [(event.camera_id, event.event_type) for event in suggested]
    assert max(alike.count(one) for one in alike) <= 4
    assert max([event.run_id for event in suggested].count(run) for run in {event.run_id for event in suggested}) <= 6
    assert len({event.camera_id for event in suggested}) == 3 and len({event.event_type for event in suggested}) == 3
    # The random ones do not depend on any score.
    chance = {item.event.event_id for item in result.items if item.random}
    flat = [event.model_copy(update={"confidence": 0.5}) for event in events]
    assert {item.event.event_id for item in choose(flat).items if item.random} == chance
    # They are spread over the list, so nobody stops before them.
    assert [index for index, item in enumerate(result.items) if item.random] == [4, 9, 14, 19]
    kinds = [row for row in result.mix if row[0] == "kind"]
    assert sum(row[2] for row in kinds) == pytest.approx(1) == pytest.approx(sum(row[4] for row in kinds))


def test_the_order_depends_only_on_data_and_seed() -> None:
    events = many()
    order = [item.event.event_id for item in choose(events, seed=3).items]
    shuffled = events[:]
    random.Random(1).shuffle(shuffled)
    assert [item.event.event_id for item in choose(shuffled, seed=3).items] == order
    assert [item.event.event_id for item in choose(events, seed=4).items] != order


def test_who_a_person_is_changes_nothing() -> None:
    events = many()
    named = [event.model_copy(update={
        "worker": WorkerIdentity(worker_id=f"W-{index % 3 + 1:03}", tag_code=index % 3, tag_reads=9)})
        for index, event in enumerate(events)]
    plain, known = choose(events), choose(named)
    assert [(item.event.event_id, item.points, item.reasons) for item in plain.items] == [
        (item.event.event_id, item.points, item.reasons) for item in known.items]


def test_what_nobody_can_decide_is_not_offered() -> None:
    result = choose([seen("a"), seen("b", 100)], usable=lambda event: "gone" if event.event_id == "a" else None)
    assert [item.event.event_id for item in result.items] == ["b"]
    assert result.left_out == {"gone": 1}
    empty = choose([])
    assert (empty.items, empty.waiting, empty.mix) == ((), 0, ())


# ---------- Training images ----------


def test_a_dismissed_setting_never_teaches_a_model(repository, tmp_path) -> None:
    frame = [TrainingFrame(path="keyframes/evt-1_clean.jpg", frame_index=5)]
    for index, (kind, reason) in enumerate((
        (ZONE, DismissalReason.RULE_SETTING), (EventType.UNEXPECTED_ABSENCE, DismissalReason.PERSON_MISSED),
        (EventType.UNEXPECTED_ABSENCE, DismissalReason.RULE_SETTING), (PHONE, DismissalReason.OTHER),
        (PHONE, DismissalReason.TABLET), (PHONE, DismissalReason.PHONE_NOT_USED),
    )):
        folder = tmp_path / f"runs/run-{index}"
        (folder / "keyframes").mkdir(parents=True)
        cv2.imwrite(str(folder / "keyframes/evt-1_clean.jpg"), noise(index, (900, 1200)))
        (folder / "detections.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in PHONE_FRAME), encoding="utf-8")
        event = seen(f"evt-{index}", kind=kind, run=f"run-{index}")
        event = event.model_copy(update={
            "evidence": event.evidence.model_copy(update={"training_frames": frame})})
        repository.save_run(
            make_manifest(run_id=f"run-{index}").model_copy(update={"video_path": f"{index}.mp4"}), folder,
            events=[event])
        repository.review_event(f"evt-{index}", ReviewStatus.DISMISSED, note="x", dismissal_reason=reason)
    result = export_for_training(repository, tmp_path / "out", sides={})
    with (tmp_path / "out/samples.csv").open(encoding="utf-8", newline="") as handle:
        rows = {row["event_id"]: row["labels"] for row in csv.DictReader(handle)}
    # A tablet teaches "no phone". A real phone that was not used stays a phone.
    assert rows == {"evt-4": "none", "evt-5": "phone"}
    assert sum(result.skipped.values()) == 4


def test_nothing_kept_aside_gets_into_the_training_images(repository, tmp_path) -> None:
    root = tmp_path / "runs"
    reviewed(repository, root, 0)
    reviewed(repository, root, 1, video="C:\\a\\Hall.mp4")
    reviewed(repository, root, 2, video="hall.mp4")
    reviewed(repository, root, 3)
    reviewed(repository, root, 4, models=[ModelInfo(name="f", backend="fake", device="cpu")])
    reviewed(repository, root, 5)
    # Another file, but the same pictures as the recording kept aside.
    (root / "run-3/keyframes/evt-1_clean.jpg").write_bytes((root / "run-1/keyframes/evt-1_clean.jpg").read_bytes())
    # Recording 4 is a demonstration, and the image of recording 5 was deleted.
    (root / "run-5/keyframes/evt-1_clean.jpg").unlink()
    sides = {"phone": {"run-0": "train", "run-1": "test"}}
    before = sorted(path for path in tmp_path.rglob("*") if path.suffix in {".jpg", ".txt"})
    counted = export_for_training(repository, None, sides=sides)
    assert sorted(path for path in tmp_path.rglob("*") if path.suffix in {".jpg", ".txt"}) == before
    assert counted.out_dir is None and counted.images == {"phone": 1}
    assert counted.skipped == {
        "the recording is kept aside for testing": 1,
        "it is a copy of a recording that is kept aside for testing": 1,
        "it looks the same as an image that is kept aside for testing": 1,
        "it comes from a demonstration, not from a camera": 1, "the image was deleted": 1,
    }
    written = export_for_training(repository, tmp_path / "out", sides=sides)
    assert (written.images, written.skipped) == (counted.images, counted.skipped)
    assert [path.name for path in (tmp_path / "out/phone/images").iterdir()] == ["evt-0_00000005.jpg"]


def test_images_of_the_fixed_test_are_kept_out_too(repository, tmp_path) -> None:
    reviewed(repository, tmp_path / "runs", 0)
    found, paths, _ = review_set(repository, "phone", {"run-0": "test"}, tmp_path / "work")
    folder = tmp_path / "base/phone/test/images"
    folder.mkdir(parents=True)
    (folder / "known.jpg").write_bytes(paths[found.items[0].name].read_bytes())
    result = export_for_training(repository, None, sides={}, base=tmp_path / "base")
    assert result.images == {} and list(result.skipped.values()) == [1]


def test_the_training_job_leaves_copies_of_its_test_out(repository, tmp_path, monkeypatch) -> None:
    root = tmp_path / "runs"
    for index in range(6):
        reviewed(repository, root, index, video="same.mp4" if index in (0, 1) else None)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"phone": {"run-0": "test", **{f"run-{n}": "train" for n in range(1, 6)}}}))
    base = tmp_path / "base"
    for part in ("train", "test"):
        for kind in ("images", "labels"):
            (base / part / kind).mkdir(parents=True)
        cv2.imwrite(str(base / part / "images/p.jpg"), np.zeros((64, 64, 3), np.uint8))
        (base / part / "labels/p.txt").write_text("")
    used: set[str] = set()

    def train(current, data, recipe, work, progress):
        used.update(path.stem for path in (data.parent / "train/images").iterdir())
        return current

    monkeypatch.setattr(review_learning, "_train", train)
    monkeypatch.setattr(review_learning, "blend", lambda current, trained, out: out.write_bytes(b"n"))
    monkeypatch.setattr(review_learning, "score_model", lambda *_, **__: Score(1, 1, 1, 0))
    options = dict(current=tmp_path / "now.pt", confidence=0.5, base=base, split_file=split,
                   progress=lambda step, share: None)
    # Four eligible images are insufficient for a minimum of six (ceil(4.5) = 5).
    with pytest.raises(ValueError, match="At least 5 images"):
        learn_from_reviews(repository, "phone", work=tmp_path / "insufficient", min_images=6, **options)
    assert not used
    report, _ = learn_from_reviews(repository, "phone", work=tmp_path / "work", min_images=5, **options)
    reviews = {name.split("_")[1] for name in used if name.startswith("review")}
    assert reviews == {"evt-2", "evt-3", "evt-4", "evt-5"}
    assert report.training_images == 4
    assert "practice_p" not in used


# ---------- The page ----------


class Office:
    """Real recordings with pictures, and the accounts of a small site."""

    def __init__(self, repository, root: Path) -> None:
        self.repository, self.root = repository, root
        self.service = AuthService(repository.database, get_settings())
        self.service.bootstrap_admin(username="admin", password=PASSWORD)

    def account(self, name: str, role: Role, cameras=()) -> str:
        user = self.service.create_user(username=name, password=PASSWORD, role=role)
        if cameras:
            self.grant(user.user_id, cameras)
        self.last = user.user_id
        return self.token(name)

    def grant(self, user_id, cameras) -> None:
        self.service.set_camera_grants(user_id, list(cameras), actor=_cli_actor())

    def token(self, name="admin") -> str:
        return self.service.authenticate_password(identifier=name, password=PASSWORD).token

    def context(self, token: str):
        return self.service.validate_session_token(token)

    def run(self, run_id: str, *events, camera="cam01", real=True) -> None:
        folder = self.root / run_id
        (folder / "keyframes").mkdir(parents=True)
        stored = []
        for event in events:
            path = f"keyframes/{event.event_id}.jpg"
            cv2.imwrite(str(folder / path), noise(1))
            stored.append(event.model_copy(update={
                "run_id": run_id, "camera_id": camera,
                "evidence": event.evidence.model_copy(update={"keyframe_paths": [path]})}))
        manifest = make_manifest(run_id=run_id, camera_id=camera, recorded_ml=real)
        self.repository.save_run(manifest, folder, events=stored)


@pytest.fixture
def office(repository, tmp_path, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(tmp_path / "outputs"), "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_DATA_ROOT": str(tmp_path / "data"), "LUMEN_AUTH_SECRET": "needs-review-signing-value-0001-abcdef",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        clear_auth_context_cache()
        _open_repository.clear()
        get_settings.cache_clear()

    fresh()
    yield Office(repository, tmp_path / "runs")
    fresh()


def show(token: str, *, suggested=True) -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    if suggested:
        at.session_state["events_review_queue"] = "Needs review"
    at.run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [one.value for group in (at.markdown, at.caption, at.info, at.warning, at.success, at.error)
             for one in group]
    parts += [one.value for one in at.html if "<style" not in one.value]
    parts += [one.value.to_string() for group in (at.table, at.dataframe) for one in group]
    parts += [str(option) for one in at.selectbox for option in one.options]
    return " ".join(parts).replace("\\", "")


def keyed(group, key: str):
    return next(one for one in group if one.key == key)


def test_the_normal_queue_stays_the_default(office) -> None:
    office.run("run-1", seen("a"), seen("b", 100))
    at = show(office.token(), suggested=False)
    assert keyed(at.selectbox, "event_selector").options
    assert not [one for one in at.selectbox if one.key == "needs_review_item"]
    before = [event.event_id for event in office.repository.list_events()[0]]
    listed = show(office.token())
    assert len(keyed(listed.selectbox, "needs_review_item").options) == 2
    assert not [one for one in listed.selectbox if one.key == "event_selector"]
    assert [event.event_id for event in office.repository.list_events()[0]] == before


def test_a_decision_goes_through_the_usual_form_and_history(office) -> None:
    office.run("run-1", seen("a", kind=ZONE, zone="z"), seen("b", 100, kind=ZONE, zone="z"))
    untouched = office.repository.get_event("b").model_dump_json(), office.repository.get_event("a").model_dump_json()
    at = show(office.account("rita", Role.REVIEWER, ["cam01"]))
    assert (office.repository.get_event("b").model_dump_json(),
            office.repository.get_event("a").model_dump_json()) == untouched
    first = keyed(at.selectbox, "needs_review_item").value
    keyed(at.selectbox, f"review_reason_{first}_none").set_value(DismissalReason.RULE_SETTING).run()
    keyed(at.button, "review_dismissed").click().run()
    assert not at.exception
    stored = office.repository.get_event(first)
    assert (stored.review_status, stored.dismissal_reason) == (ReviewStatus.DISMISSED, DismissalReason.RULE_SETTING)
    history = office.repository.list_audit(first)
    assert [entry.new_value["review_status"] for entry in history] == ["dismissed"]
    other = keyed(at.selectbox, "needs_review_item").value
    assert other != first and len(keyed(at.selectbox, "needs_review_item").options) == 1
    assert office.repository.get_event(other).review_status is ReviewStatus.PENDING


def test_a_decision_somebody_else_made_is_never_overwritten(office) -> None:
    office.run("run-1", *(seen(f"e{index}", index * 100, kind=ZONE, zone="z") for index in range(3)))
    at = show(office.token())
    chosen = keyed(at.selectbox, "needs_review_item").value
    keyed(at.text_area, f"review_note_{chosen}_pending_none").set_value("I think it is right.").run()
    office.repository.review_event(
        chosen, ReviewStatus.DISMISSED, note="Not a person.", dismissal_reason=DismissalReason.NOT_A_PERSON,
        actor="someone")
    keyed(at.button, "review_confirmed").click().run()
    assert not at.exception
    stored = office.repository.get_event(chosen)
    assert (stored.review_status, stored.review_note) == (ReviewStatus.DISMISSED, "Not a person.")
    assert len(office.repository.list_audit(chosen)) == 1
    assert "Somebody else marked" in text(at) and "nothing of yours was saved" in text(at)
    # The click did not slip through to the next observation either.
    rest = [event for event in office.repository.list_events()[0] if event.event_id != chosen]
    assert all(event.review_status is ReviewStatus.PENDING for event in rest)


def test_a_reviewer_sees_only_granted_cameras(office) -> None:
    office.run("run-1", seen("mine"))
    office.run("run-2", seen("theirs"), camera="secret-cam")
    token = office.account("rita", Role.REVIEWER, ["cam01"])
    at = show(token)
    assert len(keyed(at.selectbox, "needs_review_item").options) == 1 and "secret-cam" not in text(at)
    assert not [one for one in at.button if one.key == "needs_review_count"]
    office.grant(office.last, ["secret-cam"])
    clear_auth_context_cache()
    at.run()
    assert not at.exception
    assert keyed(at.selectbox, "needs_review_item").value == "theirs"
    assert "cam01" not in text(at)


def test_deleted_evidence_and_demonstrations_are_named(office) -> None:
    office.run("run-1", seen("kept"), seen("gone", 100))
    office.run("run-2", seen("made-up"), real=False)
    (office.root / "run-1/keyframes/gone.jpg").unlink()
    chosen, looked_at, total = build_list(office.repository, office.context(office.token()))
    assert [item.event.event_id for item in chosen.items] == ["kept"]
    assert (looked_at, total) == (3, 3)
    assert chosen.left_out == {
        "it comes from a demonstration, not from a camera": 1, "its pictures were deleted or never saved": 1}
    assert "its pictures were deleted or never saved" in text(show(office.token()))


def test_uncertain_ones_are_offered_on_request(office) -> None:
    office.run("run-1", seen("a"), seen("b", 100))
    office.repository.review_event("b", ReviewStatus.UNCERTAIN, note="Too dark.")
    context = office.context(office.token())
    assert len(build_list(office.repository, context)[0].items) == 1
    assert len(build_list(office.repository, context, uncertain=True)[0].items) == 2


def test_urgent_ones_are_pointed_to_and_usable_images_counted(office) -> None:
    office.run("run-1", seen("a"), seen("r", 100, kind=EventType.RESTRICTED_ZONE_ENTRY, zone="z"))
    at = show(office.token())
    assert "1 restricted zone observation waits for a decision" in text(at)
    keyed(at.button, "needs_review_count").click().run()
    assert not at.exception and not at.error
    assert "Usable images" in text(at)


def test_the_public_demo_has_no_such_list(monkeypatch) -> None:
    from tests.test_dashboard_public import _open

    at = _open("app_pages/events_review.py")
    assert not at.exception
    assert not [one for one in at.get("button_group") if "Needs review" in str(one.proto)]
