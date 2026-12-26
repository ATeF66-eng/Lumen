"""Comparing two models: honest numbers, no leaked images, no invented ones, and nothing is switched."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Role, permissions_for_role
from lumen.config import get_settings, load_config
from lumen.dashboard import model_comparison, model_training
from lumen.dashboard.model_comparison import (
    EventInputs,
    authorized_comparison_reader,
    example_html,
    example_picture,
    run_comparison,
)
from lumen.eval import comparison_run
from lumen.eval.annotations import CocoBox, CocoGroundTruth, EventAnnotationFile
from lumen.eval.comparison import (
    ClassMetrics,
    ExampleSource,
    ImageSet,
    Item,
    ModelRef,
    Predictions,
    Setup,
    compare_events,
    compare_set,
    decide,
    from_learning_report,
    judge,
    total_score,
)
from lumen.eval.comparison_run import (
    find_seen,
    fingerprint,
    general_set,
    review_set,
    summarize_runtime,
)
from lumen.eval.detection import evaluate_detections
from lumen.eval.review_learning import Score, match
from lumen.schemas import DetectionRecord, DismissalReason, EventType, ReviewStatus, TimestampSource
from tests.helpers import make_event, make_manifest
from tests.test_review_training import MODEL, PHONE_FRAME, event

PAGE = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app_pages/train_models.py"
SETUP = Setup(image_size=512, confidence=0.5, nms_iou=0.5, batch=16, device="cpu", seed=0)
PHONE = ("phone",)
HERE, THERE = [0.0, 0.0, 10.0, 10.0, 0.0], [50.0, 50.0, 60.0, 60.0, 0.0]


def ref(name="a", classes=PHONE) -> ModelRef:
    return ModelRef(name=f"{name}.pt", sha256=name * 8, classes=classes)


def item(name: str, expected, *, group=None, seen=None, labelled=PHONE) -> Item:
    return Item(
        name, f"sha-{name}", group or name, None if expected is None else tuple(map(tuple, expected)),
        frozenset(labelled), ExampleSource(kind="general", name=name, sha256=f"sha-{name}"), seen)


def images(*items, classes=PHONE) -> ImageSet:
    return ImageSet("general", classes, tuple(items), 100)


def boxes(which: ImageSet, rows, *, model=None, setup=SETUP) -> Predictions:
    return Predictions(model or ref(classes=which.classes), which.digest, setup.digest, rows)


def sure(box, confidence=0.9):
    return [*box, confidence]


# ---------- Counting ----------


def test_eight_found_two_false_four_missed() -> None:
    names = [f"i{index}" for index in range(12)]
    test = images(*(item(name, [HERE]) for name in names))
    rows = {name: [sure(HERE)] if index < 8 else [] for index, name in enumerate(names)}
    rows["i8"], rows["i9"] = [sure(THERE)], [sure(THERE)]
    metrics = compare_set(test, SETUP, boxes(test, rows), None).current[0]
    assert (metrics.true_positives, metrics.false_positives, metrics.false_negatives) == (8, 2, 4)
    assert metrics.precision == pytest.approx(0.8)
    assert metrics.recall == pytest.approx(0.667, abs=0.001)
    assert metrics.f1 == pytest.approx(0.727, abs=0.001)


def test_unknown_is_not_zero() -> None:
    test = images(item("empty", []), item("nobody-looked", None), item("other", [], labelled=("vest",)),
                  classes=("phone", "vest"))
    rows = {name: [sure(HERE)] for name in ("empty", "nobody-looked", "other")}
    result = compare_set(test, SETUP, boxes(test, rows), None)
    phone, vest = result.current
    # Somebody looked at one image and there was nothing: zero objects, one false box.
    assert (phone.images, phone.objects, phone.false_positives, phone.precision, phone.recall) == (1, 0, 1, 0, None)
    assert (vest.images, vest.objects, vest.false_positives, vest.recall) == (1, 0, 0, None)
    assert result.manifest.unlabelled == 1
    unknown = ClassMetrics.of("helmet", 5, None)
    assert (unknown.labelled, unknown.objects, unknown.precision, unknown.f1) == (False, None, None, None)
    assert ClassMetrics.of("helmet", 5, (0, 0, 3)).f1 == 0
    rows = model_comparison.metric_rows([("Current", (unknown, ClassMetrics.of("vest", 5, (0, 0, 0))))])
    assert [row["Found"] for row in rows] == ["not labelled", "0"]
    assert [row["Recall"] for row in rows] == ["–", "–"]


def _random_case(seed: int):
    chance = random.Random(seed)

    def box(kind):
        x, y = chance.uniform(0, 80), chance.uniform(0, 80)
        return [x, y, x + chance.uniform(8, 20), y + chance.uniform(8, 20), float(kind)]

    truth = {f"i{index}": [box(chance.randrange(2)) for _ in range(chance.randrange(4))] for index in range(30)}
    guess = {
        name: [sure([value + chance.uniform(-3, 3) for value in row[:4]] + [row[4]], chance.random())
               for row in rows if chance.random() < 0.8] + [sure(box(0), chance.random())]
        for name, rows in truth.items()
    }
    return truth, guess


def test_counting_agrees_with_both_older_evaluations() -> None:
    truth, guess = _random_case(3)
    names = ("phone", "vest")
    test = images(*(item(name, rows, labelled=names) for name, rows in truth.items()), classes=names)
    found = compare_set(test, SETUP, boxes(test, guess), None).current
    order = list(truth)
    older = evaluate_detections(
        [DetectionRecord(
            run_id="r", camera_id="c", frame_index=order.index(name), video_time_s=0,
            timestamp_source=TimestampSource.VIDEO_RELATIVE, class_id=int(row[4]), class_name=names[int(row[4])],
            confidence=row[5], bbox=tuple(row[:4]), track_id=None, model=MODEL,
        ) for name, rows in guess.items() for row in rows],
        CocoGroundTruth(
            dict(enumerate(names)), {index: index for index in range(len(order))},
            tuple(CocoBox(order.index(name), order.index(name), names[int(row[4])], tuple(row[:4]))
                  for name, rows in truth.items() for row in rows), 0),
        score_threshold=0.0,
    )
    for mine, theirs in zip(found, sorted(older.classes, key=lambda one: names.index(one.category)), strict=True):
        assert (mine.true_positives, mine.false_positives, mine.false_negatives) == (
            theirs.true_positives, theirs.false_positives, theirs.false_negatives)
    score = total_score(test, boxes(test, guess))
    pairs = [match(truth[name], guess[name]) for name in order]
    assert (score.found, score.false) == tuple(map(sum, zip(*pairs, strict=True)))
    for name in order:
        hits, right = judge(truth[name], guess[name])
        assert (sum(hits), right.count(False)) == match(truth[name], guess[name])


def test_unequal_conditions_give_no_numbers() -> None:
    one, other = images(item("a", [HERE])), images(item("a", [HERE]), item("b", []))
    good = boxes(one, {"a": [sure(HERE)]})
    softer = SETUP.model_copy(update={"confidence": 0.1})
    for candidate, reason in (
        (boxes(other, {"a": [], "b": []}), "unequal_test_sets"),
        (boxes(one, {"a": []}, setup=softer), "unequal_settings"),
        (boxes(one, {"a": []}, model=ref(classes=("mobile",))), "different_classes"),
        (boxes(one, {}), "missing_predictions"),
    ):
        result = compare_set(one, SETUP, good, candidate)
        assert (result.reasons, result.current, result.candidate, result.changes) == ((reason,), (), (), ())
    relabelled = images(item("a", [THERE]))
    assert relabelled.digest != one.digest


def test_many_pictures_of_one_scene_are_one_proof() -> None:
    def verdict(groups):
        names = [f"i{index}" for index in range(40)]
        test = images(*(item(name, [HERE], group=group) for name, group in zip(names, groups, strict=True)))
        worse = {name: [] if index < 20 else [sure(HERE)] for index, name in enumerate(names)}
        result = compare_set(
            test, SETUP, boxes(test, {name: [sure(HERE)] for name in names}), boxes(test, worse, model=ref("b")))
        change = next(one for one in result.changes if one.metric == "recall")
        assert change.difference == pytest.approx(-0.5)
        return change.verdict

    assert verdict([f"g{index}" for index in range(40)]) == "worse"
    assert verdict(["same"] * 40) == "no_clear_difference"
    # All the misses come from one scene of four.
    assert verdict([f"g{index // 20 if index < 20 else index % 3 + 1}" for index in range(40)]) != "better"


# ---------- Leaks ----------


def noise(seed: int, size=(64, 64)) -> np.ndarray:
    small = np.random.default_rng(seed).integers(0, 255, (8, 8, 3), np.uint8)
    return cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC)


def test_copies_of_training_images_are_found(tmp_path) -> None:
    def save(name, picture, quality=95):
        path = tmp_path / name
        cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return fingerprint(path)

    base = noise(1, (240, 320))
    training = [save("t1.jpg", base), save("t2.jpg", noise(2, (240, 320)))]
    test = [
        save("same.jpg", base), save("smaller.jpg", cv2.resize(base, (200, 150)), 70),
        save("darker.jpg", cv2.convertScaleAbs(base, alpha=0.97)), save("new.jpg", noise(3, (240, 320))),
    ]
    assert find_seen(test, training) == ["identical", "near_identical", "near_identical", None]
    assert find_seen(test, []) == [None] * 4


def test_leaked_images_are_left_out() -> None:
    test = images(item("a", [HERE], seen="identical"), item("b", [HERE]), item("c", [HERE], seen="near_identical"))
    rows = {"a": [sure(HERE)], "b": [], "c": [sure(HERE)]}
    result = compare_set(test, SETUP, boxes(test, rows), None)
    assert (result.manifest.images, result.current[0].recall) == (1, 0)
    assert (result.manifest.leakage.left_out, result.manifest.leakage.identical) == (2, 1)
    all_seen = images(item("a", [HERE], seen="identical"))
    assert compare_set(all_seen, SETUP, boxes(all_seen, {"a": []}), None).reasons == (
        "every_image_was_seen_in_training",)


def reviewed(repository, root: Path, index: int, *, video=None, reason=DismissalReason.TABLET, **more) -> None:
    """Store a recording with one reviewed phone event and its own picture."""
    run_id, folder = f"run-{index}", root / f"run-{index}"
    (folder / "keyframes").mkdir(parents=True)
    cv2.imwrite(str(folder / "keyframes/evt-1_clean.jpg"), noise(100 + index, (900, 1200)))
    (folder / "detections.jsonl").write_text(
        "".join(record.model_dump_json() + "\n" for record in PHONE_FRAME), encoding="utf-8")
    stored = event(EventType.POSSIBLE_PHONE_USE).model_copy(update={"event_id": f"evt-{index}", "run_id": run_id})
    manifest = make_manifest(run_id=run_id).model_copy(update={"video_path": video or f"clip-{index}.mp4", **more})
    repository.save_run(manifest, folder, events=[stored])
    repository.review_event(f"evt-{index}", ReviewStatus.DISMISSED, note="x", dismissal_reason=reason)


def test_one_recording_on_both_sides_is_noticed(repository, tmp_path) -> None:
    reviewed(repository, tmp_path / "runs", 0, video="C:\\videos\\Shift.mp4")
    reviewed(repository, tmp_path / "runs", 1, video="/other/shift.mp4")
    reviewed(repository, tmp_path / "runs", 2)
    sides = {"run-0": "train", "run-1": "test", "run-2": "test"}
    found, paths, problem = review_set(repository, "phone", sides, tmp_path / "work")
    assert problem is None and len(paths) == 2
    assert {one.source.run_id: one.seen for one in found.items} == {"run-1": "repeated_recording", "run-2": None}
    assert found.manifest().leakage.repeated_recording == 1
    # The review said there is no phone. That is a known zero.
    assert found.usable[0].expected == ()


def test_expired_review_images_are_named(repository, tmp_path) -> None:
    for index in range(3):
        reviewed(repository, tmp_path / "runs", index)
    sides = {"run-0": "train", "run-1": "test", "run-2": "test"}
    (tmp_path / "runs/run-1/keyframes/evt-1_clean.jpg").unlink()
    found, _, problem = review_set(repository, "phone", sides, tmp_path / "one")
    assert (len(found.items), problem) == (1, "some_review_images_expired")
    (tmp_path / "runs/run-2/detections.jsonl").unlink()
    assert review_set(repository, "phone", sides, tmp_path / "two")[0::2] == (None, "review_images_expired")
    assert review_set(repository, "phone", {"run-0": "train"}, tmp_path / "three")[2] == "no_held_out_reviews"


def test_only_reviewed_ppe_items_count_as_labelled(repository, tmp_path) -> None:
    from tests.test_review_training import detection

    folder = tmp_path / "runs/run-1"
    (folder / "keyframes").mkdir(parents=True)
    cv2.imwrite(str(folder / "keyframes/evt-1_clean.jpg"), noise(5, (900, 1200)))
    person = PHONE_FRAME[0].bbox
    x1, y1, x2, _ = person
    rows = [PHONE_FRAME[0], detection("no_helmet", (x1 + 10, y1 + 5, x2 - 10, y1 + 60), track=1),
            detection("vest", (x1 + 10, y1 + 100, x2 - 10, y1 + 250), track=1)]
    (folder / "detections.jsonl").write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    stored = event(EventType.POSSIBLE_MISSING_PPE, missing_items=["helmet"]).model_copy(update={"run_id": "run-1"})
    repository.save_run(make_manifest(run_id="run-1"), folder, events=[stored])
    repository.review_event("evt-1", ReviewStatus.CONFIRMED, note="x")
    found, _, _ = review_set(repository, "ppe", {"run-1": "test"}, tmp_path / "work")
    assert found.items[0].labelled == {"helmet", "no_helmet"}


# ---------- The rule and older jobs ----------


def test_better_on_reviews_but_worse_elsewhere_is_not_accepted() -> None:
    reviews = Score(50, 40, 30, 10), Score(50, 40, 38, 2)
    decision = decide(reviews, (Score(500, 400, 380, 20), Score(500, 400, 381, 40)))
    assert (decision.better, decision.source) == (False, "same_rule")
    assert "more false detections in the older test images" in decision.reason
    assert decide(reviews, (Score(500, 400, 380, 20), Score(500, 400, 380, 20))).better
    unknown = decide(None, reviews)
    assert (unknown.better, unknown.source) == (None, "none")


def test_an_older_job_keeps_its_decision_but_no_invented_details() -> None:
    def part(images, objects, found, false):
        return {"images": images, "objects": objects, "found": found, "false": false}

    report = {
        "model": "phone", "better": False, "reason": "The new model misses more objects.", "training_images": 9,
        "reviews_current": part(12, 12, 8, 2), "reviews_new": part(12, 12, 9, 2),
        "general_current": part(100, 80, 70, 5), "general_new": part(99, 80, 70, 5),
    }
    result = from_learning_report("job-1", datetime(2026, 1, 1, tzinfo=UTC), report)
    reviews, general = result.sets
    assert reviews.current[0].recall == pytest.approx(8 / 12) and reviews.changes == ()
    assert (general.reasons, general.current) == (("unequal_test_sets",), ())
    assert (result.decision.source, result.decision.better) == ("training_job", False)
    assert result.examples == () and not result.runtime.available and result.current is None


# ---------- Whole observations and speed ----------


def phone_event(name: str, start: float, end: float):
    return make_event(event_id=name, event_type=EventType.POSSIBLE_PHONE_USE, zone_id=None).model_copy(
        update={"start_video_time_s": start, "end_video_time_s": end})


def test_observations_count_only_where_somebody_labelled() -> None:
    labels = EventAnnotationFile.model_validate({"schema_version": "1.0", "camera_id": "cam01", "events": [
        {"event_type": "possible_phone_use", "start_video_time_s": 10, "end_video_time_s": 20},
        {"event_type": "possible_phone_use", "start_video_time_s": 5000, "end_video_time_s": 5010},
    ]})
    right, wrong, outside = phone_event("a", 11, 20), phone_event("b", 100, 110), phone_event("c", 4000, 4010)
    options = {"camera_id": "cam01", "labelled_types": frozenset({EventType.POSSIBLE_PHONE_USE})}
    result = compare_events(labels, [right, wrong, outside], [wrong], labelled=[(0, 1800), (900, 3600)], **options)
    phone = {one.event_type: one for one in result.current}[EventType.POSSIBLE_PHONE_USE]
    assert result.labelled_hours == 1
    assert (phone.metrics.true_positives, phone.metrics.false_positives, phone.metrics.false_negatives) == (1, 1, 0)
    assert phone.false_alarms_per_hour == 1
    new = {one.event_type: one for one in result.candidate}[EventType.POSSIBLE_PHONE_USE]
    assert new.metrics.recall == 0
    zone = {one.event_type: one for one in result.current}[EventType.ZONE_ENTRY]
    assert (zone.labelled, zone.metrics.false_positives, zone.false_alarms_per_hour) == (False, None, None)

    short = compare_events(labels, [wrong], [], labelled=[(0, 600)], **options)
    assert short.reasons == ("too_little_labelled_time",)
    assert all(one.false_alarms_per_hour is None for one in short.current)
    assert compare_events(labels, [], [], labelled=None, **options).reasons == ("labelled_time_unknown",)
    assert compare_events(None, [], [], labelled=[(0, 9)], **options).reasons == ("no_event_labels",)


def test_speed_is_only_shown_when_it_repeats() -> None:
    steady = [[[0.010] * 60, [0.011] * 60], [[0.020] * 60, [0.021] * 60]]
    result = summarize_runtime(steady, [100.0, 200.0], device="cpu", warmup=20)
    assert (result.current.p50_ms, result.candidate.peak_gpu_mb, result.current.samples) == (10.5, 200.0, 120)
    assert result.current.images_per_second == pytest.approx(95.2, abs=0.1)
    busy = [[[0.010] * 60, [0.016] * 60], steady[1]]
    assert summarize_runtime(busy, [None, None], device="cpu", warmup=20).reasons == ("computer_was_busy",)
    assert summarize_runtime([[[], []]], [None], device="cpu", warmup=20).reasons == ("not_measured",)


# ---------- The whole way, with stand-ins for the models ----------


class FakeModel:
    """The new model learned the reviews, and sees phones where there are none in other images."""

    names = {0: "phone"}

    def __init__(self, new: bool) -> None:
        self.new = new

    def predict(self, frames, **_):
        return [self._result(frame) for frame in frames]

    def _result(self, frame):
        review = frame.shape[:2] != (64, 64)
        rows = [] if review and self.new else [[10.0, 10.0, 30.0, 30.0, 0.8]]
        if self.new and not review:
            rows.append([40.0, 40.0, 60.0, 60.0, 0.7])
        table = np.array(rows).reshape(-1, 5)
        return SimpleNamespace(boxes=SimpleNamespace(xyxy=table[:, :4], cls=np.zeros(len(rows)), conf=table[:, 4]))


@pytest.fixture
def lab(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(tmp_path / "out"), "LUMEN_USB_MODEL_ROOT": str(tmp_path),
        "LUMEN_DATA_ROOT": str(tmp_path / "data"),
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    base = tmp_path / "data/external/review_base/phone"
    for part, first in (("train", 0), ("test", 50)):
        for kind in ("images", "labels"):
            (base / part / kind).mkdir(parents=True)
        for index in range(12):
            cv2.imwrite(str(base / part / f"images/p{index}.jpg"), noise(first + index))
            (base / part / f"labels/p{index}.txt").write_text("0 0.3125 0.3125 0.3125 0.3125\n")
    config = load_config(Path("configs/final_config.yaml")).config.perception
    for stage in (config.detector, config.pose, config.phone_detection, config.ppe, config.person_check):
        path = tmp_path / stage.model
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"old")
    (tmp_path / "models/new.pt").write_bytes(b"new")
    for index in range(4):
        reviewed(repository, tmp_path / "runs", index)
    split = tmp_path / "out/review-training/split.json"
    split.parent.mkdir(parents=True)
    split.write_text(json.dumps({"phone": {
        "run-0": "train", "run-1": "train", "run-2": "test", "run-3": "test"}}), encoding="utf-8")
    monkeypatch.setattr(comparison_run, "_load", lambda weights: FakeModel(weights.name == "new.pt"))
    yield tmp_path
    get_settings.cache_clear()


def files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for folder in ("models", "data", "runs", "out/review-training") for path in (root / folder).rglob("*")
        if path.is_file()
    }


def engineer(role=Role.ENGINEER, *cameras) -> AuthContext:
    return AuthContext(
        user_id="u", username="u", display_name="U", role=role, permissions=permissions_for_role(role),
        auth_method="session", actor_label="U", camera_grants=frozenset(cameras))


def test_a_comparison_judges_and_switches_nothing(lab, repository) -> None:
    before, in_use = files(lab), model_training.model_in_use("phone")
    result = run_comparison(repository, "phone", "new.pt", runtime=False)
    assert files(lab) == before
    assert model_training.model_in_use("phone") == in_use
    reviews, general = result.set_named("reviews"), result.set_named("general")
    assert reviews.current[0].false_positives == 2 and reviews.candidate[0].false_positives == 0
    assert general.current[0].f1 == 1 and general.candidate[0].false_positives == 12
    assert (result.decision.better, result.decision.source) == (False, "same_rule")
    assert "more false detections" in result.decision.reason
    assert next(one for one in general.changes if one.metric == "false_per_100_images").verdict == "worse"

    # Only the result and the fingerprints stay: no images, no paths.
    left = sorted(path.name for path in (lab / "out/model-comparisons").iterdir())
    assert left == [f"{result.comparison_id}.json", "images-phone.json"]
    text = (lab / "out/model-comparisons" / left[0]).read_text(encoding="utf-8")
    assert str(lab) not in text and "base64" not in text and lab.as_posix() not in text
    again = run_comparison(repository, "phone", "new.pt", runtime=False)
    assert again.sets == result.sets and again.setup == result.setup
    reader = authorized_comparison_reader(engineer())
    assert [one.comparison_id for one in reader.all("phone")] == [again.comparison_id, result.comparison_id]
    assert reader.latest("ppe") is None
    (lab / "out/model-comparisons/20990101-broken.json").write_text("{")
    assert reader.latest("phone") == again


def test_one_model_alone_is_a_base(lab, repository) -> None:
    result = run_comparison(repository, "phone", runtime=False)
    assert result.candidate is None and result.examples == ()
    assert result.decision.better is None and "no_candidate" in result.missing
    assert result.set_named("general").candidate == ()


def test_refused_before_any_model_runs(lab, repository, monkeypatch) -> None:
    for name in ("missing.pt", "../models/new.pt", "new.txt"):
        with pytest.raises(ValueError, match="No model file"):
            run_comparison(repository, "phone", name)
    used = Path(model_training.model_in_use("phone")).name
    with pytest.raises(ValueError, match="already in use"):
        run_comparison(repository, "phone", used)
    monkeypatch.setattr(model_comparison, "running_job", lambda: object())
    with pytest.raises(ValueError, match="training"):
        run_comparison(repository, "phone", "new.pt")
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="public demo"):
        run_comparison(repository, "phone", "new.pt")
    with pytest.raises(AuthorizationError):
        authorized_comparison_reader(engineer(Role.ADMIN))


def test_two_runs_of_different_videos_are_not_compared(lab, repository, tmp_path) -> None:
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"schema_version": "1.0", "camera_id": "cam01", "events": []}), encoding="utf-8")
    for name, video in (("one", "a.mp4"), ("two", "a.mp4"), ("three", "b.mp4")):
        (tmp_path / name).mkdir()
        manifest = make_manifest(run_id=name).model_copy(update={"video_path": video})
        (tmp_path / name / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
        (tmp_path / name / "events.jsonl").write_text(
            phone_event(name, 1, 2).model_copy(update={"run_id": name}).model_dump_json() + "\n", encoding="utf-8")

    def events(other):
        inputs = EventInputs.parse(labels, tmp_path / "one", tmp_path / other, ["0-3600"])
        return run_comparison(repository, "phone", "new.pt", runtime=False, events=inputs).events

    same = {one.event_type: one for one in events("two").current}[EventType.POSSIBLE_PHONE_USE]
    assert (same.metrics.false_positives, same.false_alarms_per_hour) == (1, 1)
    assert events("three").reasons == ("unequal_test_sets",)
    with pytest.raises(ValueError, match="0-600"):
        EventInputs.parse(labels, tmp_path, tmp_path, ["soon"])


def test_examples_are_read_again_and_only_by_those_who_may(lab, repository) -> None:
    result = run_comparison(repository, "phone", "new.pt", runtime=False)
    review = next(one for one in result.examples if one.source.kind == "reviews")
    general = next(one for one in result.examples if one.source.kind == "general")
    boss = engineer()
    picture = example_picture(boss, repository, "phone", review)
    assert picture.shape[:2] == (450, 260)
    page = example_html(picture, review, ("phone",))
    assert page.count("data:image/jpeg;base64,") == 3 and "/media/" not in page
    assert "0 found, 0 missed, 1 false" in page and "0 found, 0 missed, 0 false" in page
    assert example_picture(boss, repository, "phone", general).shape == (64, 64, 3)
    with pytest.raises(AuthorizationError):
        example_picture(engineer(Role.REVIEWER, "cam01"), repository, "phone", review)
    odd = general.model_copy(update={"source": general.source.model_copy(update={"name": "../images/p1.jpg"})})
    assert example_picture(boss, repository, "phone", odd) is None
    cv2.imwrite(str(lab / "data/external/review_base/phone/test/images" / general.source.name), noise(999))
    assert example_picture(boss, repository, "phone", general) is None
    (lab / "runs" / review.source.run_id / "keyframes/evt-1_clean.jpg").unlink()
    assert example_picture(boss, repository, "phone", review) is None


def test_the_general_images_are_checked_against_practice(lab) -> None:
    base = lab / "data/external/review_base/phone"
    (base / "test/images/copy.jpg").write_bytes((base / "train/images/p3.jpg").read_bytes())
    found, _ = general_set(base, "phone")
    assert {one.name: one.seen for one in found.items if one.seen} == {"copy.jpg": "identical"}
    assert next(one for one in found.items if one.name == "copy.jpg").expected is None


# ---------- The page ----------


def show() -> str:
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not at.exception, at.exception
    parts = [one.value for group in (at.markdown, at.caption, at.info, at.warning, at.success) for one in group]
    parts += [one.value for one in at.html if "<style" not in one.value]
    parts += [one.value.to_string() for one in at.table]
    return " ".join(parts).replace("\\", "")


def test_the_page_shows_the_evidence_and_has_no_switch(lab, repository) -> None:
    assert "lumen compare-models --model phone" in show()
    run_comparison(repository, "phone", "new.pt", runtime=False)
    page = show()
    assert "Not accepted: The new model gives more false detections in the older test images." in page
    assert "Your held-out reviews" in page and "General test images" in page
    assert "12 left out" not in page and "0 left out" in page
    assert "No recording of the site has labels for whole observations" in page
    assert "Speed was not measured." in page
    assert page.count("data:image/jpeg;base64,") == 3
    at = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not [one for one in at.button if one.key.startswith("train_use")]
