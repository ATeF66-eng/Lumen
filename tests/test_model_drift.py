"""Model drift: what changed, what is not known, one warning at a time, and never a new model."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Role, permissions_for_role
from lumen.auth.service import AuthService
from lumen.cli import app
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import model_drift, model_training
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.model_drift import advice, authorized_drift_reader, change_rows
from lumen.dashboard.runtime import _open_repository
from lumen.eval.annotations import EventAnnotationFile
from lumen.eval.drift import (
    Change,
    Labelled,
    Limit,
    Reading,
    Recording,
    Reference,
    Sample,
    check,
    compare_measure,
    differences,
    follow,
    load_rules,
)
from lumen.schemas import CameraMotionStats, EventType, ModelInfo, ReviewStatus, TimestampSource
from lumen.storage import Repository
from tests.helpers import make_event, make_manifest

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
PAGE = APP.parent / "app_pages/analytics_reports.py"
RULES = load_rules(Path("configs/monitoring/model_drift.yaml"))
DAY = timedelta(days=1)
START = datetime(2026, 11, 2, tzinfo=UTC)
END = START + 7 * DAY
SETTINGS = dict.fromkeys(
    ("picture", "task_model", "other_models", "preprocessing", "thresholds", "rules", "context", "everything", "hash"), "a")


def of(changes, name: str, *, newest: bool = False) -> Change:
    return next(item for item in changes if item.measure == name and item.newest_day == newest)


# ---------- Counting ----------


def recordings(first: datetime, days: int, *, confidence=0.7, phones=0.2, spread=0.03, settings=SETTINGS, name="r",
               each=3, hour=8, missing=0.0, seed=1, size=0.4) -> list[Recording]:
    chance = random.Random(seed)
    found = []
    for day in range(days):
        for part in range(each):
            at = first + day * DAY + timedelta(hours=hour + part)
            people, seen = 100, max(1, round(100 * (phones + chance.uniform(-0.04, 0.04))))
            found.append(Recording(
                run_id=f"{name}-{at:%m%d%H}", camera_id="cam01", at=at, hours=0.5, settings=settings, values={
                    "confidence:phone": (seen * (confidence + chance.uniform(-spread, spread)), seen),
                    "phones_per_person": (seen, people), "person_size": (people * size, people),
                    "pictures_missing": (missing * 27000, 27000), "camera_moved": (0, 1),
                }))
    return found


def light(first: datetime, days: int, level=120.0, *, hours=range(8, 12), silent=0.0) -> dict[str, list[Sample]]:
    times = [first + day * DAY + timedelta(hours=hour) for day in range(days) for hour in hours]

    def samples(value: float, count: float) -> list[Sample]:
        return [Sample(source=f"{at:%m%d%H}", at=at, total=(value + at.day % 3 * value * 0.01) * count, count=count)
                for at in times]

    return {"brightness": samples(level, 60), "sharpness": samples(200, 60), "camera_silent": samples(silent, 3600)}


def pinned(items=None, health=None) -> Reference:
    items = recordings(START, 7) if items is None else items
    samples: dict = {name: tuple(values) for name, values in (health or light(START, 7)).items()}
    for item in items:
        for name, sample in item.samples().items():
            samples[name] = (*samples.get(name, ()), sample)
    return Reference(
        reference_id="ref", camera_id="cam01", task="phone", start=START, end=END, settings=SETTINGS, model_name="a.pt",
        model_version="sha256:1", run_ids=tuple(item.run_id for item in items), hours=sum(item.hours for item in items),
        samples=samples, pinned_at=END, pinned_by="x")


def one(items, health=None, labels=(), *, moved=(), days=7, reference=None) -> Reading:
    return check(reference or pinned(), items, light(END, days) if health is None else health, labels, RULES,
                 END + days * DAY, moved)


def test_the_same_distribution_is_steady() -> None:
    reading = one(recordings(END, 7, seed=2, name="n"))
    assert reading.finding == "steady"
    assert {item.state for item in reading.of("input", "coverage", "prediction")} == {"steady"}
    seen = of(reading.changes, "confidence:phone")
    assert (seen.reference_samples, seen.recent_samples) == (21, 21) and seen.low < 0 < seen.high
    # Nobody labelled anything, so quality is unknown and not "fine".
    assert {item.state for item in reading.of("quality")} == {"not_enough"}
    assert of(reading.changes, "recall").recent is None


def test_light_that_changed_points_to_the_camera_and_not_to_the_model() -> None:
    reading = one(recordings(END, 7, seed=2, name="n"), light(END, 7, 60))
    assert of(reading.changes, "brightness").state == "changed"
    assert of(reading.changes, "confidence:phone").state == "steady"
    assert reading.finding == "camera" and advice(reading)[0] == "Check camera or coverage"
    # Also when the predictions change with it.
    reading = one(recordings(END, 7, confidence=0.5, seed=2, name="n"), light(END, 7, 60))
    assert of(reading.changes, "confidence:phone").state == "changed" and reading.finding == "camera"


def test_missing_pictures_and_sudden_darkness_come_first() -> None:
    reading = one(recordings(END, 7, confidence=0.5, missing=0.3, seed=2, name="n"))
    assert reading.finding == "camera" and of(reading.changes, "pictures_missing").difference == pytest.approx(0.3)
    reading = one(recordings(END, 7, seed=2, name="n"), light(END, 7, silent=0.5))
    assert of(reading.changes, "camera_silent").state == "changed" and reading.finding == "camera"
    # Fewer missing pictures than before is no reason to worry.
    better = pinned(recordings(START, 7, missing=0.3))
    assert one(recordings(END, 7, seed=2, name="n"), reference=better).finding == "steady"
    # Six bright days hide one dark day in the average, but not on the last day.
    week, last = light(END, 6), light(END + 6 * DAY, 1, 40)
    reading = one(recordings(END, 7, seed=2, name="n"), {name: [*week[name], *last[name]] for name in week})
    assert of(reading.changes, "brightness").state == "steady"
    assert of(reading.changes, "brightness", newest=True).state == "changed" and reading.finding == "camera"


@pytest.mark.parametrize("confidence", [0.55, 0.85])
def test_other_confidence_is_never_called_quality(confidence) -> None:
    reading = one(recordings(END, 7, confidence=confidence, seed=2, name="n"))
    assert reading.finding == "predictions"
    title, why = advice(reading)
    assert title == "Look at examples" and "does not say that the model got better or worse" in why
    assert {item.state for item in reading.of("quality")} == {"not_enough"}


def label(run_id: str, found: int, missed: int, *, chosen="random", false=0) -> Labelled:
    return Labelled(run_id=run_id, camera_id="cam01", task="phone", hours=0.5, chosen=chosen, found=found, missed=missed,
                    false=false, labelled_at=END, labelled_by="x")


def test_worse_on_labelled_recordings_is_a_change_in_quality() -> None:
    before, after = recordings(START, 7), recordings(END, 7, seed=2, name="n", confidence=0.8)
    labels = [label(item.run_id, 9, 1) for item in before[:4]] + [label(item.run_id, 5, 5) for item in after[:4]]
    reading = one(after, labels=labels)
    recall = of(reading.changes, "recall")
    assert (recall.reference, recall.recent, recall.state) == (0.9, 0.5, "changed")
    assert reading.finding == "quality" and advice(reading)[0] == "Check the model"
    # Confidence went up at the same time, which proves nothing.
    assert of(reading.changes, "confidence:phone").difference > 0
    better = [label(item.run_id, 5, 5) for item in before[:4]] + [label(item.run_id, 9, 1) for item in after[:4]]
    assert of(one(after, labels=better).changes, "recall").state == "steady"
    few = one(after, labels=labels[:6])
    assert of(few.changes, "recall").reason == "too_few" and few.finding != "quality"


def test_labels_that_were_picked_prove_nothing() -> None:
    before, after = recordings(START, 7), recordings(END, 7, seed=2, name="n")
    labels = [label(item.run_id, 9, 1) for item in before[:4]] + [
        label(item.run_id, 2, 8, chosen="picked") for item in after[:4]]
    reading = one(after, labels=labels)
    assert of(reading.changes, "recall").state == "not_enough" and reading.finding == "steady"
    assert reading.excluded == {"labels_not_by_chance": 4}


def test_too_little_is_never_steady() -> None:
    few = one(recordings(END, 1, seed=2, name="n"), light(END, 1))
    assert (few.finding, few.reason) == ("not_enough", "too_few")
    assert not any(item.state == "steady" for item in few.of("prediction"))
    none = one([], {})
    assert (none.finding, none.reason, none.recent_recordings) == ("not_enough", "no_recordings", 0)
    assert advice(none)[0] == "Check camera or coverage"
    short = [item.model_copy(update={"hours": 0.001}) for item in recordings(END, 7, seed=2, name="n")]
    assert of(one(short).changes, "confidence:phone").reason == "too_little_time"
    # The same camera at night says nothing about the day.
    night = one(recordings(END, 7, seed=2, name="n", hour=1), light(END, 7, 20, hours=range(0, 4)))
    assert {item.reason for item in night.of("input", "prediction")} == {"other_time_of_day"}


def test_another_mix_of_hours_is_not_a_change() -> None:
    def days(first, mornings, evenings):
        rows = []
        for day in range(7):
            rows += [Sample(source=f"m{day}{index}", at=first + day * DAY + timedelta(hours=8), total=140, count=1)
                     for index in range(mornings)]
            rows += [Sample(source=f"e{day}{index}", at=first + day * DAY + timedelta(hours=19), total=60, count=1)
                     for index in range(evenings)]
        return rows

    change = compare_measure("brightness", days(START, 3, 1), days(END, 1, 3), Limit(change=30), min_sources=6)
    assert (change.reference, change.recent, change.state) == (120, 120, "steady")


def test_one_long_recording_cannot_prove_a_change() -> None:
    then = [Sample(source=str(day), at=START + day * DAY, total=70, count=100) for day in range(8)]
    now = [Sample(source=str(day), at=END + day * DAY, total=70, count=100) for day in range(7)]
    now.append(Sample(source="long", at=END, total=100, count=5000))
    change = compare_measure("confidence:phone", then, now, Limit(change=0.05), min_sources=6)
    assert abs(change.difference) > 0.5 and change.state == "steady"
    assert compare_measure("confidence:phone", then, now, Limit(change=0.05), min_sources=6) == change


@pytest.mark.parametrize(("part", "code", "comparable"), [
    ("task_model", "model_changed", False), ("other_models", "other_model_changed", False),
    ("picture", "picture_size_changed", False), ("preprocessing", "preprocessing_changed", False),
    ("thresholds", "thresholds_changed", False), ("rules", "rules_changed", True), ("context", "zones_changed", True),
])
def test_other_settings_are_not_averaged(part, code, comparable) -> None:
    other = {**SETTINGS, part: "b", "everything": "b", "hash": "b"}
    before, after = recordings(START, 7), recordings(END, 7, confidence=0.3, seed=2, name="n", settings=other)
    labels = [label(item.run_id, 9, 1) for item in before[:4]] + [label(item.run_id, 1, 9) for item in after[:4]]
    reading = one(after, labels=labels)
    assert reading.excluded[code] == 21
    assert of(reading.changes, "confidence:phone").state == ("changed" if comparable else "not_enough")
    # Whole observations also depend on rules and zones.
    assert of(reading.changes, "recall").state == "not_enough"
    # The light of the camera does not depend on any of this.
    assert of(reading.changes, "brightness").state == "steady"
    if not comparable:
        assert (reading.finding, reading.reason) == ("new_reference_needed", code)
    # A few old recordings among the new ones are used, and the others are not mixed in.
    mixed = one([*after[:14], *recordings(END + 4 * DAY, 3, seed=3, name="old", each=4)], labels=())
    if not comparable:
        assert of(mixed.changes, "confidence:phone").recent == pytest.approx(0.7, abs=0.02)


def test_zones_and_unknown_settings() -> None:
    assert differences(SETTINGS, SETTINGS) == ()
    assert differences(SETTINGS, {**SETTINGS, "hash": "b"}) == ("zones_changed",)
    assert differences(SETTINGS, {**SETTINGS, "hash": "b", "everything": "b"}) == ("zones_not_proven",)
    assert differences(SETTINGS, {"picture": "b"}) == ("settings_unknown", "picture_size_changed")


def test_a_view_that_moved_breaks_the_comparison() -> None:
    items = recordings(END, 7, confidence=0.3, seed=2, name="n")
    reading = one(items, moved=[(END + 2 * DAY, END + 7 * DAY)])
    assert reading.excluded["camera_moved"] == 15
    assert of(reading.changes, "camera_moved").state == "changed" and reading.finding == "camera"
    assert of(reading.changes, "confidence:phone").recent_samples == 6


# ---------- Warnings ----------


def reading(day: int, *states: tuple[str, str]) -> Reading:
    at = END + day * DAY
    groups = {"brightness": "input", "confidence:phone": "prediction", "recall": "quality"}
    return Reading(at=at, recent_start=at - DAY, recent_recordings=1, recent_hours=1, finding="steady", changes=tuple(
        Change(measure=name, group=groups[name], state=state, limit=1) for name, state in states))


def test_one_warning_then_recovery_and_a_pause() -> None:
    kinds = {"c": ("confidence:phone", "changed"), "s": ("confidence:phone", "steady"), "?": ("confidence:phone", "not_enough")}

    def play(text: str):
        return follow([reading(day, kinds[letter]) for day, letter in enumerate(text)], RULES)

    def state(text: str) -> tuple[str, int]:
        found = next(item for item in play(text)[1] if item.kind == "predictions")
        return found.state, found.checks

    assert play("cc")[0] == () and state("cc") == ("watching", 2)
    assert play("ccscc")[0] == ()
    # Days without an answer neither help nor hurt.
    (found,), _ = play("c?c??c")
    assert found.opened_at == END + 5 * DAY and found.closed_at is None
    (found,), _ = play("ccccccccccss")
    assert found.opened_at == END + 2 * DAY and state("ccccccccccss") == ("recovering", 2)
    (found,), _ = play("cccsscccsss")
    assert found.closed_at == END + 10 * DAY and state("cccsssss") == ("clear", 5)
    # Coming back at once is held back, and shown as that. Later it is a new warning.
    assert len(play("cccsssccc")[0]) == 1 and state("cccsssccc") == ("cooling_down", 3)
    assert len(play("cccssscccccccc")[0]) == 2


def test_the_camera_is_asked_before_the_model() -> None:
    dark = [reading(day, ("brightness", "changed"), ("confidence:phone", "changed"), ("recall", "changed"))
            for day in range(5)]
    warnings, _ = follow(dark, RULES)
    assert [item.kind for item in warnings] == ["camera"]


def test_the_limits_are_complete_and_named(tmp_path) -> None:
    data = yaml.safe_load(Path("configs/monitoring/model_drift.yaml").read_text(encoding="utf-8"))
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump({**data, "persistence_checks": 1}))
    assert load_rules(path).digest != RULES.digest
    del data["limits"]["recall"]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="cannot be used"):
        load_rules(path)


# ---------- With stored recordings ----------

NOW = START + 14 * DAY + timedelta(hours=9)
CONFIG = {
    "perception": {"detector": {"model": "models/person.pt", "confidence": 0.25},
                   "phone_detection": {"model": "models/phone.pt", "hand_roi_confidence": 0.5}},
    "events": {"possible_phone_use": {"enabled": True}}, "context": {"zones_file": None},
}


def picture(run_id: str, camera: str, confidence: float) -> str:
    def box(name, value, left):
        return {"class_name": name, "confidence": value, "bbox": [left, 40, left + 30, 136], "track_id": 1}

    return json.dumps({"run_id": run_id, "camera_id": camera, "detections": [
        box("person", 0.9, 10), box("person", 0.9, 90), box("phone", confidence, 20)]})


def record(repository, root: Path, at: datetime, *, confidence=0.7, camera="cam01", version="sha256:aa", config=CONFIG,
           hash_="a" * 64, reviews=(), **changes) -> str:
    run_id = changes.pop("run_id", f"{camera}-{at:%m%d%H%M}")
    folder = root / "runs" / run_id
    folder.mkdir(parents=True)
    wobble = (at.hour + at.day) % 3 * 0.01
    (folder / "frames.jsonl").write_text(
        "\n".join(picture(run_id, camera, confidence + wobble) for _ in range(40)) + "\n", encoding="utf-8")
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = make_manifest(run_id=run_id, camera_id=camera, started_at=at, recorded_ml=True).model_copy(update={
        "duration_s": 1200.0, "processed_frames": 6000, "config_hash": hash_,
        "outputs": {"frames": "frames.jsonl", "config": "config.yaml"},
        "models": [ModelInfo(name="person.pt", version="sha256:bb", backend="ultralytics"),
                   ModelInfo(name="phone.pt", version=version, backend="ultralytics")],
        "camera_motion": CameraMotionStats(
            expected_static=True, threshold_px=3, frames_analyzed=10, frames_with_motion=0, median_motion_px=0,
            p95_motion_px=0, max_motion_px=0, exceeded=False),
        **changes})
    events = [make_event(
        event_id=f"{run_id}-{number}", run_id=run_id, camera_id=camera, event_type=EventType.POSSIBLE_PHONE_USE,
        start_timestamp=at, review_status=status, reviewed_at=None if status is ReviewStatus.PENDING else at)
        for number, status in enumerate(reviews)]
    repository.save_run(manifest, folder, events=events)
    return run_id


def account(role=Role.ADMIN, *cameras) -> AuthContext:
    return AuthContext(
        user_id="u", username="u", display_name="U", role=role, permissions=permissions_for_role(role),
        auth_method="session", actor_label=f"{role.value}:u", camera_grants=frozenset(cameras))


@pytest.fixture
def plant(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'plant.db').as_posix()}"
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_USB_MODEL_ROOT": str(tmp_path), "LUMEN_AUTH_SECRET": "model-drift-signing-value-0001-abcdefgh",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    _open_repository.clear()
    clear_auth_context_cache()
    repository = Repository.from_url(url)
    repository.initialize()
    yield SimpleNamespace(root=tmp_path, repository=repository, url=url)
    repository.dispose()
    get_settings.cache_clear()
    _open_repository.clear()
    clear_auth_context_cache()


def fill(plant, first: datetime, days: int, **options) -> None:
    for day in range(days):
        for hour in (8, 9):
            record(plant.repository, plant.root, first + day * DAY + timedelta(hours=hour), **options)


def reader(plant, context=None):
    return authorized_drift_reader(context or account(), plant.repository)


def test_one_warning_and_a_clean_recovery_without_training(plant, monkeypatch) -> None:
    monkeypatch.setattr(model_training, "start_training", lambda *_: pytest.fail("no training"))
    monkeypatch.setattr(model_training, "use_model", lambda *_: pytest.fail("no switching"))
    fill(plant, START, 7)
    fill(plant, END, 7, confidence=0.5)
    fill(plant, END + 7 * DAY, 14)
    reader(plant).pin("cam01", "phone", START, END, now=END)
    before = {path: path.stat().st_mtime_ns for path in plant.root.rglob("*") if path.is_file()}

    def at(day: int):
        return reader(plant).report("cam01", "phone", now=END + day * DAY + timedelta(hours=1))

    assert at(3).warnings == () and at(3).latest.finding in {"not_enough", "predictions"}
    during = at(7)
    (warning,) = during.open_warnings
    assert warning.kind == "predictions" and warning.because[0].measure == "confidence:phone"
    assert during.latest.finding == "predictions"
    # Looking again and again adds nothing, and the same warning stays the same one.
    assert at(7) == during and at(8).open_warnings == (warning,)
    after = at(21)
    assert [(item.opened_at, item.closed_at is not None) for item in after.warnings] == [(warning.opened_at, True)]
    assert after.latest.finding == "steady" and after.open_warnings == ()
    assert {path: path.stat().st_mtime_ns for path in plant.root.rglob("*") if path.is_file()} == before


def test_a_new_model_file_needs_a_new_reference(plant) -> None:
    fill(plant, START, 7)
    fill(plant, END, 7, confidence=0.4, version="sha256:cc")
    reader(plant).pin("cam01", "phone", START, END, now=END)
    report = reader(plant).report("cam01", "phone", now=NOW)
    assert (report.latest.finding, report.latest.reason) == ("new_reference_needed", "model_changed")
    assert report.warnings == () and "another model" in advice(report.latest)[1]
    # Only somebody who may manage models can decide that, and the old reference stays.
    with pytest.raises(AuthorizationError):
        reader(plant, account(Role.OPERATOR)).pin("cam01", "phone", END, END + 7 * DAY, now=NOW)
    assert len(reader(plant).references("cam01", "phone")) == 1
    new = reader(plant).pin("cam01", "phone", END, END + 7 * DAY, note=" new model ", now=NOW)
    old = reader(plant).references("cam01", "phone")[1]
    assert (new.replaces, new.note, new.pinned_by) == (old.reference_id, "new model", "admin:u")
    assert reader(plant).report("cam01", "phone", now=NOW).reference == new


def test_a_reference_needs_enough_of_the_same(plant) -> None:
    fill(plant, START, 2)
    for start, end, words in (
        (START, END, "Not enough"), (END, START, "must have ended"), (START, NOW + DAY, "must have ended"),
        (START - 40 * DAY, END, "at most"),
    ):
        with pytest.raises(ValueError, match=words):
            reader(plant).pin("cam01", "phone", start, end, now=NOW)
    fill(plant, START + 2 * DAY, 5)
    fill(plant, START + timedelta(hours=4), 2, version="sha256:cc", confidence=0.2)
    pinned_ = reader(plant).pin("cam01", "phone", START, END, now=NOW)
    assert len(pinned_.run_ids) == 14 and pinned_.model_version == "sha256:aa"
    # Recordings without a real time or without real detections never count.
    record(plant.repository, plant.root, START + timedelta(hours=11), run_id="upload",
           timestamp_source=TimestampSource.VIDEO_RELATIVE, timestamp_anchor=None)
    record(plant.repository, plant.root, START + timedelta(hours=11), run_id="demo",
           models=[ModelInfo(name="phone.pt", backend="fake")])
    assert reader(plant).pin("cam01", "phone", START, END, now=NOW + DAY).run_ids == pinned_.run_ids


def test_cameras_are_kept_apart(plant) -> None:
    for camera, confidence in (("cam01", 0.7), ("cam02", 0.3)):
        fill(plant, START, 7, camera=camera)
        fill(plant, END, 7, camera=camera, confidence=confidence)
        reader(plant).pin(camera, "phone", START, END, now=END)
    assert reader(plant).report("cam01", "phone", now=NOW).latest.finding == "steady"
    assert reader(plant).report("cam02", "phone", now=NOW).latest.finding == "predictions"
    limited = reader(plant, account(Role.REVIEWER, "cam01"))
    assert limited.cameras() == ["cam01"]
    assert limited.report("cam01", "phone", now=NOW) is not None
    assert limited.report("cam02", "phone", now=NOW) is None and limited.summary("cam02", now=NOW) == ()
    assert limited.references("cam02", "phone") == [] and limited.labels("cam02", "phone") == []
    nobody = AuthContext(
        user_id="u", username="u", display_name="U", role=Role.GUEST, permissions=permissions_for_role(Role.GUEST),
        auth_method="session", actor_label="g")
    with pytest.raises(AuthorizationError):
        reader(plant, nobody)


def test_the_public_demo_has_none(plant, monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    with pytest.raises(AuthorizationError):
        reader(plant)


def test_reviews_are_shown_and_never_judged(plant) -> None:
    good, bad = (ReviewStatus.CONFIRMED,), (ReviewStatus.DISMISSED, ReviewStatus.PENDING)
    fill(plant, START, 7, reviews=good)
    fill(plant, END, 7, reviews=bad)
    reader(plant).pin("cam01", "phone", START, END, now=END)
    report = reader(plant).report("cam01", "phone", now=NOW)
    # Reviewers opened only wrong ones lately. That is a choice, not a worse model.
    assert (report.reviews_then.confirmed_share, report.reviews_now.confirmed_share) == (1.0, 0.0)
    assert report.reviews_now.pending == 14
    assert report.latest.finding == "steady" and report.warnings == ()
    (summary,) = reader(plant).summary("cam01", now=NOW)
    assert (summary.task, summary.finding, summary.recordings, summary.open_warnings) == ("phone", "steady", 14, ())


def test_labelled_recordings_show_a_real_loss(plant) -> None:
    def truth(count: int) -> EventAnnotationFile:
        return EventAnnotationFile.model_validate({"schema_version": "1.0", "camera_id": "cam01", "events": [
            {"event_type": "possible_phone_use", "start_video_time_s": 0, "end_video_time_s": 10, "zone_id": "zone-a"}
        ] + [{"event_type": "possible_phone_use", "start_video_time_s": 100 * index, "end_video_time_s": 100 * index + 10,
              "zone_id": "zone-a"} for index in range(1, count)]})

    fill(plant, START, 7, reviews=(ReviewStatus.PENDING,))
    fill(plant, END, 7, reviews=(ReviewStatus.PENDING,))
    reader(plant).pin("cam01", "phone", START, END, now=END)
    runs = sorted(run.manifest.run_id for run in plant.repository.list_runs(limit=50))
    # Then every phone was found. Now one in six is.
    for run_id in runs[:7]:
        reader(plant).add_labels(run_id, "phone", truth(1), [(0, 1200)], by_chance=True, now=END)
    for run_id in runs[-7:]:
        reader(plant).add_labels(run_id, "phone", truth(6), [(0, 1200)], by_chance=True, now=NOW)
    report = reader(plant).report("cam01", "phone", now=NOW)
    assert of(report.latest.changes, "recall").reason == "too_few"
    rules = RULES.model_copy(update={"min_labelled_objects": 5})
    report = authorized_drift_reader(account(), plant.repository, rules=rules).report("cam01", "phone", now=NOW)
    recall = of(report.latest.changes, "recall")
    assert recall.reference == 1 and recall.recent == pytest.approx(1 / 6) and report.latest.finding == "quality"
    # Labelling again replaces the numbers of that recording.
    reader(plant).add_labels(runs[-1], "phone", truth(1), [(0, 1200)], by_chance=False, now=NOW + DAY)
    assert [item.chosen for item in reader(plant).labels("cam01", "phone") if item.run_id == runs[-1]] == ["picked"]
    for bad, words in (([(0, 5000)], "longer"), ([], "completely")):
        with pytest.raises(ValueError, match=words):
            reader(plant).add_labels(runs[0], "phone", truth(1), bad, by_chance=True)
    with pytest.raises(AuthorizationError):
        reader(plant, account(Role.OPERATOR)).add_labels(runs[0], "phone", truth(1), [(0, 9)], by_chance=True)


def test_camera_health_is_used_and_a_moved_camera_is_no_reference(plant) -> None:
    from lumen.camera.history import HealthHistory, history_path

    fill(plant, START, 7)
    fill(plant, END, 7)
    history = HealthHistory(history_path(get_settings()))
    with history.write() as connection:
        for day in range(14):
            for minute in range(0, 180, 5):
                at = (START + day * DAY + timedelta(hours=8, minutes=minute)).timestamp()
                connection.execute("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)", (
                    "s", "cam01", "usb", at, "brightness", 120.0 if day < 7 else 40.0 + minute % 3, "level_0_255", 60))
            start = (START + day * DAY + timedelta(hours=8)).timestamp()
            connection.execute("INSERT INTO intervals VALUES (?,?,?,?,?,?,?)", (
                "s", "cam01", "usb", "camera", "arriving", start, start + 10800))
        moved = (START + 20 * DAY).timestamp()
        connection.execute("INSERT INTO intervals VALUES (?,?,?,?,?,?,?)", (
            "s", "cam01", "usb", "geometry", "moved", moved, moved + 86400))
    reference = reader(plant).pin("cam01", "phone", START, END, now=END)
    assert len(reference.samples["brightness"]) == 21 and len(reference.samples["camera_silent"]) == 21
    report = reader(plant).report("cam01", "phone", now=NOW)
    assert of(report.latest.changes, "brightness").state == "changed"
    assert of(report.latest.changes, "confidence:phone").state == "steady"
    assert [item.kind for item in report.open_warnings] == ["camera"]
    fill(plant, START + 16 * DAY, 7)
    with pytest.raises(ValueError, match="camera moved"):
        reader(plant).pin("cam01", "phone", START + 16 * DAY, START + 23 * DAY, now=START + 24 * DAY)


def test_broken_files_are_left_out(plant) -> None:
    fill(plant, START, 7)
    reader(plant).pin("cam01", "phone", START, END, now=END)
    folder = plant.root / "out/model-drift"
    (folder / "reference-x.json").write_text("{")
    assert len(reader(plant).references("cam01", "phone")) == 1
    path = plant.root / "runs" / record(plant.repository, plant.root, END + timedelta(hours=8))
    (path / "frames.jsonl").write_bytes(b"\xff{not json\n" * 100)
    (path / "config.yaml").unlink()
    report = reader(plant).report("cam01", "phone", now=END + 2 * DAY)
    assert report.latest.excluded["settings_unknown"] == 1 and report.latest.finding != "steady"


def test_the_label_command(plant) -> None:
    run_id = record(plant.repository, plant.root, START, reviews=(ReviewStatus.PENDING,))
    path = plant.root / "labels.json"
    path.write_text(json.dumps({"schema_version": "1.0", "camera_id": "cam01", "events": [
        {"event_type": "possible_phone_use", "start_video_time_s": 0, "end_video_time_s": 10, "zone_id": "zone-a"}]}))
    command = ["label-recording", "--run", run_id, "--model", "phone", "--event-labels", str(path), "--labelled"]
    shown = CliRunner().invoke(app, [*command, "0-1200"])
    assert shown.exit_code == 0, shown.output
    assert "1 found, 0 missed, 0 false" in shown.output and "does not count" in shown.output
    assert CliRunner().invoke(app, [*command, "soon"]).exit_code == 1


# ---------- The panel ----------


PASSWORD = "A long password for tests only"


@pytest.fixture
def staff(plant, monkeypatch):
    """Accounts and a page. The clock of the panel stands still."""
    monkeypatch.setenv("LUMEN_AUTH_ENABLED", "1")
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr(model_drift, "utcnow", lambda: NOW)
    service = AuthService(plant.repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)

    def token(role: Role, *cameras) -> str:
        if role is Role.ADMIN:
            return service.authenticate_password(identifier="admin", password=PASSWORD).token
        user = service.create_user(username=role.value, password=PASSWORD, role=role)
        if cameras:
            service.set_camera_grants(user.user_id, cameras, actor=_cli_actor())
        return service.authenticate_password(identifier=role.value, password=PASSWORD).token

    return token


def show(token: str, *, menu: bool = True) -> AppTest:
    at = AppTest.from_file(str(APP if menu else PAGE), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    if menu:
        at.switch_page("app_pages/analytics_reports.py").run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success) for item in group]
    return " ".join([*parts, *(item.value.to_string() for group in (at.table, at.dataframe) for item in group)])


def button(at: AppTest, label: str):
    return next((item for item in at.button if item.label == label), None)


def test_an_admin_pins_a_reference_on_the_page(plant, staff) -> None:
    fill(plant, START, 7)
    fill(plant, END, 7, confidence=0.5)
    at = show(staff(Role.ADMIN))
    assert "Compares the last days of one camera" in text(at) and not reader(plant).references("cam01", "phone")
    at.session_state["model_drift_days"] = (START.date(), (END - DAY).date())
    button(at, "Pin reference").click().run()
    assert "Confirm that the camera" in text(at) and not reader(plant).references("cam01", "phone")
    at.checkbox(key="model_drift_sure").check()
    button(at, "Pin reference").click().run()
    assert not at.exception, at.exception
    (pinned_,) = reader(plant).references("cam01", "phone")
    assert (pinned_.start, pinned_.end) == (START, END)
    words = text(at)
    assert "Look at examples" in words and "Higher confidence is not better quality" in words
    assert "Not known: not measured" in words and "-20.1 points" in words and "14 and 14 recordings" in words
    assert {"Look at observations", "Open camera health"} <= {item.proto.label for item in at.get("page_link")}
    assert "does not say that the model got better or worse" in words
    # Showing it again pins nothing and warns once.
    at.run()
    assert len(reader(plant).references("cam01", "phone")) == 1
    assert sum("Look at examples" in item.value for item in at.warning) == 1


def test_a_reviewer_sees_only_the_granted_camera_and_cannot_pin(plant, staff) -> None:
    for camera in ("cam01", "secret-cam"):
        fill(plant, START, 7, camera=camera)
        fill(plant, END, 7, camera=camera)
        reader(plant).pin(camera, "phone", START, END, now=END)
    # The page is not in this role's menu, so open it directly.
    at = show(staff(Role.REVIEWER, "cam01"), menu=False)
    assert at.selectbox(key="model_drift_camera").options == ["cam01"]
    assert "No clear change" in text(at) and "secret-cam" not in text(at)
    assert "in Events & Review" in text(at)
    assert button(at, "Pin reference") is None


def test_the_page_without_a_reference_says_so(plant, staff) -> None:
    fill(plant, START, 1)
    at = show(staff(Role.VIEWER))
    assert "No reference yet" in text(at) + " ".join(item.value for item in at.html)
    assert "An engineer can choose" in text(at) and button(at, "Pin reference") is None


def test_unknown_is_a_dash_and_not_zero() -> None:
    (row,) = change_rows([Change(measure="recall", group="quality", state="not_enough", limit=0.1, reason="too_few")])
    assert (row["Reference"], row["Now"], row["Likely range"]) == ("–", "–", "–")
    assert row["Result"] == "Not known: too few measurements"


def test_the_limits_are_not_offered_as_settings_for_a_run() -> None:
    from lumen.dashboard.upload_runner import discover_run_configs

    assert not any(path.name == "model_drift.yaml" for path in discover_run_configs())
