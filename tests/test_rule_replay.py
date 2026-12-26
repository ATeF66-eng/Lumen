"""Trying a draft on a recording: the engine's own answer, no made-up zeros, and not one side effect."""

from __future__ import annotations

import json
import random
import shutil
import socket
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthorizationError
from lumen.auth.rbac import Permission, Role
from lumen.config import load_config
from lumen.dashboard import rule_drafts
from lumen.dashboard.rule_replay import authorized_rule_replays, pair_rows, rule_rows, timeline_html
from lumen.eval.annotations import EventAnnotationFile
from lumen.events.lifecycle import EventKey
from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.rule_builder.draft import DraftError
from lumen.rule_builder.replay import (
    ReplayCancelled,
    ReplayObservation,
    ReplayRejected,
    match_observations,
    replay,
)
from lumen.schemas import (
    COCO_KEYPOINT_NAMES,
    EventType,
    ModelInfo,
    ReviewStatus,
    RunManifest,
    TimestampSource,
)
from tests.helpers import make_event, make_manifest
from tests.test_rule_builder import (
    APP,
    ENTRY,
    HELMET,
    PHONE,
    PPE,
    account,
    drafts,
    helmet,
    models,
    press,
    site,  # noqa: F401
    staff,  # noqa: F401
    text,
    zone,
    zones_file,
)

START = datetime(2026, 11, 2, 8, tzinfo=UTC)
MODEL = {"name": "m", "version": None, "backend": "ultralytics", "device": "cpu"}
MODELS = [ModelInfo(name=name, backend="ultralytics") for name in (
    "person_yolo11s_v2.pt", "yolo11n-pose.pt", "fpi_phone_yolo11s_v7.pt", "ppe_yolo11s.pt", "yolo11s.pt")]


def box(name: str, track: int | None = 1, left: float = 1000, confidence: float = 0.9) -> dict:
    # The feet are inside the welding zone.
    return {"class_name": name, "bbox": [left, 100, left + 60, 400], "confidence": confidence, "track_id": track, "model": MODEL}


def pose(track: int = 1) -> dict:
    return {"track_id": track, "model": MODEL, "points": [
        {"name": name, "x": 1010.0, "y": 200.0, "visibility": 0.9} for name in COCO_KEYPOINT_NAMES]}


def film(root: Path, repository, name: str, seconds: float, fps: float, content, *, events=(), camera="cam01", settings=None,
         skip=(), **changes) -> str:
    """Store a recording. ``content(t)`` returns what was seen, as (boxes, poses)."""
    folder = root / "runs" / name
    folder.mkdir(parents=True)
    lines = []
    for index in range(round(seconds * fps)):
        at = index / fps
        if any(first <= at < last for first, last in skip):
            continue
        boxes, poses = content(round(at, 6))
        lines.append(json.dumps({
            "run_id": name, "camera_id": camera, "frame_index": index, "video_time_s": at, "timestamp_source": "cli",
            "timestamp": (START + timedelta(seconds=at)).isoformat(), "detections": boxes, "keypoints": poses}))
    (folder / "frames.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = yaml.safe_load((root / "configs/final_config.yaml").read_text(encoding="utf-8"))
    config["camera"]["id"] = camera
    for path, value in (settings or {}).items():
        part = config
        *parents, last = path.split(".")
        for parent in parents:
            part = part[parent]
        part[last] = value
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = make_manifest(run_id=name, camera_id=camera, started_at=START, recorded_ml=True).model_copy(update={
        "source_width": 1280, "source_height": 720, "source_fps": fps, "target_fps": 15.0, "duration_s": seconds,
        "processed_frames": len(lines), "video_path": "a.mp4", "models": MODELS,
        "outputs": {"frames": "frames.jsonl", "config": "config.yaml"}, **changes})
    repository.save_run(manifest, folder, events=list(events))
    return name


def bare_head(first: float, last: float, *more: tuple[float, float]):
    """A person who is always there and has no helmet from ``first`` to ``last``, both included."""
    def content(at: float):
        bare = any(begin - 1e-9 <= at <= end + 1e-9 for begin, end in ((first, last), *more))
        return [box("person"), box("no_helmet" if bare else "helmet"), box("vest")], [pose()]
    return content


def replays(site, context=None, **options):  # noqa: F811
    context = context or account()
    return authorized_rule_replays(context, site.repository, drafts=drafts(site, context, **options))


def tried(site, name: str, changes=HELMET, *, zones="welding.yaml", context=None, **options):  # noqa: F811
    draft = helmet(site, zones, changes=changes) if changes else drafts(site).new(
        "same", "cam01", "final_config.yaml", zones_name=zones)
    return replays(site, context).run(draft.draft_id, draft.revision, name, **options)


def helmets_in(result) -> list:
    """The occurrences of the rule under test that the draft gives. People also enter zones in these films."""
    return [item for item in result.pairs if item.rule is PPE and item.proposed]


def snapshot(site) -> dict:  # noqa: F811
    return {
        "files": {str(path): path.read_bytes() for path in site.root.rglob("*")
                  if path.is_file() and not {"rule-drafts", "rule-replays"} & set(path.parts) and "site.db" not in path.name},
        "runs": [run.manifest.model_dump_json() for run in site.repository.list_runs(limit=100)],
        "events": [item.model_dump_json() for item in site.repository.list_events()[0]],
    }


# ---------- The engine's own times ----------


@pytest.mark.parametrize("fps", [5.0, 10.0, 15.0])
def test_five_seconds_are_exactly_five_seconds(site, fps) -> None:  # noqa: F811
    film(site.root, site.repository, "enough", 20, fps, bare_head(2, 7))
    film(site.root, site.repository, "short", 20, fps, bare_head(2, 7 - 1 / fps))
    found = tried(site, "enough").result
    (pair,) = helmets_in(found)
    assert (pair.rule, pair.proposed.start_s, pair.proposed.opened_s) == (PPE, 2, pytest.approx(7))
    assert found.coverage.frames_per_second == fps
    # The rule in use needs 2 seconds, so it opens the same occurrence 3 seconds earlier.
    assert pair.kind == "shifted" and pair.baseline.opened_s == pytest.approx(4)
    short = tried(site, "short").result.of(PPE)
    assert (short.baseline, short.proposed, short.removed) == (1, 0, 1)


def test_a_live_recording_counts_time_and_not_pictures(site) -> None:  # noqa: F811
    # Every second picture is missing for a while, as when the computer was busy.
    film(site.root, site.repository, "live", 20, 15, bare_head(2, 7), video_path="live://camera/cam01",
         skip=[(index / 15 - 0.01, index / 15 + 0.01) for index in range(33, 100, 2)])
    (pair,) = helmets_in(tried(site, "live").result)
    assert pair.proposed.opened_s == pytest.approx(7, abs=0.15)


@pytest.mark.parametrize("fps", [5.0, 15.0])
def test_the_pause_after_an_observation(site, fps) -> None:  # noqa: F811
    # The first one ends when the helmet was seen again for the number of pictures of the configuration.
    film(site.root, site.repository, "pause", 100, fps, bare_head(2, 10, (40, 95)))
    first, second = [item.proposed for item in helmets_in(tried(site, "pause").result)]
    ended = 10 + {5.0: 3, 15.0: 9}[fps] / fps
    assert first.end_s == 10
    # What was seen during the pause does not count, so five new seconds are needed after it.
    assert second.start_s == pytest.approx(ended + 60, abs=1.01 / fps)
    assert second.opened_s == pytest.approx(second.start_s + 5, abs=1e-6)


def test_short_breaks_do_not_start_the_time_again(site) -> None:  # noqa: F811
    film(site.root, site.repository, "breaks", 20, 15, lambda at: (
        [box("person"), *([] if 4 <= at < 4.3 else [box("no_helmet")])], [pose()]))
    assert tried(site, "breaks").result.of(PPE).proposed == 1
    strict = {PPE: {**HELMET[PPE], "debounce_gap_frames": 0, "persistence_s": 17}}
    assert tried(site, "breaks", strict).result.of(PPE).proposed == 0


def test_the_replay_repeats_what_the_pipeline_really_said(site, tmp_path, config_payload, synthetic_video) -> None:  # noqa: F811
    """The proof that stored pictures are enough: a real run, and then the replay of its file."""
    place = {**zone("a", "A", size=(320, 240)), "polygon": [[70, 0], [90, 0], [90, 239], [70, 239]]}
    (tmp_path / "zones.yaml").write_text(zones_file(place, size=(320, 240)))
    config_payload["ingestion"]["target_fps"] = 10.0
    config_payload["perception"]["detector"]["classes"] = ["person"]
    config_payload["perception"]["phone_detection"] = {"model": "phone.pt", "backend": "fake"}
    config_payload["context"]["zones_file"] = "zones.yaml"
    config_payload["events"] = {"zone_entry": {"debounce_frames": 4, "hysteresis_frames": 3, "cooldown_s": 0.5}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config_payload))
    loaded = load_config(path)
    result = run_ingestion(
        video_path=synthetic_video, camera_id="cam01", loaded_config=loaded, output_dir=tmp_path / "run",
        detector=FakeDetector(), tracker=FakeTracker(), probe_container=False, start_time=START.isoformat())
    manifest = RunManifest.model_validate_json(result.manifest_path.read_bytes())
    stored = [json.loads(line) for line in result.events_path.read_text(encoding="utf-8").splitlines()]
    again = replay(result.frames_path, manifest, loaded.config, loaded, loaded, changed=frozenset())
    assert stored and [(item.baseline.start_s, item.baseline.end_s, item.track_id, item.place) for item in again.pairs] == [
        (item["start_video_time_s"], item["end_video_time_s"], item["track_id"], item["zone_id"]) for item in stored]
    assert {item.kind for item in again.pairs} == {"unchanged"}


def test_the_same_rules_give_no_difference(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 60, 15, bare_head(2, 10, (50, 59.9)))
    result = tried(site, "film", changes=None).result
    helmets = result.of(PPE)
    assert (helmets.baseline, helmets.proposed, helmets.unchanged) == (2, 2, 2)
    for item in result.rules:
        assert not any((item.added, item.removed, item.shifted))
    assert result.baseline_config == result.proposed_config


# ---------- Missing signals ----------


def rejected(site, name: str, changes=HELMET, **options) -> ReplayRejected:  # noqa: F811
    with pytest.raises(ReplayRejected) as problem:
        tried(site, name, changes, **options)
    assert not list((site.root / "out").glob("rule-replays/*"))
    return problem.value


@pytest.mark.parametrize(("settings", "words"), [
    ({"perception.ppe.class_names": ["helmet", "vest"]}, "did not look for: no_helmet"),
    ({"perception.ppe.enabled": False}, "without helmet and vest detection"),
    ({"perception.ppe.model": "models/other.pt"}, "without helmet and vest detection"),
])
def test_without_the_negative_there_is_no_answer(site, settings, words) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 10, 15, lambda at: ([box("person")], [pose()]), settings=settings)
    problem = rejected(site, "film")
    assert problem.code == "missing_signal" and words in str(problem)


def coverage(**counts) -> dict:
    return {
        "schema_version": "1.0", "outcome": "unknown", "config_hash": "a" * 64, "rules": [{
            "rule_id": "possible_missing_ppe", "rule_version": "1.0", "intent": "required", "readiness": "ready",
            "evaluation": "partial", "reason_codes": ["insufficient_observations"], "targets": [{
                "scope": "ppe_item", "target_id": "helmet", "readiness": "ready", "evaluation": "partial",
                "reason_codes": ["insufficient_observations"], "runtime_counts": counts}]}]}


def with_coverage(**counts):
    from lumen.schemas import RunRuleCoverage
    return RunRuleCoverage.model_validate(coverage(**counts))


def test_nothing_ever_judged_is_not_a_zero(site) -> None:  # noqa: F811
    def nobody_judged(at):
        return [box("person")], [pose()]

    film(site.root, site.repository, "silent", 10, 15, nobody_judged)
    assert "ever judged" in str(rejected(site, "silent"))
    film(site.root, site.repository, "blind", 10, 15, bare_head(1, 9),
         rule_coverage=with_coverage(negative_class_available=0, positive_class_available=1))
    assert "no_helmet" in str(rejected(site, "blind"))
    # Judged, and nothing was missing: that is a real zero.
    film(site.root, site.repository, "judged", 10, 15, nobody_judged, rule_coverage=with_coverage(
        negative_class_available=1, positive_class_available=1, usable_outputs=140, subject_opportunities=150))
    found = tried(site, "judged")
    assert (found.result.of(PPE).proposed, found.result.of(PPE).usable) == (0, 140)
    assert next(row for row in rule_rows(found) if "helmet" in row["Rule"])["Signal usable"] == "93% of 150"


def test_weaker_boxes_than_the_recording_kept(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 10, 15, bare_head(1, 9))
    problem = rejected(site, "film", {PPE: {**HELMET[PPE], "min_confidence": 0.1}})
    assert "from 30% on" in str(problem)


def test_a_rule_the_draft_leaves_alone_is_unknown_and_not_zero(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 12, 15, lambda at: ([box("person"), box("no_helmet")], []),
         settings={"perception.pose.enabled": False})
    receipt = tried(site, "film")
    phone = receipt.result.of(PHONE)
    assert phone.state == "unavailable" and (phone.baseline, phone.proposed, phone.added) == (None, None, None)
    assert "without body poses" in phone.reason and "rules_not_judged" in receipt.result.limitations
    assert next(row for row in rule_rows(receipt) if row["Rule"] == "Possible phone use")["Draft"] == "–"
    assert receipt.result.of(PPE).proposed == 1
    assert "without body poses" in str(rejected_phone(site))


def rejected_phone(site) -> ReplayRejected:  # noqa: F811
    with pytest.raises(ReplayRejected) as problem:
        tried(site, "film", {PHONE: {"persistence_s": 4}})
    return problem.value


def test_another_speed_or_nothing_to_watch(site) -> None:  # noqa: F811
    film(site.root, site.repository, "slow", 10, 30, bare_head(1, 9), target_fps=5.0)
    assert rejected(site, "slow").code == "other_speed"
    film(site.root, site.repository, "film", 10, 15, bare_head(1, 9))
    problem = rejected(site, "film", {EventType.RESTRICTED_ZONE_ENTRY: {"debounce_frames": 30}})
    assert problem.code == "no_targets"


# ---------- Recordings that cannot be trusted ----------


def change_lines(site, name: str, change) -> None:  # noqa: F811
    path = site.root / f"runs/{name}/frames.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(change(lines)) + "\n", encoding="utf-8")


def later(line: str, **values) -> str:
    return json.dumps({**json.loads(line), **values})


@pytest.mark.parametrize(("change", "code"), [
    (lambda lines: [*lines[:50], lines[20], *lines[51:]], "time_goes_back"),
    (lambda lines: [*lines[:50], later(lines[50], video_time_s=json.loads(lines[49])["video_time_s"]), *lines[51:]], "time_goes_back"),
    (lambda lines: [*lines[:50], later(lines[50], timestamp=START.isoformat()), *lines[51:]], "time_goes_back"),
    (lambda lines: lines[:-10], "incomplete"),
    (lambda lines: [*lines[:50], lines[50][:40], *lines[51:]], "unreadable"),
    (lambda lines: [*lines[:50], later(lines[50], run_id="other"), *lines[51:]], "another_recording"),
    (lambda lines: [*lines[:50], later(lines[50], camera_id="secret"), *lines[51:]], "another_recording"),
])
def test_a_damaged_recording_gives_no_answer(site, change, code) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 10, 15, bare_head(1, 9))
    change_lines(site, "film", change)
    assert rejected(site, "film").code == code


def test_recordings_that_cannot_be_used(site) -> None:  # noqa: F811
    film(site.root, site.repository, "demo", 10, 15, bare_head(1, 9), models=[ModelInfo(name="x", backend="fake")])
    assert rejected(site, "demo").code == "demonstration"
    film(site.root, site.repository, "bare", 10, 15, bare_head(1, 9))
    (site.root / "runs/bare/config.yaml").unlink()
    assert rejected(site, "bare").code == "settings_unknown"
    (site.root / "runs/bare/frames.jsonl").unlink()
    assert rejected(site, "bare").code == "no_detections" and rejected(site, "nothing").code == "no_recording"
    film(site.root, site.repository, "odd", 10, 15, bare_head(1, 9),
         outputs={"frames": "../demo/frames.jsonl", "config": "config.yaml"})
    assert rejected(site, "odd").code == "no_detections"
    assert [run.manifest.run_id for run in replays(site).recordings("cam01")] == []


# ---------- Parts, breaks, and edges ----------


def test_a_part_starts_where_the_recording_starts(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 30, 15, bare_head(3, 20))
    draft = helmet(site)
    run = replays(site).run
    whole = run(draft.draft_id, 2, "film").result
    # The beginning of the part lies inside the occurrence. Its real beginning is still known.
    part = run(draft.draft_id, 2, "film", start_s=10, end_s=15).result
    (pair,) = helmets_in(part)
    assert (pair.proposed.start_s, pair.proposed.opened_s) == (3, pytest.approx(8))
    assert pair.proposed.cut_at_start and pair.proposed.cut_at_end and pair.proposed.end_s == 15
    assert {"part_only", "cut_observations"} <= set(part.limitations) and not part.coverage.complete
    assert whole.coverage.complete and "part_only" not in whole.limitations
    assert not helmets_in(whole)[0].proposed.cut_at_end
    assert part.recording_digest == whole.recording_digest
    with pytest.raises(ReplayRejected, match="after its beginning"):
        run(draft.draft_id, 2, "film", start_s=5, end_s=5)
    with pytest.raises(ReplayRejected, match="no pictures"):
        run(draft.draft_id, 2, "film", start_s=100)


def test_breaks_and_edges_are_marked(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 30, 15, bare_head(0, 29.99), skip=[(10, 12)])
    result = tried(site, "film").result
    (gap,) = result.coverage.gaps
    assert (gap.start_s, gap.end_s) == (pytest.approx(10 - 1 / 15), 12) and "gaps" in result.limitations
    (pair,) = helmets_in(result)
    assert pair.proposed.cut_at_start and pair.proposed.cut_at_end
    assert "from the start" in pair_rows([pair])[0]["Draft"] and "until the end" in pair_rows([pair])[0]["Draft"]


def test_a_draft_that_finds_more(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 30, 15, bare_head(3, 4), events=[
        make_event(event_id="other", run_id="film", event_type=PPE, zone_id=None, track_id=7, duration_s=20)])
    receipt = tried(site, "film", {PPE: {"persistence_s": 0.5}})
    (pair,) = helmets_in(receipt.result)
    helmets = receipt.result.of(PPE)
    assert (pair.kind, helmets.added, helmets.baseline, helmets.proposed) == ("added", 1, 0, 1)
    # Somebody else's observation at that time is no evidence for this one.
    assert pair.event_id is None and pair_rows([pair])[0]["Stored observation"] == "none"
    assert "dashed" in timeline_html(receipt) and "New: 0:03.0 to 0:04.0" in timeline_html(receipt)


def test_only_stored_observations_are_linked(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9), events=[make_event(
        event_id="kept", run_id="film", event_type=PPE, zone_id=None, track_id=1, duration_s=9,
        review_status=ReviewStatus.PENDING)])
    assert helmets_in(tried(site, "film").result)[0].event_id == "kept"
    blind = replace(account(), permissions=account().permissions - {Permission.EVENTS_READ})
    draft = helmet(site)
    assert helmets_in(replays(site, blind).run(draft.draft_id, 2, "film").result)[0].event_id is None


# ---------- Matching ----------


def seen(start: float, end: float, opened: float | None = None, items=()) -> ReplayObservation:
    return ReplayObservation(start_s=start, end_s=end, opened_s=start if opened is None else opened, items=items)


def test_matching_does_not_depend_on_order() -> None:
    one, two = EventKey(rule_id="possible_missing_ppe", track_id=1), EventKey(rule_id="possible_missing_ppe", track_id=2)
    first = [(one, seen(0, 10)), (one, seen(20, 30)), (two, seen(0, 10)), (one, seen(50, 51))]
    second = [(one, seen(2, 28)), (one, seen(28.5, 40)), (two, seen(0, 10)), (two, seen(50, 51))]
    expected = match_observations(first, second, 0.03)
    assert [(item.kind, item.track_id) for item in expected] == [
        ("shifted", 1), ("unchanged", 2), ("shifted", 1), ("added", 2), ("removed", 1)]
    # The longest overlap wins, and a tie goes to the closest beginning and then to the earlier one.
    assert expected[0].proposed.start_s == 2 and expected[2].proposed.start_s == 28.5
    for seed in range(20):
        mixed = random.Random(seed).sample(first, len(first)), random.Random(seed + 1).sample(second, len(second))
        ordered = [sorted(side, key=lambda item: (item[1].start_s, str(item[0]))) for side in mixed]
        assert match_observations(*ordered, 0.03) == expected
    tie = match_observations([(one, seen(0, 10))], [(one, seen(0, 4)), (one, seen(6, 10))], 0.03)
    assert [(item.kind, item.proposed.start_s) for item in tie] == [("shifted", 0), ("added", 6)]
    # The same time but another missing item is not the same.
    assert match_observations([(one, seen(0, 9, items=("helmet", "vest")))], [(one, seen(0, 9, items=("helmet",)))], 0.03)[
        0].kind == "shifted"


# ---------- Right and wrong ----------


def test_right_and_wrong_need_labels(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 60, 15, bare_head(2, 5, (40, 55)))
    assert tried(site, "film").result.labelled is None
    labels = EventAnnotationFile.model_validate({"schema_version": "1.0", "camera_id": "cam01", "events": [
        {"event_type": "possible_missing_ppe", "start_video_time_s": 40, "end_video_time_s": 55, "track_id": 1}]})
    judged = tried(site, "film", labels=(labels, [(0, 60)])).result.labelled
    before = next(side.metrics for side in judged.current if side.labelled)
    after = next(side.metrics for side in judged.candidate if side.labelled)
    assert (before.precision, before.recall, after.precision, after.recall) == (0.5, 1, 1, 1)
    foreign = labels.model_copy(update={"camera_id": "secret"})
    with pytest.raises(ReplayRejected, match="another camera"):
        tried(site, "film", labels=(foreign, [(0, 60)]))


# ---------- Who, and stopping ----------


def test_forbidden_recordings(site) -> None:  # noqa: F811
    film(site.root, site.repository, "secret-film", 10, 15, bare_head(1, 9), camera="secret")
    film(site.root, site.repository, "film", 10, 15, bare_head(1, 9))
    assert rejected(site, "secret-film").code == "another_camera"
    draft = helmet(site)
    hidden = drafts(site).new("s", "secret", "final_config.yaml", zones_name="other.yaml")
    limited = account(Role.REVIEWER, "cam01", extra=[Permission.ZONES_READ, Permission.RULES_DRAFT])
    mine = replays(site, limited)
    assert mine.recordings("secret") == []
    with pytest.raises(ReplayRejected) as problem:
        mine.run(draft.draft_id, 2, "secret-film")
    assert problem.value.code == "no_recording"
    with pytest.raises(DraftError, match="no such draft"):
        mine.run(hidden.draft_id, 1, "secret-film")
    with pytest.raises(AuthorizationError):
        replays(site, account(Role.OPERATOR)).run(draft.draft_id, 2, "film")
    for role in (Role.GUEST, Role.REVIEWER):
        with pytest.raises(AuthorizationError):
            replays(site, account(role))
    receipt = replays(site).run(draft.draft_id, 2, "film")
    secret = replays(site).run(hidden.draft_id, 1, "secret-film")
    assert mine.receipt(receipt.receipt_id) == receipt and mine.receipt(secret.receipt_id) is None
    assert mine.receipt("../x") is None and mine.receipts(hidden.reference) == []


@pytest.mark.parametrize("why", ["stopped", "signed out", "no right", "other camera", "deleted"])
def test_stopping_leaves_nothing(site, monkeypatch, why) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 60, 15, bare_head(1, 50))
    draft, calls = helmet(site), []

    def now():
        calls.append(1)
        if len(calls) < 5:
            return account()
        if why == "deleted":
            shutil.rmtree(site.root / "runs/film")
            monkeypatch.setattr(type(site.repository), "get_run", lambda *_: None)
        return {"signed out": None, "no right": account(Role.OPERATOR), "other camera": account(
            Role.REVIEWER, "x", extra=[Permission.RULES_DRAFT])}.get(why, account())

    with pytest.raises((ReplayCancelled, PermissionError)):
        replays(site).run(draft.draft_id, 2, "film", recheck=now, stop=lambda: why == "stopped" and len(calls) > 4)
    assert len(calls) < 9 and not list((site.root / "out").glob("rule-replays/*"))


def test_a_replay_touches_nothing_else(site, monkeypatch) -> None:  # noqa: F811
    import lumen.alerts
    import lumen.evidence
    import lumen.pipeline.run as pipeline
    import lumen.storage

    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9))
    draft = helmet(site)

    def forbidden(name: str):
        return lambda *_, **__: pytest.fail(f"{name} must not be used")

    for owner, name in (
        (lumen.alerts.AlertSender, "__init__"), (pipeline, "run_ingestion"), (pipeline, "EvidenceManager"),
        (pipeline, "AnnotationWriter"), (pipeline, "build_detector"), (lumen.storage.Repository, "save_run"),
        (lumen.storage.Repository, "append_live_event"), (lumen.storage.Repository, "review_event"),
        (lumen.storage.Repository, "workers"), (socket, "create_connection"), (socket.socket, "connect"),
    ):
        monkeypatch.setattr(owner, name, forbidden(name))
    before = snapshot(site)
    receipt = replays(site).run(draft.draft_id, 2, "film")
    assert snapshot(site) == before
    assert [path.name for path in (site.root / "out/rule-replays").iterdir()] == [f"{receipt.receipt_id}.json"]
    body = receipt.model_dump_json()
    assert str(site.root.name) not in body and "frames.jsonl" not in body


# ---------- Receipts ----------


def test_a_receipt_holds_until_something_changes(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9))
    draft = helmet(site)
    mine = replays(site)
    receipt = mine.run(draft.draft_id, 2, "film")
    assert mine.stale(receipt) == () and mine.receipts(draft.reference) == [receipt]
    assert (receipt.draft, receipt.draft_digest) == (draft.reference, draft.digest)
    assert receipt.result.rule_versions["possible_missing_ppe"] == "1.0"
    # The next recording of the same camera is no change.
    film(site.root, site.repository, "newer", 5, 15, bare_head(2, 3), started_at=START + timedelta(days=1),
         finished_at=START + timedelta(days=2))
    assert mine.stale(receipt) == ()
    other = replays(site, models=lambda config, roots: tuple(
        item.model_copy(update={"sha256": "b"}) for item in models(config, roots)))
    assert other.stale(receipt) == ("camera_or_models_changed",)

    path = site.root / "runs/film/frames.jsonl"
    kept = path.read_bytes()
    path.write_bytes(kept.replace(b"0.9", b"0.8", 1))
    assert mine.stale(receipt) == ("recording_changed",)
    path.write_bytes(kept)

    base = site.configs / "final_config.yaml"
    old = base.read_text(encoding="utf-8")
    base.write_text(old.replace("cooldown_s: 60.0", "cooldown_s: 61.0"), encoding="utf-8")
    assert mine.stale(receipt) == ("baseline_changed",)
    base.write_text(old, encoding="utf-8")
    assert mine.stale(receipt) == ()

    file = site.root / f"out/rule-replays/{receipt.receipt_id}.json"
    text_ = file.read_text(encoding="utf-8")
    file.write_text(text_.replace('"proposed": 1', '"proposed": 0'), encoding="utf-8")
    assert mine.receipt(receipt.receipt_id) is None and mine.stale(receipt) == ("receipt_unreadable",)
    file.write_text(text_, encoding="utf-8")

    drafts(site).save(draft.draft_id, 2, {PPE: {"cooldown_s": 61}})
    assert mine.stale(receipt) == ("draft_changed",)


def test_a_discarded_draft_has_no_valid_receipt(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9))
    draft = helmet(site)
    receipt = replays(site).run(draft.draft_id, 2, "film")
    drafts(site).discard(draft.draft_id)
    assert replays(site).stale(receipt) == ("draft_changed",)


def test_a_draft_that_is_not_possible_is_not_tried(site) -> None:  # noqa: F811
    from lumen.rule_builder.draft import Request

    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9))
    draft = helmet(site, requests=[Request(rule=ENTRY, machine_state="running")])
    with pytest.raises(ReplayRejected) as problem:
        replays(site).run(draft.draft_id, 2, "film")
    assert problem.value.code == "draft_not_possible"


def test_other_models_are_mentioned(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9), settings={
        "perception.phone_detection.model": "models/older.pt", "perception.ppe.confidence": 0.2},
        models=[*MODELS, ModelInfo(name="older.pt", backend="ultralytics")])
    limitations = tried(site, "film").result.limitations
    assert {"other_models", "other_detection_limits"} <= set(limitations)


def test_a_recording_without_a_real_time(site) -> None:  # noqa: F811
    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9), timestamp_source=TimestampSource.VIDEO_RELATIVE,
         timestamp_anchor=None)
    change_lines(site, "film", lambda lines: [later(line, timestamp=None, timestamp_source="video_relative") for line in lines])
    assert tried(site, "film").result.of(PPE).proposed == 1


# ---------- The page ----------


def show(token: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    at.switch_page("app_pages/rule_builder.py").run()
    assert not at.exception, at.exception
    return at


def test_an_engineer_tries_a_draft_on_the_page(site, staff, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(rule_drafts, "model_facts", models)
    film(site.root, site.repository, "film", 20, 15, bare_head(2, 9), events=[make_event(
        event_id="kept", run_id="film", event_type=PPE, zone_id=None, track_id=1, duration_s=9)])
    token = staff(Role.ENGINEER)
    draft = helmet(site)
    at = show(token)
    press(at, "Try this version")
    (receipt,) = replays(site).receipts(draft.reference)
    words = text(at)
    assert "Nobody labelled this recording completely" in words and "Other time" in words and "kept" in words
    assert "does not hold any more" not in words
    at.run()
    assert replays(site).receipts(draft.reference) == [receipt]
    press(at, "Open in Events & Review")
    assert at.session_state["event_selector"] == "kept"


def test_the_page_says_why_there_is_no_result(site, staff) -> None:  # noqa: F811
    token = staff(Role.ENGINEER)
    helmet(site)
    assert "no finished recording of this camera with stored detections" in text(show(token))
    film(site.root, site.repository, "film", 20, 15, lambda at: ([box("person")], [pose()]))
    at = show(token)
    press(at, "Try this version")
    assert "No result." in text(at) and "ever judged" in text(at)
