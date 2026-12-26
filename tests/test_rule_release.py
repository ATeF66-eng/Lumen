"""Releasing rules: only what was tried and approved, one winner, always a way back, and defaults that never change."""

from __future__ import annotations

import os
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, Thread
from types import SimpleNamespace

import pytest
import yaml

from lumen.auth.context import AuthorizationError
from lumen.auth.rbac import PERMISSION_BY_ID, Permission, Role
from lumen.config import EventsConfig, get_settings, load_config
from lumen.dashboard import rule_drafts, usb_camera
from lumen.dashboard.auth import get_dashboard_auth_service
from lumen.dashboard.pipeline_config import at_source_fps
from lumen.dashboard.rule_releases import (
    ReleaseRefused,
    authorized_rule_releases,
    release_of_run,
)
from lumen.dashboard.rule_replay import authorized_rule_replays
from lumen.dashboard.upload_runner import prepare_uploaded_config
from lumen.ingestion.usb_camera import CameraDevice
from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.rule_builder import release as releasing
from lumen.rule_builder.release import (
    Entry,
    ReleaseConflict,
    ReleasedRules,
    ReleaseLog,
    mandatory_problems,
    release_folder,
    rules_for_run,
)
from lumen.schemas import EventType
from tests.test_rule_builder import (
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
)
from tests.test_rule_replay import bare_head, film, show

# ruff: noqa: F811

ENGINEER, ADMIN = account(user="eng"), account(Role.ADMIN, user="boss")
SIZE = 1280, 720


@pytest.fixture
def plant(site, monkeypatch):
    """One long recording of the camera, and releases switched on."""
    monkeypatch.setenv("LUMEN_RULE_RELEASES", "true")
    get_settings.cache_clear()
    filmed(site, "long", 150, bare_head(2, 20, (40, 60)))
    return site


def filmed(site, name: str, seconds: float, content, **options) -> None:
    """Store a video of 5 pictures per second with the settings an upload really keeps for it."""
    film(site.root, site.repository, name, seconds, 5, content, **options)
    path = site.root / "runs" / name / "config.yaml"
    path.write_text(at_source_fps(load_config(path), 5).config_text, encoding="utf-8")


def replays(site, context=ENGINEER, **options):
    return authorized_rule_replays(context, site.repository, drafts=drafts(site, context, **options))


def releases(site, context=ADMIN, **options):
    mine = drafts(site, context, **options)
    return authorized_rule_releases(
        context, site.repository, drafts=mine, replays=authorized_rule_replays(context, site.repository, drafts=mine))


def proposed(site, changes=HELMET, *, run="long", who=ENGINEER, zones="welding.yaml"):
    draft = helmet(site, zones, changes=changes, mine=drafts(site, who))
    receipt = replays(site, who).run(draft.draft_id, draft.revision, run)
    return releases(site, who).propose(draft.draft_id, draft.revision, receipt.receipt_id, note="fewer messages")


def published(site, changes=HELMET, **options) -> Entry:
    proposal = proposed(site, changes, **options)
    boss = releases(site)
    boss.approve(proposal.proposal_id, "looks right")
    active = boss.active("cam01")
    return boss.publish(proposal.proposal_id, active.version if active else 0, "agreed in the meeting")


def installed(site, camera="cam01"):
    return usb_camera._bind_usb_camera(
        load_config(site.configs / "final_config.yaml"), CameraDevice("Camera", camera), SIZE)


def codes(problem) -> set[str]:
    return {item.code for item in problem.value.problems}


def defaults(site) -> dict:
    kept = {str(path): path.read_bytes() for path in site.configs.rglob("*") if path.is_file()}
    return {"files": kept, "code": EventsConfig().model_dump_json(), "runs": [
        run.manifest.model_dump_json() for run in site.repository.list_runs(limit=100)],
        "events": site.repository.list_events()[1]}


@pytest.fixture(autouse=True)
def _own_camera_id(monkeypatch):
    # A Windows camera gets its name from its address. Here it is simply the camera of the recordings.
    monkeypatch.setattr(CameraDevice, "camera_id", property(lambda self: self.identifier))


# ---------- The whole way ----------


def test_from_a_draft_to_the_next_run_and_nothing_installed_changes(plant) -> None:
    before = defaults(plant)
    proposal = proposed(plant)
    boss = releases(plant)
    (view,) = boss.proposals("cam01")
    assert (view.state, view.problems) == ("waiting", ())
    assert "Nobody would check for a missing vest any more." in view.lost
    assert {item.name for item in view.changes} == {"required_items", "persistence_s", "cooldown_s", "zones_only"}
    with pytest.raises(ReleaseRefused, match="not approved"):
        boss.publish(proposal.proposal_id, 0, "now")
    assert rules_for_run(installed(plant), SIZE).entry is None
    approval = boss.approve(proposal.proposal_id, "looks right")
    # Approved is not released.
    assert boss.active("cam01") is None and rules_for_run(installed(plant), SIZE).entry is None
    entry = boss.publish(proposal.proposal_id, 0, "agreed")
    assert (entry.version, entry.action, entry.previous) == (1, "published", None)
    assert (entry.author, entry.approved_by, entry.approved_at) == ("engineer:eng", "admin:boss", approval.at)
    assert (entry.draft, entry.receipt_id, entry.reason) == (proposal.draft, proposal.receipt_id, "agreed")
    base = installed(plant)
    found = rules_for_run(base, SIZE)
    events = found.loaded.config.events
    assert found.entry == entry and events.possible_missing_ppe.persistence_s == 5
    assert found.loaded.rule_release == entry.reference and found.loaded.config_hash != base.config_hash
    assert [item.name for item in found.loaded.zones.zones] == ["Welding Area"]
    # Everything that is no rule is the installed one: models, speed, evidence, output, camera.
    ours, theirs = found.loaded.config.model_dump(mode="json"), base.config.model_dump(mode="json")
    assert {name for name in ours if ours[name] != theirs[name]} == {"events", "context"}
    assert defaults(plant) == before
    assert boss.proposals("cam01")[0].state == "published"


def test_a_release_holds_rules_and_nothing_else(plant) -> None:
    published(plant)
    assert set(ReleasedRules.model_fields) == {
        "camera_id", "base_name", "width", "height", "events", "zones", "workstations", "telemetry"}
    # Nobody can slip in a recipient, a message, or a model.
    entry = releases(plant).active("cam01")
    for extra in ("telegram", "recipients", "severity", "model", "machine_control"):
        with pytest.raises(ValueError):
            ReleasedRules.model_validate({**entry.rules.model_dump(), extra: "x"})
        with pytest.raises(ValueError):
            EventsConfig.model_validate({**entry.rules.events, extra: "x"})


# ---------- One winner ----------


def test_two_releases_from_one_baseline_have_one_winner(plant) -> None:
    first = proposed(plant)
    second = proposed(plant, {PHONE: {"persistence_s": 4}}, who=account(user="other"))
    boss = releases(plant)
    for proposal in (first, second):
        boss.approve(proposal.proposal_id, "fine")
    start, results = Barrier(2), []

    def publish(proposal_id: str) -> None:
        mine = releases(plant)
        start.wait()
        try:
            results.append(mine.publish(proposal_id, 0, "me first"))
        except (ReleaseConflict, ReleaseRefused) as exc:
            results.append(exc)

    threads = [Thread(target=publish, args=(item.proposal_id,)) for item in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    won = [item for item in results if isinstance(item, Entry)]
    assert len(won) == 1 and [item.version for item in boss.history("cam01")] == [1]
    loser = second if won[0].proposal_id == first.proposal_id else first
    # It cannot be pushed through afterwards either. It has to be tried against the new rules.
    with pytest.raises(ReleaseConflict):
        boss.publish(loser.proposal_id, 0, "again")
    with pytest.raises(ReleaseRefused) as problem:
        boss.publish(loser.proposal_id, 1, "again")
    assert {"other_release", "baseline_changed"} <= codes(problem)


def test_many_writers_of_one_version(plant) -> None:
    entry = published(plant)
    log, start, results = ReleaseLog(release_folder(get_settings())), Barrier(8), []

    def add(number: int) -> None:
        following = entry.model_copy(update={
            "version": 2, "previous": 1, "previous_digest": entry.digest, "proposal_id": None, "reason": str(number)})
        start.wait()
        try:
            log.add(following)
            results.append(number)
        except ReleaseConflict:
            pass

    threads = [Thread(target=add, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 1 and log.active("cam01").reason == str(results[0])


def test_doing_it_twice_releases_once(plant) -> None:
    entry = published(plant)
    boss = releases(plant)
    assert boss.publish(entry.proposal_id, 0, "clicked again") == entry
    assert boss.publish(entry.proposal_id, 1, "and again") == entry and len(boss.history("cam01")) == 1
    with pytest.raises(ReleaseConflict, match="already"):
        boss.approve(entry.proposal_id, "x")
    with pytest.raises(ReleaseConflict, match="already released"):
        boss.refuse(entry.proposal_id, "x")


# ---------- Crashes ----------


@pytest.mark.parametrize("moment", ["writing", "naming"])
def test_a_crash_leaves_the_old_release(plant, monkeypatch, moment) -> None:
    first = published(plant)
    proposal = proposed(plant, {PPE: {**HELMET[PPE], "cooldown_s": 90}})
    boss = releases(plant)
    boss.approve(proposal.proposal_id, "fine")

    def crash(*_, **__):
        raise OSError("power cut")

    with monkeypatch.context() as patch:
        patch.setattr(releasing.os, "fsync" if moment == "writing" else "rename" if os.name == "nt" else "link", crash)
        with pytest.raises(OSError, match="power cut"):
            boss.publish(proposal.proposal_id, 1, "agreed")
    assert boss.active("cam01") == first and rules_for_run(installed(plant), SIZE).entry == first
    folder = release_folder(get_settings())
    assert not list(folder.rglob("*.tmp"))
    # A half-written file of a process that was killed is ignored.
    camera = next(path.parent for path in folder.glob("*/000001.json"))
    (camera / "abc.tmp").write_text("{", encoding="utf-8")
    entry = boss.publish(proposal.proposal_id, 1, "agreed")
    assert entry.version == 2 and rules_for_run(installed(plant), SIZE).entry == entry


def test_damaged_releases_never_stop_monitoring(plant) -> None:
    published(plant)
    folder = release_folder(get_settings())
    path = next(folder.glob("*/000001.json"))
    good = path.read_text(encoding="utf-8")
    base = installed(plant)
    for bad in ("{", good.replace("Welding Area", "Kitchen"), good.replace('"persistence_s": 5', '"persistence_s": 500')):
        path.write_text(bad, encoding="utf-8")
        found = rules_for_run(base, SIZE)
        assert found.loaded is base and found.entry is None and found.problem
        with pytest.raises(ReleaseConflict):
            releases(plant).active("cam01")
    path.write_text(good, encoding="utf-8")
    assert rules_for_run(base, SIZE).entry is not None
    path.rename(path.with_name("000002.json"))
    assert rules_for_run(base, SIZE).problem


# ---------- What stops a release ----------


def test_everything_is_checked_again_at_every_step(plant) -> None:
    proposal = proposed(plant)
    boss = releases(plant)
    boss.approve(proposal.proposal_id, "fine")

    def refused(**options) -> set[str]:
        with pytest.raises(ReleaseRefused) as problem:
            releases(plant, **options).publish(proposal.proposal_id, 0, "agreed")
        assert releases(plant).active("cam01") is None
        return codes(problem)

    gone = {"models": lambda config, roots: models(config, roots, missing=("ppe",))}
    assert {"camera_or_models_changed", "not_possible_now"} <= refused(**gone)
    weaker = {"models": lambda config, roots: models(config, roots, classes={"ppe": ("helmet", "vest", "no_vest")})}
    assert {"camera_or_models_changed", "not_possible_now"} <= refused(**weaker)
    frames = plant.root / "runs/long/frames.jsonl"
    kept = frames.read_bytes()
    frames.write_bytes(kept.replace(b"0.9", b"0.8", 1))
    assert "recording_changed" in refused()
    frames.write_bytes(kept)
    base = plant.configs / "final_config.yaml"
    old = base.read_text(encoding="utf-8")
    base.write_text(old.replace("threshold_s: 30.0", "threshold_s: 31.0"), encoding="utf-8")
    assert "baseline_changed" in refused()
    base.write_text(old, encoding="utf-8")
    # The camera sends larger pictures now.
    filmed(plant, "larger", 5, bare_head(1, 2), source_width=1920, source_height=1080,
         started_at=datetime(2026, 12, 1, tzinfo=UTC), finished_at=datetime(2026, 12, 2, tzinfo=UTC))
    assert {"camera_or_models_changed", "not_possible_now"} <= refused()


def test_a_newer_or_discarded_draft_is_not_released(plant) -> None:
    proposal = proposed(plant)
    boss, mine = releases(plant), drafts(plant, ENGINEER)
    boss.approve(proposal.proposal_id, "fine")
    draft_id = proposal.draft.partition("@")[0]
    mine.save(draft_id, 2, {PPE: {"cooldown_s": 61}})
    with pytest.raises(ReleaseRefused) as problem:
        boss.publish(proposal.proposal_id, 0, "agreed")
    assert "draft_changed" in codes(problem)
    other = proposed(plant)
    drafts(plant, ENGINEER).discard(other.draft.partition("@")[0])
    with pytest.raises(ReleaseRefused) as problem:
        boss.approve(other.proposal_id, "fine")
    assert "draft_changed" in codes(problem) and boss.active("cam01") is None


def test_a_weak_replay_is_not_enough(plant) -> None:
    filmed(plant, "short", 60, bare_head(2, 20))
    filmed(plant, "empty", 150, lambda at: ([], []))
    filmed(plant, "breaks", 150, bare_head(2, 20), skip=[(50, 70)])
    filmed(plant, "older", 150, bare_head(2, 20), settings={"perception.ppe.confidence": 0.2})
    for name, code in (("short", "too_short"), ("empty", "too_few_people"), ("breaks", "too_many_breaks"),
                       ("older", "other_detection_limits")):
        with pytest.raises(ReleaseRefused) as problem:
            proposed(plant, run=name)
        assert code in codes(problem)
    draft = helmet(plant, mine=drafts(plant, ENGINEER))
    part = replays(plant).run(draft.draft_id, 2, "long", end_s=130)
    with pytest.raises(ReleaseRefused) as problem:
        releases(plant, ENGINEER).propose(draft.draft_id, 2, part.receipt_id)
    assert codes(problem) == {"part_only"}
    # The receipt of another draft proves nothing for this one.
    other = helmet(plant, mine=drafts(plant, ENGINEER))
    with pytest.raises(ReleaseRefused) as problem:
        releases(plant, ENGINEER).propose(other.draft_id, 2, part.receipt_id)
    assert codes(problem) == {"other_receipt"}


def test_another_configuration_than_cameras_run(plant) -> None:
    data = (plant.configs / "final_config.yaml").read_bytes()
    (plant.configs / "mine.yaml").write_bytes(data)
    mine = drafts(plant, ENGINEER)
    draft = mine.new("x", "cam01", "mine.yaml", zones_name="welding.yaml")
    draft = mine.save(draft.draft_id, 1, HELMET)
    receipt = replays(plant).run(draft.draft_id, 2, "long")
    with pytest.raises(ReleaseRefused) as problem:
        releases(plant, ENGINEER).propose(draft.draft_id, 2, receipt.receipt_id)
    assert "not_the_running_configuration" in codes(problem)


def test_mandatory_rules_cannot_be_silenced(plant) -> None:
    for changes in ({PPE: {**HELMET[PPE], "persistence_s": 100}}, {PPE: {**HELMET[PPE], "cooldown_s": 80_000}},
                    {PHONE: {"min_wrist_visibility": 1.0}}):
        with pytest.raises(ReleaseRefused) as problem:
            proposed(plant, changes)
        assert codes(problem) == {"mandatory"}
    base = installed(plant).config.events
    off = base.model_copy(deep=True)
    off.required_rules, off.possible_missing_ppe.enabled = [PHONE], False
    assert mandatory_problems(base, off) and not mandatory_problems(base, base)
    # What becomes mandatory later wins over a release at the next start.
    entry = published(plant, {EventType.ZONE_ENTRY: {"enabled": False}})
    path = plant.configs / "final_config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "required_rules: [possible_phone_use", "required_rules: [zone_entry, possible_phone_use"), encoding="utf-8")
    found = rules_for_run(installed(plant), SIZE)
    assert found.entry is None and "Zone entry must run" in found.problem and entry.version == 1


def test_a_release_for_other_pictures_or_another_camera(plant) -> None:
    entry = published(plant)
    base = installed(plant)
    found = rules_for_run(base, (1920, 1080))
    assert found.loaded is base and "approved for pictures of 1280x720" in found.problem
    other = releasing.apply_release(base, entry.model_copy(update={
        "rules": entry.rules.model_copy(update={"camera_id": "cam02"})}), SIZE)
    assert other.loaded is base and "another camera" in other.problem


# ---------- Who ----------


def test_every_write_needs_its_right(plant) -> None:
    assert PERMISSION_BY_ID[Permission.RULES_PUBLISH].allowed_roles == {Role.ADMIN}
    proposal = proposed(plant)
    everybody = [account(role, user="eng") for role in (Role.VIEWER, Role.OPERATOR, Role.ENGINEER)]
    for who in everybody:
        mine = releases(plant, who)
        for action in (
            lambda mine=mine: mine.approve(proposal.proposal_id, "x"), lambda mine=mine: mine.refuse(proposal.proposal_id, "x"),
            lambda mine=mine: mine.publish(proposal.proposal_id, 0, "x"), lambda mine=mine: mine.roll_back("cam01", 0, 1, "x"),
        ):
            with pytest.raises(AuthorizationError):
                action()
    draft_id = proposal.draft.partition("@")[0]
    for who in (everybody[0], everybody[1], account(user="stranger"), ADMIN):
        with pytest.raises(AuthorizationError):
            releases(plant, who).propose(draft_id, 2, proposal.receipt_id)
    for role in (Role.GUEST, Role.REVIEWER):
        with pytest.raises(AuthorizationError):
            releases(plant, account(role))
    limited = account(Role.REVIEWER, "other", extra=[
        Permission.ZONES_READ, Permission.RULES_DRAFT, Permission.RULES_PUBLISH])
    mine = releases(plant, limited)
    assert mine.history("cam01") == [] and mine.proposals("cam01") == []
    with pytest.raises(ReleaseRefused, match="no such proposal"):
        mine.approve(proposal.proposal_id, "x")
    with pytest.raises(AuthorizationError):
        mine.roll_back("cam01", 0, 1, "x")
    assert not list(release_folder(get_settings()).glob("*/000001.json"))


def test_the_public_demo_releases_nothing(plant, monkeypatch) -> None:
    published(plant)
    base = installed(plant)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    with pytest.raises(AuthorizationError):
        releases(plant)
    assert rules_for_run(base, SIZE).loaded is base


def test_a_refusal_also_ends_an_approval(plant) -> None:
    proposal = proposed(plant)
    boss = releases(plant)
    for empty in ("", "   "):
        with pytest.raises(ReleaseRefused, match="Say why"):
            boss.approve(proposal.proposal_id, empty)
    boss.approve(proposal.proposal_id, "fine")
    with pytest.raises(ReleaseConflict, match="already decided"):
        boss.approve(proposal.proposal_id, "me too")
    boss.refuse(proposal.proposal_id, "changed our mind")
    for action in (lambda: boss.publish(proposal.proposal_id, 0, "x"), lambda: boss.approve(proposal.proposal_id, "x")):
        with pytest.raises(ReleaseRefused, match="was refused"):
            action()
    (view,) = boss.proposals("cam01")
    assert view.state == "refused" and view.refusal.reason == "changed our mind"
    with pytest.raises(ReleaseRefused, match="no such proposal"):
        boss.approve("../../x", "x")


# ---------- Runs ----------


def test_a_running_camera_keeps_its_rules_until_it_starts_again(plant, monkeypatch) -> None:
    first = published(plant)
    base = load_config(plant.configs / "final_config.yaml")
    used, later = [], []

    class Capture:
        def __init__(self, *_): ...
        def __enter__(self): return self
        def __exit__(self, *_): ...

    monkeypatch.setattr(usb_camera, "UsbCapture", Capture)
    monkeypatch.setattr(usb_camera.CameraRun, "_warm", lambda self: None)
    monkeypatch.setattr(usb_camera, "wait_for_live_reader", lambda *_, **__: SimpleNamespace(
        max_duration_s=None, started_at=datetime.now(UTC), metadata=SimpleNamespace(width=1280, height=720)))
    run = usb_camera.CameraRun(lambda: None)
    run._warm_models = Future()
    run._warm_models.set_result((base, SimpleNamespace(person=None, pose=None, phone=None, ppe=None)))

    def record(**options):
        used.append(options["loaded_config"])
        if len(used) == 1:
            later.append(published(plant, {PPE: {**HELMET[PPE], "cooldown_s": 90}}))
        if len(used) in (3, 4):
            run.stop()
        return SimpleNamespace(processed_frames=1, event_count=0)

    monkeypatch.setattr(usb_camera, "run_ingestion", record)
    for _ in range(2):
        run.start(CameraDevice("Camera", "cam01"))
        run._worker.join(timeout=60)
        assert not run.running
    assert later[0].version == 2 and len(used) == 4
    assert [item.rule_release.version for item in used] == [1, 1, 1, 2]
    assert used[0] is used[2] and used[0].rule_release.digest == first.digest
    assert used[3].config.events.possible_missing_ppe.cooldown_s == 90
    # A release that cannot be used is said, and the camera runs with the installed rules.
    monkeypatch.setattr(usb_camera, "wait_for_live_reader", lambda *_, **__: SimpleNamespace(
        max_duration_s=None, started_at=datetime.now(UTC), metadata=SimpleNamespace(width=640, height=480)))
    monkeypatch.setattr(usb_camera, "run_ingestion", lambda **options: (used.append(options["loaded_config"]), run.stop(),
                        SimpleNamespace(processed_frames=1, event_count=0))[-1])
    run.start(CameraDevice("Camera", "cam01"))
    run._worker.join(timeout=60)
    assert used[-1].rule_release is None and "approved for pictures of 1280x720" in run.status


def test_a_recording_knows_its_release(plant, synthetic_video, config_payload) -> None:
    """The real pipeline writes which release it used, and says nothing when there was none."""
    config_payload["camera"]["id"] = "cam01"
    config_payload["output"]["write_db"] = True
    path = plant.root / "small.yaml"
    path.write_text(yaml.safe_dump(config_payload))
    loaded = load_config(path)
    entry = published(plant)

    def analyzed(name: str, settings):
        run_ingestion(
            video_path=synthetic_video, camera_id="cam01", loaded_config=settings, output_dir=plant.root / name, run_id=name,
            detector=FakeDetector(), tracker=FakeTracker(), probe_container=False, repository=plant.repository)
        return plant.repository.get_run(name)

    from dataclasses import replace
    with_release = analyzed("with", replace(loaded, rule_release=entry.reference))
    assert release_of_run(with_release) == {"camera_id": "cam01", "version": 1, "digest": entry.digest}
    without = analyzed("without", loaded)
    assert release_of_run(without) is None and "rule_release" not in without.manifest.outputs
    assert not (plant.root / "without/rule_release.json").exists()


def test_uploads_use_the_release_of_their_camera(plant) -> None:
    published(plant)
    path = plant.configs / "final_config.yaml"
    for name in ("models/person_yolo11s_v2.pt", "models/fpi_phone_yolo11s_v7.pt", "models/ppe_yolo11s.pt", "models/yolo11s.pt",
                 "yolo11n-pose.pt"):
        file = plant.root / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"x")
    options = {"repo_root": plant.root, "camera_id": "cam01", "video_resolution": SIZE}
    loaded, notes = prepare_uploaded_config(path, video_fps=30, **options)
    assert loaded.rule_release.version == 1 and loaded.config.events.possible_missing_ppe.persistence_s == 5
    assert [item.id for item in loaded.zones.zones] == ["weld"] and any("release 1" in note for note in notes)
    # A slow video scales the released numbers of pictures too.
    slow, _ = prepare_uploaded_config(path, video_fps=5, **options)
    assert slow.config.events.zone_entry.debounce_frames == 3 and slow.rule_release.version == 1
    # Whoever chooses other zones, another camera, or another size decides that.
    for change in ({"zones_choice": "__none__"}, {"camera_id": "cam09"}, {"video_resolution": (640, 480)}):
        other, _ = prepare_uploaded_config(path, video_fps=30, **{**options, **change})
        assert other.rule_release is None and other.config.events.possible_missing_ppe.persistence_s == 2


# ---------- Switched off, and old installations ----------


def test_switched_off_means_exactly_as_before(plant, monkeypatch) -> None:
    published(plant)
    base = installed(plant)
    monkeypatch.delenv("LUMEN_RULE_RELEASES")
    get_settings.cache_clear()
    assert get_settings().rule_releases is False
    found = rules_for_run(base, SIZE)
    assert found.loaded is base and (found.entry, found.problem) == (None, None)


def test_an_old_installation_needs_nothing(site, monkeypatch) -> None:
    base = installed(site)
    for value in ("false", "true"):
        monkeypatch.setenv("LUMEN_RULE_RELEASES", value)
        get_settings.cache_clear()
        found = rules_for_run(base, SIZE)
        assert found.loaded is base and found.problem is None
    assert not release_folder(get_settings()).exists()
    assert releases(site).history("cam01") == [] and releases(site).proposals("cam01") == []


# ---------- The way back ----------


def test_going_back_is_a_new_release(plant) -> None:
    first = published(plant)
    second = published(plant, {PPE: {**HELMET[PPE], "cooldown_s": 90}})
    assert (second.previous, second.previous_digest) == (1, first.digest)
    boss, before = releases(plant), defaults(plant)
    for bad, words in ((2, "already active"), (9, "no rules")):
        with pytest.raises(ReleaseRefused, match=words):
            boss.roll_back("cam01", bad, 2, "x")
    with pytest.raises(ReleaseRefused, match="Say why"):
        boss.roll_back("cam01", 1, 2, " ")
    with pytest.raises(ReleaseConflict):
        boss.roll_back("cam01", 1, 1, "did not look")
    back = boss.roll_back("cam01", 1, 2, "too quiet")
    assert (back.version, back.action, back.restores, back.rules) == (3, "rolled_back", 1, first.rules)
    assert (back.by, back.reason) == ("admin:boss", "too quiet")
    assert rules_for_run(installed(plant), SIZE).loaded.config.events.possible_missing_ppe.cooldown_s == 60
    none = boss.roll_back("cam01", 0, 3, "start over")
    base = installed(plant)
    assert (none.action, none.rules) == ("installed_rules", None) and rules_for_run(base, SIZE).loaded is base
    # Nothing was forgotten on the way.
    assert [item.version for item in boss.history("cam01")] == [1, 2, 3, 4]
    assert boss.history("cam01")[:2] == [first, second] and defaults(plant) == before
    again = boss.roll_back("cam01", 2, 4, "better after all")
    assert again.rules == second.rules


def test_an_old_release_must_still_be_possible(plant) -> None:
    published(plant)
    second = published(plant, {PHONE: {"persistence_s": 4}, PPE: {"required_items": ["vest"]}})
    weaker = releases(plant, models=lambda config, roots: models(config, roots, classes={"ppe": ("helmet", "vest", "no_vest")}))
    with pytest.raises(ReleaseRefused) as problem:
        weaker.roll_back("cam01", 1, 2, "too quiet")
    assert codes(problem) == {"cannot_be_used"} and "no_helmet" in str(problem.value)
    gone = releases(plant, models=lambda config, roots: models(config, roots, missing=("pose",)))
    with pytest.raises(ReleaseRefused, match="pose.pt"):
        gone.roll_back("cam01", 1, 2, "too quiet")
    # The installed rules are always possible.
    assert releases(plant).active("cam01") == second and gone.roll_back("cam01", 0, 2, "stop").version == 3


def test_a_draft_is_compared_with_the_active_release(plant) -> None:
    entry = published(plant)
    draft = helmet(plant, mine=drafts(plant, ENGINEER))
    receipt = replays(plant).run(draft.draft_id, 2, "long")
    assert (receipt.baseline, receipt.baseline_digest) == ("release 1", entry.digest)
    helmets = receipt.result.of(PPE)
    assert helmets.baseline == helmets.unchanged == helmets.proposed > 0
    releases(plant).roll_back("cam01", 0, 1, "x")
    assert replays(plant).stale(receipt) == ("baseline_changed",)


def test_the_files_of_a_release_load_like_the_run(plant) -> None:
    published(plant)
    loaded = rules_for_run(installed(plant), SIZE).loaded
    path = plant.root / "again.yaml"
    path.write_text(loaded.config_text, encoding="utf-8")
    assert "Released rules 1" in loaded.config_text.splitlines()[0]
    assert load_config(path).config_hash == loaded.config_hash


def test_guests_and_other_programs_do_not_read_releases() -> None:
    root = Path(__file__).resolve().parents[1] / "src/lumen"
    users = {path.relative_to(root).as_posix() for path in root.rglob("*.py")
             if "rules_for_run" in path.read_text(encoding="utf-8")}
    assert users == {"rule_builder/release.py", "dashboard/usb_camera.py", "dashboard/upload_runner.py"}


# ---------- The page ----------


def test_the_way_through_the_page(plant, staff, monkeypatch) -> None:
    monkeypatch.setattr(rule_drafts, "model_facts", models)
    monkeypatch.setattr(rule_drafts.authorized_rule_drafts, "__kwdefaults__", {
        **rule_drafts.authorized_rule_drafts.__kwdefaults__, "models": models})
    engineer = staff(Role.ENGINEER)
    owner = get_dashboard_auth_service().validate_session_token(engineer)
    helmet(plant, mine=drafts(plant, owner))
    at = show(engineer)
    assert "Try this version on a recording first" in text(at)
    press(at, "Try this version")
    press(at, "Ask for release")
    assert "An administrator can decide now" in text(at)
    labels = {item.label for item in at.button}
    assert not labels & {"Approve", "Release", "Refuse", "Go back"}

    service = get_dashboard_auth_service()
    boss = show(service.authenticate_password(identifier="admin", password="A long password for tests only").token)
    assert "Nobody would check for a missing vest any more." in text(boss)
    press(boss, "Approve")
    assert "Say why" in text(boss) and releases(plant).active("cam01") is None
    (view,) = releases(plant).proposals("cam01")
    key = f"rule_release_reason_{view.proposal.proposal_id}"
    boss.text_input(key=key).input("looks right").run()
    press(boss, "Approve")
    assert "It is not released yet" in text(boss)
    boss.text_input(key=key).input("agreed").run()
    press(boss, "Release")
    entry = releases(plant).active("cam01")
    assert entry.version == 1 and "used from the next start" in text(boss) and "release 1" in text(boss)
    boss.run()
    assert len(releases(plant).history("cam01")) == 1
    boss.text_input(key="rule_release_back_reason_1").input("too quiet").run()
    press(boss, "Go back")
    assert releases(plant).active("cam01").action == "installed_rules"
    actions = {item.action for item in service.audit.list_events(limit=100)}
    assert {"rule_release.proposed", "rule_release.approved", "rule_release.published", "rule_release.rolled_back"} <= actions


def test_the_page_says_when_releases_are_off(plant, staff, monkeypatch) -> None:
    published(plant)
    monkeypatch.setenv("LUMEN_RULE_RELEASES", "false")
    get_settings.cache_clear()
    assert "Releases are switched off on this computer" in text(show(staff(Role.ENGINEER)))
