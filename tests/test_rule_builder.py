"""Rule drafts: nothing lost, nothing pretended, nobody else's changed, and nothing that runs is touched."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier, Thread

import pytest
import yaml
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission, Role, permissions_for_role
from lumen.auth.service import AuthService
from lumen.config import EventsConfig, get_settings, load_config
from lumen.dashboard import rule_drafts
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.rule_drafts import authorized_rule_drafts
from lumen.dashboard.runtime import _open_repository
from lumen.events.factory import construct_rules
from lumen.rule_builder import check as checking
from lumen.rule_builder.check import ModelFacts, as_problems, check, preview
from lumen.rule_builder.draft import (
    FORM,
    DraftError,
    Request,
    compare,
    edit,
    event_differences,
    kept_fields,
    limits_of,
)
from lumen.rule_builder.store import DraftConflict, DraftStore
from lumen.schemas import EventType, MachineTelemetryFile, ModelInfo, TimestampSource
from lumen.storage import Repository
from tests.helpers import make_manifest

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
REAL = Path(__file__).resolve().parents[1] / "configs"
PPE, PHONE, STILL = EventType.POSSIBLE_MISSING_PPE, EventType.POSSIBLE_PHONE_USE, EventType.INACTIVITY_CANDIDATE
ENTRY, AWAY = EventType.ZONE_ENTRY, EventType.UNEXPECTED_ABSENCE
NOW = datetime(2026, 11, 2, 10, tzinfo=UTC)
CLASSES = {
    "person": ("person",), "pose": ("person",), "phone": ("phone",), "ppe": ("helmet", "no_helmet", "vest", "no_vest"),
    "person_check": ("person",)}
HELMET = {PPE: {"required_items": ["helmet"], "persistence_s": 5, "cooldown_s": 60, "zones_only": True}}


def account(role=Role.ENGINEER, *cameras, user="u", extra=()) -> AuthContext:
    return AuthContext(
        user_id=user, username=user, display_name=user.upper(), role=role,
        permissions=permissions_for_role(role) | set(extra), auth_method="session", actor_label=f"{role.value}:{user}",
        camera_grants=frozenset(cameras))


def zone(zone_id: str, name: str, *, kind="work_area", size=(1280, 720), camera="cam01") -> dict:
    return {"id": zone_id, "name": name, "camera_id": camera, "resolution": list(size), "kind": kind,
            "polygon": [[10, 10], [size[0] - 10, 10], [size[0] - 10, size[1] - 10]]}


def zones_file(*zones: dict, size=(1280, 720), camera="cam01") -> str:
    return yaml.safe_dump({"schema_version": "1.3", "camera_id": camera, "resolution": list(size), "zones": list(zones)})


def models(config, roots, *, missing=(), classes=None):
    return tuple(ModelFacts(step=step, name=f"{step}.pt", found=step not in missing, sha256="a", classes=(
        {**CLASSES, **(classes or {})}[step])) for step in CLASSES)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """An installation of its own with the real safety configuration, one camera, and one recording."""
    url = f"sqlite:///{(tmp_path / 'site.db').as_posix()}"
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_USB_MODEL_ROOT": str(tmp_path), "LUMEN_AUTH_ENABLED": "1",
        "LUMEN_AUTH_SECRET": "rule-builder-signing-value-0001-abcdefgh",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        get_settings.cache_clear()
        _open_repository.clear()
        clear_auth_context_cache()

    fresh()
    configs = tmp_path / "configs"
    for folder in ("zones", "workstations"):
        (configs / folder).mkdir(parents=True)
    shutil.copy(REAL / "final_config.yaml", configs)
    (configs / "zones/welding.yaml").write_text(zones_file(zone("weld", "Welding Area")))
    (configs / "zones/two.yaml").write_text(zones_file(
        zone("weld", "Welding Area"), zone("gate", "Gate"), zone("press", "Press", kind="restricted")))
    (configs / "zones/large.yaml").write_text(zones_file(zone("weld", "Welding Area", size=(1920, 1080)), size=(1920, 1080)))
    (configs / "zones/other.yaml").write_text(zones_file(zone("weld", "Welding Area", camera="secret"), camera="secret"))
    (configs / "workstations/bench.yaml").write_text(yaml.safe_dump({
        "id": "bench", "name": "Bench", "camera_id": "cam01", "zone_ids": ["weld"], "expected_occupancy": [
            {"days": ["mon"], "start_time": "06:00", "end_time": "18:00", "timezone": "UTC"}]}))
    monkeypatch.setattr(rule_drafts, "_ROOT", tmp_path)
    repository = Repository.from_url(url)
    repository.initialize()
    run(repository, tmp_path)
    tmp = type("Site", (), {"root": tmp_path, "repository": repository, "configs": configs})()
    yield tmp
    repository.dispose()
    fresh()


def run(repository, root: Path, camera="cam01", **changes) -> None:
    manifest = make_manifest(run_id=changes.pop("run_id", f"run-{camera}"), camera_id=camera, recorded_ml=True).model_copy(
        update={"source_width": 1280, "source_height": 720, "source_fps": 30.0, "video_path": "live://camera/x", **changes})
    repository.save_run(manifest, root / "runs" / manifest.run_id, events=[])


def drafts(site, context=None, **options):
    options.setdefault("models", models)
    return authorized_rule_drafts(context or account(), site.repository, configs=site.configs, **options)


def helmet(site, zones="welding.yaml", stations=(), changes=HELMET, requests=(), mine=None):
    mine = mine or drafts(site)
    first = mine.new("Welding helmet", "cam01", "final_config.yaml", zones_name=zones, workstation_names=stations)
    return mine.save(first.draft_id, 1, changes, requests=requests)


def codes(summary) -> set[str]:
    return {item.code for item in as_problems(summary)}


# ---------- The form and the configuration ----------


def test_every_setting_is_either_in_the_form_or_shown_as_kept() -> None:
    assert set(FORM) == set(EventType)
    for rule in FORM:
        model = type(getattr(EventsConfig(), rule.value))
        assert {*FORM[rule], *kept_fields(rule), "enabled"} == set(model.model_fields)
    # The check for a clearly seen missing item is not something to switch off by the way.
    assert "require_explicit_negative" in kept_fields(PPE)
    assert (limits_of(PPE, "persistence_s").low, limits_of(PPE, "persistence_s").above) == (0, True)
    assert limits_of(PPE, "min_confidence").high == 1


def test_an_imported_configuration_loses_nothing(site) -> None:
    source = yaml.safe_load((site.configs / "final_config.yaml").read_text(encoding="utf-8"))
    source["events"]["possible_phone_use"]["hysteresis_frames"] = 7
    source["evidence"]["training_frames"] = 5
    source["context"] = {"zones_file": "zones/two.yaml", "workstation_files": ["workstations/bench.yaml"]}
    (site.configs / "mine.yaml").write_text(yaml.safe_dump(source), encoding="utf-8")
    original = load_config(site.configs / "mine.yaml")
    mine = drafts(site)
    draft = mine.imported("Copy", "mine.yaml")
    again = mine.load(draft.draft_id).content.loaded()
    assert again.config_hash == original.config_hash and again.config == original.config
    assert (again.zones, again.workstations) == (original.zones, original.workstations)
    # Changing one thing changes one thing.
    changed = mine.save(draft.draft_id, 1, {PHONE: {"persistence_s": 4}}).content.loaded().config
    before, after = original.config.model_dump(mode="json"), changed.model_dump(mode="json")
    assert after["events"]["possible_phone_use"].pop("persistence_s") == 4
    before["events"]["possible_phone_use"].pop("persistence_s")
    assert before == after and changed.events.required_rules == [PHONE, PPE]
    # The text can be loaded again by the engine's own loader.
    path = site.configs / "exported.yaml"
    path.write_text(mine.yaml_text(mine.load(draft.draft_id, 1)), encoding="utf-8")
    assert load_config(path).config_hash == original.config_hash


@pytest.mark.parametrize("path", sorted(REAL.glob("*.yaml")), ids=lambda path: path.name)
def test_every_configuration_of_the_project_survives(path, site) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "perception" not in data:
        pytest.skip("not a configuration")
    loaded = load_config(path)
    from lumen.rule_builder.draft import start
    content = start(
        loaded, path.name, name="x", camera_id=loaded.config.camera.id, zones=loaded.zones,
        zones_file=loaded.config.context.zones_file, workstations=loaded.workstations,
        workstation_files=loaded.config.context.workstation_files)
    assert content.loaded().config_hash == loaded.config_hash


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), 1e9, "soon", None])
def test_impossible_times_are_refused_and_nothing_is_saved(site, value) -> None:
    mine = drafts(site)
    draft = mine.new("x", "cam01", "final_config.yaml", zones_name="welding.yaml")
    with pytest.raises(DraftError) as problem:
        mine.save(draft.draft_id, 1, {PPE: {"persistence_s": value}})
    assert problem.value.problems[0].rule is PPE and "Seen for" in str(problem.value)
    assert mine.revisions(draft.draft_id) == [1]


def test_only_form_fields_can_change(site) -> None:
    content = drafts(site).new("x", "cam01", "final_config.yaml").content
    for changes in ({PPE: {"require_explicit_negative": False}}, {PHONE: {"upper_body_min_fraction": 0}},
                    {ENTRY: {"severity": "high"}}):
        with pytest.raises(DraftError, match="cannot be changed here"):
            edit(content, changes)
    # The configuration demands this rule.
    with pytest.raises(DraftError, match="disabled rules"):
        edit(content, {PPE: {"enabled": False}})
    with pytest.raises(DraftError, match="Items to check"):
        edit(content, {PPE: {"required_items": []}})
    with pytest.raises(ValidationError):
        Request.model_validate({"rule": "zone_entry", "expression": "1 == 1"})


# ---------- What the engine would do ----------


def test_the_helmet_draft_is_possible(site) -> None:
    mine = drafts(site)
    draft = helmet(site, requests=[Request(rule=PPE, zone_ids=("weld",))], mine=mine)
    revision, summary = mine.check(draft.draft_id)
    assert summary.state == "ready" and codes(summary) == {"missing_context"}
    found = summary.of(PPE)
    assert (found.state, found.targets, found.required) == ("ready", ("helmet in Welding Area",), True)
    assert (summary.draft, summary.draft_digest) == (revision.reference, revision.digest)
    assert (summary.effective_fps, summary.camera.width, summary.camera.height) == (15, 1280, 720)
    words = preview(revision.content.loaded(), summary)[PPE]
    assert words == (
        'When the model clearly sees that a person inside zone "Welding Area" has no helmet for 5 seconds. '
        "The same person gives no new one for 60 seconds after it ended.")
    # Nobody asked about vests any more, and that is said.
    changes = {item.name: (item.before, item.after) for item in mine.changes(revision)}
    assert changes["required_items"] == (["helmet", "vest"], ["helmet"])
    assert changes["persistence_s"] == (2.0, 5.0) and changes["cooldown_s"] == (30.0, 60.0)


def test_the_engine_builds_exactly_this_rule(site) -> None:
    revision = helmet(site)
    loaded = revision.content.loaded()
    from lumen.events.coverage import resolve_run_scope
    caps = checking.capabilities_of(loaded.config, models(None, None))
    scope = resolve_run_scope(loaded, (1280, 720), TimestampSource.CLI, caps)
    rule = next(item for item in construct_rules(config=loaded.config.events, scope=scope, fps=15) if item.rule_id == PPE)
    assert rule._policy.debounce_frames == 76 and rule._policy.cooldown_s == 60
    assert rule._config.require_explicit_negative and rule._config.required_items == ["helmet"]


@pytest.mark.parametrize("rule", [PPE, PHONE, ENTRY, AWAY, EventType.RESTRICTED_ZONE_ENTRY])
def test_a_running_machine_is_no_condition_for_other_rules(site, rule) -> None:
    mine = drafts(site)
    draft = helmet(site, requests=[Request(rule=rule, machine_state="running")], mine=mine)
    summary = mine.check(draft.draft_id)[1]
    assert summary.state == "blocked" and summary.of(rule).state == "blocked"
    assert "machine_state_unsupported" in {item.code for item in summary.of(rule).problems}


def with_states(revision, *states):
    content = revision.content.model_copy(update={"telemetry": MachineTelemetryFile.model_validate({"states": [
        {"workstation_id": station, "state": state, "timestamp": (NOW - timedelta(minutes=age)).isoformat()}
        for station, state, age in states]})})
    return revision.model_copy(update={"content": content})


def test_machine_states_must_be_there_and_fresh(site) -> None:
    mine = drafts(site)
    draft = helmet(site, stations=["bench.yaml"], requests=[Request(rule=STILL, machine_state="running")], mine=mine)
    facts = mine.camera_facts("cam01")

    def result(*states):
        revision = with_states(draft, *states)
        return check(revision, revision.content.loaded(), facts, models(None, None), NOW)

    assert result(("bench", "running", 1)).state == "ready"
    assert "telemetry_missing" in codes(result()) and "telemetry_missing" in codes(result(("other", "running", 1)))
    stale = result(("bench", "running", 16))
    assert stale.state == "blocked" and "telemetry_stale" in codes(stale)
    # Without the wish an old state is no reason to stop, but the engine never forgets it.
    draft = mine.save(draft.draft_id, 2, {}, requests=[])
    old = result(("bench", "idle", 600))
    assert old.state == "ready" and "would stay silent" in old.of(STILL).notes[0]


def test_zones_that_are_missing_or_drawn_for_another_size(site) -> None:
    mine = drafts(site)
    with pytest.raises(DraftError, match="no zones file"):
        mine.new("x", "cam01", "final_config.yaml", zones_name="other.yaml")
    with pytest.raises(DraftError, match="no zones file"):
        mine.new("x", "cam01", "final_config.yaml", zones_name="../final_config.yaml")
    with pytest.raises(DraftError, match="needs zones"):
        mine.new("x", "cam01", "final_config.yaml", workstation_names=["bench.yaml"])
    none = mine.check(helmet(site, zones=None, mine=mine).draft_id)[1]
    assert none.state == "blocked" and none.of(PPE).state == "blocked"
    large = mine.check(helmet(site, zones="large.yaml", mine=mine).draft_id)[1]
    assert large.state == "blocked"
    assert "1920x1080 does not match native video 1280x720" in large.of(PPE).problems[0].text
    gone = mine.check(helmet(site, requests=[Request(rule=PPE, zone_ids=("roof",))], mine=mine).draft_id)[1]
    assert "zone_missing" in codes(gone) and gone.state == "blocked"


def test_a_choice_of_zones_the_engine_cannot_make_is_blocked(site) -> None:
    mine = drafts(site)

    def state(rule, zones, changes=HELMET, file="two.yaml"):
        return mine.check(helmet(site, file, changes=changes, requests=[Request(rule=rule, zone_ids=zones)], mine=mine).draft_id)[1]

    only = state(PPE, ("weld",))
    assert only.state == "blocked" and "would watch gate, press, weld" in only.of(PPE).problems[-1].text
    assert state(PPE, ("weld", "gate", "press")).state == "ready"
    assert "zone_choice_unsupported" in codes(state(PHONE, ("weld",)))
    everywhere = state(PPE, ("weld",), {PPE: {"required_items": ["helmet"]}}, "welding.yaml")
    assert "zone_choice_unsupported" in codes(everywhere)
    # Restricted zones have their own rule.
    assert state(ENTRY, ("weld", "gate")).state == "ready" and state(ENTRY, ("weld", "press")).state == "blocked"


def test_one_rule_cannot_be_asked_for_twice(site) -> None:
    mine = drafts(site)
    one, other = Request(rule=PPE, zone_ids=("weld",)), Request(rule=PPE)
    assert "duplicate_rule" in codes(mine.check(helmet(site, requests=[one, one], mine=mine).draft_id)[1])
    twice = mine.check(helmet(site, requests=[one, other], mine=mine).draft_id)[1]
    assert "conflicting_rule" in codes(twice) and twice.state == "blocked"


def test_missing_files_and_classes(site) -> None:
    def result(**options):
        mine = drafts(site, models=lambda config, roots: models(config, roots, **options))
        return mine.check(helmet(site, mine=mine).draft_id)[1]

    gone = result(missing=("ppe",))
    assert gone.state == "blocked" and gone.of(PPE).state == "blocked" and "model_missing" in codes(gone)
    weak = result(classes={"ppe": ("helmet", "vest", "no_vest")})
    assert weak.state == "blocked" and "no_helmet" in weak.of(PPE).problems[0].text
    assert result(classes={"ppe": None}).state == "ready"
    assert result(missing=("pose",)).of(PHONE).state == "blocked"
    assert result(missing=("person",)).of(ENTRY).state == "missing"


def test_the_real_reader_finds_a_missing_file(site) -> None:
    config = load_config(site.configs / "final_config.yaml").config
    facts = rule_drafts.model_facts(config, (site.root,))
    assert {item.step for item in facts} == set(CLASSES) and not any(item.found for item in facts)
    (site.root / "models").mkdir()
    (site.root / config.perception.ppe.model).write_bytes(b"no model")
    found = next(item for item in rule_drafts.model_facts(config, (site.root,)) if item.step == "ppe")
    assert found.found and found.classes is None and len(found.sha256) == 64


def test_a_camera_nobody_recorded_is_not_called_ready(site) -> None:
    (site.configs / "zones/new.yaml").write_text(zones_file(zone("weld", "Welding Area", camera="new"), camera="new"))
    mine = drafts(site)
    draft = mine.new("x", "new", "final_config.yaml", zones_name="new.yaml")
    summary = mine.check(draft.draft_id)[1]
    assert summary.state == "missing" and "picture_size_unknown" in codes(summary) and summary.effective_fps is None
    # Demonstrations say nothing about a camera.
    run(site.repository, site.root, "new", models=[ModelInfo(name="x", backend="fake")])
    assert mine.check(draft.draft_id)[1].camera.width is None


def test_facts_are_the_same_until_something_matters(site) -> None:
    mine = drafts(site)
    draft = helmet(site, mine=mine)
    before = mine.check(draft.draft_id)[1]
    run(site.repository, site.root, run_id="next", started_at=datetime(2026, 6, 1, tzinfo=UTC),
        finished_at=datetime(2026, 6, 2, tzinfo=UTC))
    after = mine.check(draft.draft_id)[1]
    assert after.camera.run_id == "next" and after.facts_digest == before.facts_digest
    other = drafts(site, models=lambda config, roots: models(config, roots, classes={"ppe": ("helmet", "no_helmet")}))
    assert other.check(draft.draft_id)[1].facts_digest != before.facts_digest


def test_a_slow_recording_scales_pictures_like_a_run_would(site) -> None:
    run(site.repository, site.root, run_id="late", video_path="a.mp4", source_fps=5.0,
        started_at=datetime(2026, 6, 1, tzinfo=UTC), finished_at=datetime(2026, 6, 2, tzinfo=UTC),
        timestamp_source=TimestampSource.VIDEO_RELATIVE, timestamp_anchor=None)
    mine = drafts(site)
    draft = helmet(site, stations=["bench.yaml"], mine=mine)
    summary = mine.check(draft.draft_id)[1]
    prepared = mine.prepared(draft.content, summary.camera).config.events
    assert summary.effective_fps == 5 and prepared.zone_entry.debounce_frames == 3
    assert draft.content.events.zone_entry.debounce_frames == 9
    # A recording without a real time cannot say when somebody should be there.
    assert summary.of(AWAY).state == "missing" and summary.of(AWAY).problems[0].code == "untrusted_clock"


def test_settings_slipped_in_from_outside_are_noticed(site) -> None:
    mine = drafts(site)
    draft = helmet(site, mine=mine)
    config = json.loads(json.dumps(draft.content.config))
    config["events"]["possible_missing_ppe"]["require_explicit_negative"] = False
    config["perception"]["ppe"]["confidence"] = 0.01
    odd = draft.model_copy(update={"content": draft.content.model_copy(update={"config": config})})
    summary = check(odd, odd.content.loaded(), mine.camera_facts("cam01"), models(None, None), NOW)
    assert summary.state == "blocked"
    assert "perception, possible_missing_ppe.require_explicit_negative" in summary.problems[0].text


# ---------- Who, and saving ----------


def test_reading_is_not_writing(site) -> None:
    owner = drafts(site)
    draft = helmet(site, mine=owner)
    operator = drafts(site, account(Role.OPERATOR, user="o"))
    assert operator.load(draft.draft_id) == draft and len(operator.all()) == 1
    # Even the owner's name does not help without the right.
    fallen = drafts(site, account(Role.OPERATOR, user="u"))
    for who in (operator, fallen):
        for action in (
            lambda who=who: who.save(draft.draft_id, 2, HELMET), lambda who=who: who.discard(draft.draft_id),
            lambda who=who: who.duplicate(draft.draft_id, "x"), lambda who=who: who.new("x", "cam01", "final_config.yaml"),
            lambda who=who: who.imported("x", "final_config.yaml"),
        ):
            with pytest.raises(AuthorizationError):
                action()
    for role in (Role.GUEST, Role.REVIEWER):
        with pytest.raises(AuthorizationError):
            drafts(site, account(role))
    # Another engineer can read and copy, but not change it.
    other = drafts(site, account(user="e"))
    for action in (lambda: other.save(draft.draft_id, 2, HELMET), lambda: other.discard(draft.draft_id)):
        with pytest.raises(AuthorizationError, match="only its owner"):
            action()
    copy = other.duplicate(draft.draft_id, "Mine")
    assert (copy.owner_id, copy.revision, copy.copied_from) == ("e", 1, draft.reference)
    assert compare(draft.content, copy.content) == () and owner.revisions(draft.draft_id) == [1, 2]


def test_only_cameras_of_the_account(site) -> None:
    run(site.repository, site.root, "secret")
    everything = drafts(site)
    hidden = everything.new("Secret", "secret", "final_config.yaml", zones_name="other.yaml")
    limited = drafts(site, account(Role.REVIEWER, "cam01", extra=[Permission.ZONES_READ, Permission.RULES_DRAFT]))
    assert limited.cameras() == ["cam01"] and limited.all() == []
    assert limited.load(hidden.draft_id) is None and limited.revisions(hidden.draft_id) == []
    for action in (lambda: limited.new("x", "secret", "final_config.yaml"),):
        with pytest.raises(AuthorizationError):
            action()
    for action in (lambda: limited.duplicate(hidden.draft_id, "x"), lambda: limited.check(hidden.draft_id)):
        with pytest.raises(DraftError, match="no such draft"):
            action()


def test_two_people_cannot_overwrite_each_other(site) -> None:
    mine = drafts(site)
    draft = mine.new("x", "cam01", "final_config.yaml", zones_name="welding.yaml")
    mine.save(draft.draft_id, 1, HELMET)
    with pytest.raises(DraftConflict):
        mine.save(draft.draft_id, 1, {PPE: {"cooldown_s": 1}})
    # Also when both pass every check at the same moment.
    store, start, results = DraftStore(site.root / "out/rule-drafts"), Barrier(6), []
    latest = store.load(draft.draft_id)

    def save(number: int) -> None:
        content = latest.content.model_copy(update={"note": str(number)})
        revision = latest.model_copy(update={"revision": 3, "content": content})
        start.wait()
        try:
            store.add(revision)
            results.append(number)
        except DraftConflict:
            pass

    threads = [Thread(target=save, args=(number,)) for number in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 1 and store.load(draft.draft_id).content.note == str(results[0])
    assert not list((site.root / "out/rule-drafts").rglob("*.tmp"))


def test_a_revision_never_changes_and_a_changed_file_is_refused(site) -> None:
    mine = drafts(site)
    draft = mine.new("x", "cam01", "final_config.yaml", zones_name="welding.yaml")
    digest = draft.digest
    # The zones of a revision are its own, whatever happens to the file.
    (site.configs / "zones/welding.yaml").write_text(zones_file(zone("weld", "Moved")))
    mine.save(draft.draft_id, 1, HELMET)
    first = mine.load(draft.draft_id, 1)
    assert first.digest == digest and first.content.zones.zones[0].name == "Welding Area"
    assert mine.save(draft.draft_id, 2, HELMET).revision == 2
    path = site.root / f"out/rule-drafts/{draft.draft_id}/000001.json"
    path.write_text(path.read_text(encoding="utf-8").replace("Welding Area", "Kitchen"), encoding="utf-8")
    assert mine.load(draft.draft_id, 1) is None and mine.load(draft.draft_id).revision == 2
    assert mine.load("../../etc") is None and mine.load(draft.draft_id, 9) is None
    mine.discard(draft.draft_id)
    assert mine.all() == [] and mine.load(draft.draft_id, 2) is not None
    with pytest.raises(DraftConflict, match="discarded"):
        mine.save(draft.draft_id, 2, {PPE: {"cooldown_s": 1}})


def test_drafts_touch_nothing_that_runs(site, monkeypatch) -> None:
    import lumen.alerts

    monkeypatch.setattr(lumen.alerts.AlertSender, "__init__", lambda *_: pytest.fail("no alert"))

    def state() -> dict:
        kept = {str(path): path.read_bytes() for path in site.root.rglob("*")
                if path.is_file() and "rule-drafts" not in path.parts and "site.db" not in path.name}
        return {"files": kept, "runs": [run.manifest for run in site.repository.list_runs()],
                "events": site.repository.list_events()[1], "defaults": EventsConfig().model_dump_json(),
                "active": load_config(site.configs / "final_config.yaml").config_hash}

    before = state()
    mine = drafts(site)
    draft = helmet(site, mine=mine)
    mine.check(draft.draft_id)
    mine.duplicate(draft.draft_id, "copy")
    mine.discard(draft.draft_id)
    assert state() == before
    root = Path(__file__).resolve().parents[1] / "src/lumen"
    users = {path.relative_to(root).as_posix() for path in root.rglob("*.py")
             if "rule_drafts" in path.read_text(encoding="utf-8") or "rule_builder" in path.read_text(encoding="utf-8")}
    assert not {name for name in users if name.startswith(("pipeline", "events", "live", "alerts", "api"))}


def test_a_changed_configuration_is_noticed(site) -> None:
    mine = drafts(site)
    draft = mine.new("x", "cam01", "final_config.yaml")
    assert not mine.base_changed(draft.content)
    path = site.configs / "final_config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("persistence_s: 2.0", "persistence_s: 3.0"), encoding="utf-8")
    assert mine.base_changed(draft.content) and draft.content.events.possible_missing_ppe.persistence_s == 2
    path.unlink()
    assert mine.base_changed(draft.content)


def test_the_public_demo_has_no_drafts(site, monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    with pytest.raises(AuthorizationError):
        drafts(site)


def test_differences_name_everything() -> None:
    before = EventsConfig()
    after = before.model_copy(deep=True)
    after.possible_phone_use.wrist_distance_person_heights = 0.5
    after.zone_entry.enabled = False
    assert {(item.rule, item.label) for item in event_differences(before, after)} == {
        (PHONE, "wrist distance person heights"), (ENTRY, "On")}


# ---------- The page ----------

PASSWORD = "A long password for tests only"


@pytest.fixture
def staff(site, monkeypatch):
    monkeypatch.setattr(rule_drafts, "_file_facts", lambda path, size, changed: ("a", None))
    for name in ("person_yolo11s_v2", "fpi_phone_yolo11s_v7", "ppe_yolo11s", "yolo11s"):
        path = site.root / f"models/{name}.pt"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
    (site.root / "yolo11n-pose.pt").write_bytes(b"x")
    service = AuthService(site.repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)

    def token(role: Role, name: str | None = None) -> str:
        name = name or role.value
        service.create_user(username=name, password=PASSWORD, role=role, display_name=name)
        return service.authenticate_password(identifier=name, password=PASSWORD).token

    return token


def show(token: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    at.switch_page("app_pages/rule_builder.py").run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success) for item in group]
    return " ".join([*parts, *(item.value.to_string() for group in (at.table, at.dataframe) for item in group)])


def press(at: AppTest, label: str) -> AppTest:
    next(item for item in at.button if item.label == label).click().run()
    assert not at.exception, at.exception
    return at


def saved(site) -> list:
    return drafts(site, account(Role.OPERATOR)).all()


def test_an_engineer_writes_checks_and_discards_on_the_page(site, staff) -> None:
    at = show(staff(Role.ENGINEER))
    press(at, "Create draft")
    assert "Give the draft a name" in text(at) and saved(site) == []
    at.text_input(key="rule_builder_new_name").input("Welding helmet")
    at.selectbox(key="rule_builder_new_zones_cam01").select("welding.yaml")
    press(at, "Create draft")
    (draft,) = saved(site)
    assert "Draft created" in text(at) and "It is the same as final_config.yaml" in text(at)
    at.run()
    assert len(saved(site)) == 1
    prefix = f"rule_builder_{draft.draft_id}_1_possible_missing_ppe_"
    assert at.toggle(key=f"{prefix}enabled").disabled
    at.multiselect(key=f"{prefix}required_items").set_value(["helmet"])
    at.number_input(key=f"{prefix}persistence_s").set_value(5.0)
    at.number_input(key=f"{prefix}cooldown_s").set_value(60.0)
    at.toggle(key=f"{prefix}zones_only").set_value(True)
    press(at, "Save as next version")
    (now,) = saved(site)
    assert now.revision == 2 and len(event_differences(draft.content.events, now.content.events)) == 4
    press(at, "Check this version")
    assert "The engine can run these settings" in text(at) and "has no helmet for 5 seconds" in text(at)
    # The result belongs to this version only.
    at.toggle(key=f"rule_builder_{draft.draft_id}_2_possible_missing_ppe_machine").set_value(True)
    press(at, "Save as next version")
    assert "The engine can run these settings" not in text(at)
    press(at, "Check this version")
    assert "cannot depend on whether a machine runs" in text(at) and "Not possible" in text(at)
    at.checkbox(key=f"rule_builder_sure_{draft.draft_id}").check().run()
    press(at, "Discard")
    assert saved(site) == []


def test_another_engineer_can_only_copy(site, staff) -> None:
    helmet(site)
    at = show(staff(Role.ENGINEER, "second"))
    assert "belongs to U" in text(at)
    labels = {item.label for item in at.button}
    assert "Save as next version" not in labels and "Discard" not in labels
    press(at, "Make a copy")
    assert len(saved(site)) == 2 and "Save as next version" in {item.label for item in at.button}


def test_an_operator_has_no_page(site, staff) -> None:
    at = show(staff(Role.OPERATOR))
    assert "Access denied" in text(at) and not at.selectbox
