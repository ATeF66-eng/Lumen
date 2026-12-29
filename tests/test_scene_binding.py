"""Rules, maps, and zones belong to the position of the camera they were made with, also after crashes and years."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import timedelta
from pathlib import Path

import pytest
import yaml

from lumen.auth.rbac import Role
from lumen.camera import geometry as positions
from lumen.camera.geometry import GeometryConflict, geometry_log
from lumen.camera.history import HealthHistory, history_path
from lumen.camera.scene import SCENE_PROBLEMS, scene_at, zones_digest
from lumen.config import get_settings, load_config
from lumen.context import zones as zone_files
from lumen.context.zones import read_zones_file, write_zones_file
from lumen.dashboard import camera_geometry
from lumen.dashboard.camera_geometry import CameraGeometry
from lumen.dashboard.rule_drafts import Catalog
from lumen.dashboard.rule_releases import ReleaseRefused
from lumen.dashboard.upload_runner import prepare_uploaded_config
from lumen.rule_builder.release import Entry, ReleaseLog, release_folder, rules_for_run
from lumen.rule_builder.replay import Receipt
from lumen.schemas import TimestampSource, ZonesFile, utcnow
from lumen.spatial import SpatialMode, SpatialReader
from tests.test_camera_geometry import GOOD, zones
from tests.test_camera_geometry import SIZE as LARGE
from tests.test_reports import account
from tests.test_rule_builder import PPE, drafts, helmet
from tests.test_rule_builder import site as rule_site
from tests.test_rule_release import (
    ADMIN,
    ENGINEER,
    SIZE,
    _own_camera_id,  # noqa: F401
    codes,
    filmed,
    installed,
    plant,  # noqa: F401
    proposed,
    published,
    releases,
    replays,
)
from tests.test_rule_replay import bare_head
from tests.test_spatial import BENCH, HEIGHT, UTC_START, WIDTH, ask, health, standing, zones_file
from tests.test_spatial import site as map_site

# ruff: noqa: F811

# Two fixtures of other files have the same name.
site = rule_site
maps = map_site
SEEN = GOOD.model_copy(update={"picture": (0, 0, *SIZE)})


def welding(plant) -> Path:
    return plant.configs / "zones/welding.yaml"


def approve(plant, expected=0, *, zones=None, **options):
    return CameraGeometry(ADMIN, get_settings()).approve(
        "cam01", expected, SIZE, SEEN, zones=zones or read_zones_file(welding(plant)), **options)


def moved_zones(plant, by=30.0):
    now = read_zones_file(welding(plant)).model_copy(deep=True)
    now.zones[0].polygon = [(x + by if x < 600 else x, y) for x, y in now.zones[0].polygon]
    return now


def moved(at, *, back=None, session="s1", camera="cam01", seconds=30.0) -> None:
    """Write what camera health stores when a camera is seen in another view."""
    with HealthHistory(history_path(get_settings())).write() as connection:
        rows = [("moved", at, back or at + timedelta(seconds=seconds))]
        if back:
            rows.append(("steady", back, back + timedelta(seconds=30)))
        connection.executemany("INSERT INTO intervals VALUES (?,?,?,?,?,?,?)", [
            (session, camera, "usb", "geometry", state, start.timestamp(), end.timestamp()) for state, start, end in rows])


# ---------- What a zone is ----------


def test_the_fingerprint_is_about_the_picture_and_not_about_the_file(tmp_path) -> None:
    one = zones()
    same = one.model_copy(deep=True)
    same.schema_version, same.zones[0].name, same.zones[0].notes = "1.3", "Another name", "seen on Monday"
    assert zones_digest(same) == zones_digest(one)
    for change in ({"kind": "restricted"}, {"enabled": False}, {"emit_entry": False}, {"id": "other"},
                   {"polygon": [(100, 100), (600, 100), (600, 501)]}):
        other = one.model_copy(update={"zones": [type(one.zones[0]).model_validate({**one.zones[0].model_dump(), **change})]})
        assert zones_digest(other) != zones_digest(one), change
    assert zones_digest(None) == zones_digest(one.model_copy(update={"zones": []})) == ""
    assert zones_digest(zones(size=(1280, 720))) != zones_digest(one) != zones_digest(zones("cam02"))
    path = write_zones_file(tmp_path / "z.yaml", one)
    assert zones_digest(read_zones_file(path)) == zones_digest(one)


# ---------- Before a release ----------


def test_a_new_position_ends_a_proposal_and_says_what_to_do(plant) -> None:
    approve(plant)
    proposal = proposed(plant)
    boss = releases(plant)
    boss.approve(proposal.proposal_id, "fine")
    # The same size and the same zones. Only a person can know that the camera hangs elsewhere now.
    approve(plant, 1, note="new pole")
    with pytest.raises(ReleaseRefused) as problem:
        releases(plant).publish(proposal.proposal_id, 0, "agreed")
    assert codes(problem) == {"position_changed"} and "Try them on a recording made since" in str(problem.value)
    assert [item.code for item in releases(plant).view(proposal.proposal_id).problems] == ["position_changed"]
    assert boss.active("cam01") is None


def test_changed_zones_end_a_proposal_without_any_position(plant) -> None:
    """Most cameras never had an approved position. Their zones count all the same."""
    proposal = proposed(plant)
    boss = releases(plant)
    boss.approve(proposal.proposal_id, "fine")
    kept = welding(plant).read_bytes()
    for change in (lambda: write_zones_file(welding(plant), moved_zones(plant)), lambda: welding(plant).unlink(),
                   lambda: welding(plant).write_text("zones: [", encoding="utf-8")):
        change()
        with pytest.raises(ReleaseRefused) as problem:
            releases(plant).publish(proposal.proposal_id, 0, "agreed")
        assert "zones_changed" in codes(problem)
        assert drafts(plant, ENGINEER).zones_changed(drafts(plant, ENGINEER).all()[0].content)
        welding(plant).write_bytes(kept)
    # A new name or a file saved again with the same shapes is no other zone.
    renamed = read_zones_file(welding(plant))
    renamed.zones[0].name = "Welding, hall 2"
    write_zones_file(welding(plant), renamed)
    assert releases(plant).publish(proposal.proposal_id, 0, "agreed").version == 1


def test_a_draft_without_zones_does_not_care_about_them(plant) -> None:
    proposal = proposed(plant, {PPE: {"persistence_s": 5}}, zones=None)
    releases(plant).approve(proposal.proposal_id, "fine")
    write_zones_file(welding(plant), moved_zones(plant))
    assert releases(plant).publish(proposal.proposal_id, 0, "agreed").rules.zones is None


def test_a_recording_of_the_old_view_proves_nothing(plant) -> None:
    from tests.test_rule_replay import START

    log, first = geometry_log(get_settings()), approve(plant)
    # The approvals were long ago, and the recording lies between them.
    folder = log._camera("cam01")
    for path in folder.glob("0*.json"):
        path.unlink()
    log.add(first.model_copy(update={"created_at": START - timedelta(days=2)}))
    log.add(first.model_copy(update={"created_at": START + timedelta(days=2), "revision": 2, "note": "turned"}))
    with pytest.raises(ReleaseRefused) as problem:
        proposed(plant)
    assert codes(problem) == {"other_position"}
    filmed(plant, "since", 150, bare_head(2, 20, (40, 60)), timestamp_anchor=START + timedelta(days=3), timestamp_source=TimestampSource.CLI,
           started_at=START + timedelta(days=3), finished_at=START + timedelta(days=4))
    assert proposed(plant, run="since").camera_id == "cam01"


def test_a_position_that_is_approved_during_the_trial(plant, monkeypatch) -> None:
    """A trial takes minutes. It holds for the scene it began with."""
    from lumen.dashboard import rule_replay

    real = rule_replay.replay

    def meanwhile(*args, **options):
        approve(plant)
        approve(plant, 1, note="turned while somebody was trying")
        return real(*args, **options)

    monkeypatch.setattr(rule_replay, "replay", meanwhile)
    draft = helmet(plant, mine=drafts(plant, ENGINEER))
    receipt = replays(plant).run(draft.draft_id, draft.revision, "long")
    assert replays(plant).stale(receipt) == ("position_changed",)
    with pytest.raises(ReleaseRefused) as problem:
        releases(plant, ENGINEER).propose(draft.draft_id, draft.revision, receipt.receipt_id)
    assert codes(problem) == {"position_changed"}


def test_a_camera_that_moved_since_the_trial(plant) -> None:
    proposal = proposed(plant)
    releases(plant).approve(proposal.proposal_id, "fine")
    now = utcnow()
    # It was pushed and pushed back, and the same session saw both. Another camera and an older move do not count.
    moved(now + timedelta(seconds=1), back=now + timedelta(seconds=9))
    moved(now - timedelta(hours=2), session="s0")
    moved(now + timedelta(seconds=1), session="s2", camera="cam02")
    assert releases(plant).view(proposal.proposal_id).problems == ()
    moved(now + timedelta(seconds=20), session="s3")
    with pytest.raises(ReleaseRefused) as problem:
        releases(plant).publish(proposal.proposal_id, 0, "agreed")
    assert codes(problem) == {"camera_moved"}


# ---------- When a run starts ----------


def test_a_release_is_checked_again_when_the_camera_starts(plant) -> None:
    approve(plant)
    entry = published(plant)
    assert rules_for_run(installed(plant), SIZE).entry == entry and releases(plant).why_unused("cam01") is None
    write_zones_file(welding(plant), moved_zones(plant))
    base = installed(plant)
    found = rules_for_run(base, SIZE)
    assert found.loaded is base and found.entry is None and found.problem == SCENE_PROBLEMS["zones_changed"]
    assert releases(plant).why_unused("cam01") == found.problem
    approve(plant, 1)
    assert SCENE_PROBLEMS["position_changed"] in rules_for_run(base, SIZE).problem
    # Uploads of this camera get the same answer.
    for name in ("models/person_yolo11s_v2.pt", "models/fpi_phone_yolo11s_v7.pt", "models/ppe_yolo11s.pt", "models/yolo11s.pt",
                 "yolo11n-pose.pt"):
        (plant.root / name).parent.mkdir(exist_ok=True)
        (plant.root / name).write_bytes(b"x")
    loaded, notes = prepare_uploaded_config(
        plant.configs / "final_config.yaml", repo_root=plant.root, camera_id="cam01", video_resolution=SIZE, video_fps=30)
    assert loaded.rule_release is None and any("approved again" in note for note in notes)


def test_whoever_approves_a_position_hears_that_it_ends_the_released_rules(plant, monkeypatch) -> None:
    assert not camera_geometry._uses_released_rules("cam01")
    published(plant)
    assert camera_geometry._uses_released_rules("cam01") and not camera_geometry._uses_released_rules("cam02")
    releases(plant).roll_back("cam01", 0, 1, "stop")
    assert not camera_geometry._uses_released_rules("cam01")


def test_going_back_to_the_position_brings_its_rules_back(plant) -> None:
    approve(plant)
    first = published(plant)
    write_zones_file(welding(plant), moved_zones(plant))
    approve(plant, 1)
    assert rules_for_run(installed(plant), SIZE).entry is None
    # Rules of the first position cannot be brought back while the camera has the second one.
    assert releases(plant).roll_back("cam01", 0, 1, "stop").rules is None
    with pytest.raises(ReleaseRefused, match="approved again"):
        releases(plant).roll_back("cam01", 1, 2, "again")
    # Health saw how somebody pushed the camera back. Whoever goes back to the position confirms that it hangs there again.
    moved(first.at + timedelta(milliseconds=1), back=None, session="pushed", seconds=0.001)
    CameraGeometry(ADMIN, get_settings()).go_back("cam01", 2, 1, welding(plant))
    again = releases(plant).roll_back("cam01", 1, 2, "the camera is back")
    assert again.rules == first.rules and rules_for_run(installed(plant), SIZE).entry == again


def test_positions_that_cannot_be_read_stop_a_release_and_no_camera(plant) -> None:
    approve(plant)
    published(plant)
    path = next((get_settings().effective_output_dir / "geometry").rglob("000001.json"))
    good = path.read_text(encoding="utf-8")
    for bad in ("{", good.replace("1280", "1281"), None):
        if bad is None:
            path.unlink()
        else:
            path.write_text(bad, encoding="utf-8")
        base = installed(plant)
        found = rules_for_run(base, SIZE)
        assert found.loaded is base and found.problem == SCENE_PROBLEMS["position_unreadable"]
        path.write_text(good, encoding="utf-8")
    assert rules_for_run(installed(plant), SIZE).entry is not None


# ---------- What older versions of Lumen wrote ----------


def old_release(plant, entry: Entry, **changes) -> Entry:
    """Store the release as a version of Lumen that knew no scenes did."""
    old = entry.model_copy(update={"scene": None, **changes})
    path = next(release_folder(get_settings()).glob("*/000001.json"))
    body = json.loads(old.model_dump_json(exclude={"scene"}))
    path.write_text(json.dumps({"digest": old.digest, "entry": body}), encoding="utf-8")
    return old


def test_older_releases_and_receipts_stay_readable_and_valid(plant) -> None:
    import hashlib

    entry = published(plant)
    old = old_release(plant, entry)
    # The fingerprint is the one that was written then, so the chain of releases does not break.
    assert old.digest == hashlib.sha256(old.model_dump_json(exclude={"scene"}).encode()).hexdigest() != entry.digest
    assert ReleaseLog(release_folder(get_settings())).active("cam01") == old
    assert rules_for_run(installed(plant), SIZE).entry == old
    receipt = replays(plant).receipt(entry.receipt_id)
    path = next(get_settings().effective_output_dir.resolve().glob(f"rule-replays/{entry.receipt_id}.json"))
    before = Receipt.model_validate({**receipt.model_dump(), "scene": None})
    path.write_text(f"{before.digest}\n{before.model_dump_json(indent=1, exclude={'scene'})}", encoding="utf-8")
    assert replays(plant).receipt(entry.receipt_id) == before
    assert not {"receipt_unreadable", *SCENE_PROBLEMS} & set(replays(plant).stale(before))


def test_an_older_release_is_judged_by_the_moment_of_its_approval(plant) -> None:
    entry = published(plant)
    first = approve(plant)
    # Even a legacy approval cannot prove the first position retroactively.
    old_release(plant, entry, approved_at=first.created_at - timedelta(days=1))
    assert SCENE_PROBLEMS["position_changed"] in rules_for_run(installed(plant), SIZE).problem
    old = old_release(plant, entry, approved_at=first.created_at)
    assert rules_for_run(installed(plant), SIZE).entry == old
    approve(plant, 1)
    assert SCENE_PROBLEMS["position_changed"] in rules_for_run(installed(plant), SIZE).problem
    # Approved with the present position, but the zones it holds are nobody's any more.
    old_release(plant, entry, approved_at=utcnow())
    assert rules_for_run(installed(plant), SIZE).entry is not None
    write_zones_file(welding(plant), moved_zones(plant))
    assert SCENE_PROBLEMS["zones_changed"] in rules_for_run(installed(plant), SIZE).problem


def test_first_calibration_retires_unbound_release_until_fresh_trial(plant) -> None:
    old = published(plant)
    replay = replays(plant)
    receipt = replay.receipt(old.receipt_id)
    # Publishing already changed the baseline used in the trial.
    assert replay.stale(receipt) == ("baseline_changed",)
    first = approve(plant)
    assert replay.stale(receipt) == ("baseline_changed", "position_changed")
    base = installed(plant)
    unused = rules_for_run(base, SIZE)
    assert unused.loaded is base and unused.entry is None
    assert releases(plant).why_unused("cam01") == SCENE_PROBLEMS["position_changed"]
    fresh = published(plant)
    assert fresh.scene.revision == first.revision
    assert rules_for_run(base, SIZE).entry == fresh


# ---------- Going back changes two files or none ----------


@pytest.fixture
def two(tmp_path, monkeypatch):
    """Two approved positions and the zones file of the second one."""
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "out"))
    get_settings.cache_clear()
    path = tmp_path / "zones.yaml"
    mine().approve("cam01", 0, LARGE, GOOD, zones=zones())
    mine().approve("cam01", 1, LARGE, GOOD, zones=zones(shift=50))
    write_zones_file(path, zones(shift=50))
    yield path
    get_settings.cache_clear()


def mine() -> CameraGeometry:
    return CameraGeometry(account(Role.ENGINEER), get_settings())


def folder() -> Path:
    return geometry_log(get_settings())._camera("cam01")


def test_a_failure_after_the_zones_puts_them_back(two, monkeypatch) -> None:
    before = two.read_bytes()

    def fail(*_, **__):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(positions, "write_once", fail)
        with pytest.raises(OSError, match="disk full"):
            mine().go_back("cam01", 2, 1, two)
    assert two.read_bytes() == before and len(mine().history("cam01")) == 2
    assert not (folder() / "plan.json").exists() and not list(two.parent.glob("*.tmp"))
    assert mine().go_back("cam01", 2, 1, two).revision == 3 and read_zones_file(two) == zones()
    # What the file held is kept beside the positions.
    assert (folder() / "zones-before-000003.yaml").read_bytes() == before


def test_a_half_written_zones_file_is_never_seen(two, monkeypatch) -> None:
    before = two.read_bytes()

    def fail(*_):
        raise OSError("power cut")

    for name in ("fsync", "replace"):
        with monkeypatch.context() as patch:
            patch.setattr(zone_files.os, name, fail)
            with pytest.raises(OSError, match="power cut"):
                write_zones_file(two, zones())
        assert two.read_bytes() == before and not list(two.parent.glob("*.tmp"))


KILLED = """
import os, sys
from pathlib import Path
from lumen.camera import geometry
from lumen.config import get_settings
from lumen.dashboard import camera_geometry
from tests.test_scene_binding import mine
if sys.argv[2] == "zones":
    # Killed after the zones, before the position.
    geometry.write_once = lambda *_, **__: os._exit(7)
else:
    # Killed after both, before the plan was taken away.
    geometry.GeometryLog._settle = lambda self, camera, done=[]: done.append(1) or (len(done) > 1 and os._exit(7))
mine().go_back("cam01", 2, 1, Path(sys.argv[1]))
"""


@pytest.mark.parametrize("moment", ["zones", "both"])
def test_a_killed_process_leaves_something_that_can_be_settled(two, moment) -> None:
    before = two.read_bytes()
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", KILLED, str(two), moment], cwd=root, timeout=90, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{root / 'src'}"})
    assert done.returncode == 7, done.stderr
    assert (folder() / "plan.json").exists() and read_zones_file(two) == zones()
    # The next start of Lumen settles it. The lock of the dead process holds nobody up.
    history = mine().history("cam01")
    if moment == "zones":
        assert len(history) == 2 and two.read_bytes() == before
    else:
        assert history[-1].restores == 1 and read_zones_file(two) == zones()
    assert not (folder() / "plan.json").exists()
    assert mine().go_back("cam01", len(history), 1 if moment == "zones" else 2, two).revision == len(history) + 1


def test_what_somebody_saved_after_a_crash_is_not_undone(two) -> None:
    item = mine().history("cam01")[0].model_copy(update={"revision": 3, "restores": 1})
    log = geometry_log(get_settings())
    with pytest.raises(KeyboardInterrupt), pytest.MonkeyPatch.context() as patch:
        patch.setattr(positions.GeometryLog, "_settle", lambda *_: None)

        def stop():
            write_zones_file(two, zones())
            raise KeyboardInterrupt

        log.add_with_zones(item, two, stop)
    write_zones_file(two, zones(shift=99))
    assert len(mine().history("cam01")) == 2 and read_zones_file(two) == zones(shift=99)
    assert not (folder() / "plan.json").exists()


def test_a_damaged_plan_does_not_lock_the_camera_forever(two) -> None:
    (folder() / "plan.json").write_text("{", encoding="utf-8")
    before = two.read_bytes()
    assert len(mine().history("cam01")) == 2 and two.read_bytes() == before
    assert mine().go_back("cam01", 2, 1, two).revision == 3


def test_many_editors_leave_the_zones_of_the_newest_position(two) -> None:
    barrier, results = threading.Barrier(6), []

    def work(number: int) -> None:
        editor = mine()
        barrier.wait()
        try:
            results.append(editor.go_back("cam01", 2, 1, two) if number % 2 else editor.approve(
                "cam01", 2, LARGE, GOOD, zones=zones(shift=50), note="still there"))
        except (GeometryConflict, ValueError) as problem:
            results.append(problem)

    threads = [threading.Thread(target=work, args=(number,)) for number in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    history = mine().history("cam01")
    assert sum(not isinstance(item, Exception) for item in results) == 1 and len(results) == 6 and len(history) == 3
    assert zones_digest(read_zones_file(two)) == zones_digest(history[-1].zones)
    assert not (folder() / "plan.json").exists() and not (folder() / "lock").exists()


def test_somebody_else_at_work_is_said_and_nothing_changes(two, monkeypatch) -> None:
    monkeypatch.setattr(positions, "LOCK_WAIT_S", 0.1)
    log = geometry_log(get_settings())
    with log._alone("cam01"), pytest.raises(GeometryConflict, match="right now"), log._alone("cam01", wait_s=0.1):
        pass
    assert len(mine().history("cam01")) == 2


def test_the_page_says_when_going_back_failed(two, monkeypatch) -> None:
    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(camera_geometry, "write_zones_file", fail)
    with pytest.raises(OSError):
        mine().go_back("cam01", 2, 1, two)
    assert [item.revision for item in mine().history("cam01")] == [1, 2]


# ---------- Maps of older recordings ----------


@pytest.mark.parametrize("second,allowed", [(0, True), (5, False), (30, False), (60, False), (69, False), (70, True)])
def test_map_needs_one_approved_view_over_the_entire_span(maps, tmp_path, second, allowed) -> None:
    maps.run("a", live=True)
    maps.run("b", live=True, start=UTC_START + timedelta(seconds=60))
    log = positions.GeometryLog(tmp_path / "positions")
    log.add(positions.GeometryRevision(
        camera_id="cam01", resolution=(WIDTH, HEIGHT), revision=1, created_by="test",
        evidence=GOOD.model_copy(update={"picture": (0, 0, WIDTH, HEIGHT)}),
        created_at=UTC_START + timedelta(seconds=second)))
    reader = SpatialReader(maps.repository, health=health(("s1", "steady", 0, 90)), positions=log)
    answer = reader.map(SpatialMode.DWELL, ask("b", "a"))
    if allowed:
        assert answer.total == 20 and answer.geometry.position == (1 if second == 0 else None)
    else:
        assert not answer.available and answer.reasons == ("same_view_not_proven_between_runs",)


def test_unreadable_position_history_blocks_merging_even_when_health_is_steady(maps, tmp_path) -> None:
    maps.run("a", live=True)
    maps.run("b", live=True, start=UTC_START + timedelta(seconds=60))
    log = positions.GeometryLog(tmp_path / "positions")
    camera = log._camera("cam01")
    camera.mkdir(parents=True)
    (camera / "000001.json").write_text("broken")
    reader = SpatialReader(maps.repository, health=health(("s1", "steady", 0, 90)), positions=log)
    assert reader.map(SpatialMode.DWELL, ask("a", "b")).reasons == ("same_view_not_proven_between_runs",)
    assert reader.map(SpatialMode.DWELL, ask("a")).total == 10


@pytest.mark.parametrize("after", ["edited", "deleted"])
def test_an_older_recording_keeps_the_zones_of_its_time(maps, config_payload, tmp_path, after) -> None:
    folder = maps.folder / "old"
    folder.mkdir()
    payload = {**config_payload, "context": {**config_payload.get("context", {})}, "camera": {
        **config_payload["camera"], "id": "cam01", "resolution": [WIDTH, HEIGHT]}}
    then = zones_file(BENCH)
    config_hash = maps.zones("old", payload, then)
    kept = {path.name: path.read_bytes() for path in folder.iterdir()}
    for path in folder.iterdir():
        path.unlink()
    folder.rmdir()
    maps.run("old", standing(20, (1, 200, 100)), config_hash=config_hash, outputs={"frames": "frames.jsonl", "config": "config.yaml"})
    for name, body in kept.items():
        (folder / name).write_bytes(body)
    log = positions.GeometryLog(tmp_path / "geometry")
    seen = GOOD.model_copy(update={"picture": (0, 0, WIDTH, HEIGHT)})
    base = {"camera_id": "cam01", "resolution": (WIDTH, HEIGHT), "evidence": seen, "created_by": "x"}
    start = maps.repository.get_run("old").manifest.timestamp_anchor
    log.add(positions.GeometryRevision(**base, revision=1, zones=then, created_at=start - timedelta(days=1)))
    before = SpatialReader(maps.repository, positions=log).map(SpatialMode.DWELL, ask("old"))
    assert before.geometry.zones == "proven" and before.zones and before.geometry.position == 1
    # The camera is turned, and its zones are drawn again or taken away.
    other = zones_file(("bench", [(1, 1), (50, 1), (50, 50), (1, 50)]))
    if after == "edited":
        (folder / "zones.yaml").write_text(yaml.safe_dump(other.model_dump(mode="json")), encoding="utf-8")
    else:
        (folder / "zones.yaml").unlink()
    log.add(positions.GeometryRevision(
        **base, revision=2, zones=other if after == "edited" else None, created_at=start + timedelta(days=1)))
    again = SpatialReader(maps.repository, positions=log)
    assert again.map(SpatialMode.DWELL, ask("old")) == before
    assert again.zone_shapes("old")[0].polygon == tuple(then.zones[0].polygon) and again.capabilities("old").zones == "proven"
    # Without the kept positions nobody could prove them, and that is said.
    alone = SpatialReader(maps.repository).map(SpatialMode.DWELL, ask("old"))
    assert (alone.zones, alone.geometry.zones, alone.total) == ((), "not_proven", before.total)


def test_the_configuration_can_be_read_with_other_zones(tmp_path, config_payload) -> None:
    config_payload["context"] = {"zones_file": "gone.yaml"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config_payload), encoding="utf-8")
    camera, size = config_payload["camera"]["id"], tuple(config_payload["camera"]["resolution"])
    given = ZonesFile(camera_id=camera, resolution=size, zones=[{
        "id": "a", "name": "A", "camera_id": camera, "resolution": size, "polygon": [(1, 1), (9, 1), (9, 9)]}])
    found = load_config(path, zones=given)
    assert found.zones == given and Catalog(tmp_path).folder == tmp_path
    assert load_config(path, zones=None).zones is None
    assert scene_at(get_settings(), camera, utcnow(), zones=found.zones, zones_file="a\\b.yaml").zones_file == "a/b.yaml"
