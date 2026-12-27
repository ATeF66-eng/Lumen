"""Lumen integration checks against 76a9971, dated 2026-12-26.

Put this file under tests/ in a disposable Lumen checkout and run
    python -m pytest -q tests/test_lumen_release_review.py
Each test asserts the intended outcome, so an unresolved issue will be red.
Uses the project's synthetic fixtures, temporary databases, fake delivery
and a stub trainer. No model inference, external requests or real devices.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from lumen.auth.rbac import Role
from lumen.config import get_settings
from lumen.context.zones import read_zones_file, write_zones_file
from lumen.dashboard import camera_geometry
from lumen.dashboard.camera_geometry import CameraGeometry
from lumen.dashboard.reports import ReportRefused, check_report
from lumen.dashboard.rule_releases import ReleaseRefused
from lumen.eval import review_learning
from lumen.eval.comparison_run import review_set
from lumen.eval.review_eligibility import export_for_training
from lumen.eval.review_learning import Score
from lumen.reporting.period import daily
from lumen.rule_builder.release import ReleaseConflict, rules_for_run
from lumen.schemas import EventType

from tests.test_alert_groups import Line, Service
from tests.test_alerts import settings  # noqa: F401
from tests.test_camera_geometry import GOOD, SIZE, zones
from tests.test_i18n import staff, start  # noqa: F401
from tests.test_live_delivery import queue, rounds, segment  # noqa: F401
from tests.test_model_comparison import reviewed
from tests.test_reports import DAY, SIX_TWO_ONE_ONE, R, account, add, coverage, report
from tests.test_rule_builder import site  # noqa: F401
from tests.test_rule_release import (
    ADMIN,
    _own_camera_id,  # noqa: F401
    installed,
    plant,  # noqa: F401
    proposed,
    releases,
)
from tests.test_rule_release import SIZE as RULE_SIZE


@pytest.fixture(autouse=True)
def isolate_settings(tmp_path, monkeypatch, repository):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    monkeypatch.setenv("LUMEN_AUTH_SECRET", "synthetic-review-fixture-not-for-deployment-4258")
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_new_geometry_invalidates_old_rule_approval(plant):  # noqa: F811
    """F7 + D3. The physical view can change without resizing the picture."""
    geometry = CameraGeometry(ADMIN, get_settings())
    path = plant.configs / "zones/welding.yaml"
    original = read_zones_file(path)
    evidence = GOOD.model_copy(update={"picture": (0, 0, *RULE_SIZE)})
    geometry.approve("cam01", 0, RULE_SIZE, evidence, zones=original)
    proposal = proposed(plant)
    manager = releases(plant)
    manager.approve(proposal.proposal_id, "Reviewed at the first position")
    changed = original.model_copy(deep=True)
    changed.zones[0].polygon = [(50, 50), (400, 50), (400, 460)]
    write_zones_file(path, changed)
    geometry.approve("cam01", 1, RULE_SIZE, evidence, zones=changed, note="New view")
    try:
        manager.publish(proposal.proposal_id, 0, "Recheck at publish time")
    except (ReleaseRefused, ReleaseConflict):
        assert manager.active("cam01") is None
        return
    used = rules_for_run(installed(plant), RULE_SIZE)
    pytest.fail(f"Stale proposal accepted. Next run uses {used.loaded.zones!r}")


def test_failed_rollback_leaves_position_and_file_unchanged(tmp_path, monkeypatch):
    """F7. A write failure must not advance the approved revision."""
    geometry = CameraGeometry(ADMIN, get_settings())
    path = tmp_path / "zones.yaml"
    geometry.approve("cam01", 0, SIZE, GOOD, zones=zones())
    latest = geometry.approve("cam01", 1, SIZE, GOOD, zones=zones(shift=50))
    write_zones_file(path, latest.zones)

    def fail_write(*args, **kwargs):
        raise OSError("Simulated disk error")

    monkeypatch.setattr(camera_geometry, "write_zones_file", fail_write)
    with pytest.raises((ValueError, OSError)):
        geometry.go_back("cam01", 2, 1, path)
    assert read_zones_file(path) == latest.zones
    assert geometry.history("cam01")[-1] == latest


def test_rollback_to_position_without_zones(tmp_path):
    """F7. Restore no zones or refuse the change and preserve the previous state."""
    geometry = CameraGeometry(ADMIN, get_settings())
    path = tmp_path / "zones.yaml"
    geometry.approve("cam01", 0, SIZE, GOOD, zones=None)
    latest = geometry.approve("cam01", 1, SIZE, GOOD, zones=zones())
    write_zones_file(path, latest.zones)
    try:
        geometry.go_back("cam01", 2, 1, path)
    except ValueError:
        assert geometry.history("cam01")[-1] == latest
        assert read_zones_file(path) == latest.zones
        return
    assert geometry.history("cam01")[-1].zones is None
    assert not path.exists() or not read_zones_file(path).zones


def test_cutoff_applies_to_run_and_events_together(repository, tmp_path):
    """E1 + E2. Event at 08:00:30, created at 09:00, analysis completed at 09:05."""
    start = DAY + timedelta(hours=8)
    add(repository, tmp_path, "late", start, reviews=(R.PENDING,))
    before = report(repository, cutoff=start + timedelta(minutes=62))
    after = report(repository, cutoff=start + timedelta(minutes=66))
    assert (after.totals.recordings, after.totals.counts.total) == (1, 1)
    assert (before.totals.recordings, before.totals.counts.total) == (0, 0)


def test_purge_also_invalidates_previous_period(repository, tmp_path):
    """E1 + E2. The only contributing observation is in the comparison period."""
    add(repository, tmp_path, "prior", DAY + timedelta(hours=8), reviews=(R.PENDING,))
    following_day = daily((DAY + timedelta(days=1)).date(), "UTC")
    snapshot = report(repository, period=following_day)
    assert snapshot.before.counts.total == 1 and snapshot.totals.counts.total == 0
    check_report(account(), repository, snapshot)
    repository.purge(0)
    with pytest.raises(ReportRefused):
        check_report(account(), repository, snapshot)


def test_duplicate_analysis_cannot_change_rule_coverage(repository, tmp_path):
    """E1. Same camera and hour. The reviewed run wins the entire interval."""
    start = DAY + timedelta(hours=8)
    kind = EventType.POSSIBLE_PHONE_USE
    full = coverage(kind, "ready")
    full.rules[0].evaluation = "evaluated"
    full.rules[0].applicable_opportunities = 100
    full.rules[0].evaluated_opportunities = 100
    add(
        repository,
        tmp_path,
        "kept",
        start,
        reviews=(R.CONFIRMED,),
        kind=kind,
        rule_coverage=full,
        config_hash="a" * 64,
    )
    before = report(repository)
    add(
        repository,
        tmp_path,
        "duplicate",
        start,
        kind=kind,
        rule_coverage=coverage(kind, "ready", 0, 100),
        config_hash="a" * 64,
    )
    after = report(repository)
    assert before.totals.camera_hours == after.totals.camera_hours == 1.0
    assert before.types[0].judged_share == after.types[0].judged_share == 1.0


def test_expiration_precedes_delivery_on_restart(queue):  # noqa: F811
    """F5. An eight-day-old sealed batch must expire before the first retry."""
    keep = timedelta(days=7)
    sender = queue(keep=keep)
    segment(sender, size=1000)
    queue.server.next = [401]
    rounds(sender)
    assert not queue.server.runs
    queue.clock.at += timedelta(days=8)
    restarted = queue(keep=keep)
    rounds(restarted)
    assert not queue.server.runs
    assert restarted.health()["expired"] == 2


def test_permanent_summary_failure_is_not_retried_forever(settings):  # noqa: F811
    """F6. A Telegram refusal should not rearm the same expired summary."""
    service = Service((200, {"ok": True}), *[(403, {"ok": False})] * 10)
    line = Line(settings, service)
    line(0)
    line(1)
    line.tick()
    line.tick(600)
    assert len(service.sent) == 2
    for second in (601, 602, 1201, 1800, 3600):
        line.tick(second)
    assert len(service.sent) == 2


def test_training_rejects_images_from_fixed_test_set(repository, tmp_path, monkeypatch):
    """C2. Direct training must honor the same exclusion as manual export."""
    for index in range(6):
        reviewed(repository, tmp_path / "runs", index)
    split = {"run-0": "test", **{f"run-{n}": "train" for n in range(1, 6)}}
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps({"phone": split}), encoding="utf-8")
    examples, paths, _ = review_set(repository, "phone", {"run-1": "test"}, tmp_path / "prep")
    image = paths[examples.items[0].name].read_bytes()
    base = tmp_path / "base" / "phone"
    for sub in ("train/images", "train/labels", "test/images", "test/labels"):
        (base / sub).mkdir(parents=True)
    (base / "test/images/held.jpg").write_bytes(image)
    (base / "test/labels/held.txt").write_text("", encoding="utf-8")
    manual = export_for_training(repository, None, sides={"phone": split}, base=base.parent)
    assert sum(manual.images.values()) == 4
    used = []

    def fake_train(current, data, recipe, work, progress):
        used.extend(path.read_bytes() for path in (data.parent / "train/images").iterdir())
        return current

    monkeypatch.setattr(review_learning, "_train", fake_train)
    monkeypatch.setattr(review_learning, "blend", lambda a, b, out: out.write_bytes(b"fixture"))
    monkeypatch.setattr(review_learning, "score_model", lambda *a, **kw: Score(1, 1, 1, 0))
    review_learning.learn_from_reviews(
        repository,
        "phone",
        current=tmp_path / "now.pt",
        confidence=0.5,
        base=base,
        work=tmp_path / "work",
        split_file=split_file,
        progress=lambda *_: None,
        min_images=4,
        min_recordings=4,
    )
    assert used
    collisions = sum(blob == image for blob in used)
    assert collisions == 0, f"A fixed test image reached training {collisions} time(s)"


def test_arabic_camera_picker_preserves_site_id(repository, tmp_path, staff):  # noqa: F811
    """F9. A camera ID can be identical to a translated action."""
    add(repository, tmp_path, "recording", DAY, camera="Open", reviews=SIX_TWO_ONE_ONE)
    app = start(staff(Role.ADMIN, language="ar"), "rule_builder")
    camera = app.selectbox(key="rule_builder_new_camera")
    assert camera.label != "Camera"
    assert "Open" in camera.options
