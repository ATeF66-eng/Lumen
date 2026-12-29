"""Lumen 6f3d765 review on 27 Dec 2026. Copy to tests/ in an isolated checkout.
Run python -m pytest -q tests/test_lumen_followup.py

All inputs are temporary. No real devices, messages, or model training.
These five checks are separate from the ten original regression tests.
The first-approval and legacy-report cases specify stricter behavior than
the current compatibility policy. Agree on those policies before release.
"""

import shutil
import subprocess
from datetime import timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from lumen.api import live
from lumen.camera.geometry import GeometryLog, GeometryRevision
from lumen.dashboard.reports import ReportRefused, check_report
from lumen.dashboard.rule_releases import ReleaseRefused
from lumen.evidence.writer import AnnotationWriter
from lumen.reporting.snapshot import ReportSnapshot
from lumen.schemas import TimestampSource
from lumen.spatial import SpatialMode, SpatialReader
from tests import test_live_delivery, test_scene_binding, test_training_leakage
from tests.test_camera_geometry import GOOD
from tests.test_live_delivery import DAY as LIVE_DAY
from tests.test_live_delivery import MODEL, make_event, receiver, rounds, segment
from tests.test_reports import DAY, R, account, add, report
from tests.test_reports import _settings as _settings
from tests.test_scene_binding import _own_camera_id as _own_camera_id
from tests.test_scene_binding import approve, proposed, releases
from tests.test_scene_binding import site as site
from tests.test_spatial import HEIGHT, UTC_START, WIDTH, ask, health
from tests.test_training_leakage import reviewed

# Reuse the same fixtures as the upstream tests, including their normal cleanup.
delivery_queue = test_live_delivery.queue
training_job = test_training_leakage.job
rule_plant = test_scene_binding.plant
map_inputs = test_scene_binding.maps


def test_prior_report_replaced_after_purge(repository, tmp_path):
    """Replacing a deleted observation with another one leaves counts unchanged but invalidates the snapshot."""
    then = DAY - timedelta(days=1) + timedelta(hours=8)
    add(repository, tmp_path, "then", then, reviews=(R.CONFIRMED,))
    add(repository, tmp_path, "now", DAY + timedelta(hours=8), reviews=(R.PENDING,))
    new = report(repository)
    legacy = ReportSnapshot.model_validate(new.model_dump(mode="json", exclude={"sources"}))
    repository.purge(1, now=DAY + timedelta(days=1))
    add(repository, tmp_path, "replacement", then, reviews=(R.PENDING,))
    assert repository.count_existing(["then-0"]) == 0
    assert report(repository).before.counts != legacy.before.counts
    with pytest.raises(ReportRefused):
        check_report(account(), repository, new)
    with pytest.raises(ReportRefused):
        check_report(account(), repository, legacy)


def test_pause_when_validator_times_out(delivery_queue, repository, tmp_path, monkeypatch):
    """A timeout on a valid MP4 should leave the observation queued for retry."""
    api, *_ = receiver(repository, tmp_path)
    sender = delivery_queue()
    sender.client = SimpleNamespace(base_url="https://lumen.test", put=api.put)
    directory = segment(sender, events=0, seal=False)
    run_id = f"live_{1:032x}"
    event_id = f"evt_{run_id}_0001"
    clip = f"clips/{event_id}.mp4"
    (directory / "clips").mkdir()
    with AnnotationWriter(directory / clip, (48, 32), 5) as writer:
        writer.write(np.zeros((32, 48, 3), np.uint8))
    event = make_event(
        event_id=event_id, run_id=run_id, start_timestamp=LIVE_DAY, duration_s=1.0, clip_path=clip
    )
    event = event.model_copy(
        update={
            "model_info": [MODEL],
            "timestamp_source": TimestampSource.CLI,
            "evidence": event.evidence.model_copy(update={"frame_count": 1}),
        }
    )
    assert sender.enqueue(directory, event)
    sender.seal(directory)

    def slow(command, **kwargs):
        assert command[0] == "ffprobe"
        raise subprocess.TimeoutExpired(command, 5)

    monkeypatch.setattr(live.subprocess, "run", slow)
    rounds(sender)
    h = sender.health()
    assert (h["pending"], h["set_aside"]) == (1, 0), (h["pending"], h["set_aside"], h["reason"])


def test_review_training_must_reject_identical_nonuniform_picture(training_job):
    """An exact copy must still be excluded if downsampling erased the visible pattern."""
    job = training_job
    for index in range(6):
        reviewed(job.repository, job.root / "runs", index)
    job.sides(0, count=6)
    # A black and white pattern. Each cell of the reduced, greyscale picture has the same mean.
    pattern = np.tile(np.repeat(np.array([0, 255], np.uint8), 8), (256, 17))
    assert np.unique(pattern).size == 2
    job.picture("test", "stripe", pattern)
    job.picture("train", "stripe", pattern)
    shutil.copy(job.base / "test/images/stripe.jpg", job.base / "train/images/stripe.jpg")
    assert np.std(cv2.imread(str(job.base / "test/images/stripe.jpg"))) > 100
    job.learn()
    assert "stripe" not in job.practice, job.practice


def test_first_position_approved_after_trial(rule_plant):
    """A new installation should require a trial after the first calibration when the view is unconfirmed."""
    plant = rule_plant
    proposal = proposed(plant)
    boss = releases(plant)
    boss.approve(proposal.proposal_id, "approved before calibration")
    approve(plant, note="Now installed on a different pole")
    with pytest.raises(ReleaseRefused):
        boss.publish(proposal.proposal_id, 0, "approved")


def test_recalibration_between_two_recordings(map_inputs, tmp_path):
    """One continuous health interval can disagree with two human-approved positions."""
    maps = map_inputs
    maps.run("left", live=True)
    maps.run("right", live=True, start=UTC_START + timedelta(seconds=60))
    log = GeometryLog(tmp_path / "spatial-log")
    seen = GOOD.model_copy(update={"picture": (0, 0, WIDTH, HEIGHT)})
    for revision, seconds in ((1, -30), (2, 30)):
        log.add(
            GeometryRevision(
                camera_id="cam01",
                resolution=(WIDTH, HEIGHT),
                revision=revision,
                evidence=seen,
                created_by="test",
                created_at=UTC_START + timedelta(seconds=seconds),
                note=f"New camera position {revision}",
            )
        )
    reader = SpatialReader(maps.repository, health=health(("s1", "steady", 0, 90)), positions=log)
    a = reader.map(SpatialMode.DWELL, ask("left"))
    b = reader.map(SpatialMode.DWELL, ask("right"))
    assert (a.geometry.position, b.geometry.position) == (1, 2)
    combined = reader.map(SpatialMode.DWELL, ask("left", "right"))
    assert combined.reasons, (combined.total, combined.geometry)
