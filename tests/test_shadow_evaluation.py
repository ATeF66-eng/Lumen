"""Shadow evaluation: production never notices it, it always lets go, and it judges nothing without labels."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event as Flag
from threading import Thread
from time import monotonic, perf_counter, sleep

import cv2
import numpy as np
import psutil
import pytest
import yaml
from typer.testing import CliRunner

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission, Role, permissions_for_role
from lumen.cli import app
from lumen.config import get_settings, load_config
from lumen.dashboard import inference_resources as resources
from lumen.dashboard import model_training
from lumen.dashboard import shadow_evaluation as shadow
from lumen.dashboard.shadow_evaluation import ShadowStopped, authorized_shadow_reader, run_shadow
from lumen.eval.shadow import Budget, evaluate
from lumen.eval.shadow_live import LIVE_SHADOW_OFF_BECAUSE, ShadowTap
from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.schemas import EventType, TimestampSource
from tests.fixtures.shadow_fake import backends, person
from tests.helpers import make_manifest

SMALL = Budget(memory_mb=4000, gpu_mb=64)


def account(role=Role.ADMIN, *cameras, extra=()) -> AuthContext:
    return AuthContext(
        user_id="u", username="u", display_name="U", role=role, permissions=permissions_for_role(role) | set(extra),
        auth_method="session", actor_label="U", camera_grants=frozenset(cameras))


@pytest.fixture
def site(tmp_path, repository, synthetic_video, config_payload, monkeypatch):
    """One finished recording with a zone, in an installation of its own, on a quiet computer."""
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url,
        "LUMEN_OUTPUT_DIR": str(tmp_path / "out"), "LUMEN_USB_MODEL_ROOT": str(tmp_path),
        "LUMEN_GUEST_MIN_FREE_MEMORY_MB": "0", "LUMEN_GUEST_MIN_FREE_GPU_MB": "0", "SHADOW_FAKE": "",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    monkeypatch.setattr(resources, "gpu_status", lambda: None)
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 1e6)
    perception = load_config(Path("configs/final_config.yaml")).config.perception
    for stage in (perception.detector, perception.pose, perception.phone_detection, perception.ppe,
                  perception.person_check):
        path = tmp_path / stage.model
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"old")
    (tmp_path / "models/new.pt").write_bytes(b"new")
    (tmp_path / "zones.yaml").write_text(yaml.safe_dump({
        "schema_version": "1.0", "camera_id": "cam01", "resolution": [320, 240],
        "zones": [{
            "id": "z", "name": "Z", "camera_id": "cam01", "resolution": [320, 240],
            "polygon": [[60, 0], [319, 0], [319, 239], [60, 239]]}],
    }))
    config_payload["ingestion"]["target_fps"] = 10.0
    config_payload["context"]["zones_file"] = "zones.yaml"
    config_payload["events"] = {"zone_entry": {"enabled": True, "debounce_frames": 2, "hysteresis_frames": 2}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config_payload))
    add_run(repository, tmp_path, synthetic_video)
    yield tmp_path
    get_settings.cache_clear()


def add_run(repository, root: Path, video: Path, **changes) -> None:
    loaded = load_config(root / "config.yaml")
    manifest = make_manifest(recorded_ml=True, camera_id=changes.get("camera_id", "cam01")).model_copy(update={
        "video_path": str(video), "config_path": str(root / "config.yaml"), "config_hash": loaded.config_hash, **changes})
    repository.save_run(manifest, root / "runs" / manifest.run_id, events=[])


def go(repository, **options):
    options.setdefault("budget", SMALL)
    context = options.pop("context", account())
    return run_shadow(context, repository, "person", "new.pt", options.pop("runs", None), backends=backends, **options)


def children() -> set[int]:
    return {item.pid for item in psutil.Process().children(recursive=True)}


def stored(root: Path) -> list[Path]:
    folder = root / "out/shadow-evaluations"
    return sorted(folder.iterdir()) if folder.is_dir() else []


def disk(root: Path) -> set[str]:
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and "lumen.db" not in path.name}


# ---------- The result ----------


def test_both_models_see_the_same_pictures_and_only_totals_stay(site, repository) -> None:
    before, running = disk(site), children()
    result = go(repository)
    (item,) = result.recordings
    assert item.settings == "recording" and not item.reasons
    assert item.coverage.frames == 30 and item.coverage.complete and item.coverage.stopped is None
    (people,) = item.classes
    assert (people.name, people.both, people.only_current, people.only_candidate) == ("person", 30, 0, 10)
    assert people.mean_confidence_current == 0.9
    assert item.frames_that_differ == 10 and item.examples[0].frame_index == 20
    assert item.current_runtime.samples == 20
    (seen,) = item.observations
    # The second person only appears for the candidate, in the same zone but much later than the first one.
    assert (seen.event_type, seen.both, seen.only_current) == (EventType.ZONE_ENTRY, 1, 0)
    # Nobody labelled anything, so nothing may be called an error.
    text = result.model_dump_json()
    assert result.labels == "none" and result.comparison_id is None
    assert not any(word in text for word in ("false_positive", "precision", "recall", str(site.name), "sample.avi"))
    new = disk(site) - before
    assert {Path(name).parent.name for name in new} == {"shadow-evaluations", "locks"}
    assert repository.list_events()[1] == 0 and len(repository.list_runs()) == 1
    assert children() <= running
    assert authorized_shadow_reader(account()).latest("person") == result


def test_the_same_evaluation_gives_the_same_answer(site, repository) -> None:
    first, second = go(repository), go(repository)
    drop = {"current_runtime", "candidate_runtime"}
    assert first.recordings[0].model_dump(exclude=drop) == second.recordings[0].model_dump(exclude=drop)


def test_a_part_of_a_recording_is_called_a_part(site, repository) -> None:
    item = go(repository, budget=SMALL.model_copy(update={"start_s": 1.0, "seconds": 1.0})).recordings[0]
    assert (item.coverage.start_s, item.coverage.end_s, item.coverage.frames) == (1.0, 1.9, 10)
    assert not item.coverage.complete and item.current_runtime is None


def test_a_slow_candidate_is_dropped_and_the_rest_is_a_part(site, repository, monkeypatch) -> None:
    monkeypatch.setenv("SHADOW_FAKE", "slow")
    item = go(repository, budget=SMALL.model_copy(update={"frame_ms": 30})).recordings[0]
    assert item.coverage.stopped == "too_slow" and not item.coverage.complete
    assert item.coverage.frames == 15 and item.classes[0].only_candidate == 0


def test_settings_that_cannot_be_proven_are_not_claimed(site, repository, synthetic_video) -> None:
    add_run(repository, site, synthetic_video, run_id="run-2", config_hash="b" * 64)
    (run,) = [item for item in repository.list_runs() if item.manifest.run_id == "run-2"]
    in_use = load_config(Path("configs/final_config.yaml"))
    weights = site / in_use.config.perception.detector.model, site / "models/new.pt"
    job = shadow._recording(run, "person", weights, in_use, (site,))
    assert job.settings == "in_use" and job.current.zones is None and job.current.config.camera.id == "cam01"
    assert job.current.config.perception.detector.model != job.candidate.config.perception.detector.model
    same = [side.config.model_copy(deep=True) for side in (job.current, job.candidate)]
    for config in same:
        config.perception.detector.model = ""
        assert not config.output.write_db and not config.perception.worker_id.enabled
    assert same[0] == same[1]
    (site / "yolo11n-pose.pt").unlink()
    with pytest.raises(ShadowStopped) as problem:
        shadow._recording(run, "person", weights, in_use, (site,))
    assert problem.value.code == "model_file_missing"


def test_models_with_other_classes_are_refused(site, repository, monkeypatch) -> None:
    from lumen.eval import comparison_run
    from lumen.eval.comparison import ModelRef
    from lumen.eval.shadow import Job, ShadowError

    monkeypatch.setattr(comparison_run, "model_ref", lambda path: ModelRef(
        name=path.name, sha256="a", classes=("person", *(["dog"] if path.name == "new.pt" else []))))
    job = Job("person", (site / "models/old.pt", site / "models/new.pt"), 0.5, 960, (), SMALL)
    with pytest.raises(ShadowError, match="different_classes"):
        evaluate(job, lambda step, share: None)


# ---------- Which recordings ----------


def test_only_real_finished_recordings_are_used(site, repository, synthetic_video, tmp_path) -> None:
    other = tmp_path / "other.avi"
    writer = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(3):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    fake = make_manifest(recorded_ml=True).models[0].model_copy(update={"backend": "fake"})
    for name, code, changes in (
        ("demo", "demonstration", {"models": [fake]}),
        ("made-up", "demonstration", {"timestamp_source": TimestampSource.SYNTHETIC}),
        ("live", "live_recording", {"video_path": "live://camera/cam01"}),
        ("stream", "video_gone", {"video_path": "rtsp://camera/1"}),
        ("gone", "video_gone", {"video_path": str(tmp_path / "none.mp4")}),
        ("swapped", "video_changed", {"video_path": str(other)}),
    ):
        add_run(repository, site, synthetic_video, run_id=name, **changes)
        with pytest.raises(ShadowStopped) as problem:
            go(repository, runs=[name])
        assert problem.value.code == code
    assert [run.manifest.run_id for run in shadow._choose(repository, None, Budget(recordings=20))] == ["run-1"]
    assert stored(site) == []


def test_permissions_cameras_and_the_public_demo(site, repository, synthetic_video, monkeypatch) -> None:
    with pytest.raises(AuthorizationError):
        go(repository, context=account(Role.REVIEWER, "cam01"))
    with pytest.raises(AuthorizationError):
        authorized_shadow_reader(account(Role.REVIEWER, "cam01"))
    # An account limited to one camera, with the right to manage models.
    limited = account(Role.REVIEWER, "cam02", extra=[Permission.MODELS_MANAGE])
    for runs in (None, ["run-1"]):
        with pytest.raises(ShadowStopped, match="No finished recording"):
            go(repository, context=limited, runs=runs)
    add_run(repository, site, synthetic_video, run_id="run-2", camera_id="cam02")
    result = go(repository, runs=["run-1"])
    assert authorized_shadow_reader(limited).all() == []
    path = stored(site)[0]
    both = result.model_copy(update={
        "recordings": (*result.recordings, result.recordings[0].model_copy(update={"camera_id": "cam02"}))})
    path.write_text(both.model_dump_json())
    (seen,) = authorized_shadow_reader(limited).all("person")
    assert [item.camera_id for item in seen.recordings] == ["cam02"]
    path.with_name("20990101-broken.json").write_text("{")
    assert len(authorized_shadow_reader(account()).all()) == 1
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="public demo"):
        go(repository)
    with pytest.raises(AuthorizationError):
        authorized_shadow_reader(account())


# ---------- It always lets go ----------


@pytest.mark.parametrize(("mode", "code"), [("memory", "out_of_memory"), ("crash", "worker_crashed")])
def test_a_failed_model_leaves_nothing_behind(site, repository, monkeypatch, mode, code) -> None:
    running = children()
    monkeypatch.setenv("SHADOW_FAKE", mode)
    with pytest.raises(ShadowStopped) as problem:
        go(repository)
    assert problem.value.code == code
    assert children() <= running and stored(site) == [] and not resources.looks_locked("shadow")


HOLD = (
    "import sys; from lumen.dashboard.inference_resources import _try_lock; held = _try_lock(sys.argv[1]); "
    "print('held', flush=True); sys.stdin.readline()")


def hold(name: str) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-c", HOLD, name], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "held"
    return process


@pytest.mark.parametrize("why", ["live_running", "visitor", "training", "memory_needed", "timeout", "no_longer_allowed"])
def test_it_ends_at_once_when_something_goes_first(site, repository, monkeypatch, why) -> None:
    running = children()
    monkeypatch.setenv("SHADOW_FAKE", "stuck")
    others, began = [], []
    budget, recheck = SMALL, None
    if why == "timeout":
        budget = SMALL.model_copy(update={"timeout_s": 1.0})
    if why == "no_longer_allowed":
        recheck = lambda: None if began else account()  # noqa: E731

    def progress(step: str, share: float) -> None:
        if began:
            return
        if why in {"live_running", "visitor"}:
            others.append(hold("live" if why == "live_running" else "guest-1"))
        elif why == "training":
            monkeypatch.setattr(model_training, "running_job", lambda: object())
        elif why == "memory_needed":
            monkeypatch.setattr(resources, "free_memory_mb", lambda: -1.0)
        began.append(monotonic())

    start = monotonic()
    try:
        with pytest.raises(ShadowStopped) as problem:
            go(repository, budget=budget, recheck=recheck, progress=progress)
        assert problem.value.code == why
        # A stuck model would need a minute for its first picture.
        assert monotonic() - (began[0] if began else start) < 15
    finally:
        for process in others:
            process.communicate("\n")
    assert children() <= running and stored(site) == []


def test_it_does_not_start_beside_anything(site, repository, monkeypatch) -> None:
    monkeypatch.setattr(shadow, "_supervise", lambda *_: pytest.fail("must not start"))

    def refused() -> str:
        with pytest.raises(ShadowStopped) as problem:
            go(repository)
        return problem.value.code

    for name, code in (("live", "live_running"), ("guest-0", "visitor"), ("shadow", "another_evaluation")):
        process = hold(name)
        assert refused() == code
        process.communicate("\n")
    with monkeypatch.context() as patch:
        patch.setattr(resources, "gpu_status", lambda: {"free_mb": 6000.0, "load": 80.0})
        assert refused() == "graphics_card_busy"
        patch.setattr(resources, "gpu_status", lambda: {"free_mb": 50.0, "load": 0.0})
        assert refused() == "too_little_memory"
    # What a visitor needs stays free, unless there are no visitors.
    monkeypatch.setenv("LUMEN_GUEST_MIN_FREE_MEMORY_MB", "5000")
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 8000.0)
    get_settings.cache_clear()
    assert refused() == "too_little_memory"
    monkeypatch.setenv("LUMEN_GUEST_CAMERAS", "0")
    get_settings.cache_clear()
    others = shadow._Others(get_settings())
    assert others.admit(SMALL) is None


def test_an_analysis_that_writes_is_noticed(site) -> None:
    others = shadow._Others(get_settings())
    folder = site / "out/run-new"
    folder.mkdir(parents=True)
    with (folder / "frames.jsonl").open("w") as handle:
        handle.write("a")
        handle.flush()
        assert others.busy() is None
        handle.write("b" * 10_000)
        handle.flush()
        others._looked = float("-inf")
        assert others.busy() == "analysis_running"
        others._looked = float("-inf")
        assert others.busy() is None
    (folder / "manifest.json").write_text("{}")


def test_looking_at_a_lock_never_takes_it(site) -> None:
    resources._locks_dir().mkdir(parents=True, exist_ok=True)
    (resources._locks_dir() / "guest-0.lock").touch()
    assert not resources.looks_locked("nothing-there")
    stop, failed = Flag(), []

    def look() -> None:
        while not stop.is_set():
            resources.looks_locked("guest-0")

    watcher = Thread(target=look)
    watcher.start()
    try:
        for _ in range(300):
            held = resources.hold_guest_slots(1)
            if held is None:
                failed.append(1)
            else:
                held[0].close()
    finally:
        stop.set()
        watcher.join()
    assert not failed


# ---------- Production does not notice ----------


def production(root: Path, repository, name: str, detector=None) -> dict:
    """Analyze the recording as the dashboard does, and return everything that production keeps or sends."""
    loaded = load_config(root / "config.yaml")
    config = loaded.config.model_copy(deep=True)
    config.output.write_db = True
    alerts, order = [], []
    result = run_ingestion(
        video_path=root / "sample.avi", camera_id="cam01", loaded_config=replace(loaded, config=config),
        start_time="2026-01-05T08:00:00Z", probe_container=False, output_dir=root / "production" / name, run_id=name,
        detector=detector or FakeDetector({index: [person(20 + index)] for index in range(30)}),
        tracker=FakeTracker(), repository=repository,
        on_frame=lambda image, frame: order.append((frame.frame_index, int(image.sum()))),
        on_event_opened=lambda event: alerts.append((event.event_type, event.key, event.start_video_time_s)),
    )
    events, _ = repository.list_events()
    ids = {item.event_id: str(number) for number, item in enumerate(events)}

    def plain(text: str) -> str:
        for event_id, number in ids.items():
            text = text.replace(event_id, number)
        return text.replace(name, "RUN")

    # Times of the clock and durations differ between any two runs.
    drop = {"created_at", "processing_ms", "stage_timings_ms"}
    rows = [
        {key: value for key, value in json.loads(plain(line)).items() if key not in drop}
        for path in (result.frames_path, result.detections_path, result.events_path)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    saved = [plain(item.model_dump_json(exclude={"created_at"})) for item in events if item.run_id == name]
    files = sorted(plain(str(path.relative_to(result.output_dir))) for path in result.output_dir.rglob("*"))
    return {"alerts": alerts, "order": order, "rows": rows, "saved": saved, "files": files}


def test_production_is_the_same_beside_an_evaluation(site, repository, monkeypatch) -> None:
    alone = production(site, repository, "alone")
    assert len(alone["alerts"]) == 1 and len(alone["saved"]) == 1 and len(alone["order"]) == 30
    monkeypatch.setenv("SHADOW_FAKE", "slow")
    # Here both must really run side by side, so the evaluation is not told about the other one.
    monkeypatch.setattr(shadow._Others, "busy", lambda self: None)
    started, results = Flag(), []
    worker = Thread(target=lambda: results.append(go(
        repository, runs=["run-1"], progress=lambda step, share: started.set())))
    worker.start()
    assert started.wait(60)
    beside = production(site, repository, "beside")
    worker.join(60)
    assert beside == alone
    assert results[0].recordings[0].coverage.frames == 30


@pytest.mark.parametrize("mode", ["fine", "slow", "memory", "broken", "revoked"])
def test_production_is_the_same_with_a_tap(site, repository, mode) -> None:
    alone = production(site, repository, "alone")
    release = Flag()

    def candidate(frame):
        frame[:] = 0  # Even a model that paints on its picture must not reach the original.
        if mode == "slow":
            release.wait(5)
        if mode == "memory":
            raise MemoryError
        if mode == "broken":
            raise ValueError("broken")
        return [person(20)]

    tap = ShadowTap(
        FakeDetector({index: [person(20 + index)] for index in range(30)}), candidate, every=1, waiting=2,
        budget_ms=100, allowed=lambda: mode != "revoked")
    begin = perf_counter()
    beside = production(site, repository, "beside", tap)
    took = perf_counter() - begin
    assert beside == alone
    summary = tap.summary()
    if mode == "slow":
        # One picture is being worked on and two wait. All others are dropped, and nobody waited for them.
        assert took < 5 and summary.offered == 30 and summary.dropped >= 27 and summary.compared == 0
        assert not tap.close(timeout=0.05)
        release.set()
    elif mode == "fine":
        assert summary.stopped is None and summary.compared + summary.dropped <= summary.offered
    else:
        sleep(0.2)
        assert tap.stopped == {"memory": "out_of_memory", "broken": "failed", "revoked": "no_longer_allowed"}[mode]
    assert tap.close() and tap._queue.empty()


def test_a_tap_stops_a_model_that_stays_slow_and_counts_agreement() -> None:
    frame = np.zeros((120, 160, 3), np.uint8)
    slow = ShadowTap(
        FakeDetector({}), lambda _: sleep(0.02) or [], every=1, waiting=1, budget_ms=1)
    end = monotonic() + 10
    while slow.stopped is None and monotonic() < end:
        slow.detect(frame, frame_index=0, camera_id="c")
        sleep(0.005)
    assert slow.stopped == "too_slow" and slow.close()
    tap = ShadowTap(FakeDetector({0: [person(10)]}), lambda _: [person(10, 0.4), person(80)], every=2, waiting=5)
    for _ in range(4):
        tap.detect(frame, frame_index=0, camera_id="c")
    end = monotonic() + 10
    while len(tap._pairs) < 2 and monotonic() < end:
        sleep(0.01)
    summary = tap.summary()
    assert (summary.offered, summary.compared, summary.dropped) == (2, 2, 0)
    assert (summary.classes[0].both, summary.classes[0].only_candidate) == (2, 2)
    assert tap.close()


def test_live_shadow_is_not_connected() -> None:
    assert LIVE_SHADOW_OFF_BECAUSE
    root = Path(__file__).resolve().parents[1] / "src/lumen"
    users = {path.name for path in root.rglob("*.py") if "shadow_live" in path.read_text(encoding="utf-8")}
    assert users == set()


def test_the_command(site, repository, monkeypatch) -> None:
    from lumen.eval.shadow import ShadowResult

    result = go(repository)
    assert isinstance(result, ShadowResult) and result.created_at > datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(shadow, "run_shadow", lambda *_, **options: result)
    shown = CliRunner().invoke(app, ["shadow-models", "--model", "person", "--candidate", "new.pt"])
    assert shown.exit_code == 0 and "10 only from the candidate" in shown.output
    assert "does not say which model is right" in shown.output

    def stopped(*_, **__):
        raise ShadowStopped("visitor")

    monkeypatch.setattr(shadow, "run_shadow", stopped)
    shown = CliRunner().invoke(app, ["shadow-models", "--model", "person", "--candidate", "new.pt"])
    assert shown.exit_code == 1 and "visitor" in shown.output.lower()
