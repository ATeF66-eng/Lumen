"""Training from reviews: fair test split, strict comparison, and a switch that can be undone."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import psutil
import pytest

from lumen.config import get_settings, load_config
from lumen.dashboard import model_training
from lumen.dashboard.model_training import (
    Job,
    model_in_use,
    read_job,
    running_job,
    start_training,
    stop_training,
    use_configured_model,
    use_model,
)
from lumen.dashboard.pipeline_config import resolve_local_checkpoints
from lumen.eval import review_learning
from lumen.eval.review_learning import Score, compare, learn_from_reviews, match, split_recordings
from lumen.schemas import DismissalReason, EventType, ReviewStatus
from lumen.storage import Repository
from tests.helpers import make_manifest
from tests.test_review_training import PHONE_FRAME, event


def score(found: int, false: int, objects: int = 100) -> Score:
    return Score(images=100, objects=objects, found=found, false=false)


@pytest.mark.parametrize(
    ("reviews_new", "general_new", "better"),
    [
        (score(90, 2), score(90, 10), True),
        (score(85, 5), score(90, 10), False),
        (score(90, 2), score(89, 10), False),
        (score(90, 2), score(90, 11), False),
    ],
)
def test_a_model_must_improve_on_reviews_and_not_get_worse(reviews_new, general_new, better) -> None:
    assert compare(score(85, 5), reviews_new, score(90, 10), general_new)[0] is better


def test_nothing_to_gain_when_the_current_model_is_right() -> None:
    assert not compare(score(100, 0), score(100, 0), score(90, 10), score(95, 5))[0]


def test_recordings_never_change_sides() -> None:
    counts = {f"run-{index}": 5 + index for index in range(12)}
    first = split_recordings(dict(list(counts.items())[:6]), {})
    second = split_recordings(counts, first)
    assert {run: second[run] for run in first} == first
    held = sum(counts[run] for run, side in second.items() if side == "test")
    assert 0 < held <= 0.25 * sum(counts.values())
    assert set(split_recordings({"a": 40, "b": 3, "c": 30, "d": 30}, {}).values()) == {"train", "test"}


def test_matching_needs_the_same_class_and_place() -> None:
    expected = [[0, 0, 10, 10, 1.0], [50, 50, 60, 60, 1.0]]
    predicted = [
        [0, 0, 10, 9, 1.0, 0.9], [0, 0, 10, 10, 1.0, 0.8], [50, 50, 60, 60, 0.0, 0.9],
    ]
    assert match(expected, predicted) == (1, 2)


def _reviewed_runs(repository: Repository, root: Path, count: int) -> None:
    for index in range(count):
        run_id = f"run-{index}"
        folder = root / run_id
        (folder / "keyframes").mkdir(parents=True)
        picture = np.random.default_rng(index).integers(0, 255, (9, 12, 3), np.uint8)
        cv2.imwrite(str(folder / "keyframes/evt-1_clean.jpg"), cv2.resize(picture, (1200, 900)))
        (folder / "detections.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in PHONE_FRAME), encoding="utf-8"
        )
        item = event(EventType.POSSIBLE_PHONE_USE).model_copy(
            update={"event_id": f"evt-{index}", "run_id": run_id}
        )
        manifest = make_manifest(run_id=run_id).model_copy(update={"video_path": f"clip-{index}.mp4"})
        repository.save_run(manifest, folder, events=[item])
        repository.review_event(
            f"evt-{index}", ReviewStatus.DISMISSED, note="x", dismissal_reason=DismissalReason.TABLET
        )


def _base(root: Path) -> Path:
    for part in ("train", "test"):
        for kind in ("images", "labels"):
            (root / part / kind).mkdir(parents=True)
        for index in range(4):
            # Keep real practice samples as well as one exact duplicate of a test image.
            level = 0 if part == "test" else 50 * index
            cv2.imwrite(str(root / part / f"images/{index}.jpg"), np.full((64, 64, 3), level, np.uint8))
            (root / part / f"labels/{index}.txt").write_text("")
    return root


def test_held_out_recordings_are_never_trained_on(tmp_path, repository, monkeypatch) -> None:
    _reviewed_runs(repository, tmp_path / "runs", 6)
    seen: dict[str, set[str]] = {}

    def train(current, data, recipe, work, progress):
        for part in ("train", "test"):
            seen[part] = {path.stem for path in (data.parent / part / "images").iterdir()}
        return current

    monkeypatch.setattr(review_learning, "_train", train)
    monkeypatch.setattr(review_learning, "blend", lambda current, trained, out: out.write_bytes(b"n"))
    monkeypatch.setattr(
        review_learning, "score_model",
        lambda weights, folder, **_: score(100, 0 if weights.name == "candidate.pt" else 3),
    )
    options = dict(
        current=tmp_path / "now.pt", confidence=0.5, base=_base(tmp_path / "base"),
        split_file=tmp_path / "split.json", progress=lambda step, share: None,
    )
    with pytest.raises(ValueError, match="Not enough reviews yet: 6"):
        learn_from_reviews(repository, "phone", work=tmp_path / "small", **options)
    report, _ = learn_from_reviews(
        repository, "phone", work=tmp_path / "work", min_images=6, **options
    )
    assert report.better
    split = json.loads((tmp_path / "split.json").read_text())["phone"]
    held = {f"evt-{run.removeprefix('run-')}" for run, side in split.items() if side == "test"}
    assert held
    assert {name.split("_")[0] for name in seen["test"]} == held
    assert not any(evt in name for evt in held for name in seen["train"])
    assert any(name.startswith("practice_") for name in seen["train"])
    assert "practice_0" not in seen["train"]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LUMEN_USB_MODEL_ROOT", str(tmp_path))
    get_settings.cache_clear()
    (tmp_path / "models").mkdir()
    yield tmp_path
    get_settings.cache_clear()


def test_only_a_better_model_can_be_used_and_undone(workspace: Path) -> None:
    configured = model_in_use("phone")
    checkpoint = "models/phone_reviews_1.pt"
    (workspace / checkpoint).write_bytes(b"new")
    good = Job(workspace, "phone", "finished", "", 1.0, {"better": True}, checkpoint)
    with pytest.raises(ValueError, match="passed the comparison"):
        use_model(Job(workspace, "phone", "finished", "", 1.0, {"better": False}, checkpoint))
    use_model(good)
    assert model_in_use("phone") == checkpoint

    config = load_config(Path("configs/final_config.yaml"))
    for stage in (config.config.perception.detector, config.config.perception.pose,
                  config.config.perception.phone_detection, config.config.perception.ppe,
                  config.config.perception.person_check):
        path = workspace / stage.model
        path.write_bytes(b"old")
    resolved = resolve_local_checkpoints(config, (workspace,)).config.perception
    assert Path(resolved.phone_detection.model) == workspace / checkpoint
    assert Path(resolved.ppe.model).name == "ppe_yolo11s.pt"

    (workspace / checkpoint).unlink()
    resolved = resolve_local_checkpoints(config, (workspace,)).config.perception
    assert Path(resolved.phone_detection.model) == workspace / configured
    use_configured_model("phone")
    assert model_in_use("phone") == configured


def test_one_job_runs_at_a_time_and_only_that_job_is_stopped(workspace, monkeypatch) -> None:
    import subprocess
    import sys

    real = subprocess.Popen
    monkeypatch.setattr(
        model_training.subprocess, "Popen",
        lambda command, **options: real(
            [sys.executable, "-c", "import time; time.sleep(60)"], **options
        ),
    )
    job = start_training("phone")
    assert running_job() == job
    with pytest.raises(ValueError, match="already training"):
        start_training("ppe")
    (job.folder / "data").mkdir()
    stop_training(job)
    stopped = read_job(job.folder)
    assert (stopped.state, stopped.step) == ("stopped", "Stopped by you.")
    assert not (job.folder / "data").exists()
    assert running_job() is None


def test_a_reused_process_number_is_not_the_job(workspace: Path) -> None:
    folder = workspace / "job"
    folder.mkdir()
    (folder / "status.json").write_text(json.dumps({"model": "phone", "state": "running"}))
    (folder / "process.json").write_text(json.dumps({"pid": os.getpid(), "started": 1.0}))
    assert read_job(folder).state == "failed"
    stop_training(read_job(folder))
    assert psutil.pid_exists(os.getpid())
