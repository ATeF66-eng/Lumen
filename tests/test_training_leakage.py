"""What a test uses is never learned from, whichever way training images are made."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumen.eval import review_learning
from lumen.eval.comparison_run import review_set
from lumen.eval.review_eligibility import export_for_training, exported_images, without_test_images
from lumen.eval.review_learning import Score, learn_from_reviews
from lumen.schemas import ModelInfo
from tests.test_model_comparison import noise, reviewed


class Job:
    """One training job with a stub instead of the training itself."""

    def __init__(self, repository, root: Path, monkeypatch) -> None:
        self.repository, self.root = repository, root
        self.split, self.used, self.practice = root / "split.json", set(), set()
        self.base = root / "base/phone"
        for part in ("train", "test"):
            for kind in ("images", "labels"):
                (self.base / part / kind).mkdir(parents=True)
        self.picture("train", "practice", noise(900, (90, 120)))
        self.picture("test", "fixed", noise(901, (90, 120)))

        def train(current, data, recipe, work, progress):
            for path in (data.parent / "train/images").iterdir():
                (self.used if path.name.startswith("review") else self.practice).add(path.stem.split("_")[1])
            return current

        monkeypatch.setattr(review_learning, "_train", train)
        monkeypatch.setattr(review_learning, "blend", lambda a, b, out: out.write_bytes(b"x"))
        monkeypatch.setattr(review_learning, "score_model", lambda *_, **__: Score(1, 1, 1, 0))

    def picture(self, part: str, name: str, image) -> None:
        cv2.imwrite(str(self.base / part / f"images/{name}.jpg"), image)
        (self.base / part / f"labels/{name}.txt").write_text("")

    def sides(self, *test: int, count: int) -> dict[str, str]:
        sides = {f"run-{index}": "test" if index in test else "train" for index in range(count)}
        self.split.write_text(json.dumps({"phone": sides}), encoding="utf-8")
        return sides

    def learn(self, **options):
        self.used.clear()
        self.practice.clear()
        shutil.rmtree(self.root / "work", ignore_errors=True)
        return learn_from_reviews(
            self.repository, "phone", current=self.root / "now.pt", confidence=0.5, base=self.base, work=self.root / "work",
            split_file=self.split, progress=lambda *_: None, **{"min_images": 4, "min_recordings": 4, **options})[0]

    def exported(self, sides) -> set[str]:
        out = self.root / "download"
        shutil.rmtree(out, ignore_errors=True)
        result = export_for_training(self.repository, out, sides={"phone": sides}, base=self.base.parent)
        return {row["event_id"] for row in exported_images(result.out_dir, "phone")}


@pytest.fixture
def job(repository, tmp_path, monkeypatch) -> Job:
    return Job(repository, tmp_path, monkeypatch)


def same_picture(root: Path, source: int, target: int) -> None:
    name = "keyframes/evt-1_clean.jpg"
    (root / f"run-{target}" / name).write_bytes((root / f"run-{source}" / name).read_bytes())


def test_both_ways_learn_from_exactly_the_same_images(job) -> None:
    root = job.root / "runs"
    for index in range(10):
        reviewed(job.repository, root, index, video="C:\\v\\Shift.mp4" if index == 0 else "/x/shift.mp4" if index == 1 else None)
    reviewed(job.repository, root, 10, models=[ModelInfo(name="f", backend="fake", device="cpu")])
    # 0 is kept aside, 1 is another analysis of it, 2 has its picture, 3 is a picture of the fixed test, 10 is a demonstration.
    same_picture(root, 0, 2)
    sides = job.sides(0, count=10)
    found, paths, _ = review_set(job.repository, "phone", {"run-3": "test"}, job.root / "prepared")
    shutil.copy(paths[found.items[0].name], job.base / "test/images/of-run-3.jpg")
    report = job.learn()
    assert job.used == job.exported(sides) == {f"evt-{index}" for index in range(4, 10)}
    assert report.training_images == 6


def test_a_kept_recording_counts_after_its_pictures_expired(job) -> None:
    """The first analysis was deleted by the retention, but the same video was analyzed again."""
    root = job.root / "runs"
    for index in range(7):
        reviewed(job.repository, root, index, video="hall.mp4" if index in (0, 1) else None)
    sides = job.sides(0, 6, count=7)
    (root / "run-0/keyframes/evt-1_clean.jpg").unlink()
    job.learn()
    assert job.used == job.exported(sides) == {"evt-2", "evt-3", "evt-4", "evt-5"}


def test_the_needed_number_counts_what_is_left(job) -> None:
    root = job.root / "runs"
    for index in range(8):
        reviewed(job.repository, root, index)
    for copy in range(1, 5):
        same_picture(root, 0, copy)
    job.sides(0, count=8)
    before = job.split.read_text(encoding="utf-8")
    # Eight reviews are enough, but four of them show the picture that is kept aside.
    with pytest.raises(ValueError, match=r"3 image\(s\) are left for training, and 4 recording\(s\). 4 image\(s\) show"):
        job.learn(min_images=8)
    with pytest.raises(ValueError, match="Not enough reviews yet"):
        job.learn(min_recordings=5)
    assert not job.used and job.split.read_text(encoding="utf-8") == before
    assert job.learn(min_images=4).training_images == 3


def test_practice_images_repeat_no_test(job) -> None:
    root = job.root / "runs"
    for index in range(6):
        reviewed(job.repository, root, index)
    sides = job.sides(0, count=6)
    held, paths, _ = review_set(job.repository, "phone", sides, job.root / "prepared")
    fixed = cv2.imread(str(job.base / "test/images/fixed.jpg"))
    job.picture("train", "same", fixed)
    shutil.copy(job.base / "test/images/fixed.jpg", job.base / "train/images/same.jpg")
    # Saved again a little brighter: no byte is the same, but every eye sees that the picture is.
    job.picture("train", "nearly", np.clip(fixed.astype(int) + 2, 0, 255).astype(np.uint8))
    shutil.copy(paths[held.items[0].name], job.base / "train/images/review.jpg")
    (job.base / "train/labels/review.txt").write_text("")
    job.learn()
    assert job.practice == {"practice"}


def test_identical_flat_pictures_are_excluded_even_with_a_cache(job, tmp_path) -> None:
    for part in ("train", "test"):
        job.picture(part, "black", np.zeros((64, 64, 3), np.uint8))
    job.picture("train", "white", np.full((64, 64, 3), 255, np.uint8))
    practice, tests = (sorted((job.base / part / "images").iterdir()) for part in ("train", "test"))
    allowed = [path for path in practice if path.name != "black.jpg"]
    assert without_test_images(practice, tests, "phone") == allowed
    # The fingerprints are kept for the next job. They are no pictures.
    assert without_test_images(practice, tests, "phone", tmp_path / "kept") == allowed
    assert without_test_images(practice, tests, "phone", tmp_path / "kept") == allowed
    assert [path.name for path in (tmp_path / "kept").iterdir()] == ["images-phone.json"]


def test_fractional_minimum_rounds_up_after_filtering(job) -> None:
    root = job.root / "runs"
    for index in range(30):
        reviewed(job.repository, root, index)
    job.sides(0, count=30)
    for index in range(1, 7):
        same_picture(root, 0, index)
    assert job.learn(min_images=30).training_images == 23
    same_picture(root, 0, 7)
    with pytest.raises(ValueError, match=r"22 image.*At least 23 images"):
        job.learn(min_images=30)
    assert not job.used


def test_no_second_copy_of_the_pictures_stays(job) -> None:
    for index in range(6):
        reviewed(job.repository, job.root / "runs", index)
    job.sides(0, count=6)
    job.learn()
    assert not (job.root / "work/allowed").exists() and (job.root / "work/export").is_dir()
