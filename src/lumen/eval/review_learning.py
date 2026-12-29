"""Train a model from reviews and decide whether it is really better.

The result is judged on images no training job uses: reviews from held-out recordings, and a fixed
set of older test images. The rule in :func:`compare` is fixed, so a model cannot be argued in.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from lumen.eval.review_training import MODEL_CLASSES, export_review_training
from lumen.storage import Repository

MIN_IMAGES = 30
MIN_RECORDINGS = 4
_TEST_SHARE = 0.25
_REVIEW_SHARE = 0.2
_MAX_REPEATS = 8

Progress = Callable[[str, float], None]


@dataclass(frozen=True)
class Recipe:
    """Short fine-tuning settings for one model."""

    imgsz: int
    batch: int
    epochs: int
    practice_images: int


RECIPES: dict[str, Recipe] = {
    "phone": Recipe(imgsz=512, batch=16, epochs=4, practice_images=4000),
    "ppe": Recipe(imgsz=512, batch=16, epochs=6, practice_images=2000),
    "person": Recipe(imgsz=960, batch=6, epochs=3, practice_images=1500),
}


@dataclass(frozen=True)
class Score:
    """Results on one set of images at the threshold Lumen really uses."""

    images: int
    objects: int
    found: int
    false: int

    @property
    def mistakes(self) -> int:
        """Missed objects plus false boxes."""
        return self.objects - self.found + self.false


@dataclass(frozen=True)
class LearningReport:
    """The current and the new model on the same images."""

    model: str
    reviews_current: Score
    reviews_new: Score
    general_current: Score
    general_new: Score
    training_images: int
    better: bool
    reason: str

    def to_dict(self) -> dict:
        """Return plain JSON data."""
        return asdict(self)


def compare(
    reviews_current: Score, reviews_new: Score, general_current: Score, general_new: Score,
) -> tuple[bool, str]:
    """Accept only fewer mistakes on held-out reviews without getting worse at everything else."""
    if reviews_current.mistakes == 0:
        return False, "The current model already gets every held-out review right."
    if reviews_new.mistakes >= reviews_current.mistakes:
        return False, "The new model makes no fewer mistakes on held-out reviews."
    if general_new.found < general_current.found - 0.005 * general_current.objects:
        return False, "The new model misses more objects in the older test images."
    if general_new.false > general_current.false * 1.05:
        return False, "The new model gives more false detections in the older test images."
    return True, "Fewer mistakes on held-out reviews, and no worse on the older test images."


def split_recordings(counts: dict[str, int], known: dict[str, str]) -> dict[str, str]:
    """Hold out whole recordings. A recording keeps its side forever, so tests stay unseen."""
    split = {run: known[run] for run in counts if run in known}
    new = sorted(set(counts) - set(split))
    random.Random(0).shuffle(new)
    # Small recordings first, so the held-out part never swallows most of the images.
    for run in sorted(new, key=counts.__getitem__):
        total = sum(counts[item] for item in split) + counts[run]
        held = sum(counts[item] for item in split if split[item] == "test")
        split[run] = "test" if held + counts[run] <= _TEST_SHARE * total else "train"
    if split and "test" not in split.values():
        movable = [run for run in new if split[run] == "train"]
        if movable:
            split[min(movable, key=lambda run: (counts[run], run))] = "test"
    return split


def _link(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _add(folder: Path, image: Path, name: str) -> None:
    label = image.parent.parent / "labels" / f"{image.stem}.txt"
    for part in ("images", "labels"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    _link(image, folder / "images" / f"{name}{image.suffix}")
    _link(label, folder / "labels" / f"{name}.txt")


def _inside(box: list[float], other: list[float]) -> float:
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    areas = sum((item[2] - item[0]) * (item[3] - item[1]) for item in (box, other))
    return shared / (areas - shared)


def match(expected: list[list[float]], predicted: list[list[float]]) -> tuple[int, int]:
    """Count found objects and false boxes. Rows are ``x1, y1, x2, y2, class[, confidence]``."""
    free = list(expected)
    false = 0
    for box in sorted(predicted, key=lambda row: -row[5]):
        same = [item for item in free if item[4] == box[4] and _inside(box, item) >= 0.5]
        if same:
            free.remove(max(same, key=lambda item: _inside(box, item)))
        else:
            false += 1
    return len(expected) - len(free), false


def score_model(weights: Path, folder: Path, *, imgsz: int, confidence: float) -> Score:
    """Score one checkpoint on a folder of images and YOLO labels."""
    from ultralytics import YOLO

    model = YOLO(weights)
    images = sorted((folder / "images").iterdir())
    objects = found = false = 0
    for start in range(0, len(images), 16):
        batch = images[start : start + 16]
        frames = [cv2.imread(str(path)) for path in batch]
        results = model.predict(
            frames, imgsz=imgsz, conf=confidence, iou=0.5, rect=False, verbose=False
        )
        for path, frame, result in zip(batch, frames, results, strict=True):
            height, width = frame.shape[:2]
            expected = []
            for line in (folder / "labels" / f"{path.stem}.txt").read_text().splitlines():
                kind, x, y, w, h = (float(value) for value in line.split())
                expected.append([
                    (x - w / 2) * width, (y - h / 2) * height,
                    (x + w / 2) * width, (y + h / 2) * height, kind,
                ])
            boxes = result.boxes
            predicted = [
                [*box, kind, conf] for box, kind, conf in zip(
                    boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True
                )
            ]
            hits, wrong = match(expected, predicted)
            objects += len(expected)
            found += hits
            false += wrong
    return Score(len(images), objects, found, false)


def _train(current: Path, data: Path, recipe: Recipe, work: Path, progress: Progress) -> Path:
    from ultralytics import YOLO

    model = YOLO(current)

    def report(trainer) -> None:
        done = trainer.epoch + 1
        progress(f"Training: round {done} of {recipe.epochs} done", 0.15 + 0.6 * done / recipe.epochs)

    model.add_callback("on_train_epoch_end", report)
    # One loader process: more of them exhausted the memory of a 16 GB computer.
    model.train(
        data=str(data), epochs=recipe.epochs, patience=0, imgsz=recipe.imgsz, batch=recipe.batch,
        workers=1, optimizer="AdamW", lr0=2e-4, lrf=0.05, cos_lr=True, warmup_epochs=0.5,
        mosaic=0.3, close_mosaic=1, mixup=0, scale=0.4, translate=0.1, degrees=5, erasing=0,
        seed=7, plots=False, val=False, project=str(work), name="run", exist_ok=True, verbose=False,
    )
    weights = work / "run/weights/last.pt"
    if not weights.is_file():
        raise RuntimeError("training stopped before it saved a model")
    return weights


def blend(current: Path, trained: Path, out: Path) -> None:
    """Average both checkpoints. Earlier phone and person models were best as such a blend."""
    from ultralytics import YOLO

    model = YOLO(current)
    model.model.float()
    other = YOLO(trained).model.float().state_dict()
    for name, value in model.model.state_dict().items():
        if value.is_floating_point():
            value.copy_((value + other[name].to(value.device)) / 2)
    model.save(out)


def learn_from_reviews(
    repository: Repository,
    model: str,
    *,
    current: Path,
    confidence: float,
    base: Path,
    work: Path,
    split_file: Path,
    progress: Progress,
    min_images: int = MIN_IMAGES,
    min_recordings: int = MIN_RECORDINGS,
    cache: Path | None = None,
) -> tuple[LearningReport, Path]:
    """Train and judge one model. Returns the report and the new checkpoint.

    Nothing that any test uses is learned from: the same rules as for the download of training images decide that. The needed
    number of reviews is checked again afterwards. ``cache`` keeps fingerprints of images between jobs, and no image.
    """
    # Imported here, because the evaluation behind it uses the scores of this module.
    from lumen.eval.review_eligibility import (
        RealRecordings,
        export_for_training,
        exported_images,
        without_test_images,
    )

    recipe = RECIPES[model]
    if not (base / "train/images").is_dir() or not (base / "test/images").is_dir():
        raise ValueError(
            f"The practice images for the {model} model are missing. "
            "Run scripts/prepare_review_base.py once."
        )
    progress("Collecting your reviews", 0.02)
    export = work / "export"
    result = export_review_training(repository, export, gate=RealRecordings())
    rows = exported_images(result.out_dir, model)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["run_id"]] = counts.get(row["run_id"], 0) + 1
    if len(rows) < min_images or len(counts) < min_recordings:
        raise ValueError(
            f"Not enough reviews yet: {len(rows)} usable image(s) from {len(counts)} recording(s). "
            f"At least {min_images} from {min_recordings} recordings are needed."
        )
    known = json.loads(split_file.read_text(encoding="utf-8")) if split_file.is_file() else {}
    split = split_recordings(counts, known.get(model, {}))
    if set(split.values()) != {"train", "test"}:
        raise ValueError("Review events from more recordings, so some can be kept for testing.")
    known[model] = {**known.get(model, {}), **split}

    progress("Leaving out what the tests use", 0.04)
    allowed = {row["image"] for row in exported_images(export_for_training(
        repository, work / "allowed", sides={model: known[model]}, fixed={model: base / "test/images"}, cache=cache,
    ).out_dir, model)}
    # Only the names were needed. The pictures are in the export already.
    shutil.rmtree(work / "allowed", ignore_errors=True)
    held = [row for row in rows if split[row["run_id"]] == "test"]
    training = [row for row in rows if split[row["run_id"]] == "train" and row["image"] in allowed]
    # Up to a quarter is kept for testing. The rest of what is needed has to be there after leaving copies out.
    needed = max(1, math.ceil((1 - _TEST_SHARE) * min_images))
    recordings = {row["run_id"] for row in (*held, *training)}
    if len(training) < needed or len(recordings) < min_recordings:
        raise ValueError(
            f"Not enough reviews yet: {len(training)} image(s) are left for training, and {len(recordings)} recording(s). "
            f"{len(rows) - len(held) - len(training)} image(s) show what a test already uses. "
            f"At least {needed} images and {min_recordings} recordings are needed."
        )
    split_file.write_text(json.dumps(known, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    progress("Mixing in practice images", 0.06)
    practice = sorted((base / "train/images").iterdir())
    practice = random.Random(7).sample(practice, min(len(practice), recipe.practice_images))
    practice = without_test_images(
        practice, [*sorted((base / "test/images").iterdir()), *(export / row["image"] for row in held)], model, cache)
    repeats = min(_MAX_REPEATS, max(1, round(_REVIEW_SHARE * len(practice) / len(training))))
    data = work / "data"
    for path in practice:
        _add(data / "train", path, f"practice_{path.stem}")
    for row in held:
        path = export / row["image"]
        _add(data / "test", path, path.stem)
    for row in training:
        path = export / row["image"]
        for copy in range(repeats):
            _add(data / "train", path, f"review{copy}_{path.stem}")
    # JSON is valid YAML. The held-out part is listed only because Ultralytics wants a ``val``.
    (data / "data.yaml").write_text(
        json.dumps({
            "path": data.resolve().as_posix(), "train": "train/images", "val": "test/images",
            "names": list(MODEL_CLASSES[model]),
        }),
        encoding="utf-8",
    )
    progress("Training: starting", 0.15)
    trained = _train(current, data / "data.yaml", recipe, work, progress)
    candidate = work / "candidate.pt"
    blend(current, trained, candidate)
    scores = []
    for number, (weights, folder) in enumerate((
        (current, data / "test"), (candidate, data / "test"),
        (current, base / "test"), (candidate, base / "test"),
    )):
        progress("Comparing with the current model", 0.76 + 0.04 * number)
        scores.append(score_model(weights, folder, imgsz=recipe.imgsz, confidence=confidence))
    better, reason = compare(*scores)
    return LearningReport(model, *scores, len(training), better, reason), candidate
