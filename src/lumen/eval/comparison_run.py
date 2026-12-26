"""Prepare test sets and run models for :mod:`lumen.eval.comparison`.

Every image of a test set is checked against the training images before a model sees it. Images of reviews are
written to a temporary folder only and are gone afterwards.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from lumen.eval.comparison import (
    ExampleSource,
    ImageSet,
    Item,
    ModelRef,
    Predictions,
    Row,
    RuntimeComparison,
    RuntimeSide,
    Setup,
)
from lumen.eval.review_training import (
    MODEL_CLASSES,
    _inside,
    _read_detections,
    _sample,
    _Skip,
    export_review_training,
)
from lumen.pipeline.manifest import get_git_state
from lumen.storage import Repository, StoredRun

_GONE = {"the image was deleted", "the run's detections were deleted"}
#: Two pictures are near copies if at most this many of 256 brightness steps differ, and also the small pictures.
NEAR_BITS = 10
_NEAR_GRAY = 6.0
_WARMUP = 20
_TIMED = 120
#: The same model measured twice must agree this well, or something else used the computer.
_STEADY = 0.15


@dataclass(frozen=True)
class Fingerprint:
    """What is needed to find the same picture again: its content, its size, and a tiny copy."""

    sha256: str
    width: int
    height: int
    bits: tuple[int, int, int, int]
    gray: bytes


def fingerprint(path: Path) -> Fingerprint:
    """Read one image and describe it."""
    return describe(path.read_bytes())


def describe(data: bytes) -> Fingerprint:
    """Describe an encoded image."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("not an image")
    small = cv2.resize(image, (17, 16), interpolation=cv2.INTER_AREA)
    words = np.packbits(small[:, 1:] > small[:, :-1]).view(np.uint64)
    return Fingerprint(
        hashlib.sha256(data).hexdigest(), image.shape[1], image.shape[0],
        tuple(int(word) for word in words), small[:, :16].tobytes(),
    )


def fingerprints(paths: Sequence[Path], cache: Path | None = None) -> dict[Path, Fingerprint]:
    """Describe many images. ``cache`` keeps the result by size and time of the files; it holds no image."""
    known: dict[str, list] = {}
    if cache is not None and cache.is_file():
        try:
            known = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            known = {}
    found, fresh = {}, []
    for path in paths:
        stat = path.stat()
        key = f"{path.parent.parent.name}/{path.name}|{stat.st_size}|{stat.st_mtime_ns}"
        if key in known:
            sha, width, height, bits, gray = known[key]
            found[path] = Fingerprint(sha, width, height, tuple(bits), bytes.fromhex(gray))
        else:
            fresh.append((path, key))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (path, key), item in zip(fresh, pool.map(fingerprint, [path for path, _ in fresh]), strict=True):
            found[path] = item
            known[key] = [item.sha256, item.width, item.height, item.bits, item.gray.hex()]
    if cache is not None and fresh:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known), encoding="utf-8")
    return found


def find_seen(test: Sequence[Fingerprint], training: Sequence[Fingerprint]) -> list[str | None]:
    """Say for each test image whether training holds the same or nearly the same picture."""
    known = {item.sha256 for item in training}
    result: list[str | None] = ["identical" if item.sha256 in known else None for item in test]
    if not training or not test:
        return result
    base = np.array([item.bits for item in training], dtype=np.uint64)
    grays = np.array([np.frombuffer(item.gray, np.uint8) for item in training], dtype=np.int16)
    for index, item in enumerate(test):
        if result[index] is not None:
            continue
        distance = np.bitwise_count(base ^ np.array(item.bits, dtype=np.uint64)).sum(axis=1)
        close = np.flatnonzero(distance <= NEAR_BITS)
        if len(close):
            gray = np.frombuffer(item.gray, np.uint8).astype(np.int16)
            if np.abs(grays[close] - gray).mean(axis=1).min() <= _NEAR_GRAY:
                result[index] = "near_identical"
    return result


def scenes(items: Sequence[Fingerprint], groups: Sequence[str]) -> list[str]:
    """Join images that look alike or share a group, so that one scene counts as one."""
    parent = list(range(len(items)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first: dict[str, int] = {}
    for index, group in enumerate(groups):
        parent[root(index)] = root(first.setdefault(group, index))
    bits = np.array([item.bits for item in items], dtype=np.uint64).reshape(-1, 4)
    grays = np.array([np.frombuffer(item.gray, np.uint8) for item in items], dtype=np.int16)
    for index in range(len(items)):
        distance = np.bitwise_count(bits[index + 1:] ^ bits[index]).sum(axis=1)
        for other in np.flatnonzero(distance <= 3 * NEAR_BITS) + index + 1:
            if np.abs(grays[other] - grays[index]).mean() <= 2 * _NEAR_GRAY:
                parent[root(int(other))] = root(index)
    return [f"scene{root(index)}" for index in range(len(items))]


def _boxes(label: Path, size: Fingerprint) -> tuple[tuple[float, ...], ...] | None:
    """Read a YOLO label in pixels. No file means unknown, an empty file means nothing is there."""
    if not label.is_file():
        return None
    rows = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        kind, x, y, w, h = (float(value) for value in line.split())
        rows.append((
            (x - w / 2) * size.width, (y - h / 2) * size.height,
            (x + w / 2) * size.width, (y + h / 2) * size.height, kind,
        ))
    return tuple(rows)


def _photo(model: str, stem: str) -> str:
    """Return the name of the photo an image was cut from."""
    return stem.rsplit("_", 1)[0] if model == "ppe" else stem


def _pictures(folder: Path) -> list[Path]:
    return sorted((folder / "images").iterdir()) if (folder / "images").is_dir() else []


def general_set(base: Path, model: str, cache: Path | None = None) -> tuple[ImageSet, dict[str, Path]]:
    """Return the fixed test images of one model, checked against its practice images."""
    test, training = _pictures(base / "test"), _pictures(base / "train")
    if not test:
        raise ValueError(f"The test images for the {model} model are missing. Run scripts/prepare_review_base.py once.")
    known = fingerprints([*test, *training], cache)
    marks = [known[path] for path in test]
    seen = find_seen(marks, [known[path] for path in training])
    groups = scenes(marks, [_photo(model, path.stem) for path in test])
    classes = MODEL_CLASSES[model]
    items = tuple(
        Item(
            name=path.name, sha256=mark.sha256, group=group,
            expected=_boxes(base / "test/labels" / f"{path.stem}.txt", mark), labelled=frozenset(classes),
            source=ExampleSource(kind="general", name=path.name, sha256=mark.sha256), seen=was,
        ) for path, mark, group, was in zip(test, marks, groups, seen, strict=True)
    )
    return ImageSet("general", classes, items, len(training)), {path.name: path for path in test}


def recording_identity(run: StoredRun) -> str:
    """Name the recording behind a run. Two analyses of one video file share it; live sessions never do."""
    manifest = run.manifest
    if manifest.video_path.startswith("live://"):
        return f"live:{manifest.run_id}"
    name = manifest.video_path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return f"{name}|{manifest.source_width}x{manifest.source_height}|{manifest.duration_s:.1f}"


def review_set(
    repository: Repository, model: str, sides: dict[str, str], work: Path
) -> tuple[ImageSet | None, dict[str, Path], str | None]:
    """Return the held-out review images, and the reason why some or all are missing.

    ``sides`` maps runs to ``train`` or ``test``, as the training job stored them. It is only read here.
    """
    if "test" not in sides.values():
        return None, {}, "no_held_out_reviews"
    export = work / "export"
    result = export_review_training(repository, export)
    if result.out_dir is None:
        return None, {}, "review_images_expired"
    with (export / "samples.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["image"].startswith(f"{model}/")]
    held = [row for row in rows if sides.get(row["run_id"]) == "test"]
    if not held:
        return None, {}, "review_images_expired"
    others = [row for row in rows if sides.get(row["run_id"]) == "train"]
    # The recording counts even if its images are gone, because a model may have learned from them.
    learned = {
        recording_identity(run) for run_id, side in sides.items()
        if side == "train" and (run := repository.get_run(run_id)) is not None
    }
    paths = {row["image"]: export / row["image"] for row in rows}
    known = fingerprints(list(paths.values()))
    marks = [known[paths[row["image"]]] for row in held]
    seen = find_seen(marks, [known[paths[row["image"]]] for row in others])
    classes = MODEL_CLASSES[model]
    items = []
    for row, mark, was in zip(held, marks, seen, strict=True):
        run, path = repository.get_run(row["run_id"]), paths[row["image"]]
        if run is not None and recording_identity(run) in learned:
            was = "repeated_recording"
        event = repository.get_event(row["event_id"])
        labelled = frozenset(classes)
        if model == "ppe":
            # The review decided these items only. The boxes of the others came from a model.
            missing = set(event.params.get("missing_items", ())) if event is not None else set()
            labelled = frozenset(name for name in classes if name.removeprefix("no_") in missing)
        items.append(Item(
            name=path.name, sha256=mark.sha256, group=row["run_id"],
            expected=_boxes(export / model / "labels" / f"{path.stem}.txt", mark), labelled=labelled, seen=was,
            source=ExampleSource(
                kind="reviews", name=path.name, sha256=mark.sha256, event_id=row["event_id"], run_id=row["run_id"],
                camera_id=row["camera_id"], frame_index=int(path.stem.rsplit("_", 1)[1]),
            ),
        ))
    return ImageSet("reviews", classes, tuple(items), len(others)), {
        path.name: path for path in (paths[row["image"]] for row in held)
    }, "some_review_images_expired" if _GONE & set(result.skipped) else None


def review_picture(repository: Repository, source: ExampleSource) -> np.ndarray | None:
    """Cut the picture of a reviewed example again. ``None`` when its evidence is gone or was changed."""
    event = None if source.event_id is None else repository.get_event(source.event_id)
    run = None if event is None else repository.get_run(event.run_id)
    if event is None or run is None or source.frame_index is None or event.run_id != source.run_id:
        return None
    frame = next((item for item in event.evidence.training_frames if item.frame_index == source.frame_index), None)
    detections = _inside(run.output_dir, run.manifest.outputs.get("detections", "detections.jsonl"))
    path = None if frame is None else _inside(run.output_dir, frame.path)
    image = None if path is None else cv2.imread(str(path))
    if image is None or detections is None:
        return None
    try:
        found = _read_detections(detections, {source.frame_index})[source.frame_index]
        crop = _sample(event, found, (image.shape[1], image.shape[0])).crop(image)
    except _Skip:
        return None
    done, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not done or hashlib.sha256(data.tobytes()).hexdigest() != source.sha256:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------- Models ----------


def _load(weights: Path):
    from ultralytics import YOLO

    return YOLO(weights)


def model_ref(weights: Path) -> ModelRef:
    """Identify a model file by its content."""
    names = _load(weights).names
    return ModelRef(
        name=weights.name, sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        classes=tuple(str(names[index]) for index in sorted(names)),
    )


def setup_for(image_size: int, confidence: float, *, seed: int = 0) -> Setup:
    """Return the settings training uses to judge a model, with everything needed to repeat them."""
    import torch
    import ultralytics

    commit, dirty = get_git_state()
    return Setup(
        image_size=image_size, confidence=confidence, nms_iou=0.5, batch=16, seed=seed,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        versions={
            "lumen": f"{commit or 'unknown'}{' with local changes' if dirty else ''}",
            "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "opencv": cv2.__version__, "python": platform.python_version(),
        },
    )


def _predict(model, frames: list[np.ndarray], setup: Setup) -> list[list[Row]]:
    results = model.predict(
        frames, imgsz=setup.image_size, conf=setup.confidence, iou=setup.nms_iou, rect=False, verbose=False)
    return [
        [[*box, kind, score] for box, kind, score in zip(
            item.boxes.xyxy.tolist(), item.boxes.cls.tolist(), item.boxes.conf.tolist(), strict=True)]
        for item in results
    ]


def _seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict(
    weights: Path, reference: ModelRef, images: ImageSet, paths: dict[str, Path], setup: Setup,
    progress: Callable[[float], None] = lambda _: None,
) -> Predictions:
    """Run one model on every image of a set."""
    _seed(setup.seed)
    model, names, boxes = _load(weights), sorted(item.name for item in images.items), {}
    for start in range(0, len(names), setup.batch):
        part = names[start:start + setup.batch]
        frames = [cv2.imread(str(paths[name])) for name in part]
        boxes.update(zip(part, _predict(model, frames, setup), strict=True))
        progress(min(1.0, (start + len(part)) / len(names)))
    return Predictions(reference, images.digest, setup.digest, boxes)


def _time(model, frames: Sequence[np.ndarray], setup: Setup) -> list[float]:
    taken = []
    for frame in frames:
        begin = perf_counter()
        _predict(model, [frame], setup)
        taken.append(perf_counter() - begin)
    return taken


def summarize_runtime(
    rounds: Sequence[Sequence[Sequence[float]]], peaks: Sequence[float | None], *, device: str, warmup: int
) -> RuntimeComparison:
    """Turn two timed rounds per model into percentiles, if the rounds agree with each other."""
    if any(not part for model in rounds for part in model):
        return RuntimeComparison(available=False, reasons=("not_measured",))
    for first, second in rounds:
        a, b = float(np.median(first)), float(np.median(second))
        if abs(a - b) > _STEADY * min(a, b):
            return RuntimeComparison(available=False, reasons=("computer_was_busy",), device=device, warmup=warmup)
    sides = []
    for model, peak in zip(rounds, peaks, strict=True):
        taken = np.array([value for part in model for value in part])
        sides.append(RuntimeSide(
            p50_ms=round(float(np.percentile(taken, 50)) * 1000, 2),
            p95_ms=round(float(np.percentile(taken, 95)) * 1000, 2),
            images_per_second=round(len(taken) / float(taken.sum()), 1), peak_gpu_mb=peak, samples=len(taken),
        ))
    return RuntimeComparison(
        available=True, device=device, warmup=warmup, current=sides[0], candidate=sides[1] if len(sides) > 1 else None,
    )


def measure_runtime(weights: Sequence[Path], pictures: Iterable[Path], setup: Setup) -> RuntimeComparison:
    """Time the models on the same images in the order A, B, B, A, so that a slow drift hits both alike."""
    import torch

    chosen = list(pictures)
    chosen = chosen[:: max(1, len(chosen) // _TIMED)][:_TIMED]
    if len(chosen) < _TIMED // 2:
        return RuntimeComparison(available=False, reasons=("too_few_images",))
    frames = [cv2.imread(str(path)) for path in chosen]
    peaks: list[float | None] = []
    for path in weights:
        # Alone on the card, so that the other model does not count.
        peak = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = _load(path)
        _time(model, frames[:_WARMUP], setup)
        if torch.cuda.is_available():
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        del model
        peaks.append(peak)
    models = [_load(path) for path in weights]
    for model in models:
        _time(model, frames[:_WARMUP], setup)
    rounds: list[list[list[float]]] = [[] for _ in models]
    for order in (range(len(models)), reversed(range(len(models)))):
        for index in order:
            rounds[index].append(_time(models[index], frames, setup))
    return summarize_runtime(rounds, peaks, device=setup.device, warmup=_WARMUP)

