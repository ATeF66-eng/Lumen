"""Which reviewed images may be used for training, and why the others may not.

The labels still come from :mod:`lumen.eval.review_training`. This module only keeps images out: those of recordings
that are kept aside for testing, copies of them, and demonstrations.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from lumen.eval.comparison_run import (
    Fingerprint,
    describe,
    find_seen,
    fingerprints,
    recording_identity,
)
from lumen.eval.review_training import (
    MODEL_CLASSES,
    ExportGate,
    ReviewTrainingResult,
    export_review_training,
    reviewed_model,
)
from lumen.schemas import Event
from lumen.storage import Repository, StoredRun

DEMONSTRATION = "it comes from a demonstration, not from a camera"
KEPT_ASIDE = "the recording is kept aside for testing"
COPY = "it is a copy of a recording that is kept aside for testing"
LOOKS_LIKE_TEST = "it looks the same as an image that is kept aside for testing"


def is_demonstration(run: StoredRun) -> bool:
    """Say whether the detections or the pictures of a run were made up."""
    coverage = run.manifest.rule_coverage
    origin = coverage.provenance if coverage else None
    return any((model.backend or "").lower() == "fake" for model in run.manifest.models) or (
        origin is not None and (origin.perception == "fake" or origin.input_kind == "synthetic"))


class RealRecordings(ExportGate):
    """Keep demonstrations out. The training job uses it and divides the recordings itself."""

    def event(self, event: Event, run: StoredRun) -> str | None:
        return DEMONSTRATION if is_demonstration(run) else None


def read_sides(path: Path) -> dict[str, dict[str, str]]:
    """Read which recordings each model keeps aside. The training job writes this file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        model: {str(run): str(side) for run, side in sides.items()}
        for model, sides in (data.items() if isinstance(data, dict) else ()) if isinstance(sides, dict)
    }


class _Collect(RealRecordings):
    """Look at the pictures of recordings kept aside without writing them anywhere."""

    def __init__(self, sides: Mapping[str, Mapping[str, str]]) -> None:
        self._sides = sides
        self.seen: dict[str, list[Fingerprint]] = {model: [] for model in MODEL_CLASSES}

    def event(self, event: Event, run: StoredRun) -> str | None:
        model = reviewed_model(event)
        kept = model is not None and self._sides.get(model, {}).get(event.run_id) == "test"
        return None if kept else "not kept aside"

    def picture(self, model: str, image: np.ndarray) -> str | None:
        self.seen[model].append(_describe(image))
        return "only looked at"


def _describe(image: np.ndarray) -> Fingerprint:
    done, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not done:
        raise ValueError("the picture cannot be described")
    return describe(data.tobytes())


class TrainingOnly(RealRecordings):
    """Let only images through that no test uses, now or later."""

    def __init__(
        self, repository: Repository, sides: Mapping[str, Mapping[str, str]], base: Path | None = None,
        cache: Path | None = None, fixed: Mapping[str, Path] | None = None,
    ) -> None:
        self._sides = sides
        self._kept = {
            model: {
                recording_identity(run) for run_id, side in runs.items()
                if side == "test" and (run := repository.get_run(run_id)) is not None
            } for model, runs in sides.items()
        }
        collected = _Collect(sides)
        export_review_training(repository, None, gate=collected)
        self._tests = collected.seen
        folders = {} if base is None else {model: base / model / "test/images" for model in MODEL_CLASSES}
        for model, folder in {**folders, **(fixed or {})}.items():
            if folder.is_dir():
                known = fingerprints(sorted(folder.iterdir()), None if cache is None else cache / f"images-{model}.json")
                self._tests[model] = [*self._tests[model], *known.values()]

    def event(self, event: Event, run: StoredRun) -> str | None:
        if (problem := super().event(event, run)) is not None:
            return problem
        model = reviewed_model(event)
        if model is None:
            return None
        if self._sides.get(model, {}).get(event.run_id) == "test":
            return KEPT_ASIDE
        return COPY if recording_identity(run) in self._kept.get(model, set()) else None

    def picture(self, model: str, image: np.ndarray) -> str | None:
        return LOOKS_LIKE_TEST if find_seen([_describe(image)], self._tests[model])[0] else None


def export_for_training(
    repository: Repository, out_dir: Path | None, *, sides: Mapping[str, Mapping[str, str]],
    base: Path | None = None, cache: Path | None = None, fixed: Mapping[str, Path] | None = None,
) -> ReviewTrainingResult:
    """Run the existing export without anything that is kept aside. ``None`` as folder only counts.

    The download, the command line, and the training job all use this, so there is one answer to what may be learned from.
    ``base`` holds the fixed test images of every model. ``fixed`` names the folder of a model that is somewhere else.
    """
    return export_review_training(repository, out_dir, gate=TrainingOnly(repository, sides, base, cache, fixed))


def exported_images(folder: Path | None, model: str) -> list[dict[str, str]]:
    """Return the rows of an export that belong to one model."""
    if folder is None:
        return []
    with (folder / "samples.csv").open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["image"].startswith(f"{model}/")]


def without_test_images(
    practice: Sequence[Path], tests: Sequence[Path], model: str, cache: Path | None = None,
) -> list[Path]:
    """Return practice images that no test shows again. An image of one flat color shows nothing that could be remembered."""
    known = fingerprints([*practice, *tests], None if cache is None else cache / f"images-{model}.json")
    seen = find_seen([known[path] for path in practice], [known[path] for path in tests])
    return [path for path, was in zip(practice, seen, strict=True)
            if was is None or len(set(known[path].gray)) == 1]
