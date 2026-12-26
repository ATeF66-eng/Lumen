"""Compare two models on the same images, and say what is not known.

This module holds the result types and the counting. It loads no model and reads no image, see
:mod:`lumen.eval.comparison_run` for that. Boxes are matched by :func:`lumen.eval.review_learning.match` and a
candidate is judged by :func:`lumen.eval.review_learning.compare`, the same functions that training uses.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, Field

from lumen.eval.annotations import EventAnnotationFile
from lumen.eval.events import EventEvaluation, evaluate_events
from lumen.eval.review_learning import Score, _inside, compare, match
from lumen.schemas import Event, EventType, LumenModel

COMPARISON_SCHEMA_VERSION = "1.0"
#: Raise it whenever matching or counting changes, because old numbers are not comparable then.
EVALUATION_VERSION = "1"
MATCH_IOU = 0.5
MIN_LABELLED_HOURS = 0.5
_RESAMPLES = 1000

Row = list[float]


class _ResultModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelRef(_ResultModel):
    """A model file, known by its content. The name is only a label."""

    name: str
    sha256: str
    classes: tuple[str, ...]


class Setup(_ResultModel):
    """Everything besides the model that can change a number."""

    image_size: int
    confidence: float
    nms_iou: float
    match_iou: float = MATCH_IOU
    letterbox: Literal["square"] = "square"
    batch: int
    device: str
    seed: int
    evaluation_version: str = EVALUATION_VERSION
    versions: dict[str, str] = Field(default_factory=dict)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class Leakage(_ResultModel):
    """Test images that training may have seen. They are left out of the metrics."""

    checked_against: int
    identical: int
    near_identical: int
    repeated_recording: int
    #: Images left out for any of these reasons.
    left_out: int


class SetManifest(_ResultModel):
    """The exact images and labels of a test set, as one fingerprint."""

    name: Literal["general", "reviews"]
    digest: str | None
    images: int
    #: Groups of images that belong together, such as one photo or one scene.
    groups: int | None = None
    unlabelled: int = 0
    leakage: Leakage | None = None


class ClassMetrics(_ResultModel):
    """Results for one class. ``None`` is unknown, zero is zero."""

    name: str
    labelled: bool
    images: int
    objects: int | None = None
    true_positives: int | None = None
    false_positives: int | None = None
    false_negatives: int | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None

    @classmethod
    def of(cls, name: str, images: int, counts: tuple[int, int, int] | None) -> ClassMetrics:
        """Build the metrics from true positives, false positives, and false negatives."""
        if counts is None or images == 0:
            return cls(name=name, labelled=False, images=images)
        hits, false, missed = counts
        return cls(
            name=name, labelled=True, images=images, objects=hits + missed, true_positives=hits,
            false_positives=false, false_negatives=missed, precision=_share(hits, hits + false),
            recall=_share(hits, hits + missed), f1=_share(2 * hits, 2 * hits + false + missed),
        )


class Change(_ResultModel):
    """The difference candidate minus current. The interval says how far chance alone could move it."""

    class_name: str
    metric: Literal["recall", "false_per_100_images"]
    current: float
    candidate: float
    difference: float
    low: float
    high: float
    verdict: Literal["better", "worse", "no_clear_difference"]


class SetComparison(_ResultModel):
    """Both models on one test set."""

    manifest: SetManifest
    current: tuple[ClassMetrics, ...] = ()
    candidate: tuple[ClassMetrics, ...] = ()
    changes: tuple[Change, ...] = ()
    #: Why there are no numbers, or no comparison.
    reasons: tuple[str, ...] = ()


class EventSide(_ResultModel):
    event_type: EventType
    labelled: bool
    metrics: ClassMetrics
    false_alarms_per_hour: float | None = None


class EventComparison(_ResultModel):
    """Whole observations matched by time and place. Never mixed with boxes."""

    available: bool
    reasons: tuple[str, ...] = ()
    labelled_hours: float | None = None
    min_temporal_iou: float | None = None
    current: tuple[EventSide, ...] = ()
    candidate: tuple[EventSide, ...] = ()


class RuntimeSide(_ResultModel):
    p50_ms: float
    p95_ms: float
    images_per_second: float
    peak_gpu_mb: float | None
    samples: int


class RuntimeComparison(_ResultModel):
    """Speed of the plain model files, one image at a time, after a warm-up."""

    available: bool
    reasons: tuple[str, ...] = ()
    device: str | None = None
    warmup: int | None = None
    current: RuntimeSide | None = None
    candidate: RuntimeSide | None = None


class Decision(_ResultModel):
    """What Lumen's fixed rule said. ``better`` is None when the rule was never applied."""

    better: bool | None
    reason: str
    source: Literal["training_job", "same_rule", "none"]


class ExampleSource(_ResultModel):
    """Where an image can be found again. No image is stored with a comparison."""

    kind: Literal["general", "reviews"]
    name: str
    sha256: str
    event_id: str | None = None
    run_id: str | None = None
    camera_id: str | None = None
    frame_index: int | None = None


class Example(_ResultModel):
    """The real boxes of both models on one image: ``x1, y1, x2, y2, class[, confidence]``."""

    source: ExampleSource
    expected: tuple[tuple[float, ...], ...]
    current: tuple[tuple[float, ...], ...]
    candidate: tuple[tuple[float, ...], ...]


class ModelComparison(_ResultModel):
    """The complete, read-only answer. It switches nothing and holds no image and no path."""

    schema_version: Literal["1.0"] = COMPARISON_SCHEMA_VERSION
    comparison_id: str
    created_at: datetime
    model: Literal["phone", "ppe", "person"]
    current: ModelRef | None
    candidate: ModelRef | None
    setup: Setup | None
    sets: tuple[SetComparison, ...]
    events: EventComparison
    runtime: RuntimeComparison
    decision: Decision
    examples: tuple[Example, ...] = ()
    #: What cannot be answered, and why.
    missing: tuple[str, ...] = ()

    def set_named(self, name: str) -> SetComparison | None:
        """Return the ``general`` or the ``reviews`` part."""
        return next((item for item in self.sets if item.manifest.name == name), None)


def _share(part: int, whole: int) -> float | None:
    return None if whole == 0 else part / whole


# ---------- Test sets and predictions ----------


@dataclass(frozen=True)
class Item:
    """One test image with its labels. ``expected`` is None when nobody labelled it."""

    name: str
    sha256: str
    group: str
    expected: tuple[tuple[float, ...], ...] | None
    #: The classes the label speaks about.
    labelled: frozenset[str]
    source: ExampleSource
    #: ``identical``, ``near_identical``, or ``repeated_recording`` if training may have seen it.
    seen: str | None = None


@dataclass(frozen=True)
class ImageSet:
    """The labelled images of one test set."""

    name: Literal["general", "reviews"]
    classes: tuple[str, ...]
    items: tuple[Item, ...]
    checked_against: int | None = None

    @property
    def digest(self) -> str:
        """Change with every image, label, class map, or group."""
        rows = [
            [item.name, item.sha256, item.group, item.expected, sorted(item.labelled), item.seen]
            for item in sorted(self.items, key=lambda item: item.name)
        ]
        return hashlib.sha256(json.dumps([self.name, self.classes, rows]).encode()).hexdigest()

    @property
    def usable(self) -> tuple[Item, ...]:
        """The labelled images that training did not see."""
        return tuple(item for item in self.items if item.expected is not None and item.seen is None)

    def manifest(self) -> SetManifest:
        seen = [item.seen for item in self.items if item.seen is not None]
        return SetManifest(
            name=self.name, digest=self.digest, images=len(self.usable),
            groups=len({item.group for item in self.usable}),
            unlabelled=sum(item.expected is None for item in self.items),
            leakage=None if self.checked_against is None else Leakage(
                checked_against=self.checked_against, identical=seen.count("identical"),
                near_identical=seen.count("near_identical"),
                repeated_recording=seen.count("repeated_recording"), left_out=len(seen),
            ),
        )


@dataclass(frozen=True)
class Predictions:
    """The boxes one model gave for one test set with one setup."""

    model: ModelRef
    set_digest: str
    setup_digest: str
    boxes: Mapping[str, Sequence[Row]] = field(repr=False)


def judge(expected: Sequence[Sequence[float]], predicted: Sequence[Row]) -> tuple[list[bool], list[bool]]:
    """Say which objects were found and which boxes are right, one by one, in the way ``match`` counts them."""
    found, right = [False] * len(expected), [False] * len(predicted)
    for index in sorted(range(len(predicted)), key=lambda item: -predicted[item][5]):
        free = [number for number, done in enumerate(found) if not done]
        # Asking for one pair at a time keeps a single definition of "the same place".
        fits = [number for number in free if match([list(expected[number])], [predicted[index]])[0]]
        if fits:
            best = max(fits, key=lambda number: _inside(predicted[index], list(expected[number])))
            found[best] = right[index] = True
    return found, right


def _count(expected: Sequence[Sequence[float]], predicted: Sequence[Row], kind: int) -> tuple[int, int, int]:
    wanted = [list(row) for row in expected if row[4] == kind]
    hits, false = match(wanted, [row for row in predicted if row[4] == kind])
    return hits, false, len(wanted) - hits


def _table(images: ImageSet, predictions: Predictions, kind: int) -> tuple[np.ndarray, list[str]]:
    """Return hits, false boxes, and misses for every image that is labelled for one class."""
    name = images.classes[kind]
    items = [item for item in images.usable if name in item.labelled]
    rows = [_count(item.expected or (), predictions.boxes[item.name], kind) for item in items]
    return np.array(rows, dtype=np.int64).reshape(-1, 3), [item.group for item in items]


def total_score(images: ImageSet, predictions: Predictions) -> Score:
    """Count like the training job does: every labelled image, all classes together."""
    items = [item for item in images.items if item.expected is not None]
    pairs = [match([list(row) for row in item.expected or ()], list(predictions.boxes[item.name])) for item in items]
    return Score(
        len(items), sum(len(item.expected or ()) for item in items),
        sum(hits for hits, _ in pairs), sum(false for _, false in pairs),
    )


def _changes(name: str, current: np.ndarray, candidate: np.ndarray, groups: Sequence[str]) -> list[Change]:
    """Compare both models on resampled groups, so that images of one scene do not count as proof many times."""
    if not len(current):
        return []
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    size = int(index.max()) + 1
    sums = np.zeros((2, size, 4))
    for side, table in enumerate((current, candidate)):
        np.add.at(sums[side], index, np.column_stack([table, np.ones(len(table))]))
    picks = np.random.default_rng(0).integers(size, size=(_RESAMPLES, size))

    def values(totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hits, false, missed, images = np.moveaxis(totals, -1, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return hits / (hits + missed), 100 * false / images

    drawn = [values(side[picks].sum(axis=1)) for side in sums]
    exact = [values(side.sum(axis=0)) for side in sums]
    found = []
    for number, (metric, better) in enumerate((("recall", 1), ("false_per_100_images", -1))):
        before, after = float(exact[0][number]), float(exact[1][number])
        spread = drawn[1][number] - drawn[0][number]
        spread = spread[np.isfinite(spread)]
        if not np.isfinite([before, after]).all() or not len(spread):
            continue
        low, high = (float(value) for value in np.percentile(spread, (2.5, 97.5)))
        # One group cannot show how much groups differ.
        verdict = "no_clear_difference"
        if size > 1 and (low > 0 or high < 0):
            verdict = "better" if (low > 0) == (better > 0) else "worse"
        found.append(Change(
            class_name=name, metric=metric, current=before, candidate=after, difference=after - before,
            low=low, high=high, verdict=verdict,
        ))
    return found


def compare_set(
    images: ImageSet, setup: Setup, current: Predictions, candidate: Predictions | None
) -> SetComparison:
    """Return the metrics of both models. Unequal images or settings give a reason and no numbers."""
    manifest = images.manifest()
    sides = [current] if candidate is None else [current, candidate]
    problems = []
    if any(side.set_digest != images.digest for side in sides):
        problems.append("unequal_test_sets")
    if any(side.setup_digest != setup.digest for side in sides):
        problems.append("unequal_settings")
    if any(tuple(side.model.classes) != images.classes for side in sides):
        problems.append("different_classes")
    if not problems and any(item.name not in side.boxes for side in sides for item in images.items):
        problems.append("missing_predictions")
    if not problems and not images.usable:
        problems.append("every_image_was_seen_in_training" if any(
            item.seen for item in images.items) else "nothing_labelled")
    if problems:
        return SetComparison(manifest=manifest, reasons=tuple(problems))
    metrics: list[list[ClassMetrics]] = [[], []]
    changes: list[Change] = []
    for kind, name in enumerate(images.classes):
        tables = []
        for index, side in enumerate(sides):
            table, groups = _table(images, side, kind)
            counts = tuple(int(value) for value in table.sum(axis=0)) if len(table) else None
            metrics[index].append(ClassMetrics.of(name, len(table), counts))
            tables.append(table)
        if len(tables) == 2:
            changes += _changes(name, *tables, groups)
    return SetComparison(
        manifest=manifest, current=tuple(metrics[0]), candidate=tuple(metrics[1]), changes=tuple(changes),
    )


def pick_examples(
    images: ImageSet, current: Predictions, candidate: Predictions | None, limit: int = 24
) -> tuple[Example, ...]:
    """Return images on which the two models make a different number of mistakes, the largest difference first."""
    if candidate is None:
        return ()

    def mistakes(item: Item, side: Predictions) -> int:
        hits, false = match([list(row) for row in item.expected or ()], list(side.boxes[item.name]))
        return len(item.expected or ()) - hits + false

    ranked = sorted(
        ((mistakes(item, candidate) - mistakes(item, current), item) for item in images.usable),
        key=lambda pair: (-abs(pair[0]), pair[1].name),
    )
    # As many that got worse as got better, so the choice favors no model.
    better = [item for change, item in ranked if change < 0]
    worse = [item for change, item in ranked if change > 0]
    half = limit // 2
    chosen = [*better[:max(half, limit - len(worse))], *worse[:max(half, limit - len(better))]]

    def plain(rows: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(round(float(value), 3) for value in row) for row in rows)

    return tuple(
        Example(
            source=item.source, expected=plain(item.expected or ()), current=plain(current.boxes[item.name]),
            candidate=plain(candidate.boxes[item.name]),
        ) for item in chosen
    )


# ---------- The rule, whole observations, and old jobs ----------


def decide(
    reviews: tuple[Score, Score] | None, general: tuple[Score, Score] | None
) -> Decision:
    """Apply the rule of the training job. It needs both test sets."""
    if reviews is None or general is None:
        which = "held-out reviews" if reviews is None else "general test images"
        return Decision(better=None, reason=f"The rule was not applied: there are no {which}.", source="none")
    better, reason = compare(*reviews, *general)
    return Decision(better=better, reason=reason, source="same_rule")


def _in_labelled(moment: float, labelled: Sequence[tuple[float, float]]) -> bool:
    return any(start <= moment < end for start, end in labelled)


def compare_events(
    annotations: EventAnnotationFile | None,
    current: Sequence[Event],
    candidate: Sequence[Event],
    *,
    camera_id: str,
    labelled: Sequence[tuple[float, float]] | None,
    labelled_types: frozenset[EventType],
    min_temporal_iou: float = 0.3,
) -> EventComparison:
    """Match whole observations inside the time a person really labelled.

    ``labelled`` are stretches in video seconds in which every observation of ``labelled_types`` was written down.
    Without them a detection outside the labels could be right, so nothing is counted.
    """
    if annotations is None:
        return EventComparison(available=False, reasons=("no_event_labels",))
    if not labelled or not labelled_types:
        return EventComparison(available=False, reasons=("labelled_time_unknown",))
    merged: list[list[float]] = []
    for start, end in sorted(labelled):
        if start < 0 or end <= start:
            raise ValueError("labelled intervals must be increasing, non-negative seconds")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    stretches = [(start, end) for start, end in merged]
    seconds = sum(end - start for start, end in stretches)
    truth = annotations.model_copy(update={"events": [
        item for item in annotations.events
        if item.event_type in labelled_types and _in_labelled(item.start_video_time_s, stretches)
    ]})

    def evaluate(events: Sequence[Event]) -> EventEvaluation:
        inside = [
            item for item in events
            if item.event_type in labelled_types and _in_labelled(item.start_video_time_s, stretches)
        ]
        return evaluate_events(
            inside, truth, camera_id=camera_id, duration_s=seconds, min_temporal_iou=min_temporal_iou)

    def side(evaluation: EventEvaluation) -> tuple[EventSide, ...]:
        rows = []
        for item in evaluation.types:
            assert item.event_type is not None
            known = item.event_type in labelled_types
            counts = (item.true_positives, item.false_positives, item.false_negatives) if known else None
            rows.append(EventSide(
                event_type=item.event_type, labelled=known,
                metrics=ClassMetrics.of(item.event_type.value, 1, counts),
                false_alarms_per_hour=(
                    item.false_alerts_per_camera_hour
                    if known and seconds >= MIN_LABELLED_HOURS * 3600 else None),
            ))
        return tuple(rows)

    return EventComparison(
        available=True, reasons=() if seconds >= MIN_LABELLED_HOURS * 3600 else ("too_little_labelled_time",),
        labelled_hours=seconds / 3600, min_temporal_iou=min_temporal_iou,
        current=side(evaluate(current)), candidate=side(evaluate(candidate)),
    )


def from_learning_report(comparison_id: str, created_at: datetime, report: Mapping[str, Any]) -> ModelComparison:
    """Read the counts an older training job stored. It kept no boxes, so there are no classes and no examples."""
    sets = []
    for name in ("reviews", "general"):
        pair = [Score(**{key: int(report[f"{name}_{side}"][key]) for key in ("images", "objects", "found", "false")})
                for side in ("current", "new")]
        same = (pair[0].images, pair[0].objects) == (pair[1].images, pair[1].objects)
        manifest = SetManifest(name=name, digest=None, images=pair[0].images)
        sides = [
            (ClassMetrics.of("all classes together", item.images,
                             (item.found, item.false, item.objects - item.found)),) for item in pair
        ]
        sets.append(
            SetComparison(manifest=manifest, current=sides[0], candidate=sides[1], reasons=("only_totals_stored",))
            if same else SetComparison(manifest=manifest, reasons=("unequal_test_sets",))
        )
    return ModelComparison(
        comparison_id=comparison_id, created_at=created_at, model=report["model"], current=None, candidate=None,
        setup=None, sets=tuple(sets),
        events=EventComparison(available=False, reasons=("no_event_labels",)),
        runtime=RuntimeComparison(available=False, reasons=("not_measured",)),
        decision=Decision(better=bool(report["better"]), reason=str(report["reason"]), source="training_job"),
        missing=("only_totals_stored",),
    )
