"""Compare the model in use with another one, keep the result, and show it on Train Models.

Nothing here switches, trains, or changes a model. A result holds numbers, boxes, and the names of test images.
The images themselves are read again for every view, if they still exist and the account may see them.
"""

from __future__ import annotations

import base64
import json
import logging
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Permission
from lumen.config import Settings, get_settings, load_config
from lumen.dashboard import model_training
from lumen.dashboard.components import data_table, empty_state, panel
from lumen.dashboard.i18n import own, t, words_of
from lumen.dashboard.inference_resources import training_slot
from lumen.dashboard.model_training import running_job
from lumen.dashboard.pipeline_config import WINDOWS_SAFETY_CONFIG, resolve_local_checkpoints
from lumen.dashboard.theme import LIGHT_COLORS
from lumen.eval.annotations import load_event_annotations, read_events, read_manifest
from lumen.eval.comparison import (
    ClassMetrics,
    Decision,
    EventComparison,
    Example,
    ModelComparison,
    RuntimeComparison,
    SetComparison,
    compare_events,
    compare_set,
    decide,
    from_learning_report,
    judge,
    pick_examples,
    total_score,
)
from lumen.eval.comparison_run import (
    fingerprint,
    general_set,
    measure_runtime,
    model_ref,
    predict,
    review_picture,
    review_set,
    setup_for,
)
from lumen.eval.errors import EvalError
from lumen.eval.review_learning import RECIPES
from lumen.schemas import EventType, utcnow
from lumen.storage import Repository

logger = logging.getLogger(__name__)
_KEY = "model_comparison_"
_KEPT = 100
_EVENT_TYPES = {
    "phone": frozenset({EventType.POSSIBLE_PHONE_USE}),
    "ppe": frozenset({EventType.POSSIBLE_MISSING_PPE}),
    "person": frozenset({EventType.ZONE_ENTRY, EventType.RESTRICTED_ZONE_ENTRY, EventType.INACTIVITY_CANDIDATE}),
}
_MODELS = {"phone": "Phones", "ppe": "Helmets and vests", "person": "People"}
_SETS = {"reviews": "Your held-out reviews", "general": "General test images"}

REASONS = {
    "no_held_out_reviews": "No reviewed recordings are kept aside yet. They appear after the first training from reviews.",
    "review_images_expired": "The images of the held-out reviews were deleted.",
    "some_review_images_expired": "Some images of reviews were deleted, so fewer could be used.",
    "unequal_test_sets": "The two models were not tested on the same images.",
    "unequal_settings": "The two models were not tested with the same settings.",
    "different_classes": "The two models do not know the same classes.",
    "missing_predictions": "Some images have no stored result.",
    "every_image_was_seen_in_training": "Training may have seen every one of these images.",
    "nothing_labelled": "Nobody labelled these images.",
    "only_totals_stored": "This training kept totals only: no single classes, no images, and no speed.",
    "no_event_labels": (
        "No recording of the site has labels for whole observations. Write down when each one really happened, "
        "and Lumen can count missed ones and false alarms per hour."),
    "labelled_time_unknown": "It is not known which part of the recording was labelled completely.",
    "too_little_labelled_time": "Less than half an hour was labelled, too little for false alarms per hour.",
    "not_measured": "Speed was not measured.",
    "computer_was_busy": "Two measurements of the same model differed too much. Something else used the computer.",
    "too_few_images": "There are too few images to measure speed.",
    "no_candidate": "Only the model in use was tested, as a base for later comparisons.",
}


def reason_text(code: str) -> str:
    """Say a reason in words."""
    return REASONS.get(code, f"{code.replace('_', ' ').capitalize()}.")


# ---------- Run ----------


@dataclass(frozen=True)
class EventInputs:
    """Two runs of one labelled recording."""

    labels: Path
    current: Path
    candidate: Path
    labelled: tuple[tuple[float, float], ...]

    @classmethod
    def parse(cls, labels: Path, current: Path, candidate: Path, labelled: Sequence[str]) -> EventInputs:
        stretches = []
        for text in labelled:
            start, _, end = text.partition("-")
            try:
                stretches.append((float(start), float(end)))
            except ValueError:
                raise ValueError(f"not a stretch of seconds such as 0-600: {text}") from None
        return cls(labels, current, candidate, tuple(stretches))


def _compare_runs(model: str, inputs: EventInputs) -> EventComparison:
    try:
        manifests = [read_manifest(folder) for folder in (inputs.current, inputs.candidate)]
        first, second = (
            (item.camera_id, Path(item.video_path).name, item.duration_s, item.target_fps) for item in manifests)
        if first != second:
            return EventComparison(available=False, reasons=("unequal_test_sets",))
        events = [read_events(folder / "events.jsonl") for folder in (inputs.current, inputs.candidate)]
        return compare_events(
            load_event_annotations(inputs.labels), *events, camera_id=manifests[0].camera_id,
            labelled=inputs.labelled, labelled_types=_EVENT_TYPES[model],
        )
    except EvalError as exc:
        raise ValueError(str(exc)) from exc


def _folder(settings: Settings) -> Path:
    return settings.effective_output_dir.resolve() / "model-comparisons"


def _candidate(root: Path, name: str) -> Path:
    path = (root / "models" / name).resolve()
    if Path(name).name != name or path.suffix != ".pt" or not path.is_file():
        raise ValueError(f"No model file with this name in the models folder: {name}")
    return path


def run_comparison(
    repository: Repository, model: str, candidate: str | None = None, *, runtime: bool = True,
    events: EventInputs | None = None, progress: Callable[[str, float], None] = lambda step, share: None,
) -> ModelComparison:
    """Test one or two models and store the result. The graphics card must be free of live detection."""
    settings = get_settings()
    if settings.is_public_demo:
        raise ValueError("Comparing models is not available in the public demo.")
    root = settings.usb_model_root.resolve()
    loaded = resolve_local_checkpoints(
        load_config(model_training._ROOT / "configs" / WINDOWS_SAFETY_CONFIG), (root, model_training._ROOT))
    stage, confidence = model_training._stage(loaded.config, model)
    weights = [Path(stage.model), *([] if candidate is None else [_candidate(root, candidate)])]
    if len(weights) == 2 and weights[0].resolve() == weights[1].resolve():
        raise ValueError("This model is already in use. Choose another one.")
    if running_job() is not None:
        raise ValueError("A model is training. Wait until it is done.")
    store = _folder(settings)
    store.mkdir(parents=True, exist_ok=True)
    progress("Checking the test images", 0.02)
    base = settings.data_root / "external/review_base" / model
    general, paths = general_set(base, model, store / f"images-{model}.json")
    split = settings.effective_output_dir.resolve() / "review-training/split.json"
    try:
        sides = json.loads(split.read_text(encoding="utf-8")).get(model, {})
    except (OSError, ValueError, AttributeError):
        sides = {}
    work = Path(tempfile.mkdtemp(prefix="work-", dir=store))
    try:
        with training_slot():
            refs, setup = [model_ref(path) for path in weights], setup_for(RECIPES[model].imgsz, confidence)
            held, held_paths, problem = review_set(repository, model, sides, work)
            parts, scores, examples = [], {}, []
            for number, (images, where) in enumerate(((held, held_paths), (general, paths))):
                if images is None:
                    continue
                boxes = []
                for index, (path, reference) in enumerate(zip(weights, refs, strict=True)):
                    begin = 0.1 + 0.35 * number + 0.35 / len(weights) * index
                    label = f"{_SETS[images.name]}: {'candidate' if index else 'model in use'}"
                    boxes.append(predict(
                        path, reference, images, where, setup,
                        lambda share, begin=begin, label=label: progress(label, begin + 0.35 / len(weights) * share),
                    ))
                other = boxes[1] if len(boxes) == 2 else None
                parts.append(compare_set(images, setup, boxes[0], other))
                if other is not None and not parts[-1].reasons:
                    scores[images.name] = tuple(total_score(images, side) for side in boxes)
                    examples += pick_examples(images, boxes[0], other, 12)
            speed = RuntimeComparison(available=False, reasons=("not_measured",))
            if runtime:
                progress("Measuring speed", 0.85)
                speed = measure_runtime(weights, [paths[name] for name in sorted(paths)], setup)
    finally:
        # The copies of review images must not stay.
        shutil.rmtree(work, ignore_errors=True)
    observed = (
        EventComparison(available=False, reasons=("no_event_labels",)) if events is None
        else _compare_runs(model, events)
    )
    decision = Decision(better=None, reason=reason_text("no_candidate"), source="none")
    if candidate is not None:
        decision = _job_decision(model, candidate) or decide(scores.get("reviews"), scores.get("general"))
    created = utcnow()
    result = ModelComparison(
        comparison_id=f"{created:%Y%m%dT%H%M%S%f}-{model}", created_at=created, model=model, current=refs[0],
        candidate=refs[1] if len(refs) == 2 else None, setup=setup, sets=tuple(parts), events=observed,
        runtime=speed, decision=decision, examples=tuple(examples),
        missing=tuple(dict.fromkeys([
            *([problem] if problem else []), *([] if candidate else ["no_candidate"]), *observed.reasons,
        ])),
    )
    target = store / f"{result.comparison_id}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    temporary.replace(target)
    progress("Done", 1.0)
    return result


def _job_decision(model: str, candidate: str) -> Decision | None:
    """Return what the training job said about exactly this file."""
    for job in _finished_jobs():
        if job.model == model and job.checkpoint == f"models/{candidate}" and job.report:
            return Decision(better=bool(job.report["better"]), reason=str(job.report["reason"]), source="training_job")
    return None


def _finished_jobs() -> list[model_training.Job]:
    folder = model_training._jobs_dir()
    paths = sorted(folder.iterdir(), reverse=True)[:_KEPT] if folder.is_dir() else []
    jobs = [model_training.read_job(path) for path in paths if (path / "status.json").is_file()]
    return [job for job in jobs if not job.running and job.report]


# ---------- Read ----------


class ComparisonReader:
    """The stored results, newest first. Use :func:`authorized_comparison_reader` to create it."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def all(self, model: str | None = None) -> list[ModelComparison]:
        """Return comparisons, and the totals that older training jobs kept."""
        found = []
        for path in sorted(self._folder.glob("2*.json"), reverse=True)[:_KEPT]:
            try:
                found.append(ModelComparison.model_validate_json(path.read_bytes()))
            except (OSError, ValidationError):
                logger.warning("a stored model comparison cannot be read")
        for job in _finished_jobs():
            try:
                created = datetime.strptime(job.folder.name.split("-")[0], "%Y%m%dT%H%M%S%f").replace(tzinfo=UTC)
                found.append(from_learning_report(f"job-{job.folder.name}", created, job.report or {}))
            except (KeyError, TypeError, ValueError):
                logger.warning("a stored training report cannot be read")
        found.sort(key=lambda item: item.created_at, reverse=True)
        return [item for item in found if model in (None, item.model)]

    def latest(self, model: str) -> ModelComparison | None:
        """Return the newest result of one model."""
        return next(iter(self.all(model)), None)


def authorized_comparison_reader(context: AuthContext, settings: Settings | None = None) -> ComparisonReader:
    """Return the reader for an account that may manage models. The public demo has none."""
    resolved = settings or get_settings()
    if resolved.is_public_demo:
        raise AuthorizationError(Permission.MODELS_MANAGE, "the public demo has no models to compare")
    context.require(Permission.MODELS_MANAGE)
    return ComparisonReader(_folder(resolved))


def example_picture(context: AuthContext, repository: Repository, model: str, example: Example) -> np.ndarray | None:
    """Read the image of an example again, for an account that may see it. ``None`` when it is gone."""
    context.require(Permission.MODELS_MANAGE)
    source = example.source
    if source.kind == "reviews":
        context.require(Permission.EVENTS_READ)
        return review_picture(repository.scoped_to(context.camera_scope), source)
    folder = get_settings().data_root / "external/review_base" / model / "test/images"
    path = folder / source.name
    try:
        if Path(source.name).name != source.name or fingerprint(path).sha256 != source.sha256:
            return None
    except (OSError, ValueError):
        return None
    return cv2.imread(str(path))


# ---------- Show ----------


def _percent(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _count(value: int | None) -> str:
    return "not labelled" if value is None else f"{value:,}"


def _name(name: str) -> str:
    return name.replace("_", " ").capitalize()


def metric_rows(sides: Sequence[tuple[str, Sequence[ClassMetrics]]]) -> list[dict[str, str]]:
    """Return one row per class and model. A dash is unknown, never zero."""
    names = [item.name for item in sides[0][1]] if sides else []
    return [
        {
            "Class": _name(name), "Model": label, "Images": f"{item.images:,}", "Objects": _count(item.objects),
            "Found": _count(item.true_positives), "Missed": _count(item.false_negatives),
            "False": _count(item.false_positives), "Precision": _percent(item.precision),
            "Recall": _percent(item.recall), "F1": _percent(item.f1),
        }
        for index, name in enumerate(names) for label, metrics in sides for item in [metrics[index]]
    ]


def _render_set(part: SetComparison) -> None:
    manifest = part.manifest
    st.markdown(f"**{_SETS[manifest.name]}** · {manifest.images:,} images"
                + ("" if manifest.groups is None else f" from {manifest.groups:,} separate scenes"))
    for code in part.reasons:
        st.caption(reason_text(code))
    if not part.current:
        return
    sides = [("In use", part.current), *([("Candidate", part.candidate)] if part.candidate else [])]
    data_table(
        pd.DataFrame(metric_rows(sides)), key=f"{_KEY}{manifest.name}", wrap=True,
        alt=f"Metrics per class on {_SETS[manifest.name].lower()}",
    )
    if part.changes:
        words = {"better": "Better", "worse": "Worse", "no_clear_difference": "No clear difference"}
        rows = []
        for item in part.changes:
            recall = item.metric == "recall"
            scale, unit = (100, " points") if recall else (1, "")
            rows.append({
                "Class": _name(item.class_name),
                "Measure": "Recall" if recall else "False boxes per 100 images",
                "In use": _percent(item.current) if recall else f"{item.current:.1f}",
                "Candidate": _percent(item.candidate) if recall else f"{item.candidate:.1f}",
                "Difference": f"{item.difference * scale:+.1f}{unit}",
                "Likely range": f"{item.low * scale:+.1f} to {item.high * scale:+.1f}",
                "Result": words[item.verdict],
            })
        data_table(pd.DataFrame(rows), key=f"{_KEY}{manifest.name}_changes", wrap=True, alt="What changed")
        st.caption("The likely range shows how far other scenes could move the difference. A range around 0 proves nothing.")
    notes = []
    if manifest.unlabelled:
        notes.append(f"{manifest.unlabelled} images without a label were not counted.")
    if manifest.leakage is not None:
        left = manifest.leakage
        notes.append(
            f"Compared with {left.checked_against:,} training images: {left.left_out} left out because training "
            f"may have seen them ({left.identical} identical, {left.near_identical} nearly identical, "
            f"{left.repeated_recording} from a repeated recording).")
    if notes:
        st.caption(" ".join(notes))


def _render_events(events: EventComparison) -> None:
    st.markdown("**Whole observations**")
    for code in events.reasons:
        st.caption(reason_text(code))
    if not events.available:
        return
    rows = []
    for number, item in enumerate(events.current):
        for label, side in (("In use", item), ("Candidate", events.candidate[number])):
            if side.labelled:
                rows += [{
                    **metric_rows([(label, (side.metrics,))])[0],
                    "False alarms per hour": (
                        "–" if side.false_alarms_per_hour is None else f"{side.false_alarms_per_hour:.1f}"),
                }]
    for row in rows:
        row.pop("Images")
        row["Observation"] = row.pop("Class")
    st.caption(f"{events.labelled_hours or 0:.1f} hours were labelled completely.")
    data_table(pd.DataFrame(rows), key=f"{_KEY}events", wrap=True, alt="Metrics for whole observations")


def _render_runtime(runtime: RuntimeComparison) -> None:
    st.markdown("**Speed**")
    if not runtime.available or runtime.current is None:
        for code in runtime.reasons:
            st.caption(reason_text(code))
        return
    rows = [
        {
            "Model": label, "Half of the images within": f"{side.p50_ms:.1f} ms",
            "95% of the images within": f"{side.p95_ms:.1f} ms", "Images per second": f"{side.images_per_second:.1f}",
            "Graphics memory": "–" if side.peak_gpu_mb is None else f"{side.peak_gpu_mb:,.0f} MB",
            "Measured images": f"{side.samples:,}",
        }
        for label, side in (("In use", runtime.current), ("Candidate", runtime.candidate)) if side is not None
    ]
    data_table(pd.DataFrame(rows), key=f"{_KEY}runtime", wrap=True, alt="Speed and graphics memory")
    st.caption(
        f"One image at a time on {runtime.device}, after {runtime.warmup} images of warm-up. Live detection uses a "
        "faster form of the model, so its times are lower.")


def _drawing(image: np.ndarray, rows: Sequence[tuple[tuple[float, ...], str, str]]) -> str:
    """Return a small copy with boxes as a data address, so the image never gets an address of its own."""
    scale = min(1.0, 640 / max(image.shape[:2]))
    copy = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    for box, color, words in rows:
        red, green, blue = (int(color[index:index + 2], 16) for index in (1, 3, 5))
        x1, y1, x2, y2 = (round(value * scale) for value in box[:4])
        cv2.rectangle(copy, (x1, y1), (x2, y2), (255, 255, 255), 4)
        cv2.rectangle(copy, (x1, y1), (x2, y2), (blue, green, red), 2)
        place = max(0, min(x1, copy.shape[1] - 60)), max(12, y1 - 5)
        cv2.putText(copy, words, place, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(copy, words, place, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (blue, green, red), 1, cv2.LINE_AA)
    _, data = cv2.imencode(".jpg", copy, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return f"data:image/jpeg;base64,{base64.b64encode(data.tobytes()).decode('ascii')}"


def example_html(image: np.ndarray, example: Example, classes: Sequence[str]) -> str:
    """Show the labels and the boxes of both models on the same image, side by side."""
    good, bad = LIGHT_COLORS["mint_ink"], LIGHT_COLORS["coral_ink"]

    def label(row: Sequence[float]) -> str:
        return classes[int(row[4])].replace("_", " ")

    panes = [("Labels", _drawing(image, [(row, LIGHT_COLORS["blue_dark"], label(row)) for row in example.expected]),
              f"{len(example.expected)} object{'' if len(example.expected) == 1 else 's'}")]
    for name, boxes in (("In use", example.current), ("Candidate", example.candidate)):
        found, right = judge(example.expected, [list(row) for row in boxes])
        rows = [(row, good if ok else bad, f"{label(row)} {row[5]:.2f}{'' if ok else ' false'}")
                for row, ok in zip(boxes, right, strict=True)]
        words = f"{sum(found)} found, {found.count(False)} missed, {right.count(False)} false"
        panes.append((name, _drawing(image, rows), words))
    cells = "".join(
        f'<figure style="margin:0"><figcaption style="font-weight:700">{escape(name)}'
        f'</figcaption><img src="{address}" alt="{escape(f"{name}: {words}", quote=True)}" '
        f'style="width:100%;height:auto;border-radius:4px"><div style="opacity:0.8">{escape(words)}</div>'
        "</figure>" for name, address, words in panes
    )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:12px">'
        f"{cells}</div>"
    )


def _render_examples(result: ModelComparison, repository: Repository, auth: AuthContext) -> None:
    if not result.examples or result.candidate is None:
        return
    st.markdown("**Look at the difference**")
    number = st.selectbox(
        "Image", range(len(result.examples)), key=f"{_KEY}example_{result.comparison_id}",
        format_func=lambda index: t(f"{index + 1} of {len(result.examples)} · "
                                    f"{_SETS[result.examples[index].source.kind]}"),
    )
    example = result.examples[number]
    try:
        image = example_picture(auth, repository, result.model, example)
    except AuthorizationError:
        image = None
    if image is None:
        st.info("This image was deleted, changed, or is not visible to your account.")
        return
    st.html(example_html(image, example, result.candidate.classes))
    st.caption("Only images on which the models differ are listed, as many better as worse where possible.")


def _render_details(result: ModelComparison) -> None:
    with st.expander("How this was measured"):
        rows = []
        for label, model in (("Model in use", result.current), ("Candidate", result.candidate)):
            if model is not None:
                rows += [(label, model.name), (f"{label}, fingerprint", model.sha256[:16])]
        if result.setup is not None:
            setup = result.setup
            rows += [
                ("Smallest confidence", f"{setup.confidence:.2f}"), ("Image size", f"{setup.image_size} px"),
                ("A box is right from", f"{setup.match_iou:.0%} overlap"), ("Device", setup.device),
                ("Seed", str(setup.seed)), ("Counting method", f"version {setup.evaluation_version}"),
                *((f"Version of {name}", version) for name, version in setup.versions.items()),
            ]
        rows += [
            (f"{_SETS[part.manifest.name]}, fingerprint", (part.manifest.digest or "not stored")[:16])
            for part in result.sets
        ]
        data_table(
            pd.DataFrame(rows, columns=["Setting", "Value"]), key=f"{_KEY}details", wrap=True,
            alt="Settings of the comparison",
        )


def render_model_comparison(repository: Repository, auth: AuthContext) -> None:
    """Show the panel. This is the only entry point for a page."""
    try:
        reader = authorized_comparison_reader(auth)
    except AuthorizationError:
        return
    with panel(
        "Compare models",
        eyebrow="Evidence",
        description=(
            "The model in use and another one on exactly the same test images. Looking at a comparison never "
            "switches a model."
        ),
        key="model_comparison_panel",
    ):
        model = st.segmented_control(
            "Model", list(_MODELS), default="phone", format_func=words_of(_MODELS), key=f"{_KEY}model",
        ) or "phone"
        results = reader.all(model)
        if not results:
            empty_state(
                "No comparison yet",
                f"An administrator can run: lumen compare-models --model {model} --candidate FILE.pt", tone="info")
            return
        by_id = {item.comparison_id: item for item in results}
        if st.session_state.get(f"{_KEY}id") not in by_id:
            st.session_state[f"{_KEY}id"] = results[0].comparison_id

        def label(name: str) -> str:
            item = by_id[name]
            what = "training result" if name.startswith("job-") else (
                own(item.candidate.name) if item.candidate else "model in use only")
            return t(f"{item.created_at:%Y-%m-%d %H:%M} UTC · {what}")

        result = by_id[st.selectbox("Comparison", list(by_id), format_func=label, key=f"{_KEY}id")]
        decision = result.decision
        if decision.better is None:
            st.info(decision.reason)
        else:
            (st.success if decision.better else st.warning)(
                f"{'Passed' if decision.better else 'Not accepted'}: {decision.reason}")
        for part in result.sets:
            _render_set(part)
        if result.set_named("reviews") is None:
            st.markdown(f"**{_SETS['reviews']}**")
            for code in result.missing:
                if code in {"no_held_out_reviews", "review_images_expired"}:
                    st.caption(reason_text(code))
        _render_events(result.events)
        _render_runtime(result.runtime)
        _render_examples(result, repository, auth)
        st.caption(
            "The share of confirmed reviews is something else: it covers only what a model reported, so it says "
            "nothing about what the model missed.")
        _render_details(result)


__all__ = [
    "ComparisonReader", "EventInputs", "authorized_comparison_reader", "example_picture", "reason_text",
    "render_model_comparison", "run_comparison",
]
