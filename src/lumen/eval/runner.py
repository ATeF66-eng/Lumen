"""Orchestrate offline evaluation for one run directory."""

from __future__ import annotations

from pathlib import Path

from lumen.config import get_settings
from lumen.eval.annotations import (
    load_coco_ground_truth,
    load_event_annotations,
    load_mot_ground_truth,
    read_detections,
    read_events,
    read_manifest,
)
from lumen.eval.detection import evaluate_detections
from lumen.eval.errors import EvalError
from lumen.eval.events import evaluate_events
from lumen.eval.report import EvaluationResult, render_report
from lumen.eval.reviews import evaluate_reviews
from lumen.eval.runtime import evaluate_runtime
from lumen.eval.tracking import evaluate_tracking
from lumen.schemas import RunStatus
from lumen.storage import Repository


def _artifact(
    run_dir: Path,
    manifest_outputs: dict[str, str],
    key: str,
    default: str,
) -> Path | None:
    relative = manifest_outputs.get(key, default)
    if not relative:
        return None
    candidate = Path(relative)
    if candidate.is_absolute():
        raise EvalError(f"manifest output {key!r} must be a relative path")
    root = Path(run_dir).resolve()
    resolved = (root / candidate).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise EvalError(f"manifest output {key!r} escapes the run directory")
    return resolved if resolved.is_file() else None


def evaluate_run(
    run_dir: Path,
    *,
    coco_gt: Path | None = None,
    mot_gt: Path | None = None,
    events_gt: Path | None = None,
    score_threshold: float = 0.25,
    match_iou: float = 0.5,
    event_iou: float = 0.3,
    mot_class: int = 1,
    mot_min_visibility: float = 0.0,
    repository: Repository | None = None,
    include_reviews: bool = False,
) -> EvaluationResult:
    """Evaluate one completed run directory and optionally include review precision."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise EvalError(f"run directory not found: {run_dir}")
    manifest = read_manifest(run_dir)
    if manifest.status is not RunStatus.COMPLETED:
        raise EvalError(
            f"run {manifest.run_id!r} has status {manifest.status.value!r}; "
            "only completed runs can be evaluated"
        )

    frames_path = _artifact(run_dir, manifest.outputs, "frames", "frames.jsonl")
    detections_path = _artifact(run_dir, manifest.outputs, "detections", "detections.jsonl")
    events_path = _artifact(run_dir, manifest.outputs, "events", "events.jsonl")

    detection = None
    tracking = None
    records = None
    if coco_gt is not None or mot_gt is not None:
        if detections_path is None:
            raise EvalError(
                f"run {manifest.run_id!r} has no detections.jsonl; detection or tracking "
                "evaluation cannot run"
            )
        records = read_detections(detections_path)
    if coco_gt is not None:
        detection = evaluate_detections(
            records or [],
            load_coco_ground_truth(Path(coco_gt)),
            score_threshold=score_threshold,
            match_iou=match_iou,
        )
    if mot_gt is not None:
        tracking = evaluate_tracking(
            records or [],
            load_mot_ground_truth(
                Path(mot_gt),
                mot_class=mot_class,
                min_visibility=mot_min_visibility,
            ),
            iou_threshold=match_iou,
        )

    events = None
    if events_gt is not None:
        if events_path is None:
            raise EvalError(
                f"run {manifest.run_id!r} has no events.jsonl; event evaluation cannot run"
            )
        events = evaluate_events(
            read_events(events_path),
            load_event_annotations(Path(events_gt)),
            camera_id=manifest.camera_id,
            duration_s=manifest.duration_s,
            min_temporal_iou=event_iou,
        )

    if include_reviews and repository is None:
        raise EvalError("include_reviews requires a database repository")
    if include_reviews and repository is not None and get_settings().is_public_demo and not repository.read_only:
        raise EvalError(
            "Evaluation review queries require a read-only repository in public "
            "demonstration mode."
        )
    reviews = (
        evaluate_reviews(repository, run_id=manifest.run_id)
        if include_reviews and repository is not None
        else None
    )
    return EvaluationResult(
        run_dir=run_dir,
        manifest=manifest,
        frames_path=frames_path,
        detections_path=detections_path,
        events_path=events_path,
        detection=detection,
        tracking=tracking,
        events=events,
        runtime=evaluate_runtime(manifest, frames_path),
        reviews=reviews,
        coco_gt=Path(coco_gt) if coco_gt is not None else None,
        mot_gt=Path(mot_gt) if mot_gt is not None else None,
        events_gt=Path(events_gt) if events_gt is not None else None,
    )


def write_report(result: EvaluationResult, out_path: Path) -> Path:
    """Render and write a Markdown report with explicit UTF-8 and LF newlines."""
    if get_settings().is_public_demo:
        raise EvalError(
            "Writing evaluation reports is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for offline evaluation."
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = render_report(result)
    if not text.endswith("\n"):
        text += "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path
