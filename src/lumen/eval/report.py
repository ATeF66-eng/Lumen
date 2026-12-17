"""Deterministic Markdown evaluation reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lumen.eval.detection import DetectionEvaluation
from lumen.eval.events import EventEvaluation, EventTypeMetrics
from lumen.eval.reviews import ReviewEvaluation
from lumen.eval.runtime import RuntimeEvaluation
from lumen.eval.tracking import TrackingEvaluation
from lumen.schemas import RunManifest


@dataclass(frozen=True)
class EvaluationResult:
    """All evaluation sections for one run."""

    run_dir: Path
    manifest: RunManifest
    frames_path: Path | None
    detections_path: Path | None
    events_path: Path | None
    detection: DetectionEvaluation | None
    tracking: TrackingEvaluation | None
    events: EventEvaluation | None
    runtime: RuntimeEvaluation
    reviews: ReviewEvaluation | None
    coco_gt: Path | None
    mot_gt: Path | None
    events_gt: Path | None
    tracking_before: TrackingEvaluation | None = None
    fragmentation: float | None = None
    fragmentation_before: float | None = None
    mot_class: int = 1
    mot_min_visibility: float = 0.0


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f}%"


def _display_path(path: Path | None, *, base: Path | None = None) -> str:
    if path is None:
        return "n/a"
    resolved = Path(path).resolve()
    if base is not None:
        try:
            return resolved.relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            pass
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [str(cell).replace("|", "\\|") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_review_table(reviews: ReviewEvaluation) -> str:
    """Render the review-precision table shared by the CLI and the report."""
    rows = [
        [
            rule.rule_id,
            rule.pending,
            rule.confirmed,
            rule.dismissed,
            rule.uncertain,
            rule.decided,
            _pct(rule.precision),
        ]
        for rule in reviews.rules
    ]
    rows.append(
        [
            reviews.overall.rule_id,
            reviews.overall.pending,
            reviews.overall.confirmed,
            reviews.overall.dismissed,
            reviews.overall.uncertain,
            reviews.overall.decided,
            _pct(reviews.overall.precision),
        ]
    )
    return _table(
        [
            "Rule",
            "Pending",
            "Confirmed",
            "Dismissed",
            "Uncertain",
            "Decided",
            "Precision",
        ],
        rows,
    )


def _detection_section(detection: DetectionEvaluation | None) -> list[str]:
    if detection is None:
        return [
            "## Detection",
            "",
            "Not evaluated: no COCO ground truth was supplied. Pass `--coco-gt` to evaluate "
            "`detections.jsonl`.",
            "",
        ]
    lines = [
        "## Detection",
        "",
        "AP uses 101-point interpolation. Precision/recall/F1 are reported at score "
        f"{_fmt(detection.score_threshold, 2)} and IoU {_fmt(detection.match_iou, 2)}.",
        "",
        _table(
            ["Metric", "Value"],
            [
                ["mAP@[.50:.95]", _fmt(detection.map_50_95)],
                ["mAP@.50", _fmt(detection.map_50)],
                ["mAP@.75", _fmt(detection.map_75)],
                ["Micro precision", _pct(detection.micro_precision)],
                ["Micro recall", _pct(detection.micro_recall)],
                ["Micro F1", _fmt(detection.micro_f1)],
                ["True positives", detection.true_positives],
                ["False positives", detection.false_positives],
                ["False negatives", detection.false_negatives],
                ["Ignored crowd annotations", detection.ignored_crowd],
                ["Unknown-class predictions", detection.unknown_class_predictions],
                ["Out-of-scope predictions", detection.out_of_scope_predictions],
            ],
        ),
        "",
        _table(
            [
                "Class",
                "GT",
                "Pred",
                "AP",
                "AP50",
                "AP75",
                "Precision",
                "Recall",
                "F1",
                "TP",
                "FP",
                "FN",
            ],
            [
                [
                    item.category,
                    item.ground_truth,
                    item.predictions,
                    _fmt(item.ap),
                    _fmt(item.ap50),
                    _fmt(item.ap75),
                    _pct(item.precision),
                    _pct(item.recall),
                    _fmt(item.f1),
                    item.true_positives,
                    item.false_positives,
                    item.false_negatives,
                ]
                for item in detection.classes
            ],
        ),
        "",
        "False-positive breakdown at the score threshold:",
        "",
        _table(
            ["Reason", "Count"],
            [[reason, detection.error_counts[reason]] for reason in sorted(detection.error_counts)],
        ),
        "",
    ]
    return lines


def _tracking_section(tracking: TrackingEvaluation | None) -> list[str]:
    if tracking is None:
        return [
            "## Tracking",
            "",
            "Not evaluated: no MOT ground truth was supplied. Pass `--mot-gt` to evaluate "
            "tracked person boxes.",
            "",
        ]
    return [
        "## Tracking",
        "",
        "Single-class CLEAR MOT and compact HOTA. Matching uses optimal IoU assignment at each "
        "threshold; HOTA is averaged over IoU 0.05:0.05:0.95.",
        "",
        _table(
            ["Metric", "Value"],
            [
                ["MOTA", _fmt(tracking.mota)],
                ["IDF1", _fmt(tracking.idf1)],
                ["HOTA", _fmt(tracking.hota)],
                ["DetA", _fmt(tracking.deta)],
                ["AssA", _fmt(tracking.assa)],
                ["ID switches", tracking.id_switches],
                ["Frames", tracking.frames],
                ["Ground-truth detections", tracking.ground_truth_detections],
                ["Predicted detections", tracking.predicted_detections],
                ["Matches", tracking.matches],
                ["False positives", tracking.false_positives],
                ["False negatives", tracking.false_negatives],
                ["Matching IoU", _fmt(tracking.iou_threshold, 2)],
            ],
        ),
        "",
    ]


def _event_type_label(metrics: EventTypeMetrics) -> str:
    return "all" if metrics.event_type is None else metrics.event_type.value


def _event_section(events: EventEvaluation | None) -> list[str]:
    if events is None:
        return [
            "## Events",
            "",
            "Not evaluated: no event annotation file was supplied. Pass `--events-gt` to compare "
            "`events.jsonl` with labeled intervals.",
            "",
        ]
    rows = [
        [
            _event_type_label(metrics),
            metrics.ground_truth,
            metrics.predictions,
            metrics.true_positives,
            metrics.false_positives,
            metrics.false_negatives,
            _pct(metrics.precision),
            _pct(metrics.recall),
            _fmt(metrics.f1),
            _fmt(metrics.false_alerts_per_camera_hour, 2),
            _fmt(metrics.mean_delay_s, 2),
            _fmt(metrics.max_delay_s, 2),
            _fmt(metrics.mean_absolute_duration_error_s, 2),
            _pct(metrics.matched_clip_reference_rate),
        ]
        for metrics in (*events.types, events.overall)
    ]
    lines = [
        "## Events",
        "",
        "One-to-one greedy matching per event type by temporal IoU, with zone/workstation scope "
        f"when the label declares it (minimum IoU {_fmt(events.min_temporal_iou, 2)}). Delay is "
        "candidate start minus labeled start; positive means late.",
        "",
        _table(
            [
                "Event type",
                "GT",
                "Pred",
                "TP",
                "FP",
                "FN",
                "Precision",
                "Recall",
                "F1",
                "FP/hour",
                "Mean delay s",
                "Max delay s",
                "Mean absolute duration error s",
                "Matched events with clip references",
            ],
            rows,
        ),
        "",
    ]

    unmatched_predictions = [
        (metrics, index)
        for metrics in events.types
        for index in metrics.unmatched_predictions
    ]
    if unmatched_predictions:
        lines.append("Unmatched candidate events:")
        lines.append("")
        for _metrics, index in unmatched_predictions[:10]:
            event = events.predictions[index]
            scope = event.zone_id or event.workstation_id or "no zone/workstation"
            lines.append(
                f"- `{event.event_id}` {event.event_type.value} "
                f"{event.start_video_time_s:.1f}-{event.end_video_time_s:.1f}s "
                f"({scope})"
            )
        if len(unmatched_predictions) > 10:
            lines.append(f"- ... and {len(unmatched_predictions) - 10} more")
        lines.append("")

    unmatched_ground_truth = [
        (metrics, index)
        for metrics in events.types
        for index in metrics.unmatched_ground_truth
    ]
    if unmatched_ground_truth:
        lines.append("Missed labeled intervals:")
        lines.append("")
        for _metrics, index in unmatched_ground_truth[:10]:
            annotation = events.ground_truth[index]
            scope = annotation.zone_id or annotation.workstation_id or "no zone/workstation"
            lines.append(
                f"- {annotation.event_type.value} "
                f"{annotation.start_video_time_s:.1f}-{annotation.end_video_time_s:.1f}s "
                f"({scope})"
            )
        if len(unmatched_ground_truth) > 10:
            lines.append(f"- ... and {len(unmatched_ground_truth) - 10} more")
        lines.append("")
    return lines


def _runtime_section(runtime: RuntimeEvaluation) -> list[str]:
    rows: list[list[object]] = [
        ["Processed frames", runtime.processed_frames],
        ["Wall-clock duration", f"{_fmt(runtime.wall_clock_s, 2)} s"],
        ["Processing FPS", _fmt(runtime.processing_fps, 2)],
        [
            "Frame processing latency",
            f"p50 {_fmt(runtime.frame_latency.p50_ms, 2)} ms / "
            f"p95 {_fmt(runtime.frame_latency.p95_ms, 2)} ms "
            f"({runtime.frame_latency.count} samples)",
        ],
        ["Peak process RSS", f"{_fmt(runtime.peak_rss_mb, 1)} MB"],
    ]
    if runtime.stage_latency:
        percentages = runtime.stage_percentages
        for stage in sorted(runtime.stage_latency):
            stats = runtime.stage_latency[stage]
            rows.append(
                [
                    f"{stage} latency",
                    f"p50 {_fmt(stats.p50_ms, 2)} ms / p95 {_fmt(stats.p95_ms, 2)} ms "
                    f"({stats.count} samples, {_fmt(percentages.get(stage), 1)}% of measured stage time)",
                ]
            )
    else:
        rows.append(["Stage latency", "n/a"])
    return [
        "## Runtime",
        "",
        "Wall-clock throughput includes model loading and evidence encoding; per-frame latency "
        "covers perception work only.",
        "",
        _table(["Metric", "Value"], rows),
        "",
    ]


def _reviews_section(reviews: ReviewEvaluation | None) -> list[str]:
    if reviews is None:
        return [
            "## Review precision",
            "",
            "Not requested. Run `lumen eval reviews` or pass `--include-reviews` to include "
            "confirmed/dismissed precision for this run.",
            "",
        ]
    return [
        "## Review precision",
        "",
        "Precision is confirmed / (confirmed + dismissed). Pending and uncertain reviews are "
        "reported but excluded from the denominator.",
        "",
        render_review_table(reviews),
        "",
    ]


def _limitations() -> list[str]:
    return [
        "## Limitations",
        "",
        "- Synthetic, fixture, or demo data is not evidence of field accuracy. A real pilot clip "
        "and independent labels are still required.",
        "- Detection AP is a compact 101-point evaluator, not pycocotools; tracking uses compact "
        "CLEAR MOT and HOTA, not TrackEval or motmetrics.",
        "- Event matching is temporal and scope-based. It does not prove that a candidate has the "
        "same cause as a labeled interval.",
        "- Confidence values are detection/rule aggregates, not calibrated probabilities.",
        "- Runtime numbers depend on hardware, model files, codecs, and background load.",
        "- These metrics describe temporary tracks and candidate events. They are never worker "
        "scores, intent, or productivity measures.",
        "",
    ]


def render_report(result: EvaluationResult) -> str:
    """Render a deterministic Markdown report for one evaluation result."""
    manifest = result.manifest
    run_label = _display_path(result.run_dir)
    video_label = _display_path(Path(manifest.video_path), base=result.run_dir)
    git_label = manifest.git_commit or "n/a"
    if manifest.git_dirty:
        git_label += " (dirty)"
    models = (
        "; ".join(
            f"{model.name} {model.version or 'n/a'} ({model.backend or 'n/a'})"
            for model in manifest.models
        )
        or "n/a"
    )
    lines = [
        "# Lumen evaluation report",
        "",
        "This report is generated from local run artifacts. It is a measurement aid, not a "
        "claim that the system is safe or accurate in production.",
        "",
        "## Run",
        "",
        _table(
            ["Field", "Value"],
            [
                ["Run id", manifest.run_id],
                ["Run directory", run_label],
                ["Camera", manifest.camera_id],
                ["Video", video_label],
                ["Status", manifest.status.value],
                ["Started", manifest.started_at.isoformat()],
                ["Finished", manifest.finished_at.isoformat()],
                ["Duration", f"{_fmt(manifest.duration_s, 2)} s"],
                ["Processed frames", manifest.processed_frames],
                ["Target FPS", _fmt(manifest.target_fps, 2)],
                ["Source FPS", _fmt(manifest.source_fps, 2)],
                ["Timestamp source", manifest.timestamp_source.value],
                ["Config hash", manifest.config_hash],
                ["Git commit", git_label],
                ["Lumen version", manifest.lumen_version],
                ["Device", manifest.device],
                ["Models", models],
            ],
        ),
        "",
        "## Evaluation inputs",
        "",
        _table(
            ["Input", "Path"],
            [
                ["COCO detection ground truth", _display_path(result.coco_gt)],
                ["MOT tracking ground truth", _display_path(result.mot_gt)],
                ["Event ground truth", _display_path(result.events_gt)],
                ["Frames", _display_path(result.frames_path, base=result.run_dir)],
                ["Detections", _display_path(result.detections_path, base=result.run_dir)],
                ["Events", _display_path(result.events_path, base=result.run_dir)],
            ],
        ),
        "",
    ]
    lines.extend(_detection_section(result.detection))
    lines.extend(_tracking_section(result.tracking))
    lines.extend(_event_section(result.events))
    lines.extend(_runtime_section(result.runtime))
    lines.extend(_reviews_section(result.reviews))
    lines.extend(_limitations())

    command = f"lumen eval report --run-dir {run_label}"
    if result.coco_gt is not None:
        command += f" --coco-gt {_display_path(result.coco_gt)}"
    if result.mot_gt is not None:
        command += f" --mot-gt {_display_path(result.mot_gt)}"
    if result.events_gt is not None:
        command += f" --events-gt {_display_path(result.events_gt)}"
    command += " --out reports/eval_report.md"
    lines.extend(
        [
            "## Reproduce",
            "",
            "```powershell",
            command,
            f"lumen eval reviews --run-id {manifest.run_id}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)
