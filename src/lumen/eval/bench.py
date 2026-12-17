"""Benchmark one clip across named tuning presets.

The benchmark keeps per-preset runs in a temporary directory and writes only a Markdown report.
It never downloads a model or dataset, never writes the repository database, and never presents a
score for labels that were not supplied. Accuracy cells are therefore ``n/a`` unless the caller
provides COCO person/phone boxes or MOT person tracks.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from lumen.config import LoadedConfig, PresetConfig, apply_preset, get_settings, with_config
from lumen.eval.annotations import (
    load_coco_ground_truth,
    load_mot_ground_truth,
    read_detections,
    read_manifest,
)
from lumen.eval.detection import ClassDetectionMetrics, evaluate_detections
from lumen.eval.errors import EvalError
from lumen.eval.phone import (
    PHONE_BUCKETS,
    PHONE_CLASS_NAMES,
    PhoneBucketMetrics,
    PhoneEvaluation,
    evaluate_phones,
)
from lumen.eval.runtime import RuntimeEvaluation, evaluate_runtime
from lumen.eval.tracking import TrackingEvaluation, evaluate_tracking
from lumen.pipeline.run import run_ingestion
from lumen.schemas import DetectionRecord, RunManifest

__all__ = [
    "BenchPresetResult",
    "BenchResult",
    "evaluate_phones",
    "render_bench_report",
    "run_bench",
    "write_bench_report",
]

_DEVICE_PATTERN = re.compile(r"(auto|cpu|mps|cuda(:\d+)?)")


def _validate_devices(devices: tuple[str, ...]) -> None:
    for device in devices:
        if not _DEVICE_PATTERN.fullmatch(device):
            raise EvalError(
                f"invalid device {device!r}; use auto, cpu, mps, cuda, or cuda:N"
            )


def _run_slug(label: str) -> str:
    """Return a filesystem-safe run id fragment for a preset/device label."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-") or "run"


@dataclass(frozen=True)
class BenchPresetResult:
    """Metrics for one preset on one clip."""

    preset: str
    manifest: RunManifest
    runtime: RuntimeEvaluation
    person: ClassDetectionMetrics | None
    phone: PhoneEvaluation | None
    tracking: TrackingEvaluation | None
    tracked_persons: int
    tracked_persons_before_stitching: int
    median_person_count: float | None
    track_fragmentation: float | None
    track_fragmentation_before_stitching: float | None


@dataclass(frozen=True)
class BenchResult:
    """A complete multi-preset benchmark result."""

    video_path: Path
    base_config_path: Path
    results: tuple[BenchPresetResult, ...]
    coco_gt: Path | None
    mot_gt: Path | None
    phone_gt: Path | None
    score_threshold: float
    match_iou: float
    max_frames: int | None = None
    mot_class: int = 1
    mot_min_visibility: float = 0.0
    phone_classes: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()


def _artifact(run_dir: Path, manifest: RunManifest, key: str, default: str) -> Path | None:
    relative = manifest.outputs.get(key, default)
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


def _read_frame_indices(path: Path | None) -> set[int]:
    if path is None or not path.is_file():
        return set()
    indices: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalError(f"invalid frame record in {path}: {exc}") from exc
            if not isinstance(record, dict):
                continue
            frame_index = record.get("frame_index")
            if (
                isinstance(frame_index, int)
                and not isinstance(frame_index, bool)
                and frame_index >= 0
            ):
                indices.add(frame_index)
    return indices


def _person_counts(records: list[DetectionRecord]) -> tuple[int, int]:
    """Return unique predicted person ids after and before motion-only stitching.

    Stitched detections keep the established id and record the replaced new id in
    ``stitched_from``. The union of both sets therefore recovers the raw tracklet count without
    storing appearance features or a second tracker pass.
    """
    after: set[int] = set()
    before: set[int] = set()
    for record in records:
        if record.class_name != "person":
            continue
        if record.track_id is not None:
            after.add(record.track_id)
            before.add(record.track_id)
        if record.stitched_from is not None:
            before.add(record.stitched_from)
    return len(after), len(before)


def _person_summary(
    records: list[DetectionRecord],
    frames_path: Path | None,
) -> tuple[int, int, float | None]:
    """Return person ids after/before stitching and the median person count per processed frame."""
    counts: Counter[int] = Counter()
    for record in records:
        if record.class_name != "person":
            continue
        counts[record.frame_index] += 1

    tracked_persons, tracked_persons_before = _person_counts(records)
    frame_indices = _read_frame_indices(frames_path)
    if not frame_indices:
        frame_indices = set(counts)
    per_frame = [float(counts.get(frame, 0)) for frame in sorted(frame_indices)]
    return (
        tracked_persons,
        tracked_persons_before,
        float(median(per_frame)) if per_frame else None,
    )


def _track_fragmentation(
    tracked_persons: int,
    mot_tracks: int | None,
) -> float | None:
    if mot_tracks is None or mot_tracks == 0:
        return None
    return tracked_persons / mot_tracks - 1.0


def _bench_config(
    base: LoadedConfig,
    preset: PresetConfig,
    preset_name: str,
    device: str | None = None,
) -> LoadedConfig:
    config = apply_preset(base.config, preset)
    if device is not None:
        detector = config.perception.detector.model_copy(update={"device": device})
        pose = config.perception.pose.model_copy(update={"device": device})
        phone_detection = config.perception.phone_detection
        if phone_detection.model is not None:
            phone_detection = phone_detection.model_copy(update={"device": device})
        perception = config.perception.model_copy(
            update={
                "detector": detector,
                "pose": pose,
                "phone_detection": phone_detection,
            }
        )
        config = config.model_copy(update={"perception": perception})
    output = config.output.model_copy(
        update={
            "annotated_video": False,
            "write_jsonl": True,
            "write_db": False,
        }
    )
    config = config.model_copy(update={"output": output})
    device_note = f", device {device}" if device is not None else ""
    return with_config(
        base,
        config,
        comment=(
            f"Effective Lumen benchmark configuration: base {base.path.name}, "
            f"preset {preset_name}{device_note}. Annotated video and database output are disabled."
        ),
    )


def run_bench(
    *,
    video_path: Path,
    base: LoadedConfig,
    presets: dict[str, PresetConfig],
    coco_gt: Path | None = None,
    mot_gt: Path | None = None,
    phone_gt: Path | None = None,
    score_threshold: float = 0.25,
    match_iou: float = 0.5,
    mot_class: int = 1,
    mot_min_visibility: float = 0.0,
    phone_classes: frozenset[str] = PHONE_CLASS_NAMES,
    max_frames: int | None = None,
    devices: tuple[str, ...] = (),
) -> BenchResult:
    """Run each preset on one clip and collect accuracy, tracking, and runtime metrics.

    Annotated video and database writes are disabled for benchmark runs. Each run directory is
    temporary and is deleted after its metrics are read. Evidence clips and rule evaluation follow
    the base configuration, so throughput reflects the configured pipeline without video encoding.
    When ``devices`` is non-empty, every preset runs once per device so CPU and GPU throughput can
    be compared in one report; an empty tuple keeps each preset's configured device.
    """
    if get_settings().is_public_demo:
        raise EvalError(
            "Benchmark runs are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local benchmarks."
        )
    if not presets:
        raise EvalError("at least one preset is required")
    if len(devices) != len(set(devices)):
        raise EvalError("devices must be unique")
    _validate_devices(devices)
    video_path = Path(video_path)
    if not video_path.is_file():
        raise EvalError(f"video not found: {video_path}")
    if max_frames is not None and max_frames < 1:
        raise EvalError("max_frames must be at least 1")
    if not phone_classes:
        raise EvalError("phone_classes must be non-empty")

    person_gt = load_coco_ground_truth(coco_gt) if coco_gt is not None else None
    phone_source = phone_gt if phone_gt is not None else coco_gt
    phone_ground_truth = (
        load_coco_ground_truth(phone_source) if phone_source is not None else None
    )
    mot_ground_truth = (
        load_mot_ground_truth(
            mot_gt,
            mot_class=mot_class,
            min_visibility=mot_min_visibility,
        )
        if mot_gt is not None
        else None
    )

    runs = [
        (preset_name, preset, device)
        for preset_name, preset in presets.items()
        for device in (devices or (None,))
    ]
    results: list[BenchPresetResult] = []
    for preset_name, preset, device in runs:
        label = preset_name if device is None else f"{preset_name}@{device}"
        loaded = _bench_config(base, preset, preset_name, device=device)
        with tempfile.TemporaryDirectory(
            prefix=f"lumen-bench-{_run_slug(label)}-"
        ) as temporary:
            run_dir = Path(temporary) / "run"
            run_ingestion(
                video_path=video_path,
                camera_id=loaded.config.camera.id,
                loaded_config=loaded,
                output_dir=run_dir,
                max_frames=max_frames,
                run_id=f"bench-{_run_slug(label)}",
                probe_container=False,
            )
            manifest = read_manifest(run_dir)
            frames_path = _artifact(run_dir, manifest, "frames", "frames.jsonl")
            detections_path = _artifact(run_dir, manifest, "detections", "detections.jsonl")
            if detections_path is None:
                raise EvalError(
                    f"benchmark run for preset {label!r} produced no detections.jsonl"
                )
            records = read_detections(detections_path)

            person: ClassDetectionMetrics | None = None
            if person_gt is not None:
                detection = evaluate_detections(
                    records,
                    person_gt,
                    score_threshold=score_threshold,
                    match_iou=match_iou,
                )
                person = next(
                    (
                        metrics
                        for metrics in detection.classes
                        if metrics.category == "person" and metrics.ground_truth > 0
                    ),
                    None,
                )

            phone = (
                evaluate_phones(
                    records,
                    phone_ground_truth,
                    score_threshold=score_threshold,
                    match_iou=match_iou,
                    phone_classes=phone_classes,
                )
                if phone_ground_truth is not None
                else None
            )
            tracking = (
                evaluate_tracking(
                    records,
                    mot_ground_truth,
                    iou_threshold=match_iou,
                )
                if mot_ground_truth is not None
                else None
            )
            tracked_persons, tracked_persons_before, median_person_count = _person_summary(
                records, frames_path
            )
            mot_tracks = (
                len({box.track_id for box in mot_ground_truth})
                if mot_ground_truth is not None
                else None
            )
            results.append(
                BenchPresetResult(
                    preset=label,
                    manifest=manifest,
                    runtime=evaluate_runtime(manifest, frames_path),
                    person=person,
                    phone=phone,
                    tracking=tracking,
                    tracked_persons=tracked_persons,
                    tracked_persons_before_stitching=tracked_persons_before,
                    median_person_count=median_person_count,
                    track_fragmentation=_track_fragmentation(tracked_persons, mot_tracks),
                    track_fragmentation_before_stitching=_track_fragmentation(
                        tracked_persons_before, mot_tracks
                    ),
                )
            )

    return BenchResult(
        video_path=video_path,
        base_config_path=base.path,
        results=tuple(results),
        coco_gt=Path(coco_gt) if coco_gt is not None else None,
        mot_gt=Path(mot_gt) if mot_gt is not None else None,
        phone_gt=Path(phone_gt) if phone_gt is not None else None,
        score_threshold=score_threshold,
        match_iou=match_iou,
        max_frames=max_frames,
        mot_class=mot_class,
        mot_min_visibility=mot_min_visibility,
        phone_classes=tuple(sorted(phone_classes)),
        devices=devices,
    )


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f}%"


def _display_path(path: Path | None) -> str:
    if path is None:
        return "not supplied"
    resolved = Path(path).resolve()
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


def _bucket_row(
    preset: str,
    bucket_name: str,
    bucket: PhoneBucketMetrics | None,
) -> list[object]:
    if bucket is None:
        return [preset, bucket_name, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"]
    return [
        preset,
        bucket.bucket,
        bucket.ground_truth,
        bucket.true_positives,
        bucket.false_positives,
        bucket.false_negatives,
        _pct(bucket.precision),
        _pct(bucket.recall),
    ]


def _summary_rows(result: BenchResult) -> list[list[object]]:
    rows: list[list[object]] = []
    for item in result.results:
        rows.append(
            [
                item.preset,
                item.manifest.device,
                item.runtime.processed_frames,
                _fmt(item.runtime.processing_fps, 2),
                _fmt(item.runtime.frame_latency.p50_ms, 2),
                _fmt(item.runtime.frame_latency.p95_ms, 2),
                item.tracked_persons,
                item.tracked_persons_before_stitching,
                _fmt(item.median_person_count, 2),
                _fmt(item.track_fragmentation, 2),
                _fmt(item.track_fragmentation_before_stitching, 2),
            ]
        )
    return rows


def _accuracy_rows(result: BenchResult) -> list[list[object]]:
    rows: list[list[object]] = []
    for item in result.results:
        person = item.person
        phone = item.phone
        rows.append(
            [
                item.preset,
                "n/a" if person is None else person.ground_truth,
                "n/a" if person is None else person.true_positives,
                "n/a" if person is None else person.false_positives,
                "n/a" if person is None else person.false_negatives,
                _pct(person.precision) if person is not None else "n/a",
                _pct(person.recall) if person is not None else "n/a",
                "n/a" if phone is None else phone.ground_truth,
                "n/a" if phone is None else phone.true_positives,
                "n/a" if phone is None else phone.false_positives,
                "n/a" if phone is None else phone.false_negatives,
                _pct(phone.precision) if phone is not None else "n/a",
                _pct(phone.recall) if phone is not None else "n/a",
            ]
        )
    return rows


def _tracking_rows(result: BenchResult) -> list[list[object]]:
    rows: list[list[object]] = []
    for item in result.results:
        tracking = item.tracking
        rows.append(
            [
                item.preset,
                _fmt(tracking.mota) if tracking is not None else "n/a",
                _fmt(tracking.idf1) if tracking is not None else "n/a",
                _fmt(tracking.hota) if tracking is not None else "n/a",
                tracking.id_switches if tracking is not None else "n/a",
                tracking.ground_truth_detections if tracking is not None else "n/a",
                item.tracked_persons,
                item.tracked_persons_before_stitching,
                _fmt(item.track_fragmentation, 2),
                _fmt(item.track_fragmentation_before_stitching, 2),
            ]
        )
    return rows


def _hardware_rows(result: BenchResult) -> list[list[object]]:
    grouped: dict[str, list[BenchPresetResult]] = {}
    for item in result.results:
        grouped.setdefault(item.manifest.device, []).append(item)

    rows: list[list[object]] = []
    for device in sorted(grouped):
        items = grouped[device]
        fps = [
            item.runtime.processing_fps
            for item in items
            if item.runtime.processing_fps is not None
        ]
        rows.append(
            [
                device,
                len(items),
                ", ".join(item.preset for item in items),
                _fmt(max(fps), 2) if fps else "n/a",
                _fmt(median(fps), 2) if fps else "n/a",
            ]
        )
    return rows


def _hardware_note(result: BenchResult) -> str:
    cpu_fps = [
        item.runtime.processing_fps
        for item in result.results
        if item.manifest.device == "cpu" and item.runtime.processing_fps is not None
    ]
    gpu_fps = [
        item.runtime.processing_fps
        for item in result.results
        if item.manifest.device.startswith("cuda")
        and item.runtime.processing_fps is not None
    ]
    if cpu_fps and gpu_fps:
        best_cpu = max(cpu_fps)
        best_gpu = max(gpu_fps)
        if best_cpu <= 0.0:
            return "CPU FPS was zero, so no CPU-versus-GPU ratio is reported."
        return (
            f"Best CUDA FPS is {best_gpu / best_cpu:.2f}x the best CPU FPS on this clip. "
            "Compare the same preset; `half: auto` uses half precision on CUDA and full "
            "precision on CPU."
        )
    if cpu_fps:
        return (
            "Only CPU runs were recorded. On a CUDA machine, add `--devices cpu,cuda` "
            "to compare CPU and GPU FPS in one report."
        )
    if gpu_fps:
        return (
            "Only CUDA runs were recorded. Add `--devices cpu,cuda` on a CUDA machine "
            "to compare CPU and GPU FPS in one report."
        )
    return "No CPU or CUDA throughput was recorded."


def _base_preset_names(result: BenchResult) -> list[str]:
    return list(dict.fromkeys(item.preset.split("@", 1)[0] for item in result.results))


def _effective_phone_gt(result: BenchResult) -> Path | None:
    return result.phone_gt if result.phone_gt is not None else result.coco_gt


def _quoted_path(path: Path | None) -> str:
    return f'"{_display_path(path)}"' if path is not None else ""


def render_bench_report(result: BenchResult, out_path: Path | None = None) -> str:
    """Render a deterministic Markdown benchmark report."""
    output_path = Path(out_path) if out_path is not None else Path("reports/bench.md")
    preset_names = ", ".join(item.preset for item in result.results)
    phone_source = _effective_phone_gt(result)
    phone_source_label = _display_path(phone_source)
    if phone_source is not None and result.phone_gt is None:
        phone_source_label += " (shared with person labels)"
    command = (
        f"lumen bench --video {_quoted_path(result.video_path)} "
        f"--config {_quoted_path(result.base_config_path)} "
        f"--presets {','.join(_base_preset_names(result))}"
    )
    if result.devices:
        command += f" --devices {','.join(result.devices)}"
    if result.coco_gt is not None:
        command += f" --coco-gt {_quoted_path(result.coco_gt)}"
    if result.mot_gt is not None:
        command += f" --mot-gt {_quoted_path(result.mot_gt)}"
    if result.phone_gt is not None:
        command += f" --phone-gt {_quoted_path(result.phone_gt)}"
    if result.max_frames is not None:
        command += f" --max-frames {result.max_frames}"
    command += f" --score-threshold {_fmt(result.score_threshold, 2)}"
    command += f" --match-iou {_fmt(result.match_iou, 2)}"
    if result.mot_gt is not None:
        command += f" --mot-class {result.mot_class}"
        command += f" --mot-min-visibility {_fmt(result.mot_min_visibility, 2)}"
    if result.phone_classes:
        command += f' --phone-classes "{",".join(result.phone_classes)}"'
    command += f" --out {_quoted_path(output_path)}"

    lines: list[str] = [
        "# Lumen preset benchmark",
        "",
        "This report compares named tuning presets on one recorded clip. It is a measurement aid, "
        "not a claim that any setting is accurate in production.",
        "",
        "## Inputs",
        "",
        _table(
            ["Input", "Value"],
            [
                ["Video", _display_path(result.video_path)],
                ["Base config", _display_path(result.base_config_path)],
                ["Presets", preset_names],
                ["Person ground truth (COCO)", _display_path(result.coco_gt)],
                ["Phone ground truth (COCO)", phone_source_label],
                ["Phone class names", ", ".join(result.phone_classes) or "not supplied"],
                ["Tracking ground truth (MOT)", _display_path(result.mot_gt)],
                ["Score threshold", _fmt(result.score_threshold, 2)],
                ["Matching IoU", _fmt(result.match_iou, 2)],
            ],
        ),
        "",
        "## Summary",
        "",
        "FPS is wall-clock throughput for the configured pipeline with annotated video and database "
        "output disabled. Per-frame latency covers perception work only. Tracked persons are unique "
        "temporary person ids after optional stitching; the before column recovers raw tracker ids "
        "from `stitched_from`. The median is over processed frames.",
        "",
        _table(
            [
                "Preset",
                "Device",
                "Frames",
                "FPS",
                "p50 latency ms",
                "p95 latency ms",
                "Tracked persons",
                "Tracked persons before stitching",
                "Median persons/frame",
                "Track fragmentation",
                "Track fragmentation before stitching",
            ],
            _summary_rows(result),
        ),
        "",
        "## Hardware",
        "",
        "FPS is grouped by the device each run resolved to. `auto` is resolved before the run. "
        "CPU always uses full precision; CUDA uses half precision when `half: auto`.",
        "",
        _table(
            ["Device", "Runs", "Presets", "Best FPS", "Median FPS"],
            _hardware_rows(result),
        ),
        "",
        _hardware_note(result),
        "",
        "## Detection accuracy",
        "",
        "Person and phone precision/recall use COCO boxes at the score threshold and matching IoU "
        "above. Phone labels may be supplied with `--phone-gt`; otherwise a COCO file passed with "
        "`--coco-gt` is used when it contains `cell phone` or `phone` boxes.",
        "",
        _table(
            [
                "Preset",
                "Person GT",
                "Person TP",
                "Person FP",
                "Person FN",
                "Person precision",
                "Person recall",
                "Phone GT",
                "Phone TP",
                "Phone FP",
                "Phone FN",
                "Phone precision",
                "Phone recall",
            ],
            _accuracy_rows(result),
        ),
        "",
        "## Phone accuracy by width",
        "",
        "Ground-truth width defines GT, true-positive, and false-negative buckets. Predicted width "
        "defines the false-positive bucket, so a correct detection is not penalized when a one-pixel "
        "width error crosses a boundary. Buckets are `<24`, `24-48`, and `>48` native pixels.",
        "",
    ]
    bucket_rows: list[list[object]] = []
    for item in result.results:
        if item.phone is None:
            bucket_rows.extend(
                _bucket_row(item.preset, bucket, None) for bucket in PHONE_BUCKETS
            )
            continue
        by_bucket = {bucket.bucket: bucket for bucket in item.phone.buckets}
        bucket_rows.extend(
            _bucket_row(item.preset, bucket, by_bucket.get(bucket)) for bucket in PHONE_BUCKETS
        )
    lines.extend(
        [
            _table(
                [
                    "Preset",
                    "Width px",
                    "GT",
                    "TP",
                    "FP",
                    "FN",
                    "Precision",
                    "Recall",
                ],
                bucket_rows,
            ),
            "",
            "## Tracking",
            "",
            "MOTA, IDF1, and HOTA follow the offline evaluator. Track fragmentation is "
            "`(unique predicted person ids / unique MOT ground-truth person ids) - 1`; `0.00` means "
            "no extra predicted ids after matching the label count, not that every association is "
            "correct. Fragmentation is reported before and after motion-only stitching; both use "
            "the same MOT labels. Fragmentation requires MOT labels.",
            "",
            _table(
                [
                    "Preset",
                    "MOTA",
                    "IDF1",
                    "HOTA",
                    "ID switches",
                    "GT detections",
                    "Predicted person tracks",
                    "Predicted person tracks before stitching",
                    "Track fragmentation",
                    "Track fragmentation before stitching",
                ],
                _tracking_rows(result),
            ),
            "",
            "## Notes and limitations",
            "",
        ]
    )

    missing: list[str] = []
    person_boxes = any(
        item.person is not None and item.person.ground_truth > 0 for item in result.results
    )
    if result.coco_gt is None:
        missing.append(
            "Person detection metrics are not evaluated: pass `--coco-gt` with COCO person boxes."
        )
    elif not person_boxes:
        missing.append(
            "Person detection metrics are not evaluated: the supplied COCO ground truth "
            "contains no person boxes."
        )
    phone_boxes = any(
        item.phone is not None and item.phone.ground_truth > 0 for item in result.results
    )
    if phone_source is None:
        missing.append(
            "Phone metrics are not evaluated: pass `--phone-gt` with COCO `cell phone` boxes. "
            "Roughly 50-100 labeled frames across the expected phone sizes are recommended."
        )
    elif not phone_boxes:
        missing.append(
            "Phone metrics are not evaluated: the supplied phone ground truth contains no "
            f"phone boxes for {', '.join(result.phone_classes)}."
        )
    if result.mot_gt is None:
        missing.append(
            "Track fragmentation and MOT metrics are not evaluated: pass `--mot-gt` with MOT "
            "person tracks."
        )
    if missing:
        lines.extend(f"- {item}" for item in missing)
        lines.append("")
    lines.extend(
        [
            "- Benchmark runs are temporary and are not written to the repository database. "
            "Only this report is persisted.",
            "- Synthetic or fixture results are not field accuracy. A real pilot clip and "
            "independent labels are still required.",
            "- Confidence values are detection aggregates, not calibrated probabilities. These "
            "metrics describe temporary tracks, never worker performance or intent.",
            "",
            "## Reproduce",
            "",
            "```powershell",
            command,
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_bench_report(result: BenchResult, out_path: Path) -> Path:
    """Render and write a Markdown benchmark report with UTF-8 and LF newlines."""
    if get_settings().is_public_demo:
        raise EvalError(
            "Writing benchmark reports is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local benchmarks."
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = render_bench_report(result, out_path)
    if not text.endswith("\n"):
        text += "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    return out_path
