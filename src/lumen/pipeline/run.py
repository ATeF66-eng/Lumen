"""Phase 1 run pipeline: video -> detections/tracks/pose -> features -> events -> evidence.

M3 added zone-entry candidates, evidence clips/keyframes, and event output on top of the M2
detection/tracking run. M6 added optional pose keypoints and sliding-window movement features. M7
adds phone, absence, and workstation-scoped inactivity rules through the shared lifecycle engine.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import psutil
from sqlalchemy.exc import SQLAlchemyError

from lumen.camera.motion import MotionMonitor, MotionSummary
from lumen.camera.preprocess import Preprocessor
from lumen.config import (
    ConfigError,
    LoadedConfig,
    current_public_demo_seed_scope,
    get_settings,
)
from lumen.context.telemetry import MachineStateIndex
from lumen.events import EventEngine, OpenedEvent
from lumen.events.coverage import RuleCoverageBlocked, resolve_run_scope
from lumen.events.factory import construct_rules
from lumen.events.rules import AbsenceRule, InactivityRule, MissingPpeRule
from lumen.events.runtime_coverage import RuntimeCoverage
from lumen.evidence import EvidenceManager
from lumen.evidence.writer import LiveRecordingTimeline
from lumen.features import FeatureExtractor
from lumen.ingestion.camera import TimestampAnchor, TimestampMapper, resolve_timestamp_anchor
from lumen.ingestion.live import LiveReader
from lumen.ingestion.sampling import SamplingSchedule
from lumen.ingestion.video import FrameSample, VideoError, VideoReader, resize_for_inference
from lumen.live_metrics import LiveMetrics
from lumen.perception.base import Detector, PhoneDetector, PoseEstimator, Tracker, inference_pass
from lumen.perception.edge import filter_edge_persons
from lumen.perception.factory import (
    build_detector,
    build_person_checker,
    build_phone_detector,
    build_pose_estimator,
    build_ppe_detector,
    build_tracker,
)
from lumen.perception.filters import (
    PersonFilter,
    filter_class_confidences,
    merge_nested_persons,
    verify_low_confidence_persons,
)
from lumen.perception.person_check import PersonCheckStage, PersonNumbers
from lumen.perception.phone import PhoneDetectionStage
from lumen.perception.ppe import PPE_CLASSES, PpeDetectionStage
from lumen.perception.worker_id import WorkerIdStage
from lumen.pipeline.annotate import AnnotationWriter, annotate_frame
from lumen.pipeline.manifest import (
    build_manifest,
    configured_models,
    staged_manifest,
    write_manifest,
)
from lumen.pipeline.preflight import (
    configured_capabilities,
    loaded_capabilities,
    validate_media_preflight,
)
from lumen.pipeline.timings import RunProfiler
from lumen.pipeline.writers import JsonlWriter
from lumen.schemas import (
    CameraMotionStats,
    CoverageTermination,
    Detection,
    DetectionRecord,
    Event,
    EventEvidence,
    EventType,
    FrameResult,
    ModelInfo,
    RunManifest,
    RunStatus,
    TimestampSource,
    ensure_utc,
    utcnow,
)
from lumen.storage import Repository, StorageError

logger = logging.getLogger(__name__)

CAMERA_MOTION_NOTE = "camera moved; zone geometry may be invalid"


@dataclass(frozen=True)
class RunResult:
    """Summary of a completed pipeline run."""

    run_id: str
    output_dir: Path
    manifest_path: Path
    frames_path: Path | None
    processed_frames: int
    detections_path: Path | None = None
    annotated_video_path: Path | None = None
    events_path: Path | None = None
    features_path: Path | None = None
    event_count: int = 0
    clips_dir: Path | None = None


def make_run_id(now: datetime | None = None) -> str:
    """Create a sortable, unique run id."""
    timestamp = (now or utcnow()).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{timestamp}_{uuid4().hex[:8]}"


def _resolve_output_dir(output_dir: Path | None, run_id: str) -> Path:
    if output_dir is not None:
        return Path(output_dir).resolve()
    return (Path(get_settings().effective_output_dir) / run_id).resolve()


def _write_run_config(loaded: LoadedConfig, out_dir: Path, *, exclusive: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = loaded.path.read_bytes() if loaded.config_text is None else loaded.config_text.encode()
    with (out_dir / "config.yaml").open("xb" if exclusive else "wb") as target:
        target.write(payload)


def _backend_provenance(backend: object, stage: str) -> ModelInfo:
    info = getattr(backend, "model_info", None)
    if isinstance(info, ModelInfo):
        return info
    return ModelInfo(name=f"{stage} adapter", backend="unverified")



def _map_detection_to_native(detection: Detection, sample: FrameSample) -> Detection | None:
    """Map a detector box from inference pixels back to native video pixels."""
    width, height = sample.native_size
    x1, y1, x2, y2 = detection.bbox
    # ``scale_x``/``scale_y`` are inference/native ratios, so divide to return to native pixels.
    x1 = min(max(x1 / sample.scale_x, 0.0), float(width))
    y1 = min(max(y1 / sample.scale_y, 0.0), float(height))
    x2 = min(max(x2 / sample.scale_x, 0.0), float(width))
    y2 = min(max(y2 / sample.scale_y, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    if (x1, y1, x2, y2) == detection.bbox:
        return detection
    return detection.model_copy(update={"bbox": (x1, y1, x2, y2)})


def _process_rss_mb() -> float | None:
    """Return the current process RSS in MiB, or ``None`` if the platform cannot report it."""
    try:
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except (psutil.Error, OSError):
        return None


def _camera_motion_stats(summary: MotionSummary) -> CameraMotionStats:
    """Convert aggregate motion measurements into the schema record."""
    return CameraMotionStats(
        expected_static=summary.expected_static,
        threshold_px=summary.threshold_px,
        frames_analyzed=summary.frames_analyzed,
        frames_with_motion=summary.frames_with_motion,
        median_motion_px=summary.median_motion_px,
        p95_motion_px=summary.p95_motion_px,
        max_motion_px=summary.max_motion_px,
        exceeded=summary.exceeded,
    )


def _attach_camera_motion_note(event: Event) -> Event:
    """Append the motion caveat to a zone-scoped event without removing other notes."""
    if event.zone_id is None or CAMERA_MOTION_NOTE in event.evidence.notes:
        return event
    notes = [*event.evidence.notes, CAMERA_MOTION_NOTE]
    return event.model_copy(
        update={"evidence": event.evidence.model_copy(update={"notes": notes})}
    )


def _attach_worker(event: Event, stage: WorkerIdStage | None) -> Event:
    """Name the worker when one was certain for the whole event."""
    worker = stage.worker_for(event) if stage is not None else None
    return event if worker is None else event.model_copy(update={"worker": worker})


def _registered_tags(repository: Repository | None) -> dict[int, str]:
    """Load the tags in use. A run without the register continues with unknown workers."""
    storage = repository
    try:
        if storage is None:
            storage = Repository.from_url(get_settings().effective_database_url)
        if not storage.read_only:
            storage.initialize()
        return storage.workers.active_tags()
    except (StorageError, SQLAlchemyError):
        logger.warning("the worker register is unavailable; workers stay unknown", exc_info=True)
        return {}
    finally:
        if repository is None and storage is not None:
            storage.dispose()


def _ensure_run_ingestion_allowed(
    *,
    video_path: Path | str,
    output_dir: Path | None,
    write_db: bool,
    repository: Repository | None,
) -> None:
    """Block operational pipeline writes in public mode outside controlled demo seeding."""
    settings = get_settings()
    if not settings.is_public_demo:
        return
    scope = current_public_demo_seed_scope()
    if scope is None:
        raise ConfigError(
            "Pipeline ingestion is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or production runs."
        )
    if isinstance(video_path, str) and "://" in video_path:
        raise ConfigError(
            "Stream ingestion is disabled in public demonstration mode."
        )
    if output_dir is None:
        raise ConfigError(
            "Public demonstration seeding requires an explicit isolated output directory."
        )
    raw_out = Path(output_dir)
    if raw_out.is_symlink():
        raise ConfigError(
            "Public demonstration seeding cannot write to a symlinked directory."
        )
    resolved_out = raw_out.resolve()
    if resolved_out == scope.output_dir or not resolved_out.is_relative_to(scope.output_dir):
        raise ConfigError(
            "Public demonstration seeding cannot write outside the isolated demo directory."
        )
    if write_db and (
        repository is None
        or repository.read_only
        or repository.database_url != scope.database_url
    ):
        raise ConfigError(
            "Public demonstration seeding can only persist to the isolated demo repository."
        )
    if repository is not None and (
        repository.read_only or repository.database_url != scope.database_url
    ):
        raise ConfigError(
            "Public demonstration seeding cannot attach a non-isolated repository."
        )


def run_ingestion(
    *,
    video_path: Path | str,
    camera_id: str,
    loaded_config: LoadedConfig,
    start_time: str | None = None,
    timestamp_anchor: TimestampAnchor | None = None,
    output_dir: Path | None = None,
    max_frames: int | None = None,
    run_id: str | None = None,
    probe_container: bool = True,
    reader: Any | None = None,
    machine_states: MachineStateIndex | None = None,
    detector: Detector | None = None,
    tracker: Tracker | None = None,
    pose_estimator: PoseEstimator | None = None,
    phone_detector: Detector | PhoneDetector | None = None,
    ppe_detector: Detector | PhoneDetector | None = None,
    person_checker: Detector | None = None,
    worker_tags: Mapping[int, str] | None = None,
    repository: Repository | None = None,
    synthetic_input: bool = False,
    on_progress: Callable[[int, float], None] | None = None,
    on_frame: Callable[[np.ndarray, FrameResult], None] | None = None,
    on_running: Callable[[RunManifest], None] | None = None,
    on_live_event: Callable[[Event], None] | None = None,
    live_metrics: LiveMetrics | None = None,
    on_event_opened: Callable[[OpenedEvent], None] | None = None,
) -> RunResult:
    """Read a video, run perception, write detections, zone events, evidence, and a manifest.

    Args:
        video_path: Recorded video to process.
        camera_id: Must match the configured camera id.
        loaded_config: Validated YAML configuration and context files.
        start_time: Optional ISO 8601 wall-clock start with a timezone.
        timestamp_anchor: Optional pre-resolved anchor, used by the synthetic demo. Mutually
            exclusive with ``start_time``.
        output_dir: Exact output directory. Defaults to ``<LUMEN_OUTPUT_DIR>/<run_id>``.
        max_frames: Optional limit on processed frames.
        run_id: Optional run id, mainly for deterministic tests and the demo.
        probe_container: Set false in tests to skip ffmpeg container-metadata probing.
        detector: Optional detector override, mainly for deterministic tests.
        tracker: Optional tracker override, mainly for deterministic tests.
        pose_estimator: Optional pose override, mainly for deterministic tests. Requires
            ``perception.pose.enabled``.
        repository: Optional storage repository. When omitted and ``output.write_db`` is true,
            a repository is created from the environment database URL.
        synthetic_input: Whether the caller generated the input footage.
        on_frame: Receive each annotated frame even when video-file output is disabled.
        on_running: Receive the initial manifest after model and rule preflight.
        on_live_event: Receive finalized EventEngine output after evidence encoding.
            The caller owns delivery and must leave repository writes disabled.
        live_metrics: Optional live-worker stage telemetry.
        on_event_opened: Receive each candidate the moment it opens, before it is saved. It runs on
            the processing thread, so it must return at once.

    Returns:
        A :class:`RunResult` describing the files written.

    Raises:
        ConfigError: If the camera id or configuration is inconsistent with the run.
        VideoError: If the video cannot be opened or decoded.
        PerceptionError: If a detector or tracker backend cannot be configured or run.
        RuleCoverageBlocked: If required safety prerequisites are unavailable.
        EvidenceError: If evidence clips or keyframes cannot be encoded.
        StorageError: If ``output.write_db`` is true and persistence fails.
    """
    config = loaded_config.config
    if on_live_event is not None and (synthetic_input or config.output.write_db):
        raise ValueError("live event delivery requires operational input and API-only persistence")
    _ensure_run_ingestion_allowed(
        video_path=video_path,
        output_dir=output_dir,
        write_db=config.output.write_db,
        repository=repository,
    )
    validate_media_preflight(
        config, synthetic_input=synthetic_input and reader is None and "://" not in str(video_path),
    )
    identity_free = config.pilot_candidate or get_settings().privacy_locked
    if identity_free:
        perception = config.perception
        stages = (
            (perception.detector, detector),
            (perception.pose if perception.pose.enabled else None, pose_estimator),
            (perception.phone_detection, phone_detector),
            (perception.ppe if perception.ppe.enabled else None, ppe_detector),
            (
                perception.person_check if perception.person_check.enabled else None,
                person_checker,
            ),
        )
        for stage, override in stages:
            if stage is None or override is not None or stage.model is None:
                continue
            if (stage.backend or perception.detector.backend) == "yolo" and not Path(
                stage.model
            ).is_file():
                raise ConfigError("Privacy-locked inference requires locally staged model files")
    if camera_id != config.camera.id:
        raise ConfigError(
            f"--camera-id {camera_id!r} does not match config camera id {config.camera.id!r}"
        )
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if start_time is not None and timestamp_anchor is not None:
        raise ValueError("start_time and timestamp_anchor are mutually exclusive")
    if pose_estimator is not None and not config.perception.pose.enabled:
        raise ValueError("pose_estimator requires perception.pose.enabled")

    source_is_uri = isinstance(video_path, str) and "://" in video_path
    live_source = isinstance(video_path, str) and video_path.startswith("live://camera/")
    resolved_video: Path | str = (
        video_path if source_is_uri else Path(video_path).resolve()
    )
    started_at = utcnow()
    explicit_run_id = run_id is not None
    run_id = run_id or make_run_id(started_at)
    out_dir = _resolve_output_dir(output_dir, run_id)
    prior_manifest = out_dir / "manifest.json"
    if explicit_run_id and prior_manifest.is_file():
        previous = RunManifest.model_validate_json(prior_manifest.read_bytes())
        if previous.run_id == run_id and previous.status == RunStatus.COMPLETED:
            raise FileExistsError(f"completed run {run_id} already exists in {out_dir}")
    frames_path = out_dir / "frames.jsonl" if config.output.write_jsonl else None
    detections_path = out_dir / "detections.jsonl" if config.output.write_jsonl else None
    events_path = out_dir / "events.jsonl" if config.output.write_jsonl else None
    features_path = (
        out_dir / "features.jsonl"
        if config.output.write_jsonl and config.perception.features.enabled
        else None
    )
    annotated_path = out_dir / "annotated.mp4" if config.output.annotated_video else None

    if timestamp_anchor is not None:
        anchor = timestamp_anchor
    elif source_is_uri:
        anchor = resolve_timestamp_anchor(
            start_time, Path("stream"), probe_container=False
        )
    else:
        anchor = resolve_timestamp_anchor(
            start_time, Path(resolved_video), probe_container=probe_container
        )
    if (anchor.wall_clock is None) != (anchor.source is TimestampSource.VIDEO_RELATIVE):
        raise ValueError("recording timestamp anchor does not match its declared source")
    ensure_utc(anchor.wall_clock)
    mapper = TimestampMapper(anchor)

    reader_ctx = nullcontext(reader) if reader is not None else VideoReader(Path(resolved_video))
    with reader_ctx as active_reader:
        reader = active_reader
        if config.camera.resolution is not None and tuple(config.camera.resolution) != (
            reader.metadata.width,
            reader.metadata.height,
        ):
            logger.warning(
                "configured camera resolution does not match the video; update the config "
                "before defining zones",
                extra={
                    "context": {
                        "configured": list(config.camera.resolution),
                        "video": [reader.metadata.width, reader.metadata.height],
                    }
                },
            )

        native_size = (reader.metadata.width, reader.metadata.height)
        outputs: dict[str, str] = {"manifest": "manifest.json"}
        effective_fps = SamplingSchedule(
            reader.metadata.fps, config.ingestion.target_fps
        ).effective_fps
        scope = resolve_run_scope(
            loaded_config, native_size, anchor.source,
            configured_capabilities(
                config, has_phone_override=phone_detector is not None,
                has_ppe_override=ppe_detector is not None,
            ),
        )
        coverage = None
        zone_index = scope.zones
        telemetry_index = machine_states or (
            MachineStateIndex(
                state for state in loaded_config.machine_telemetry.states
                if state.camera_id is None or state.camera_id == camera_id
            )
            if loaded_config.machine_telemetry is not None
            else None
        )
        motion_monitor = MotionMonitor(
            threshold_px=config.camera.motion_threshold_px,
            expected_static=config.camera.expected_static,
        )
        preprocessor = (
            Preprocessor(config.preprocess) if config.preprocess.enabled else None
        )
        person_filter = PersonFilter.from_config(config.perception.detector)
        motion_warned = False

        processed_frames = 0
        profiler = RunProfiler()
        detection_count = 0
        tracked_person_ids: set[int] = set()
        phone_detections = 0
        ppe_detections = 0
        pose_count = 0
        feature_count = 0
        last_video_time_s = 0.0
        peak_rss_mb: float | None = None
        device = "n/a"
        injected_models = [
            _backend_provenance(backend, stage)
            for stage, backend in (
                ("detector", detector), ("tracker", tracker), ("pose", pose_estimator),
                ("phone", phone_detector), ("PPE", ppe_detector),
                ("person check", person_checker),
            )
            if backend is not None
        ]
        models: list[ModelInfo] = []
        error: BaseException | None = None
        runtime: RuntimeCoverage | None = None
        evaluating = False
        evaluation_failed = False
        evaluating_rule = None
        frames_writer: JsonlWriter | None = None
        detections_writer: JsonlWriter | None = None
        events_writer: JsonlWriter | None = None
        features_writer: JsonlWriter | None = None
        annotation_writer: AnnotationWriter | None = None
        evidence_manager: EvidenceManager | None = None
        event_engine: EventEngine | None = None
        feature_extractor: FeatureExtractor | None = None
        phone_stage: PhoneDetectionStage | None = None
        ppe_stage: PpeDetectionStage | None = None
        closed_events: list[Event] = []
        alerts_by_frame: dict[int, dict[int, frozenset[EventType]]] = {}
        alert_history = 1
        evidence_map: dict[str, EventEvidence] = {}
        pending_live_events: dict[str, Event] = {}
        delivered_counts = {"evidence_clips": 0, "keyframes": 0}
        worker_stage: WorkerIdStage | None = None
        if config.perception.worker_id.enabled and not identity_free:
            if worker_tags is None and config.output.write_db:
                worker_tags = _registered_tags(repository)
            if worker_tags:
                worker_stage = WorkerIdStage(config.perception.worker_id, worker_tags)

        def deliver_live_evidence(ready: dict[str, EventEvidence]) -> None:
            assert on_live_event is not None
            for event_id, evidence in ready.items():
                event = pending_live_events.pop(event_id)
                if all(model.backend == "ultralytics" for model in event.model_info):
                    delivery = event.model_copy(update={"evidence": evidence})
                    delivery = _attach_worker(delivery, worker_stage)
                    if config.camera.expected_static and motion_monitor.exceeded:
                        delivery = _attach_camera_motion_note(delivery)
                    on_live_event(delivery)
                    delivered_counts["evidence_clips"] += int(evidence.clip_path is not None)
                    delivered_counts["keyframes"] += len(evidence.keyframe_paths)


        logger.info(
            "run started",
            extra={
                "context": {
                    "run_id": run_id,
                    "camera_id": camera_id,
                    "video": str(video_path),
                    "timestamp_source": anchor.source.value,
                    "target_fps": config.ingestion.target_fps,
                    "detector": config.perception.detector.backend,
                    "tracker": config.perception.tracker.backend,
                    "pose": config.perception.pose.backend
                    if config.perception.pose.enabled
                    else None,
                    "phone_detection": config.perception.phone_detection.mode,
                    "ppe": config.perception.ppe.enabled,
                    "features": config.perception.features.enabled,
                    "zones": len(zone_index.zones) if zone_index is not None else 0,
                }
            },
        )
        try:
            if scope.blocked:
                coverage = scope.coverage(loaded_config, native_size)
                raise RuleCoverageBlocked(run_id, coverage, scope.blocked_details)
            runtime = RuntimeCoverage(
                scope.coverage(loaded_config, native_size), synthetic_input=synthetic_input,
            )
            evaluating = True
            if detector is None:
                detector = build_detector(
                    config.perception.detector,
                    allowed_missing_classes=frozenset({
                        "person", *config.perception.phone_detection.class_names,
                    }),
                )
            if tracker is None:
                tracker = build_tracker(config.perception.tracker)
            device = detector.model_info.device or "n/a"
            models = [detector.model_info]
            models.append(_backend_provenance(tracker, "tracker"))
            if config.perception.pose.enabled:
                if pose_estimator is None:
                    pose_estimator = build_pose_estimator(config.perception.pose)
                models.append(pose_estimator.model_info)
            if phone_detector is None:
                phone_detector = build_phone_detector(
                    config.perception.phone_detection, config.perception.detector
                )
            if ppe_detector is None and config.perception.ppe.enabled:
                ppe_detector = build_ppe_detector(config.perception.ppe, config.perception.detector)
            person_check = config.perception.person_check
            if person_checker is None:
                person_checker = build_person_checker(person_check, config.perception.detector)
            for stage, backend in (
                ("phone", phone_detector), ("PPE", ppe_detector), ("person check", person_checker),
            ):
                if backend is not None:
                    info = _backend_provenance(backend, stage)
                    if info not in models:
                        models.append(info)

            capabilities, phone_detector = loaded_capabilities(
                config, detector, tracker, pose_estimator, phone_detector, ppe_detector,
            )
            scope = resolve_run_scope(loaded_config, native_size, anchor.source, capabilities)
            if scope.blocked:
                coverage = scope.coverage(loaded_config, native_size)
                runtime = None
                raise RuleCoverageBlocked(run_id, coverage, scope.blocked_details)
            zone_index = scope.zones
            for detail in scope.skipped_details:
                logger.info("safety target skipped: %s", detail)
            if not capabilities.pose:
                pose_estimator = None
            person_numbers = PersonNumbers()
            person_check_stage = (
                PersonCheckStage(
                    config=person_check,
                    checker=person_checker,
                    pose_available=pose_estimator is not None,
                )
                if person_check.enabled and person_checker is not None
                else None
            )
            coverage = scope.coverage(loaded_config, native_size)
            runtime = RuntimeCoverage(coverage, synthetic_input=synthetic_input)
            rules = construct_rules(
                config=config.events, scope=scope, fps=effective_fps, machine_states=telemetry_index,
            )
            ppe_rule = next((rule for rule in rules if isinstance(rule, MissingPpeRule)), None)
            phone_coverage = runtime.rules[EventType.POSSIBLE_PHONE_USE]
            ppe_coverage = runtime.rules[EventType.POSSIBLE_MISSING_PPE]
            ppe_coverage.ppe_classes = capabilities.ppe_classes
            phone_classes = scope.phone_classes
            if phone_classes:
                phone_stage = PhoneDetectionStage(
                    config=config.perception.phone_detection,
                    detector=detector,
                    detector_config=config.perception.detector,
                    phone_classes=phone_classes,
                    pose_available=pose_estimator is not None,
                    wrist_distance_person_heights=(
                        config.events.possible_phone_use.wrist_distance_person_heights
                    ),
                    min_wrist_visibility=config.events.possible_phone_use.min_wrist_visibility,
                    phone_detector=phone_detector,
                    coverage=phone_coverage if phone_coverage.targets else None,
                )
            if ppe_detector is not None and capabilities.ppe_classes:
                ppe = config.perception.ppe
                ppe_classes = [name for name in ppe.class_names if name in capabilities.ppe_classes]
                ppe_stage = PpeDetectionStage(
                    config=ppe.model_copy(update={"class_names": ppe_classes}),
                    ppe_detector=ppe_detector,
                    coverage=ppe_coverage if ppe_coverage.targets else None,
                )
            evaluating = False

            _write_run_config(loaded_config, out_dir)
            outputs["config"] = "config.yaml"
            if frames_path is not None:
                frames_writer = JsonlWriter(frames_path)
                outputs["frames"] = frames_path.name
            if detections_path is not None:
                detections_writer = JsonlWriter(detections_path)
                outputs["detections"] = detections_path.name
            if events_path is not None:
                events_writer = JsonlWriter(events_path)
                outputs["events"] = events_path.name
            if features_path is not None:
                features_writer = JsonlWriter(features_path)
                outputs["features"] = features_path.name
            if features_path is not None:
                feature_extractor = FeatureExtractor(
                    run_id=run_id,
                    camera_id=camera_id,
                    config=config.perception.features,
                    model_info=models,
                    timestamp_source=anchor.source,
                )
                if pose_estimator is None:
                    logger.warning(
                        "movement features are enabled without pose; "
                        "keypoint-derived fields will be null"
                    )
            if annotated_path is not None:
                annotation_writer = AnnotationWriter(
                    annotated_path,
                    (reader.metadata.width, reader.metadata.height),
                    effective_fps,
                    codec=config.output.codec,
                    crf=config.output.crf,
                    preset=config.output.preset,
                )
                outputs["annotated_video"] = annotated_path.name
            if rules:
                event_engine = EventEngine(
                    run_id=run_id,
                    camera_id=camera_id,
                    timestamp_mapper=mapper,
                    models=models,
                    live_fps=effective_fps if isinstance(reader, LiveReader) else None,
                )
            if rules and (on_live_event is not None or config.output.write_db or not live_source):
                (out_dir / "clips").mkdir(parents=True, exist_ok=True)
                (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)
                outputs["clips"] = "clips"
                outputs["keyframes"] = "keyframes"
                alert_history = int(config.evidence.pre_roll_s * effective_fps) + 60
                evidence_manager = EvidenceManager(
                    output_dir=out_dir,
                    size=(reader.metadata.width, reader.metadata.height),
                    fps=effective_fps,
                    pre_roll_s=config.evidence.pre_roll_s,
                    post_roll_s=config.evidence.post_roll_s,
                    keyframes=config.evidence.keyframes,
                    # The live API accepts only the clip and keyframes, and blur must not be bypassed.
                    training_frames=(
                        0
                        if on_live_event is not None
                        or (
                            config.evidence.head_blur.enabled
                            and config.evidence.head_blur.apply_to_evidence
                        )
                        else config.evidence.training_frames
                    ),
                    render=lambda image, result: annotate_frame(
                        image,
                        result,
                        config.evidence.head_blur,
                        apply_blur=config.evidence.head_blur.apply_to_evidence,
                        zones=zone_index,
                        draw_unconfirmed_phones=config.output.draw_unconfirmed_phones,
                        draw_ppe_boxes=config.output.draw_ppe_boxes,
                        draw_pose_keypoints=config.output.draw_pose_keypoints,
                        compact_overlay=config.output.compact_overlay,
                        person_only_overlay=config.output.person_only_overlay,
                        alerts=alerts_by_frame.get(result.frame_index),
                    ),
                    codec=config.output.codec,
                    crf=config.output.crf,
                    preset=config.output.preset,
                    max_recorders=2 if live_source else None,
                    preserve_capture_timing=live_source and on_live_event is None,
                )
                logger.info(
                    "rules configured",
                    extra={"context": {"rules": [rule.rule_id for rule in rules]}},
                )

            if on_running is not None:
                on_running(build_manifest(
                    run_id=run_id, loaded_config=loaded_config, video=reader.metadata,
                    target_fps=config.ingestion.target_fps, processed_frames=0,
                    started_at=started_at, finished_at=started_at, timestamp_anchor=anchor,
                    outputs={}, counts={}, status=RunStatus.RUNNING, error=None,
                    device=device, models=models,
                ))

            live_recording = (
                LiveRecordingTimeline(effective_fps, annotation_writer.write)
                if isinstance(reader, LiveReader) and annotation_writer is not None else None
            )
            for sample in reader.iter_sampled(
                target_fps=config.ingestion.target_fps,
                max_inference_width=config.ingestion.max_inference_width,
                max_frames=max_frames,
            ):
                runtime.sampled += 1
                if live_metrics is not None:
                    live_metrics.count("sampled_frames")
                evaluating = True
                if sample.native_size != native_size:
                    raise VideoError(
                        f"native frame dimensions changed from {native_size} to {sample.native_size}"
                    )
                started_frame = perf_counter()
                motion_monitor.update(sample.original)
                if config.camera.expected_static and motion_monitor.exceeded and not motion_warned:
                    motion_warned = True
                    motion_state = motion_monitor.summary()
                    logger.warning(
                        "camera motion exceeds the expected-static threshold; "
                        "zone geometry may be invalid (threshold %.1f native px, "
                        "%d/%d comparisons, median %.2f native px, frame %d)",
                        config.camera.motion_threshold_px, motion_state.frames_with_motion,
                        motion_state.frames_analyzed, motion_state.median_motion_px,
                        sample.frame_index,
                        extra={
                            "context": {
                                "threshold_px": config.camera.motion_threshold_px,
                                "frames_with_motion": motion_state.frames_with_motion,
                                "frames_analyzed": motion_state.frames_analyzed,
                                "median_motion_px": motion_state.median_motion_px,
                                "frame_index": sample.frame_index,
                            }
                        },
                    )
                preprocess_ms: float | None = None
                if preprocessor is not None:
                    preprocess_started = perf_counter()
                    processed = preprocessor.apply(sample.original)
                    preprocess_ms = (perf_counter() - preprocess_started) * 1000.0
                    if processed is not sample.original:
                        image, scale_x, scale_y = resize_for_inference(
                            processed, config.ingestion.max_inference_width
                        )
                        sample = FrameSample(
                            frame_index=sample.frame_index,
                            video_time_s=sample.video_time_s,
                            image=image,
                            original=processed,
                            scale_x=scale_x,
                            scale_y=scale_y,
                            presentation_time_s=sample.presentation_time_s,
                        )
                if live_metrics is not None:
                    live_metrics.count("detector_calls")
                detector_started = perf_counter()
                raw_detections = list(detector.detect(
                    sample.image,
                    frame_index=sample.frame_index,
                    camera_id=camera_id,
                ))
                detector_pass = inference_pass(detector)
                detector_ms = (perf_counter() - detector_started) * 1000.0
                if live_metrics is not None and detector_pass.executed:
                    live_metrics.count("detector_inference_calls")
                    live_metrics.observe("yolo_detector", detector_ms)
                native_detections = []
                invalid_persons = 0
                invalid_phones = 0
                for detection in raw_detections:
                    mapped = _map_detection_to_native(detection, sample)
                    if mapped is not None:
                        native_detections.append(mapped)
                    else:
                        invalid_persons += int(detection.class_name == "person")
                        invalid_phones += int(detection.class_name in phone_classes)
                native_detections = filter_class_confidences(
                    native_detections,
                    config.perception.detector,
                    phone_classes=phone_classes,
                )
                native_detections = person_filter.apply(
                    native_detections, frame_size=sample.native_size
                )
                native_detections = filter_edge_persons(
                    native_detections,
                    frame_size=sample.native_size,
                    min_confidence=config.perception.detector.edge_min_confidence,
                    margin_px=config.perception.detector.edge_margin_px,
                )
                if config.perception.detector.merge_nested_persons:
                    native_detections = merge_nested_persons(native_detections)
                if live_metrics is not None:
                    live_metrics.count("usable_detections", len(native_detections))
                tracker_started = perf_counter()
                tracker_subjects = sum(
                    detection.class_name == "person" for detection in native_detections
                )
                tracked = tracker.update(
                    native_detections,
                    frame=sample.original,
                    video_time_s=sample.video_time_s,
                )
                tracked_subjects = sum(
                    detection.class_name == "person" and detection.track_id is not None
                    for detection in tracked
                )
                untracked = max(
                    tracker_subjects - tracked_subjects,
                    sum(d.class_name == "person" and d.track_id is None for d in tracked),
                )
                tracker_ms = (perf_counter() - tracker_started) * 1000.0
                pose_ms: float | None = None
                pose_executed = False
                if pose_estimator is not None:
                    if live_metrics is not None:
                        live_metrics.count("pose_estimator_calls")
                    pose_started = perf_counter()
                    keypoints = pose_estimator.estimate(
                        sample.original,
                        detections=tracked,
                        frame_index=sample.frame_index,
                        camera_id=camera_id,
                    )
                    pose_executed = inference_pass(pose_estimator).executed
                    pose_ms = (perf_counter() - pose_started) * 1000.0
                else:
                    keypoints = []
                tracked, keypoints = verify_low_confidence_persons(
                    tracked, keypoints, config.perception.pose
                )
                all_tracked = tracked
                person_check_ms: float | None = None
                if person_check_stage is not None:
                    tracked, keypoints, person_check_ms = person_check_stage.process(
                        frame=sample.original,
                        detections=tracked,
                        keypoints=keypoints,
                        frame_index=sample.frame_index,
                        camera_id=camera_id,
                    )
                    person_numbers.assign(tracked)
                    tracked = person_numbers.detections(tracked)
                    keypoints = person_numbers.keypoints(keypoints)
                    all_tracked = person_numbers.detections(all_tracked)
                worker_id_ms: float | None = None
                if worker_stage is not None:
                    worker_started = perf_counter()
                    tracked = worker_stage.process(
                        sample.original, tracked, sample.video_time_s, tracked=all_tracked,
                    )
                    worker_id_ms = (perf_counter() - worker_started) * 1000.0
                phone_ms: float | None = None
                if phone_stage is not None:
                    evaluating_rule = phone_coverage
                    tracked, phone_ms = phone_stage.process(
                        frame=sample.original,
                        detections=tracked,
                        keypoints=keypoints,
                        frame_index=sample.frame_index,
                        camera_id=camera_id,
                    )
                    evaluating_rule = None
                    if worker_stage is not None:
                        tracked = worker_stage.withhold_contested(tracked, sample.video_time_s)
                ppe_ms: float | None = None
                if ppe_stage is not None:
                    evaluating_rule = ppe_coverage
                    try:
                        tracked, ppe_ms = ppe_stage.process(
                            frame=sample.original,
                            detections=tracked,
                            frame_index=sample.frame_index,
                            camera_id=camera_id,
                        )
                    except Exception:
                        if ppe_rule is not None:
                            ppe_rule.record_crop_failure(tracked, ppe_coverage)
                        raise
                    evaluating_rule = None
                processing_ms = (perf_counter() - started_frame) * 1000.0
                profiler.perception.record(processing_ms)
                stage_timings_ms = {"detector": detector_ms, "tracker": tracker_ms}
                if preprocess_ms is not None:
                    stage_timings_ms["preprocess"] = preprocess_ms
                if pose_ms is not None:
                    stage_timings_ms["pose"] = pose_ms
                if person_check_ms is not None:
                    stage_timings_ms["person_check"] = person_check_ms
                if worker_id_ms is not None:
                    stage_timings_ms["worker_id"] = worker_id_ms
                if phone_ms is not None:
                    stage_timings_ms["phone"] = phone_ms
                if ppe_ms is not None:
                    stage_timings_ms["ppe"] = ppe_ms
                if live_metrics is not None:
                    live_metrics.observe("tracking", tracker_ms)
                    if pose_ms is not None:
                        if pose_executed:
                            live_metrics.count("pose_inference_calls")
                        pose_stage = "pose_estimator" if pose_executed else "pose_estimator_skipped"
                        live_metrics.observe(pose_stage, pose_ms)
                    if phone_ms is not None:
                        live_metrics.observe("phone", phone_ms)
                    if ppe_ms is not None:
                        live_metrics.observe("ppe", ppe_ms)

                for stage_name, milliseconds in stage_timings_ms.items():
                    profiler.record_stage(stage_name, milliseconds)
                if identity_free:
                    tracked = [
                        detection.model_copy(update={"worker_id": None})
                        if detection.worker_id is not None else detection
                        for detection in tracked
                    ]
                frame_result = FrameResult(
                    run_id=run_id,
                    camera_id=camera_id,
                    frame_index=sample.frame_index,
                    video_time_s=sample.video_time_s,
                    timestamp=mapper.at(sample.video_time_s),
                    timestamp_source=anchor.source,
                    detections=tracked,
                    keypoints=keypoints,
                    processing_ms=processing_ms,
                    stage_timings_ms=stage_timings_ms,
                )
                inference_valid = detector_pass.executed and detector_pass.usable and not invalid_persons
                if inference_valid:
                    runtime.inferred += 1
                evaluating = False
                if frames_writer is not None:
                    frames_writer.write(frame_result)
                if detections_writer is not None:
                    for detection in tracked:
                        detections_writer.write(
                            DetectionRecord(
                                run_id=run_id,
                                camera_id=camera_id,
                                frame_index=sample.frame_index,
                                video_time_s=sample.video_time_s,
                                timestamp=frame_result.timestamp,
                                timestamp_source=anchor.source,
                                class_id=detection.class_id,
                                class_name=detection.class_name,
                                bbox=detection.bbox,
                                confidence=detection.confidence,
                                track_id=detection.track_id,
                                stitched_from=detection.stitched_from,
                                model=detection.model,
                                phone_confirmation=detection.phone_confirmation,
                                worker_id=detection.worker_id,
                            )
                        )
                if feature_extractor is not None and features_writer is not None:
                    for feature in feature_extractor.observe(frame_result):
                        features_writer.write(feature)
                        feature_count += 1

                alerts: dict[int, frozenset[EventType]] = {}
                if event_engine is not None:
                    rules_started = perf_counter() if live_metrics is not None else 0.0
                    evaluating = True
                    observations = []
                    for rule in rules:
                        evidence = runtime.rules[rule.rule_id]
                        evidence.begin_frame(
                            untracked=untracked, pose_executed=pose_executed,
                            inference_valid=inference_valid,
                        )
                        for target in evidence.targets.values():
                            if not inference_valid:
                                target.count("input_gaps", invalid_persons or 1)
                            if rule.rule_id == EventType.POSSIBLE_PHONE_USE and invalid_phones:
                                target.count("input_gaps", invalid_phones)
                        try:
                            observations.extend(rule.observe(frame_result, evidence=evidence))
                        except Exception:
                            evidence.errors += 1
                            raise
                    update = event_engine.update(observations, sample.video_time_s)
                    closed_events.extend(update.closed)
                    if on_event_opened is not None:
                        for opened_event in update.opened:
                            on_event_opened(opened_event)
                    alerts = event_engine.open_alerts()
                    # Buffered evidence frames are drawn later with the alerts of their own moment.
                    alerts_by_frame[sample.frame_index] = alerts
                    if len(alerts_by_frame) > alert_history:
                        alerts_by_frame.pop(next(iter(alerts_by_frame)))
                    if ppe_coverage.targets:
                        runtime.ppe_candidates.observe(
                            observations, update, sample.video_time_s, ppe_coverage,
                        )
                    evaluating = False
                    if evidence_manager is not None:
                        evidence_manager.observe(
                            sample.original,
                            frame_result,
                            opened=update.opened,
                            active_event_ids=update.active,
                        )
                    if on_live_event is not None:
                        pending_live_events.update((event.event_id, event) for event in update.closed)
                    for event in update.closed:
                        if evidence_manager is not None:
                            evidence_manager.mark_closed(event)

                    if evidence_manager is not None and on_live_event is not None:
                        deliver_live_evidence(evidence_manager.take_ready())
                    if live_metrics is not None:
                        live_metrics.observe("rule_evidence", (perf_counter() - rules_started) * 1000)

                if annotation_writer is not None or on_frame is not None:
                    annotation_started = perf_counter() if live_metrics is not None else 0.0
                    annotated = annotate_frame(
                        sample.original,
                        frame_result,
                        config.evidence.head_blur,
                        zones=zone_index,
                        draw_unconfirmed_phones=config.output.draw_unconfirmed_phones,
                        draw_ppe_boxes=config.output.draw_ppe_boxes,
                        draw_pose_keypoints=config.output.draw_pose_keypoints,
                        compact_overlay=config.output.compact_overlay,
                        person_only_overlay=config.output.person_only_overlay,
                        alerts=alerts,
                    )
                    if live_metrics is not None:
                        live_metrics.observe("annotation", (perf_counter() - annotation_started) * 1000)
                    if live_recording is not None:
                        if on_frame is not None:
                            on_frame(annotated, frame_result)
                        live_recording.write(annotated, sample.video_time_s)
                    else:
                        if annotation_writer is not None:
                            annotation_writer.write(annotated)
                        if on_frame is not None:
                            on_frame(annotated, frame_result)

                processed_frames += 1
                if on_progress is not None:
                    on_progress(processed_frames, sample.video_time_s)
                runtime.processed_frame(
                    sample.frame_index, sample.video_time_s, sample.presentation_time_s,
                )
                detection_count += len(tracked)
                pose_count += len(keypoints)
                tracked_person_ids.update(
                    detection.track_id
                    for detection in tracked
                    if detection.class_name == "person" and detection.track_id is not None
                )
                phone_detections += sum(
                    1 for detection in tracked if detection.class_name in phone_classes
                )
                ppe_detections += sum(
                    1 for detection in tracked if detection.class_name in PPE_CLASSES
                )
                last_video_time_s = sample.video_time_s
                current_rss_mb = _process_rss_mb()
                if current_rss_mb is not None:
                    peak_rss_mb = (
                        current_rss_mb
                        if peak_rss_mb is None
                        else max(peak_rss_mb, current_rss_mb)
                    )

            finalize_started = perf_counter() if live_metrics is not None else 0.0
            evaluating = True
            for rule in rules:
                evidence = runtime.rules[rule.rule_id]
                if isinstance(rule, InactivityRule):
                    rule.finish_coverage(evidence)
                if isinstance(rule, AbsenceRule) and runtime.first_time is not None:
                    start = mapper.at(runtime.first_time)
                    end_time = runtime.last_time
                    if getattr(reader, "termination_reason", None) == "end_of_input":
                        end_time = (reader.decoded_frames - 1) / reader.metadata.fps
                    end = mapper.at(end_time)
                    if start is not None and end is not None:
                        rule.finish_coverage(evidence, start, end)
            if event_engine is not None:
                remaining = event_engine.finalize()
                closed_events.extend(remaining)
                if on_live_event is not None:
                    pending_live_events.update((event.event_id, event) for event in remaining)
                if evidence_manager is not None:
                    for event in remaining:
                        evidence_manager.mark_closed(event)
            evaluating = False
            if evidence_manager is not None:
                evidence_map = evidence_manager.finalize()
                if on_live_event is not None:
                    deliver_live_evidence(evidence_manager.take_ready())
                    evidence_map.clear()
            if live_metrics is not None and event_engine is not None:
                live_metrics.observe("rule_evidence_finalize", (perf_counter() - finalize_started) * 1000)
            if feature_extractor is not None and features_writer is not None:
                for feature in feature_extractor.finalize():
                    features_writer.write(feature)
                    feature_count += 1

            exported_events: list[Event] = []
            motion_exceeded = config.camera.expected_static and motion_monitor.summary().exceeded
            for event in closed_events:
                evidence = evidence_map.get(event.event_id)
                if evidence is not None:
                    event = event.model_copy(update={"evidence": evidence})
                event = _attach_worker(event, worker_stage)
                if motion_exceeded:
                    event = _attach_camera_motion_note(event)
                if events_writer is not None:
                    events_writer.write(event)
                exported_events.append(event)
            closed_events = exported_events
        except (Exception, KeyboardInterrupt) as exc:
            error = exc
            evaluation_failed = evaluating
            if evaluating_rule is not None and isinstance(exc, Exception):
                evaluating_rule.errors += 1
        finally:
            for writer in (
                annotation_writer,
                frames_writer,
                detections_writer,
                events_writer,
                features_writer,
            ):
                if writer is None:
                    continue
                try:
                    writer.close()
                except Exception as exc:  # pragma: no cover - encoder/close failure path
                    logger.exception("failed to close an output writer")
                    if error is None:
                        error = exc
            if evidence_manager is not None:
                try:
                    evidence_manager.close()
                except Exception as exc:  # pragma: no cover - encoder/close failure path
                    logger.exception("failed to close evidence clips")
                    if error is None:
                        error = exc

        motion_summary = motion_monitor.summary()
        camera_motion = _camera_motion_stats(motion_summary)
        counts = {
            "frames": processed_frames,
            "detections": detection_count,
            "tracked_persons": len(tracked_person_ids),
            "phones": phone_detections,
            "ppe": ppe_detections,
            "poses": pose_count,
            "feature_windows": feature_count,
            "events": len(closed_events),
            "evidence_clips": len(evidence_map) + delivered_counts["evidence_clips"],
            "keyframes": (
                sum(len(evidence.keyframe_paths) for evidence in evidence_map.values())
                + delivered_counts["keyframes"]
            ),
            "evidence_pre_roll_frames": int(round(config.evidence.pre_roll_s * effective_fps)),
            "evidence_post_roll_frames": int(round(config.evidence.post_roll_s * effective_fps)),
        }
        blocked = isinstance(error, RuleCoverageBlocked)
        if blocked:
            counts["evidence_pre_roll_frames"] = 0
            counts["evidence_post_roll_frames"] = 0
            # Keep a prior manifest and reserve the config atomically for concurrent attempts.
            if (out_dir / "manifest.json").exists():
                out_dir = Path(mkdtemp(prefix="blocked-", dir=out_dir))
            try:
                _write_run_config(loaded_config, out_dir, exclusive=True)
            except FileExistsError:
                out_dir = Path(mkdtemp(prefix="blocked-", dir=out_dir))
                _write_run_config(loaded_config, out_dir, exclusive=True)
            outputs["config"] = "config.yaml"
        elif "config" not in outputs:
            _write_run_config(loaded_config, out_dir)
            outputs["config"] = "config.yaml"
        if blocked and not models and injected_models:
            models = [*configured_models(config, device), *injected_models]
        if runtime is not None:
            reader_stop = getattr(reader, "termination_reason", "unknown")
            termination: CoverageTermination = reader_stop
            if isinstance(error, KeyboardInterrupt):
                termination = "cancelled"
            elif error is not None:
                termination = (
                    "decode_exception" if reader_stop == "decode_exception"
                    else "evaluation_error" if evaluation_failed else "processing_error"
                )
            decoded = getattr(reader, "decoded_frames", None)
            timing = getattr(reader, "coverage_timing", "unknown")
            expected = (
                runtime.sampled if reader_stop in {"end_of_input", "interval_limit"}
                else max_frames if termination == "processing_limit" else None
            )
            backends = {model.backend for model in models}
            perception = (
                "fake" if "fake" in backends else
                "real_model" if runtime.inferred and backends == {"ultralytics"} else "unverified"
            )
            coverage = runtime.finish(
                termination=termination, decoded=decoded, expected=expected, timing=timing,
                perception=perception, events=closed_events,
                reported_source_frames=reader.metadata.frame_count or None,
                source_verified=reader_stop == "end_of_input",
            )

        if coverage is not None and live_source:
            for rule in coverage.rules:
                if rule.readiness == "ready":
                    logger.info(
                        "live safety coverage %s on %s: %s (%s), candidates=%s, inputs=%s",
                        rule.rule_id, camera_id, rule.evaluation, ", ".join(rule.reason_codes),
                        rule.candidate_count, rule.runtime_counts,
                    )

        manifest = build_manifest(
            run_id=run_id,
            loaded_config=loaded_config,
            video=reader.metadata,
            target_fps=config.ingestion.target_fps,
            processed_frames=processed_frames,
            started_at=started_at,
            finished_at=utcnow(),
            timestamp_anchor=anchor,
            outputs=outputs,
            counts=counts,
            status=RunStatus.COMPLETED if error is None else RunStatus.FAILED,
            error=(str(error) or type(error).__name__) if error is not None else None,
            device=device,
            duration_s=reader.metadata.duration_s or last_video_time_s,
            models=models,
            peak_rss_mb=peak_rss_mb,
            camera_motion=camera_motion,
            rule_coverage=coverage,
            timings=profiler.summary(),
        )
        manifest_path = out_dir / "manifest.json"
        save_to_db = config.output.write_db and (
            error is None or (blocked and (repository is None or not repository.read_only))
        )
        if error is not None or not save_to_db:
            write_manifest(manifest_path, manifest)
        if save_to_db:
            owned = repository is None
            storage = repository
            try:
                pending = staged_manifest(manifest_path, manifest) if error is None else nullcontext()
                with pending as staged:
                    if storage is None:
                        storage = Repository.from_url(get_settings().effective_database_url)
                    storage.initialize()
                    storage.save_run(manifest, out_dir, events=closed_events)
                    if staged is not None:
                        staged.replace(manifest_path)
            except (Exception, KeyboardInterrupt) as exc:
                if runtime is not None and error is None:
                    failed_coverage = runtime.finish(
                        termination="cancelled" if isinstance(exc, KeyboardInterrupt) else "processing_error",
                        decoded=decoded, expected=expected,
                        timing=timing, perception=perception, events=closed_events,
                        reported_source_frames=reader.metadata.frame_count or None,
                        source_verified=reader_stop == "end_of_input",
                    )
                    if isinstance(exc, KeyboardInterrupt):
                        safe_error = "cancelled"
                    elif isinstance(exc, (SQLAlchemyError, StorageError)):
                        safe_error = f"persistence failed ({type(exc).__name__})"
                    else:
                        safe_error = type(exc).__name__
                    failed = manifest.model_copy(update={
                        "status": RunStatus.FAILED, "error": safe_error,
                        "rule_coverage": failed_coverage,
                    })
                    write_manifest(manifest_path, failed)
                raise
            else:
                logger.info(
                    "run persisted",
                    extra={
                        "context": {
                            "run_id": run_id,
                            "events": len(closed_events),
                        }
                    },
                )
            finally:
                if owned and storage is not None:
                    storage.dispose()
        if error is not None:
            raise error

    logger.info(
        "run completed",
        extra={
            "context": {
                "run_id": run_id,
                "processed_frames": processed_frames,
                "detections": detection_count,
                "tracked_persons": len(tracked_person_ids),
                "events": len(closed_events),
                "evidence_clips": len(evidence_map) + delivered_counts["evidence_clips"],
                "output_dir": str(out_dir),
            }
        },
    )
    return RunResult(
        run_id=run_id,
        output_dir=out_dir,
        manifest_path=manifest_path,
        frames_path=frames_path,
        processed_frames=processed_frames,
        detections_path=detections_path,
        annotated_video_path=annotated_path,
        events_path=events_path,
        features_path=features_path,
        event_count=len(closed_events),
        clips_dir=(out_dir / "clips") if event_engine is not None else None,
    )
