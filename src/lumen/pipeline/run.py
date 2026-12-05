"""Phase 1 run pipeline: video -> detections/tracks/pose -> features -> events -> evidence.

M3 added zone-entry candidates, evidence clips/keyframes, and event output on top of the M2
detection/tracking run. M6 added optional pose keypoints and sliding-window movement features. M7
adds phone, absence, and workstation-scoped inactivity rules through the shared lifecycle engine.
"""

from __future__ import annotations

import logging
import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import psutil

from lumen.camera.motion import MotionMonitor, MotionSummary
from lumen.camera.preprocess import Preprocessor
from lumen.config import ConfigError, LoadedConfig, get_settings
from lumen.context.telemetry import MachineStateIndex
from lumen.context.zones import ZoneIndex
from lumen.events import EventEngine, Rule, build_rules
from lumen.evidence import EvidenceManager
from lumen.features import FeatureExtractor
from lumen.ingestion.camera import TimestampAnchor, TimestampMapper, resolve_timestamp_anchor
from lumen.ingestion.sampling import SamplingSchedule
from lumen.ingestion.video import FrameSample, VideoReader, resize_for_inference
from lumen.perception.base import Detector, PhoneDetector, PoseEstimator, Tracker
from lumen.perception.edge import filter_edge_persons
from lumen.perception.factory import (
    build_detector,
    build_phone_detector,
    build_pose_estimator,
    build_ppe_detector,
    build_tracker,
)
from lumen.perception.filters import (
    PersonFilter,
    filter_class_confidences,
    verify_low_confidence_persons,
)
from lumen.perception.phone import PhoneDetectionStage
from lumen.perception.ppe import PPE_CLASSES, PpeDetectionStage
from lumen.pipeline.annotate import AnnotationWriter, annotate_frame
from lumen.pipeline.manifest import build_manifest, write_manifest
from lumen.pipeline.writers import JsonlWriter
from lumen.schemas import (
    CameraMotionStats,
    Detection,
    DetectionRecord,
    Event,
    EventEvidence,
    FrameResult,
    ModelInfo,
    RunStatus,
    utcnow,
)
from lumen.storage import Repository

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
    repository: Repository | None = None,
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

    Returns:
        A :class:`RunResult` describing the files written.

    Raises:
        ConfigError: If the camera id or configuration is inconsistent with the run.
        VideoError: If the video cannot be opened or decoded.
        PerceptionError: If a detector or tracker backend cannot be configured or run.
        EvidenceError: If evidence clips or keyframes cannot be encoded.
        StorageError: If ``output.write_db`` is true and persistence fails.
    """
    config = loaded_config.config
    if camera_id != config.camera.id:
        raise ConfigError(
            f"--camera-id {camera_id!r} does not match config camera id {config.camera.id!r}"
        )
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if start_time is not None and timestamp_anchor is not None:
        raise ValueError("start_time and timestamp_anchor are mutually exclusive")

    source_is_uri = isinstance(video_path, str) and "://" in video_path
    resolved_video: Path | str = (
        video_path if source_is_uri else Path(video_path).resolve()
    )
    started_at = utcnow()
    run_id = run_id or make_run_id(started_at)
    out_dir = _resolve_output_dir(output_dir, run_id)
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

        out_dir.mkdir(parents=True, exist_ok=True)
        if loaded_config.config_text is not None:
            (out_dir / "config.yaml").write_text(
                loaded_config.config_text,
                encoding="utf-8",
                newline="\n",
            )
        else:
            shutil.copyfile(loaded_config.path, out_dir / "config.yaml")
        outputs: dict[str, str] = {
            "config": "config.yaml",
            "manifest": "manifest.json",
        }
        if frames_path is not None:
            outputs["frames"] = "frames.jsonl"
        if detections_path is not None:
            outputs["detections"] = "detections.jsonl"
        if events_path is not None:
            outputs["events"] = "events.jsonl"
        if features_path is not None:
            outputs["features"] = "features.jsonl"
        if annotated_path is not None:
            outputs["annotated_video"] = "annotated.mp4"

        effective_fps = SamplingSchedule(
            reader.metadata.fps, config.ingestion.target_fps
        ).effective_fps
        zone_index = ZoneIndex(loaded_config.zones) if loaded_config.zones is not None else None
        telemetry_index = machine_states or (
            MachineStateIndex(loaded_config.machine_telemetry)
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
        phone_classes = tuple(
            name
            for name in config.perception.phone_detection.class_names
            if name in config.perception.detector.classes
        )
        motion_warned = False

        processed_frames = 0
        detection_count = 0
        tracked_person_ids: set[int] = set()
        phone_detections = 0
        ppe_detections = 0
        pose_count = 0
        feature_count = 0
        last_video_time_s = 0.0
        peak_rss_mb: float | None = None
        device = "n/a"
        models: list[ModelInfo] = []
        error: Exception | None = None
        frames_writer = JsonlWriter(frames_path) if frames_path is not None else None
        detections_writer = JsonlWriter(detections_path) if detections_path is not None else None
        events_writer = JsonlWriter(events_path) if events_path is not None else None
        features_writer = JsonlWriter(features_path) if features_path is not None else None
        annotation_writer: AnnotationWriter | None = None
        evidence_manager: EvidenceManager | None = None
        event_engine: EventEngine | None = None
        rules: list[Rule] = []
        feature_extractor: FeatureExtractor | None = None
        phone_stage: PhoneDetectionStage | None = None
        ppe_stage: PpeDetectionStage | None = None
        closed_events: list[Event] = []
        evidence_map: dict[str, EventEvidence] = {}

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
            if detector is None:
                detector = build_detector(config.perception.detector)
            if tracker is None:
                tracker = build_tracker(config.perception.tracker)
            if pose_estimator is not None and not config.perception.pose.enabled:
                raise ValueError("pose_estimator requires perception.pose.enabled")
            device = detector.model_info.device or "n/a"
            models = [detector.model_info]
            tracker_info = tracker.model_info
            if tracker_info is not None:
                models.append(tracker_info)
            if config.perception.pose.enabled:
                if pose_estimator is None:
                    pose_estimator = build_pose_estimator(config.perception.pose)
                models.append(pose_estimator.model_info)
            else:
                pose_estimator = None
            if phone_detector is None:
                phone_detector = build_phone_detector(
                    config.perception.phone_detection, config.perception.detector
                )
            if phone_detector is not None:
                phone_model_info = getattr(phone_detector, "model_info", None)
                if isinstance(phone_model_info, ModelInfo) and phone_model_info not in models:
                    models.append(phone_model_info)
                dedicated_classes = getattr(phone_detector, "classes", None)
                if dedicated_classes:
                    phone_classes = tuple(
                        dict.fromkeys([*phone_classes, *dedicated_classes])
                    )
                else:
                    phone_classes = tuple(config.perception.phone_detection.class_names)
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
                    min_wrist_visibility=(
                        config.events.possible_phone_use.min_wrist_visibility
                    ),
                    phone_detector=phone_detector,
                )
            if ppe_detector is None and config.perception.ppe.enabled:
                ppe_detector = build_ppe_detector(
                    config.perception.ppe, config.perception.detector
                )
            if ppe_detector is not None and config.perception.ppe.enabled:
                ppe_model_info = getattr(ppe_detector, "model_info", None)
                if isinstance(ppe_model_info, ModelInfo) and ppe_model_info not in models:
                    models.append(ppe_model_info)
                ppe_stage = PpeDetectionStage(
                    config=config.perception.ppe,
                    ppe_detector=ppe_detector,
                )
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
            rules = build_rules(
                config=config.events,
                zones=zone_index,
                workstations=loaded_config.workstations,
                fps=effective_fps,
                pose_enabled=pose_estimator is not None,
                phone_classes=phone_classes,
                ppe_enabled=ppe_stage is not None,
                machine_states=telemetry_index,
            )
            if rules:
                event_engine = EventEngine(
                    run_id=run_id,
                    camera_id=camera_id,
                    timestamp_mapper=mapper,
                    models=models,
                )
                (out_dir / "clips").mkdir(parents=True, exist_ok=True)
                (out_dir / "keyframes").mkdir(parents=True, exist_ok=True)
                outputs["clips"] = "clips"
                outputs["keyframes"] = "keyframes"
                evidence_manager = EvidenceManager(
                    output_dir=out_dir,
                    size=(reader.metadata.width, reader.metadata.height),
                    fps=effective_fps,
                    pre_roll_s=config.evidence.pre_roll_s,
                    post_roll_s=config.evidence.post_roll_s,
                    keyframes=config.evidence.keyframes,
                    render=lambda image, result: annotate_frame(
                        image,
                        result,
                        config.evidence.head_blur,
                        apply_blur=config.evidence.head_blur.apply_to_evidence,
                        zones=zone_index,
                        draw_unconfirmed_phones=config.output.draw_unconfirmed_phones,
                        draw_ppe_boxes=config.output.draw_ppe_boxes,
                        compact_overlay=config.output.compact_overlay,
                    ),
                    codec=config.output.codec,
                    crf=config.output.crf,
                    preset=config.output.preset,
                )
                logger.info(
                    "rules configured",
                    extra={"context": {"rules": [rule.rule_id for rule in rules]}},
                )

            for sample in reader.iter_sampled(
                target_fps=config.ingestion.target_fps,
                max_inference_width=config.ingestion.max_inference_width,
                max_frames=max_frames,
            ):
                started_frame = perf_counter()
                motion_monitor.update(sample.original)
                if config.camera.expected_static and motion_monitor.exceeded and not motion_warned:
                    motion_warned = True
                    motion_state = motion_monitor.summary()
                    logger.warning(
                        "camera motion exceeds the expected-static threshold; "
                        "zone geometry may be invalid",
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
                        )
                detector_started = perf_counter()
                raw_detections = detector.detect(
                    sample.image,
                    frame_index=sample.frame_index,
                    camera_id=camera_id,
                )
                detector_ms = (perf_counter() - detector_started) * 1000.0
                native_detections = [
                    mapped
                    for detection in raw_detections
                    if (mapped := _map_detection_to_native(detection, sample)) is not None
                ]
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
                tracker_started = perf_counter()
                tracked = tracker.update(
                    native_detections,
                    frame=sample.original,
                    video_time_s=sample.video_time_s,
                )
                tracker_ms = (perf_counter() - tracker_started) * 1000.0
                pose_ms: float | None = None
                if pose_estimator is not None:
                    pose_started = perf_counter()
                    keypoints = pose_estimator.estimate(
                        sample.original,
                        detections=tracked,
                        frame_index=sample.frame_index,
                        camera_id=camera_id,
                    )
                    pose_ms = (perf_counter() - pose_started) * 1000.0
                else:
                    keypoints = []
                tracked, keypoints = verify_low_confidence_persons(
                    tracked, keypoints, config.perception.pose
                )
                phone_ms: float | None = None
                if phone_stage is not None:
                    tracked, phone_ms = phone_stage.process(
                        frame=sample.original,
                        detections=tracked,
                        keypoints=keypoints,
                        frame_index=sample.frame_index,
                        camera_id=camera_id,
                    )
                ppe_ms: float | None = None
                if ppe_stage is not None:
                    tracked, ppe_ms = ppe_stage.process(
                        frame=sample.original,
                        detections=tracked,
                        frame_index=sample.frame_index,
                        camera_id=camera_id,
                    )
                processing_ms = (perf_counter() - started_frame) * 1000.0
                stage_timings_ms = {"detector": detector_ms, "tracker": tracker_ms}
                if preprocess_ms is not None:
                    stage_timings_ms["preprocess"] = preprocess_ms
                if pose_ms is not None:
                    stage_timings_ms["pose"] = pose_ms
                if phone_ms is not None:
                    stage_timings_ms["phone"] = phone_ms
                if ppe_ms is not None:
                    stage_timings_ms["ppe"] = ppe_ms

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
                            )
                        )
                if feature_extractor is not None and features_writer is not None:
                    for feature in feature_extractor.observe(frame_result):
                        features_writer.write(feature)
                        feature_count += 1

                if event_engine is not None:
                    observations = [
                        observation
                        for rule in rules
                        for observation in rule.observe(frame_result)
                    ]
                    update = event_engine.update(observations, sample.video_time_s)
                    if evidence_manager is not None:
                        evidence_manager.observe(
                            sample.original,
                            frame_result,
                            opened=update.opened,
                            active_event_ids=update.active,
                        )
                    for event in update.closed:
                        if evidence_manager is not None:
                            evidence_manager.mark_closed(event)
                        closed_events.append(event)

                if annotation_writer is not None:
                    annotation_writer.write(
                        annotate_frame(
                            sample.original,
                            frame_result,
                            config.evidence.head_blur,
                            zones=zone_index,
                            draw_unconfirmed_phones=config.output.draw_unconfirmed_phones,
                            draw_ppe_boxes=config.output.draw_ppe_boxes,
                            compact_overlay=config.output.compact_overlay,
                        )
                    )

                processed_frames += 1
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

            if event_engine is not None:
                closed_events.extend(event_engine.finalize())
            if evidence_manager is not None:
                evidence_map = evidence_manager.finalize()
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
                if motion_exceeded:
                    event = _attach_camera_motion_note(event)
                if events_writer is not None:
                    events_writer.write(event)
                exported_events.append(event)
            closed_events = exported_events
        except Exception as exc:
            error = exc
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
            "evidence_clips": len(evidence_map),
            "keyframes": sum(len(evidence.keyframe_paths) for evidence in evidence_map.values()),
            "evidence_pre_roll_frames": int(round(config.evidence.pre_roll_s * effective_fps)),
            "evidence_post_roll_frames": int(round(config.evidence.post_roll_s * effective_fps)),
        }
        if error is not None:
            failed = build_manifest(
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
                status=RunStatus.FAILED,
                error=str(error),
                device=device,
                duration_s=reader.metadata.duration_s or last_video_time_s,
                models=models or None,
                peak_rss_mb=peak_rss_mb,
                camera_motion=camera_motion,
            )
            write_manifest(out_dir / "manifest.json", failed)
            raise error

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
            status=RunStatus.COMPLETED,
            error=None,
            device=device,
            duration_s=reader.metadata.duration_s or last_video_time_s,
            models=models,
            peak_rss_mb=peak_rss_mb,
            camera_motion=camera_motion,
        )
        manifest_path = out_dir / "manifest.json"
        write_manifest(manifest_path, manifest)
        if config.output.write_db:
            owned = repository is None
            storage = repository or Repository.from_url(get_settings().effective_database_url)
            try:
                storage.initialize()
                storage.save_run(manifest, out_dir, events=closed_events, replace=True)
                logger.info(
                    "run persisted",
                    extra={
                        "context": {
                            "run_id": run_id,
                            "database_url": storage.database_url,
                            "events": len(closed_events),
                        }
                    },
                )
            finally:
                if owned:
                    storage.dispose()

    logger.info(
        "run completed",
        extra={
            "context": {
                "run_id": run_id,
                "processed_frames": processed_frames,
                "detections": detection_count,
                "tracked_persons": len(tracked_person_ids),
                "events": len(closed_events),
                "evidence_clips": len(evidence_map),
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
