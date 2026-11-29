"""Phase 1 run pipeline: video -> detections -> tracks -> annotated evidence + manifest.

M2 extends the M1 run layout with flat detection rows and an annotated H.264 video. Zones,
events, and evidence clips remain later milestones; this module must not invent them.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from lumen.config import ConfigError, LoadedConfig, get_settings
from lumen.ingestion.camera import TimestampMapper, resolve_timestamp_anchor
from lumen.ingestion.sampling import SamplingSchedule
from lumen.ingestion.video import FrameSample, VideoReader
from lumen.perception.base import Detector, Tracker
from lumen.perception.factory import build_detector, build_tracker
from lumen.pipeline.annotate import AnnotationWriter, annotate_frame
from lumen.pipeline.manifest import build_manifest, write_manifest
from lumen.pipeline.writers import JsonlWriter
from lumen.schemas import (
    Detection,
    DetectionRecord,
    FrameResult,
    ModelInfo,
    RunStatus,
    utcnow,
)

logger = logging.getLogger(__name__)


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


def make_run_id(now: datetime | None = None) -> str:
    """Create a sortable, unique run id."""
    timestamp = (now or utcnow()).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{timestamp}_{uuid4().hex[:8]}"


def _resolve_output_dir(output_dir: Path | None, run_id: str) -> Path:
    if output_dir is not None:
        return Path(output_dir).resolve()
    return (Path(get_settings().output_dir) / run_id).resolve()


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


def run_ingestion(
    *,
    video_path: Path,
    camera_id: str,
    loaded_config: LoadedConfig,
    start_time: str | None = None,
    output_dir: Path | None = None,
    max_frames: int | None = None,
    run_id: str | None = None,
    probe_container: bool = True,
    detector: Detector | None = None,
    tracker: Tracker | None = None,
) -> RunResult:
    """Read a video, run perception, write frame/detection records and an annotated video.

    Args:
        video_path: Recorded video to process.
        camera_id: Must match the configured camera id.
        loaded_config: Validated YAML configuration and context files.
        start_time: Optional ISO 8601 wall-clock start with a timezone.
        output_dir: Exact output directory. Defaults to ``<LUMEN_OUTPUT_DIR>/<run_id>``.
        max_frames: Optional limit on processed frames.
        run_id: Optional run id, mainly for deterministic tests and the demo.
        probe_container: Set false in tests to skip ffmpeg container-metadata probing.
        detector: Optional detector override, mainly for deterministic tests.
        tracker: Optional tracker override, mainly for deterministic tests.

    Returns:
        A :class:`RunResult` describing the files written.

    Raises:
        ConfigError: If the camera id or configuration is inconsistent with the run.
        VideoError: If the video cannot be opened or decoded.
        PerceptionError: If a detector or tracker backend cannot be configured or run.
    """
    config = loaded_config.config
    if camera_id != config.camera.id:
        raise ConfigError(
            f"--camera-id {camera_id!r} does not match config camera id {config.camera.id!r}"
        )
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")

    video_path = Path(video_path).resolve()
    started_at = utcnow()
    run_id = run_id or make_run_id(started_at)
    out_dir = _resolve_output_dir(output_dir, run_id)
    frames_path = out_dir / "frames.jsonl" if config.output.write_jsonl else None
    detections_path = out_dir / "detections.jsonl" if config.output.write_jsonl else None
    annotated_path = out_dir / "annotated.mp4" if config.output.annotated_video else None

    anchor = resolve_timestamp_anchor(start_time, video_path, probe_container=probe_container)
    mapper = TimestampMapper(anchor)

    with VideoReader(video_path) as reader:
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
        shutil.copyfile(loaded_config.path, out_dir / "config.yaml")
        outputs: dict[str, str] = {
            "config": "config.yaml",
            "manifest": "manifest.json",
        }
        if frames_path is not None:
            outputs["frames"] = "frames.jsonl"
        if detections_path is not None:
            outputs["detections"] = "detections.jsonl"
        if annotated_path is not None:
            outputs["annotated_video"] = "annotated.mp4"

        processed_frames = 0
        detection_count = 0
        tracked_person_ids: set[int] = set()
        phone_detections = 0
        last_video_time_s = 0.0
        device = "n/a"
        models: list[ModelInfo] = []
        error: Exception | None = None
        frames_writer = JsonlWriter(frames_path) if frames_path is not None else None
        detections_writer = JsonlWriter(detections_path) if detections_path is not None else None
        annotation_writer: AnnotationWriter | None = None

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
                }
            },
        )
        try:
            if detector is None:
                detector = build_detector(config.perception.detector)
            if tracker is None:
                tracker = build_tracker(config.perception.tracker)
            device = detector.model_info.device or "n/a"
            models = [detector.model_info]
            tracker_info = tracker.model_info
            if tracker_info is not None:
                models.append(tracker_info)
            if config.perception.pose.enabled:
                logger.warning(
                    "pose estimation is configured but is not implemented until M6; "
                    "keypoints will be empty"
                )
            if annotated_path is not None:
                effective_fps = SamplingSchedule(
                    reader.metadata.fps, config.ingestion.target_fps
                ).effective_fps
                annotation_writer = AnnotationWriter(
                    annotated_path,
                    (reader.metadata.width, reader.metadata.height),
                    effective_fps,
                    codec=config.output.codec,
                    crf=config.output.crf,
                    preset=config.output.preset,
                )

            for sample in reader.iter_sampled(
                target_fps=config.ingestion.target_fps,
                max_inference_width=config.ingestion.max_inference_width,
                max_frames=max_frames,
            ):
                started_frame = perf_counter()
                raw_detections = detector.detect(
                    sample.image,
                    frame_index=sample.frame_index,
                    camera_id=camera_id,
                )
                native_detections = [
                    mapped
                    for detection in raw_detections
                    if (mapped := _map_detection_to_native(detection, sample)) is not None
                ]
                tracked = tracker.update(native_detections, frame=sample.original)
                processing_ms = (perf_counter() - started_frame) * 1000.0

                frame_result = FrameResult(
                    run_id=run_id,
                    camera_id=camera_id,
                    frame_index=sample.frame_index,
                    video_time_s=sample.video_time_s,
                    timestamp=mapper.at(sample.video_time_s),
                    timestamp_source=anchor.source,
                    detections=tracked,
                    keypoints=[],
                    processing_ms=processing_ms,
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
                                model=detection.model,
                            )
                        )
                if annotation_writer is not None:
                    annotation_writer.write(
                        annotate_frame(
                            sample.original,
                            frame_result,
                            config.evidence.head_blur,
                        )
                    )

                processed_frames += 1
                detection_count += len(tracked)
                tracked_person_ids.update(
                    detection.track_id
                    for detection in tracked
                    if detection.class_name == "person" and detection.track_id is not None
                )
                phone_detections += sum(
                    1 for detection in tracked if detection.class_name == "cell phone"
                )
                last_video_time_s = sample.video_time_s
        except Exception as exc:
            error = exc
        finally:
            for writer in (annotation_writer, frames_writer, detections_writer):
                if writer is None:
                    continue
                try:
                    writer.close()
                except Exception as exc:  # pragma: no cover - encoder/close failure path
                    logger.exception("failed to close an output writer")
                    if error is None:
                        error = exc

        counts = {
            "frames": processed_frames,
            "detections": detection_count,
            "tracked_persons": len(tracked_person_ids),
            "phones": phone_detections,
            "poses": 0,
            "events": 0,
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
        )
        manifest_path = out_dir / "manifest.json"
        write_manifest(manifest_path, manifest)

    logger.info(
        "run completed",
        extra={
            "context": {
                "run_id": run_id,
                "processed_frames": processed_frames,
                "detections": detection_count,
                "tracked_persons": len(tracked_person_ids),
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
    )
