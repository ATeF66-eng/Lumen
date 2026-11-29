"""M1 ingestion run: video -> schema-valid frame JSONL + run manifest.

Detection, tracking, annotation, and events are added in later milestones. The run layout and
manifest are intentionally stable so M2 can extend the same output directory without moving
files.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from lumen.config import ConfigError, LoadedConfig, get_settings
from lumen.ingestion.camera import TimestampMapper, resolve_timestamp_anchor
from lumen.ingestion.video import VideoReader
from lumen.pipeline.manifest import build_manifest, write_manifest
from lumen.pipeline.writers import JsonlWriter
from lumen.schemas import FrameResult, RunStatus, utcnow

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    """Summary of a completed ingestion run."""

    run_id: str
    output_dir: Path
    manifest_path: Path
    frames_path: Path | None
    processed_frames: int


def make_run_id(now: datetime | None = None) -> str:
    """Create a sortable, unique run id."""
    timestamp = (now or utcnow()).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{timestamp}_{uuid4().hex[:8]}"


def _resolve_output_dir(output_dir: Path | None, run_id: str) -> Path:
    if output_dir is not None:
        return Path(output_dir).resolve()
    return (Path(get_settings().output_dir) / run_id).resolve()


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
) -> RunResult:
    """Read a video, write sampled frame records and a run manifest.

    Args:
        video_path: Recorded video to process.
        camera_id: Must match the configured camera id.
        loaded_config: Validated YAML configuration and context files.
        start_time: Optional ISO 8601 wall-clock start with a timezone.
        output_dir: Exact output directory. Defaults to ``<LUMEN_OUTPUT_DIR>/<run_id>``.
        max_frames: Optional limit on processed frames.
        run_id: Optional run id, mainly for deterministic tests and the demo.
        probe_container: Set false in tests to skip ffmpeg container-metadata probing.

    Returns:
        A :class:`RunResult` describing the files written.

    Raises:
        ConfigError: If the camera id or configuration is inconsistent with the run.
        VideoError: If the video cannot be opened or decoded.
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

        processed_frames = 0
        last_video_time_s = 0.0
        writer = JsonlWriter(frames_path) if frames_path is not None else None
        logger.info(
            "run started",
            extra={
                "context": {
                    "run_id": run_id,
                    "camera_id": camera_id,
                    "video": str(video_path),
                    "timestamp_source": anchor.source.value,
                    "target_fps": config.ingestion.target_fps,
                }
            },
        )
        try:
            for sample in reader.iter_sampled(
                target_fps=config.ingestion.target_fps,
                max_inference_width=config.ingestion.max_inference_width,
                max_frames=max_frames,
            ):
                frame_result = FrameResult(
                    run_id=run_id,
                    camera_id=camera_id,
                    frame_index=sample.frame_index,
                    video_time_s=sample.video_time_s,
                    timestamp=mapper.at(sample.video_time_s),
                    timestamp_source=anchor.source,
                    detections=[],
                    keypoints=[],
                    processing_ms=None,
                )
                if writer is not None:
                    writer.write(frame_result)
                processed_frames += 1
                last_video_time_s = sample.video_time_s
        except Exception as exc:
            finished_at = utcnow()
            failed = build_manifest(
                run_id=run_id,
                loaded_config=loaded_config,
                video=reader.metadata,
                target_fps=config.ingestion.target_fps,
                processed_frames=processed_frames,
                started_at=started_at,
                finished_at=finished_at,
                timestamp_anchor=anchor,
                outputs=outputs,
                counts={"frames": processed_frames},
                status=RunStatus.FAILED,
                error=str(exc),
                device="n/a",
                duration_s=reader.metadata.duration_s or last_video_time_s,
            )
            write_manifest(out_dir / "manifest.json", failed)
            raise
        finally:
            if writer is not None:
                writer.close()

        finished_at = utcnow()
        manifest = build_manifest(
            run_id=run_id,
            loaded_config=loaded_config,
            video=reader.metadata,
            target_fps=config.ingestion.target_fps,
            processed_frames=processed_frames,
            started_at=started_at,
            finished_at=finished_at,
            timestamp_anchor=anchor,
            outputs=outputs,
            counts={
                "frames": processed_frames,
                "detections": 0,
                "poses": 0,
                "events": 0,
            },
            status=RunStatus.COMPLETED,
            error=None,
            device="n/a",
            duration_s=reader.metadata.duration_s or last_video_time_s,
        )
        manifest_path = out_dir / "manifest.json"
        write_manifest(manifest_path, manifest)

    logger.info(
        "run completed",
        extra={
            "context": {
                "run_id": run_id,
                "processed_frames": processed_frames,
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
    )
