"""Run the fully offline synthetic demo through the real pipeline."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from lumen.config import ConfigError, get_settings, load_config
from lumen.demo.synthetic import (
    DEMO_START_TIME,
    build_detection_script,
    render_source_video,
)
from lumen.ingestion.camera import TimestampAnchor
from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.pipeline.preflight import validate_media_preflight
from lumen.pipeline.run import RunResult, run_ingestion
from lumen.schemas import TimestampSource
from lumen.storage import Repository


class DemoError(RuntimeError):
    """Raised when the demo cannot be prepared or run."""


@dataclass(frozen=True)
class DemoResult:
    """Paths and counts produced by the offline demo."""

    output_dir: Path
    source_video: Path
    run: RunResult


def run_demo(
    *,
    config_path: Path,
    output_dir: Path,
    force: bool = False,
    repository: Repository | None = None,
) -> DemoResult:
    """Generate the synthetic video and run the pipeline with fake perception backends."""
    if get_settings().is_public_demo:
        raise DemoError(
            "Local demo runs write to operational storage and are disabled in public "
            "demonstration mode. Set LUMEN_DEMO_MODE=normal for local runs."
        )
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == Path(output_dir.anchor) or output_dir.parent == output_dir:
        raise DemoError(f"refusing to use a filesystem root as the demo output: {output_dir}")
    try:
        loaded = load_config(config_path)
        validate_media_preflight(loaded.config, synthetic_input=True)
    except ConfigError as exc:
        raise DemoError(str(exc)) from exc
    if output_dir.exists() and output_dir.is_file():
        raise DemoError(f"demo output path is a file, not a directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not force:
            raise DemoError(
                f"demo output directory is not empty: {output_dir}. "
                "Pass --force to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_video = output_dir / "source.mp4"
    render_source_video(source_video)
    anchor = TimestampAnchor(wall_clock=DEMO_START_TIME, source=TimestampSource.SYNTHETIC)
    run = run_ingestion(
        video_path=source_video,
        camera_id=loaded.config.camera.id,
        loaded_config=loaded,
        timestamp_anchor=anchor,
        output_dir=output_dir,
        run_id="demo",
        probe_container=False,
        synthetic_input=True,
        detector=FakeDetector(build_detection_script()),
        tracker=FakeTracker(),
        repository=repository,
    )
    return DemoResult(output_dir=output_dir, source_video=source_video, run=run)
