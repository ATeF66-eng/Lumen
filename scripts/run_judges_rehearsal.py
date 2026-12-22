"""Process two real recordings with clearly labeled demo zone and workstation settings."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from lumen.config import get_settings, load_config_context
from lumen.dashboard.upload_runner import prepare_uploaded_config, probe_uploaded_video
from lumen.ingestion.camera import TimestampAnchor
from lumen.pipeline.run import run_ingestion
from lumen.schemas import TimestampSource
from lumen.storage import Repository

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DEMO_SHIFT = TimestampAnchor(datetime(2026, 12, 17, 8, tzinfo=UTC), TimestampSource.SYNTHETIC)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--footage-root", required=True, type=Path, help="Directory containing data/.")
    arguments = parser.parse_args()
    settings = get_settings()
    if settings.is_public_demo:
        parser.error("Set LUMEN_DEMO_MODE=normal and configure your pilot database.")

    examples = (
        ("judges_workstation", "data/workingzone/full.mp4", DEMO_SHIFT),
        ("judges_factory_floor", "data/raw/mendeley/safe/4_tr6.mp4", None),
    )
    repository = Repository.from_url(settings.effective_database_url)
    try:
        repository.initialize()
        for name, relative_path, anchor in examples:
            source = (arguments.footage_root / relative_path).resolve()
            video = probe_uploaded_video(source)
            loaded, _ = prepare_uploaded_config(CONFIGS / "final_config.yaml", video_fps=video.fps, repo_root=ROOT)
            config = loaded.config
            config.camera.name = "Judges rehearsal"
            config.camera.resolution = (video.width, video.height)
            config.context.zones_file = CONFIGS / "zones" / f"{name}.yaml"
            config.context.workstation_files = [CONFIGS / "workstations" / f"{name}.yaml"]
            config.events.unexpected_absence.threshold_s = 5.0
            config.events.inactivity_candidate.threshold_s = 4.0
            config.events.inactivity_candidate.movement_threshold = 0.03
            loaded = load_config_context(config, loaded.path)
            result = run_ingestion(
                video_path=source, camera_id=config.camera.id, loaded_config=loaded,
                timestamp_anchor=anchor, repository=repository,
            )
            print(f"{source.name} · {result.run_id} · {result.event_count} candidates", flush=True)
    finally:
        repository.dispose()


if __name__ == "__main__":
    main()
