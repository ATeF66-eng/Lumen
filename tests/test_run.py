"""End-to-end M1 ingestion tests: video -> frames.jsonl + manifest.json."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lumen.config import ConfigError, load_config
from lumen.pipeline.run import run_ingestion
from lumen.schemas import FrameResult, RunManifest, RunStatus, TimestampSource


def read_jsonl(path: Path) -> list[FrameResult]:
    return [
        FrameResult.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_run_with_cli_start_time(synthetic_video: Path, config_path: Path, tmp_path: Path) -> None:
    loaded = load_config(config_path)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        start_time="2026-01-01T08:00:00Z",
        output_dir=tmp_path / "run",
        run_id="run-test",
        probe_container=False,
    )

    assert result.processed_frames == 15
    assert result.frames_path is not None
    frames = read_jsonl(result.frames_path)
    assert len(frames) == 15
    assert frames[0].frame_index == 0
    assert frames[0].timestamp == datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
    assert frames[-1].timestamp == datetime(2026, 1, 1, 8, 0, 2, 800000, tzinfo=UTC)
    assert all(frame.timestamp_source is TimestampSource.CLI for frame in frames)
    assert all(frame.detections == [] for frame in frames)

    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.status is RunStatus.COMPLETED
    assert manifest.run_id == "run-test"
    assert manifest.processed_frames == 15
    assert manifest.timestamp_source is TimestampSource.CLI
    assert manifest.timestamp_anchor == datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
    assert manifest.config_hash == loaded.config_hash
    assert manifest.outputs["frames"] == "frames.jsonl"
    assert manifest.counts["frames"] == 15
    assert (result.output_dir / "config.yaml").exists()
    assert (result.output_dir / "manifest.json").exists()


def test_relative_run_has_null_wall_clock(
    synthetic_video: Path, config_path: Path, tmp_path: Path
) -> None:
    loaded = load_config(config_path)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        start_time=None,
        output_dir=tmp_path / "relative",
        run_id="run-relative",
        probe_container=False,
    )

    frames = read_jsonl(result.frames_path)  # type: ignore[arg-type]
    assert all(frame.timestamp is None for frame in frames)
    assert all(frame.timestamp_source is TimestampSource.VIDEO_RELATIVE for frame in frames)
    manifest = RunManifest.model_validate_json(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest.timestamp_anchor is None
    assert manifest.timestamp_source is TimestampSource.VIDEO_RELATIVE


def test_max_frames_is_respected(synthetic_video: Path, config_path: Path, tmp_path: Path) -> None:
    loaded = load_config(config_path)
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "limited",
        max_frames=3,
        probe_container=False,
    )
    assert result.processed_frames == 3
    assert len(read_jsonl(result.frames_path)) == 3  # type: ignore[arg-type]


def test_camera_id_must_match_config(
    synthetic_video: Path, config_path: Path, tmp_path: Path
) -> None:
    loaded = load_config(config_path)
    with pytest.raises(ConfigError, match="camera-id"):
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam02",
            loaded_config=loaded,
            output_dir=tmp_path / "mismatch",
            probe_container=False,
        )


def test_failed_run_writes_failed_manifest(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = load_config(config_path)

    def boom(self: object, record: object) -> None:
        raise RuntimeError("simulated writer failure")

    monkeypatch.setattr("lumen.pipeline.run.JsonlWriter.write", boom)
    with pytest.raises(RuntimeError, match="simulated writer failure"):
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=tmp_path / "failed",
            probe_container=False,
        )

    payload = json.loads((tmp_path / "failed" / "manifest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert "simulated writer failure" in payload["error"]
