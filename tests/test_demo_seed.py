"""Tests for multi-camera Demo Mode manifest loading and shared-timeline seeding (D0)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import get_settings
from lumen.demo import (
    DEFAULT_DEMO_MANIFEST,
    DemoError,
    DemoSeedSession,
    load_demo_manifest,
    seed_demo_manifest,
)
from lumen.schemas import TimestampSource, ZoneKind, ZonesFile
from lumen.storage import Repository

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_committed_demo_manifest_and_referenced_configs_are_valid() -> None:
    manifest_path = ROOT / DEFAULT_DEMO_MANIFEST
    assert manifest_path.is_file()

    manifest = load_demo_manifest(manifest_path)
    assert len(manifest.cameras) >= 2
    assert manifest.timeline_start.tzinfo is not None

    for camera in manifest.cameras:
        assert (ROOT / camera.config_path).is_file(), f"Missing demo config: {camera.config_path}"
        if camera.zones_file is not None:
            zones_path = ROOT / camera.zones_file
            assert zones_path.is_file(), f"Missing demo zones file: {camera.zones_file}"
            zones = ZonesFile.model_validate(yaml.safe_load(zones_path.read_text(encoding="utf-8")))
            assert zones.camera_id == camera.id


def test_demo_manifest_rejects_duplicate_camera_ids_and_bad_offsets(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "bad_demo.yaml"
    bad_manifest.write_text(
        yaml.safe_dump(
            {
                "demo_id": "bad-demo",
                "timeline_start": "2026-12-05T08:00:00Z",
                "loop_duration_s": 20.0,
                "cameras": [
                    {
                        "id": "cam01",
                        "display_name": "Bay 1",
                        "area": "Hall A",
                        "video_path": "missing1.mp4",
                        "loop_length_s": 10.0,
                        "offset_s": 0.0,
                    },
                    {
                        "id": "cam01",
                        "display_name": "Bay 2",
                        "area": "Hall B",
                        "video_path": "missing2.mp4",
                        "loop_length_s": 10.0,
                        "offset_s": 2.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DemoError, match="duplicate camera id"):
        load_demo_manifest(bad_manifest)


def _write_test_manifest(tmp_path: Path) -> Path:
    zones_dir = tmp_path / "zones"
    zones_dir.mkdir(parents=True, exist_ok=True)
    for cam_id, kind in (("cam_a", ZoneKind.WORK_AREA), ("cam_b", ZoneKind.RESTRICTED)):
        (zones_dir / f"{cam_id}.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": "1.3",
                    "camera_id": cam_id,
                    "resolution": [1280, 720],
                    "zones": [
                        {
                            "schema_version": "1.3",
                            "id": f"{cam_id}_z1",
                            "name": f"{cam_id} Zone",
                            "camera_id": cam_id,
                            "resolution": [1280, 720],
                            "polygon": [
                                [100.0, 100.0],
                                [600.0, 100.0],
                                [600.0, 500.0],
                                [100.0, 500.0],
                            ],
                            "kind": kind.value,
                            "emit_entry": True,
                            "enabled": True,
                        }
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    manifest_path = tmp_path / "demo.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "demo_id": "seed-test",
                "title": "Seed Test Replay",
                "timeline_start": "2026-12-05T08:00:00Z",
                "loop_duration_s": 30.0,
                "cameras": [
                    {
                        "id": "cam_a",
                        "display_name": "Camera Alpha",
                        "area": "Assembly",
                        "video_path": "videos/cam_a.mp4",
                        "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                        "zones_file": "zones/cam_a.yaml",
                        "loop_length_s": 24.0,
                        "offset_s": 0.0,
                        "max_frames": 60,
                    },
                    {
                        "id": "cam_b",
                        "display_name": "Camera Beta",
                        "area": "Press Bay",
                        "video_path": "videos/cam_b.mp4",
                        "config_path": str((ROOT / "configs" / "demo.yaml").resolve()),
                        "zones_file": "zones/cam_b.yaml",
                        "loop_length_s": 24.0,
                        "offset_s": 5.0,
                        "max_frames": 60,
                    },
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_seed_demo_manifest_requires_explicit_fallback_for_missing_videos(
    tmp_path: Path, repository: Repository
) -> None:
    manifest_path = _write_test_manifest(tmp_path)
    with pytest.raises(DemoError, match="--fallback-synthetic"):
        seed_demo_manifest(
            manifest_path=manifest_path,
            output_dir=tmp_path / "out",
            fallback_synthetic=False,
            repository=repository,
        )


def test_force_synthetic_ignores_existing_videos_and_weights(
    tmp_path: Path,
    repository: Repository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = _write_test_manifest(tmp_path)
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "cam_a.mp4").write_bytes(b"real footage")
    (videos / "cam_b.mp4").write_bytes(b"real footage")

    # Simulate a fully provisioned local installation: real videos exist and
    # model weights are reported present. Public demonstration bootstrap must
    # still force deterministic synthetic footage.
    monkeypatch.setattr(
        "lumen.demo.seed._needs_local_weights_missing",
        lambda *_args, **_kwargs: False,
    )

    session = seed_demo_manifest(
        manifest_path=manifest_path,
        output_dir=tmp_path / "forced_demo",
        force_synthetic=True,
        fallback_synthetic=False,
        repository=repository,
    )

    assert len(session.cameras) == 2
    assert all(camera.used_synthetic_fallback for camera in session.cameras)


def test_seed_demo_manifest_stores_runs_on_shared_synthetic_timeline(
    tmp_path: Path, repository: Repository
) -> None:
    manifest_path = _write_test_manifest(tmp_path)
    out_dir = tmp_path / "demo_seed"

    session = seed_demo_manifest(
        manifest_path=manifest_path,
        output_dir=out_dir,
        fallback_synthetic=True,
        repository=repository,
    )
    assert len(session.cameras) == 2
    assert session.timestamp_source is TimestampSource.SYNTHETIC
    assert all(cam.used_synthetic_fallback for cam in session.cameras)
    assert session.cameras[0].timeline_start == datetime(2026, 12, 5, 8, 0, 0, tzinfo=UTC)
    assert session.cameras[1].timeline_start == datetime(2026, 12, 5, 8, 0, 5, tzinfo=UTC)

    runs = repository.list_runs()
    assert len(runs) == 2
    by_camera = {run.manifest.camera_id: run for run in runs}
    assert by_camera["cam_a"].manifest.timestamp_source is TimestampSource.SYNTHETIC
    assert by_camera["cam_b"].manifest.timestamp_source is TimestampSource.SYNTHETIC

    from lumen.schemas import FrameResult

    frame_a0 = FrameResult.model_validate_json(
        (out_dir / "cam_a" / "frames.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    frame_b0 = FrameResult.model_validate_json(
        (out_dir / "cam_b" / "frames.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert frame_a0.timestamp == datetime(2026, 12, 5, 8, 0, 0, tzinfo=UTC)
    assert frame_b0.timestamp == datetime(2026, 12, 5, 8, 0, 5, tzinfo=UTC)
    events_a, _ = repository.list_events()
    by_cam_events = {
        cam_id: [ev for ev in events_a if ev.camera_id == cam_id]
        for cam_id in ("cam_a", "cam_b")
    }
    assert by_cam_events["cam_a"]
    assert by_cam_events["cam_b"]
    assert (
        by_cam_events["cam_b"][0].start_timestamp
        - by_cam_events["cam_a"][0].start_timestamp
    ) == timedelta(seconds=5)

    assert (out_dir / "demo_session.json").is_file()
    reloaded = DemoSeedSession.model_validate_json(
        (out_dir / "demo_session.json").read_text(encoding="utf-8")
    )
    assert [c.camera_id for c in reloaded.cameras] == ["cam_a", "cam_b"]
    for cam in reloaded.cameras:
        assert (Path(cam.output_dir) / "annotated.mp4").is_file()

    with pytest.raises(DemoError, match="Pass --force"):
        seed_demo_manifest(
            manifest_path=manifest_path,
            output_dir=out_dir,
            fallback_synthetic=True,
            repository=repository,
        )


def test_cli_demo_seed_runs_with_fallback_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = _write_test_manifest(tmp_path)
    out_dir = tmp_path / "cli_seed"
    db_url = f"sqlite:///{(tmp_path / 'cli-seed.db').as_posix()}"
    monkeypatch.setenv("LUMEN_DATABASE_URL", db_url)
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "demo",
                "seed",
                "--manifest",
                str(manifest_path),
                "--output-dir",
                str(out_dir),
                "--fallback-synthetic",
            ],
        )
    finally:
        get_settings.cache_clear()

    assert result.exit_code == 0, result.output
    assert "Demo session seed-test: 2 camera(s)" in result.output
    assert "offset=+5.0s" in result.output
    assert (out_dir / "demo_session.json").is_file()


def test_normal_mode_seed_force_replaces_dedicated_dir_and_rejects_shared_dirs(
    tmp_path: Path, repository: Repository
) -> None:
    manifest_path = _write_test_manifest(tmp_path)
    out_dir = tmp_path / "normal_seed"
    out_dir.mkdir()
    (out_dir / "stale.txt").write_text("stale", encoding="utf-8")

    session = seed_demo_manifest(
        manifest_path=manifest_path,
        output_dir=out_dir,
        force=True,
        fallback_synthetic=True,
        repository=repository,
    )
    assert len(session.cameras) == 2
    assert not (out_dir / "stale.txt").exists()
    assert (out_dir / "demo_session.json").is_file()

    with pytest.raises(DemoError, match="refusing demo seed output"):
        seed_demo_manifest(
            manifest_path=manifest_path,
            output_dir=Path("/tmp"),
            force=True,
            fallback_synthetic=True,
            repository=repository,
        )
