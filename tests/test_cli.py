"""CLI skeleton tests using Typer's CliRunner."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from os import utime
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import get_settings
from lumen.schemas import EventType, ReviewStatus
from lumen.storage import Repository
from tests.helpers import make_event, make_manifest, seed_run, write_evidence_files

runner = CliRunner()

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def plain(output: str) -> str:
    """Strip ANSI styling so help assertions do not depend on terminal color support."""
    return _ANSI_ESCAPE.sub("", output)


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.1.0"


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    output = plain(result.output)
    assert "run" in output
    assert "export-schemas" in output
    assert "demo" in output
    assert "zones" in output
    assert "serve" in output
    assert "purge" in output
    assert "bench" in output
    assert "camera" in output


def test_camera_check_reports_json(shifted_pattern_video: Path) -> None:
    result = runner.invoke(
        app,
        [
            "camera",
            "check",
            "--video",
            str(shifted_pattern_video),
            "--target-fps",
            "10",
            "--max-frames",
            "20",
            "--motion-threshold-px",
            "3",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["width"] == 320
    assert payload["height"] == 240
    assert payload["verdict"] == "moving"
    assert payload["motion_median_px"] > 3.0
    assert payload["recommendations"]


def test_camera_check_text_output(static_pattern_video: Path) -> None:
    result = runner.invoke(
        app,
        [
            "camera",
            "check",
            "--video",
            str(static_pattern_video),
            "--target-fps",
            "10",
        ],
    )
    assert result.exit_code == 0, result.output
    output = plain(result.output)
    assert "Resolution: 320x240" in output
    assert "Laplacian variance" in output
    assert "Verdict: static" in output
    assert "Recommendations:" in output


def test_zones_help_lists_draw() -> None:
    result = runner.invoke(app, ["zones", "--help"])
    assert result.exit_code == 0
    assert "draw" in plain(result.output)

    result = runner.invoke(app, ["zones", "draw", "--help"])
    assert result.exit_code == 0
    output = plain(result.output)
    assert "--video" in output
    assert "--camera-id" in output


def test_demo_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url = f"sqlite:///{(tmp_path / 'cli-demo.db').as_posix()}"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    get_settings.cache_clear()
    output_dir = tmp_path / "demo"
    try:
        result = runner.invoke(
            app,
            [
                "demo",
                "--config",
                "configs/demo.yaml",
                "--output-dir",
                str(output_dir),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "events.jsonl").exists()
    assert (output_dir / "features.jsonl").exists()
    assert "event(s)" in result.output
    assert "Features:" in result.output
    assert "Evidence clips:" in result.output

    repository = Repository.from_url(database_url)
    try:
        assert repository.get_run("demo") is not None
        assert repository.list_events()[1] == 3
    finally:
        repository.dispose()


def test_export_schemas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["export-schemas", "--out", str(tmp_path / "schemas")])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    checked_in = Path(__file__).resolve().parents[1] / "schemas"
    assert {file.name for file in (tmp_path / "schemas").glob("*.json")} == {
        file.name for file in checked_in.glob("*.json")
    }


def test_validate_config(config_path: Path) -> None:
    result = runner.invoke(app, ["validate-config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "Valid config" in result.output
    assert "Config hash" in result.output


def test_validate_invalid_config(tmp_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["unexpected"] = True
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    result = runner.invoke(app, ["validate-config", str(path)])
    assert result.exit_code == 1


def test_run_ingestion_command(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    output_dir = tmp_path / "cli-run"
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(config_path),
                "--start-time",
                "2026-01-01T08:00:00Z",
                "--output-dir",
                str(output_dir),
                "--max-frames",
                "3",
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "frames.jsonl").exists()
    assert (output_dir / "detections.jsonl").exists()
    assert "completed: 3 frames" in result.output
    assert "Detections:" in result.output


@pytest.mark.parametrize(
    ("preset", "model", "imgsz", "target_fps", "tracker_backend"),
    [
        ("fast", "yolo11n.pt", "640", "5.0", "bytetrack"),
        ("balanced", "yolo11s.pt", "960", "10.0", "botsort"),
        ("accurate", "yolo11m.pt", "1280", "10.0", "botsort"),
    ],
)
def test_run_with_preset_writes_effective_config(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: str,
    model: str,
    imgsz: str,
    target_fps: str,
    tracker_backend: str,
) -> None:
    from lumen.perception.fake import FakeTracker
    from lumen.perception.stitching import TrackStitcher

    observed_trackers: list[str] = []

    def _fake_build_tracker(tracker_config: Any) -> Any:
        observed_trackers.append(tracker_config.backend)
        tracker = FakeTracker()
        if tracker_config.stitching.enabled:
            return TrackStitcher(tracker, tracker_config.stitching)
        return tracker

    monkeypatch.setattr("lumen.pipeline.run.build_tracker", _fake_build_tracker)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    output_dir = tmp_path / f"preset-run-{preset}"
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(config_path),
                "--preset",
                preset,
                "--output-dir",
                str(output_dir),
                "--max-frames",
                "2",
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert observed_trackers == [tracker_backend]
    effective = (output_dir / "config.yaml").read_text(encoding="utf-8")
    assert f"model: {model}" in effective
    assert f"imgsz: {imgsz}" in effective
    assert f"target_fps: {target_fps}" in effective
    assert f"backend: {tracker_backend}" in effective
    assert "backend: fake" in effective
    assert "Effective Lumen configuration" in effective


def test_run_with_unknown_preset_fails(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(config_path),
                "--preset",
                "missing",
                "--output-dir",
                str(tmp_path / "missing-preset"),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "Preset 'missing' was not found" in plain(result.output)


def test_validate_config_with_preset(config_path: Path) -> None:
    result = runner.invoke(
        app,
        ["validate-config", str(config_path), "--preset", "balanced"],
    )
    assert result.exit_code == 0, result.output
    assert "Valid config" in result.output
    assert "Config hash" in result.output


def test_naive_start_time_fails(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(config_path),
                "--start-time",
                "2026-01-01T08:00:00",
                "--output-dir",
                str(tmp_path / "bad-time"),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1


def test_serve_passes_settings_without_starting_a_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    captured: dict[str, Any] = {}

    def fake_run(app_path: str, **kwargs: Any) -> None:
        captured["app_path"] = app_path
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["serve", "--host", "127.0.0.1", "--port", "8123"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert captured["app_path"] == "lumen.api.app:create_app"
    assert captured["factory"] is True
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123


def test_serve_refuses_non_loopback_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    def fail_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("uvicorn.run must not be called without an API key")

    monkeypatch.setattr(uvicorn, "run", fail_run)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.delenv("LUMEN_API_KEY", raising=False)
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "Refusing to bind '0.0.0.0'" in result.output
    assert "LUMEN_API_KEY" in result.output


def test_serve_allows_non_loopback_with_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    captured: dict[str, Any] = {}

    def fake_run(app_path: str, **kwargs: Any) -> None:
        captured["app_path"] = app_path
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_API_KEY", "test-key")
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--port", "8124"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 8124


@pytest.mark.parametrize(("mode", "script"), [("normal", "compose_app.py"), ("public", "app.py")])
def test_dashboard_launches_streamlit_with_current_interpreter(
    monkeypatch: pytest.MonkeyPatch, mode: str, script: str,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(command: list[str], check: bool = False) -> subprocess.CompletedProcess:
        captured["command"] = command
        captured["check"] = check
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("LUMEN_DEMO_MODE", mode)
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["dashboard", "--port", "8600"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    command = captured["command"]
    assert command[0] == sys.executable
    assert command[1:3] == ["-m", "streamlit"]
    assert command[3] == "run"
    assert Path(command[4]).name == script
    assert "--server.port" in command
    assert command[command.index("--server.port") + 1] == "8600"
    assert captured["check"] is False


def test_demo_default_config_works_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url = f"sqlite:///{(tmp_path / 'outside-demo.db').as_posix()}"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    output_dir = tmp_path / "demo"
    try:
        result = runner.invoke(app, ["demo", "--output-dir", str(output_dir)])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert (output_dir / "manifest.json").exists()


def test_demo_missing_default_config_has_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("lumen.cli._repo_root", lambda: None)
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["demo", "--output-dir", str(tmp_path / "demo")])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "configs/demo.yaml" in result.output
    assert "Run from the repository root or pass --config explicitly." in result.output


def test_eval_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["eval", "--help"])
    assert result.exit_code == 0
    output = plain(result.output)
    assert "report" in output
    assert "reviews" in output


def test_eval_report_command(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    output_dir = tmp_path / "eval-run"
    report_path = tmp_path / "reports" / "eval_report.md"
    try:
        run_result = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(config_path),
                "--output-dir",
                str(output_dir),
                "--max-frames",
                "5",
            ],
        )
        assert run_result.exit_code == 0, run_result.output

        result = runner.invoke(
            app,
            [
                "eval",
                "report",
                "--run-dir",
                str(output_dir),
                "--out",
                str(report_path),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "Detection: not evaluated" in result.output
    assert "Tracking: not evaluated" in result.output
    assert "Events: not evaluated" in result.output
    assert f"Report: {report_path}" in result.output
    text = report_path.read_text(encoding="utf-8")
    assert "# Lumen evaluation report" in text
    assert "## Runtime" in text
    assert "Processing FPS" in text
    assert "## Limitations" in text


def test_eval_report_rejects_failed_run(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "failed-run"

    def boom(self: object, record: object) -> None:
        raise RuntimeError("simulated writer failure")

    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setattr("lumen.pipeline.run.JsonlWriter.write", boom)
    get_settings.cache_clear()
    try:
        run_result = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(config_path),
                "--output-dir",
                str(output_dir),
                "--max-frames",
                "2",
            ],
        )
        assert run_result.exit_code == 1

        result = runner.invoke(
            app,
            [
                "eval",
                "report",
                "--run-dir",
                str(output_dir),
                "--out",
                str(tmp_path / "report.md"),
            ],
        )
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "only completed runs can be evaluated" in result.output


def test_eval_reviews_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database_url = f"sqlite:///{(tmp_path / 'eval-reviews.db').as_posix()}"
    repository = Repository.from_url(database_url)
    repository.initialize()
    try:
        seed_run(
            repository,
            tmp_path / "run-1",
            [
                make_event(event_id="zone-1"),
                make_event(event_id="phone-1", event_type=EventType.POSSIBLE_PHONE_USE),
            ],
        )
        repository.review_event("zone-1", ReviewStatus.CONFIRMED, note="Checked the evidence.")
        repository.review_event("phone-1", ReviewStatus.DISMISSED, note="Checked the evidence.")
    finally:
        repository.dispose()

    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    get_settings.cache_clear()
    out_path = tmp_path / "reviews.md"
    try:
        result = runner.invoke(app, ["eval", "reviews", "--out", str(out_path)])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "zone_entry" in result.output
    assert "possible_phone_use" in result.output
    assert "100.0%" in result.output
    assert "0.0%" in result.output
    assert "50.0%" in result.output
    assert out_path.exists()
    assert "Review precision" in out_path.read_text(encoding="utf-8")


def test_purge_cli_dry_run_then_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url = f"sqlite:///{(tmp_path / 'purge.db').as_posix()}"
    run_dir = tmp_path / "run-1"
    repository = Repository.from_url(database_url)
    repository.initialize()
    old_event = make_event(
        event_id="old",
        start_timestamp=datetime.now(UTC) - timedelta(days=60),
        clip_path="clips/old.mp4",
        keyframe_paths=("keyframes/old.jpg",),
    )
    seed_run(repository, run_dir, [old_event])
    repository.dispose()

    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    get_settings.cache_clear()
    try:
        dry = runner.invoke(app, ["purge", "--older-than-days", "30", "--dry-run"])
        assert dry.exit_code == 0, dry.output
        assert "Would delete 1 event(s), 1 clip(s), 1 keyframe(s)" in dry.output
        assert "Dry run only" in dry.output
        assert (run_dir / "clips" / "old.mp4").exists()

        real = runner.invoke(app, ["purge", "--older-than-days", "30"])
        assert real.exit_code == 0, real.output
        assert "Deleted 1 event(s), 1 clip(s), 1 keyframe(s)" in real.output
        assert "Audit summary written." in real.output
        assert not (run_dir / "clips" / "old.mp4").exists()
        assert not (run_dir / "keyframes" / "old.jpg").exists()
    finally:
        get_settings.cache_clear()

    repository = Repository.from_url(database_url)
    try:
        assert repository.get_event("old") is None
        assert repository.ping() is None
    finally:
        repository.dispose()


def test_purge_run_artifacts_cli_previews_and_deletes_only_eligible_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url = f"sqlite:///{(tmp_path / 'artifacts.db').as_posix()}"
    now = datetime.now(UTC)
    old = make_manifest(started_at=now - timedelta(days=60))
    old.outputs.update(annotated_video="annotated.mp4", frames="frames.jsonl", events="events.jsonl")
    reused = old.model_copy(update={"run_id": "reused"})
    recent = make_manifest(run_id="recent", started_at=now - timedelta(days=1))
    recent.outputs.update(old.outputs)
    run_dir = tmp_path / old.run_id
    event = make_event(clip_path="clips/event-1.mp4", keyframe_paths=("keyframes/first.jpg",))
    repository = Repository.from_url(database_url)
    try:
        repository.initialize()
        for manifest in (old, reused, recent):
            directory = tmp_path / manifest.run_id
            directory.mkdir()
            (directory / "annotated.mp4").write_bytes(b"video")
            (directory / "events.jsonl").write_bytes(b"{}\n")
            marker = recent if manifest is reused else manifest
            (directory / "manifest.json").write_text(marker.model_dump_json(), encoding="utf-8")
            repository.save_run(manifest, directory, events=[event] if manifest is old else [])
        write_evidence_files(run_dir, event)
        (run_dir / "config.yaml").write_text("camera: cam01", encoding="utf-8")
        frames = run_dir / "frames.jsonl"
        frames.write_bytes(b"{}\n")
        newer = (run_dir / "manifest.json").stat().st_mtime_ns + 2_000_000_000
        utime(frames, ns=(newer, newer))
        repository.review_event(event.event_id, ReviewStatus.CONFIRMED, note="Verified.")

        monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
        monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
        get_settings.cache_clear()
        for args in ([], ["--dry-run"]):
            preview = runner.invoke(app, ["purge-run-artifacts", *args])
            assert preview.exit_code == 0, preview.output
            assert "Would delete 2 run artifact(s)" in preview.output
            assert str(run_dir / "annotated.mp4") in preview.output
            assert str(run_dir / "events.jsonl") in preview.output
            assert "on-disk manifest differs from the registered run" in preview.output
            assert "newer than the run manifest" in preview.output
            assert (run_dir / "annotated.mp4").is_file()

        applied = runner.invoke(app, ["purge-run-artifacts", "--apply"])
        assert applied.exit_code == 0, applied.output
        assert "Deleted 2 run artifact(s)" in applied.output
        assert not (run_dir / "annotated.mp4").exists()
        assert not (run_dir / "events.jsonl").exists()
        assert frames.is_file()
        assert (tmp_path / "recent" / "annotated.mp4").is_file()
        assert (tmp_path / "reused" / "annotated.mp4").is_file()
        assert (run_dir / "clips" / "event-1.mp4").is_file()
        assert (run_dir / "keyframes" / "first.jpg").is_file()
        assert (run_dir / "config.yaml").is_file()
        assert (run_dir / "manifest.json").is_file()
        assert repository.get_run(old.run_id) is not None
        assert repository.list_audit(event.event_id)[0].note == "Verified."

        repeated = runner.invoke(app, ["purge-run-artifacts", "--apply"])
        assert repeated.exit_code == 0, repeated.output
        assert "Deleted 0 run artifact(s)" in repeated.output
    finally:
        repository.dispose()
        get_settings.cache_clear()


def test_serve_refuses_public_demo_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    def fail_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("uvicorn.run must not be called in public demo mode")

    monkeypatch.setattr(uvicorn, "run", fail_run)
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'operational.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["serve", "--host", "127.0.0.1"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 1
    assert "disabled in public demonstration mode" in result.output
    assert "write endpoints" in result.output


def test_serve_and_purge_refuse_missing_or_invalid_demo_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    def fail_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("uvicorn.run must not be called without explicit LUMEN_DEMO_MODE=normal")

    monkeypatch.setattr(uvicorn, "run", fail_run)
    monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'operational.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        missing_serve = runner.invoke(app, ["serve", "--host", "127.0.0.1"])
        assert missing_serve.exit_code == 1
        assert "disabled in public demonstration mode" in missing_serve.output

        missing_purge = runner.invoke(app, ["purge", "--dry-run"])
        assert missing_purge.exit_code == 1
        assert "disabled in public demonstration mode" in missing_purge.output

        monkeypatch.setenv("LUMEN_DEMO_MODE", "bogus")
        get_settings.cache_clear()
        invalid_serve = runner.invoke(app, ["serve", "--host", "127.0.0.1"])
        assert invalid_serve.exit_code == 1
        assert "Invalid configuration" in invalid_serve.output
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("mode_value", ["public", None, "bogus", "pub lic", ""])
def test_eval_reviews_rejects_database_url_bypass_and_writes_in_non_normal_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_value: str | None,
) -> None:
    operational_db_path = tmp_path / "operational_eval.db"
    operational_db_url = f"sqlite:///{operational_db_path.as_posix()}"
    out_path = tmp_path / "reports" / "reviews.md"

    def fail_from_url(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Repository.from_url must not be called")

    monkeypatch.setattr("lumen.cli.Repository.from_url", fail_from_url)
    if mode_value is None:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DEMO_MODE", mode_value)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", operational_db_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        result = runner.invoke(
            app,
            [
                "eval",
                "reviews",
                "--database-url",
                operational_db_url,
                "--out",
                str(out_path),
            ],
        )
    finally:
        get_settings.cache_clear()

    assert result.exit_code == 1
    assert not operational_db_path.exists()
    assert not out_path.exists()
    if mode_value in {"public", None}:
        assert "disabled in public demonstration mode" in result.output
    else:
        assert "Invalid configuration" in result.output


@pytest.mark.parametrize("mode_value", ["public", None, "bogus", "pub lic", ""])
@pytest.mark.parametrize("include_reviews", [False, True])
def test_eval_report_rejects_database_url_bypass_and_report_writes_in_non_normal_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_value: str | None,
    include_reviews: bool,
) -> None:
    run_dir = tmp_path / "run_dir"
    run_dir.mkdir()
    operational_db_path = tmp_path / "operational_report.db"
    operational_db_url = f"sqlite:///{operational_db_path.as_posix()}"
    out_path = tmp_path / "reports" / "eval_report.md"

    def fail_from_url(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Repository.from_url must not be called")

    def fail_eval_run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("evaluate_run must not be called")

    monkeypatch.setattr("lumen.cli.Repository.from_url", fail_from_url)
    monkeypatch.setattr("lumen.cli.evaluate_run", fail_eval_run)
    if mode_value is None:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DEMO_MODE", mode_value)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", operational_db_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    args = ["eval", "report", "--run-dir", str(run_dir), "--out", str(out_path)]
    if include_reviews:
        args.extend(["--include-reviews", "--database-url", operational_db_url])
    try:
        result = runner.invoke(app, args)
    finally:
        get_settings.cache_clear()

    assert result.exit_code == 1
    assert not operational_db_path.exists()
    assert not out_path.exists()
    if mode_value in {"public", None}:
        assert "disabled in public demonstration mode" in result.output
    else:
        assert "Invalid configuration" in result.output


@pytest.mark.parametrize("mode_value", ["public", None, "bogus", "pub lic", ""])
def test_zones_draw_bench_and_export_schemas_refuse_non_normal_modes(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_value: str | None,
) -> None:
    def fail_draw(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("draw_zones_interactive must not be called")

    def fail_bench(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("run_bench must not be called")

    def fail_export(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("export_schemas must not be called")

    def fail_load_config(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_config must not be called before demo-mode check")

    monkeypatch.setattr("lumen.cli.draw_zones_interactive", fail_draw)
    monkeypatch.setattr("lumen.cli.run_bench", fail_bench)
    monkeypatch.setattr("lumen.cli.export_schemas", fail_export)
    monkeypatch.setattr("lumen.cli.load_config", fail_load_config)

    if mode_value is None:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DEMO_MODE", mode_value)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    zones_out = tmp_path / "zones.yaml"
    bench_out = tmp_path / "bench.md"
    schemas_out = tmp_path / "schemas"
    try:
        zones_res = runner.invoke(
            app,
            [
                "zones",
                "draw",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--out",
                str(zones_out),
            ],
        )
        bench_res = runner.invoke(
            app,
            [
                "bench",
                "--video",
                str(synthetic_video),
                "--config",
                str(config_path),
                "--presets",
                "fast",
                "--out",
                str(bench_out),
            ],
        )
        schemas_res = runner.invoke(app, ["export-schemas", "--out", str(schemas_out)])
    finally:
        get_settings.cache_clear()

    for res in (zones_res, bench_res, schemas_res):
        assert res.exit_code == 1
        if mode_value in {"public", None}:
            assert "disabled in public demonstration mode" in res.output
        else:
            assert "Invalid configuration" in res.output
    assert not zones_out.exists()
    assert not bench_out.exists()
    assert not schemas_out.exists()


@pytest.mark.parametrize("mode_value", ["public", None, "bogus", "pub lic", ""])
def test_stream_run_and_demo_check_settings_before_loading_operational_configs(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_value: str | None,
) -> None:
    missing_config = tmp_path / "does_not_exist.yaml"

    def fail_load_config(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_config must not be called in non-normal modes")

    def fail_load_preset(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_load_preset_by_name must not be called in non-normal modes")

    def fail_run_stream(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("run_stream must not be called in non-normal modes")

    def fail_run_ingestion(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("run_ingestion must not be called in non-normal modes")

    monkeypatch.setattr("lumen.cli.load_config", fail_load_config)
    monkeypatch.setattr("lumen.cli._load_preset_by_name", fail_load_preset)
    monkeypatch.setattr("lumen.cli.run_stream", fail_run_stream)
    monkeypatch.setattr("lumen.cli.run_ingestion", fail_run_ingestion)

    if mode_value is None:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DEMO_MODE", mode_value)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        stream_res = runner.invoke(
            app,
            [
                "stream",
                "--source",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(missing_config),
                "--preset",
                "fast",
            ],
        )
        run_res = runner.invoke(
            app,
            [
                "run",
                "--video",
                str(synthetic_video),
                "--camera-id",
                "cam01",
                "--config",
                str(missing_config),
            ],
        )
        demo_res = runner.invoke(app, ["demo", "--config", str(missing_config)])
        seed_res = runner.invoke(app, ["demo", "seed", "--manifest", str(missing_config)])
    finally:
        get_settings.cache_clear()

    for res in (stream_res, run_res, demo_res, seed_res):
        assert res.exit_code == 1
        if mode_value in {"public", None}:
            assert "disabled in public demonstration mode" in res.output
        else:
            assert "Invalid configuration" in res.output
        assert "Config file not found" not in res.output
