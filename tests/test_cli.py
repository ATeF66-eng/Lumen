"""CLI skeleton tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from typer.testing import CliRunner

from lumen.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.1.0"


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "export-schemas" in result.output
    assert "demo" in result.output
    assert "zones" in result.output


def test_zones_help_lists_draw() -> None:
    result = runner.invoke(app, ["zones", "--help"])
    assert result.exit_code == 0
    assert "draw" in result.output

    result = runner.invoke(app, ["zones", "draw", "--help"])
    assert result.exit_code == 0
    assert "--video" in result.output
    assert "--camera-id" in result.output


def test_demo_command(tmp_path: Path) -> None:
    output_dir = tmp_path / "demo"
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
    assert result.exit_code == 0, result.output
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "events.jsonl").exists()
    assert "event(s)" in result.output
    assert "Evidence clips:" in result.output


def test_export_schemas(tmp_path: Path) -> None:
    result = runner.invoke(app, ["export-schemas", "--out", str(tmp_path / "schemas")])
    assert result.exit_code == 0, result.output
    assert len(list((tmp_path / "schemas").glob("*.json"))) == 11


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


def test_run_ingestion_command(synthetic_video: Path, config_path: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "cli-run"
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
    assert result.exit_code == 0, result.output
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "frames.jsonl").exists()
    assert (output_dir / "detections.jsonl").exists()
    assert "completed: 3 frames" in result.output
    assert "Detections:" in result.output


def test_naive_start_time_fails(synthetic_video: Path, config_path: Path, tmp_path: Path) -> None:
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
    assert result.exit_code == 1


def test_later_milestone_command_is_explicit() -> None:
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2
    assert "M4" in result.stderr
