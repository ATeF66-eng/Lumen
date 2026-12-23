"""Regression tests for Finding 10: CI smoke isolation, Quick Start docs, and public-mode write refusal."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.helpers import make_manifest

ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
README = ROOT / "README.md"
CLI = [sys.executable, "-c", "from lumen.cli import app; app()"]


def _clean_env(tmp_path: Path, *, mode: str | None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("LUMEN_")}
    env.update(
        {
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "LUMEN_DATABASE_URL": f"sqlite:///{(tmp_path / 'isolated.db').as_posix()}",
            "LUMEN_OUTPUT_DIR": str(tmp_path / "isolated_outputs"),
        }
    )
    if mode is not None:
        env["LUMEN_DEMO_MODE"] = mode
    return env


def test_ci_workflow_smoke_uses_normal_mode_and_isolated_paths() -> None:
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["test"]["steps"]
    smoke_step = next(step for step in steps if step.get("name") == "Demo and evaluation smoke")

    env = smoke_step["env"]
    assert env["LUMEN_DEMO_MODE"] == "normal"
    assert "runner.temp" in env["LUMEN_DATABASE_URL"]
    assert "runner.temp" in env["LUMEN_OUTPUT_DIR"]

    run_script = smoke_step["run"]
    assert "outputs/ci-demo" not in run_script.replace("${{ runner.temp }}/lumen-ci-smoke/outputs/ci-demo", "")
    assert "reports/ci-eval.md" not in run_script.replace("${{ runner.temp }}/lumen-ci-smoke/reports/ci-eval.md", "")
    assert "${{ runner.temp }}/lumen-ci-smoke/outputs/ci-demo" in run_script
    assert "${{ runner.temp }}/lumen-ci-smoke/reports/ci-eval.md" in run_script


def test_readme_quickstart_documents_normal_demo_mode_and_api_auth() -> None:
    readme = README.read_text(encoding="utf-8")
    assert 'LUMEN_DEMO_MODE = "normal"' in readme
    assert "LUMEN_DEMO_MODE=normal" in readme
    assert "LUMEN_ALLOW_INSECURE_LOCAL_API" in readme
    assert 'defaults to `"public"`' in readme


def test_ci_smoke_commands_succeed_in_normal_mode_with_isolated_paths(
    tmp_path: Path,
) -> None:
    env = _clean_env(tmp_path, mode="normal")
    demo_dir = tmp_path / "isolated_outputs" / "ci-demo"
    report_path = tmp_path / "isolated_reports" / "ci-eval.md"

    demo_res = subprocess.run(
        [*CLI, "demo", "--output-dir", str(demo_dir), "--force"],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert "Run " in demo_res.stdout
    assert (demo_dir / "manifest.json").is_file()
    assert (demo_dir / "events.jsonl").is_file()
    assert (tmp_path / "isolated.db").is_file()

    eval_res = subprocess.run(
        [
            *CLI,
            "eval",
            "report",
            "--run-dir",
            str(demo_dir),
            "--events-gt",
            str(ROOT / "data" / "annotations" / "demo_events.json"),
            "--out",
            str(report_path),
        ],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert eval_res.returncode == 0
    assert report_path.is_file()
    assert "zone_entry" in report_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["public", None])
def test_public_and_unset_modes_refuse_prohibited_cli_write_operations(
    tmp_path: Path,
    synthetic_video: Path,
    config_path: Path,
    mode: str | None,
) -> None:
    env = _clean_env(tmp_path, mode=mode)
    run_dir = tmp_path / "existing_run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(make_manifest().model_dump_json(), encoding="utf-8")

    forbidden_commands: list[tuple[list[str], str]] = [
        (["demo", "--output-dir", str(tmp_path / "demo_out"), "--force"], "public demonstration mode"),
        (["demo", "seed", "--output-dir", str(tmp_path / "seed_out"), "--force-synthetic"], "public demonstration mode"),
        (
            ["run", "--video", str(synthetic_video), "--camera-id", "cam01", "--config", str(config_path), "--output-dir", str(tmp_path / "run_out")],
            "public demonstration mode",
        ),
        (
            ["stream", "--source", str(synthetic_video), "--camera-id", "cam01", "--config", str(config_path), "--output-dir", str(tmp_path / "stream_out")],
            "public demonstration mode",
        ),
        (
            ["zones", "draw", "--video", str(synthetic_video), "--camera-id", "cam01", "--out", str(tmp_path / "zones.yaml")],
            "public demonstration mode",
        ),
        (["serve", "--host", "127.0.0.1", "--port", "8000"], "public demonstration mode"),
        (["purge", "--older-than-days", "30"], "public demonstration mode"),
        (["purge-run-artifacts", "--older-than-days", "30", "--apply"], "public demonstration mode"),
        (
            ["bench", "--video", str(synthetic_video), "--config", str(config_path), "--presets", "fast", "--out", str(tmp_path / "bench.md")],
            "public demonstration mode",
        ),
        (
            ["eval", "report", "--run-dir", str(run_dir), "--out", str(tmp_path / "eval.md")],
            "public demonstration mode",
        ),
    ]

    for args, expected_msg in forbidden_commands:
        res = subprocess.run(
            [*CLI, *args],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert res.returncode != 0, f"expected failure for {args}"
        combined = (res.stdout + res.stderr).lower()
        assert expected_msg in combined, f"missing message for {args}: {combined}"

    assert not (tmp_path / "isolated.db").exists()
    assert not (tmp_path / "demo_out").exists()
    assert not (tmp_path / "seed_out").exists()
    assert not (tmp_path / "run_out").exists()
    assert not (tmp_path / "stream_out").exists()
    assert not (tmp_path / "zones.yaml").exists()
    assert not (tmp_path / "bench.md").exists()
    assert not (tmp_path / "eval.md").exists()
