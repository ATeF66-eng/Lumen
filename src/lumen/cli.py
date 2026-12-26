"""Typer command-line interface for Lumen.

The CLI is the single entry point for running the pipeline, exporting schemas, validating
configuration, serving the API, opening the dashboard, and producing the offline demo. Commands
that belong to later milestones fail with a clear message instead of pretending to work.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError

from lumen import __version__
from lumen.auth.service import AuthService
from lumen.auth.startup import AuthStartupError, ensure_auth_startup
from lumen.camera.check import check_video
from lumen.cli_auth import auth_app, db_app
from lumen.config import (
    ConfigError,
    PresetConfig,
    Settings,
    get_settings,
    is_loopback_host,
    load_config,
    load_preset,
)
from lumen.context.draw import draw_zones_interactive
from lumen.context.zones import ZoneError
from lumen.dataset import DatasetError, check_dataset
from lumen.demo import DemoError, run_demo, seed_demo_manifest
from lumen.eval import (
    EvalError,
    evaluate_reviews,
    evaluate_run,
    render_review_table,
    write_report,
)
from lumen.eval.bench import run_bench, write_bench_report
from lumen.eval.component_tracking import track_component
from lumen.eval.panel_detector import track_detected_panel
from lumen.eval.pick_and_place import evaluate_component_track, evaluate_pick_and_place
from lumen.eval.review_eligibility import export_for_training, read_sides
from lumen.eval.review_training import new_export_dir
from lumen.eval.work_pause_review import save_work_pause_review
from lumen.eval.work_pause_video import render_work_pause_replay
from lumen.eval.work_pauses import BenchPauseConfig, BenchPauseLabels, replay_bench_pauses
from lumen.ingestion.stream import run_stream
from lumen.ingestion.video import VideoError
from lumen.logging import configure_logging
from lumen.perception.base import PerceptionError
from lumen.pipeline.run import run_ingestion
from lumen.schemas import ZoneKind, export_schemas, utcnow
from lumen.storage import Repository, StorageError
from lumen.storage.db import Database

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="lumen",
    help="Human-aware industrial perception with reviewable evidence.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(auth_app, name="auth")
app.add_typer(db_app, name="db")


def _fail(message: str, *, code: int = 1) -> NoReturn:
    typer.secho(f"Error: {message}", err=True, fg=typer.colors.RED)
    raise typer.Exit(code=code)


def _load_settings() -> Settings:
    try:
        return get_settings()
    except (ValidationError, ConfigError) as exc:
        _fail(f"Invalid configuration: {exc}")


def _repo_root() -> Path | None:
    """Find the repository root used for default config paths."""
    for candidate in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        current = candidate
        while True:
            if (current / "pyproject.toml").is_file() and (current / "configs").is_dir():
                return current
            if current.parent == current:
                break
            current = current.parent
    return None


def _resolve_config_path(explicit: Path | None, default_relative: str) -> Path:
    """Resolve an explicit config or the repository default, with a clear failure."""
    if explicit is not None:
        if not explicit.is_file():
            _fail(f"Config file not found: {explicit}")
        return explicit
    root = _repo_root()
    if root is not None:
        candidate = root / default_relative
        if candidate.is_file():
            return candidate
    _fail(
        f"Default config {default_relative!r} was not found. "
        "Run from the repository root or pass --config explicitly."
    )


_PRESET_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _load_preset_by_name(name: str) -> PresetConfig:
    """Resolve and load a named preset from configs/presets."""
    normalized = name.strip()
    if not _PRESET_NAME.fullmatch(normalized):
        _fail(
            f"Invalid preset name {name!r}; use lowercase letters, digits, '-', or '_'."
        )
    root = _repo_root()
    if root is None:
        _fail("Preset directory was not found. Run from the repository root.")
    path = root / "configs" / "presets" / f"{normalized}.yaml"
    if not path.is_file():
        _fail(f"Preset {normalized!r} was not found at {path}")
    return load_preset(path)


data_app = typer.Typer(help="Check the local dataset inventory.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("check")
def data_check(
    root: Annotated[
        Path | None, typer.Option("--root", help="Override the configured data root.")
    ] = None,
    manifest: Annotated[
        Path | None, typer.Option("--manifest", help="Override the dataset manifest file.")
    ] = None,
) -> None:
    """Validate the files listed in the local dataset manifest."""
    try:
        recordings = check_dataset(root if root is not None else get_settings().data_root, manifest)
    except DatasetError as exc:
        _fail(str(exc))
    count = sum(len(files) for files in recordings.values())
    typer.echo(f"Validated {count} file(s) across {len(recordings)} recording(s).")


@app.command()
def version() -> None:
    """Print the Lumen package version."""
    typer.echo(__version__)


@app.command()
def run(
    video: Annotated[
        Path,
        typer.Option("--video", exists=True, dir_okay=False, readable=True, help="Recorded video."),
    ],
    camera_id: Annotated[str, typer.Option("--camera-id", help="Camera id from the config.")],
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            dir_okay=False,
            help="YAML run configuration; defaults to configs/default.yaml.",
        ),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Named tuning preset from configs/presets (fast, balanced, or accurate).",
        ),
    ] = None,
    start_time: Annotated[
        str | None,
        typer.Option(
            "--start-time",
            help="ISO 8601 recording start with timezone, e.g. 2026-01-01T08:00:00Z.",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Exact output directory; defaults to outputs/<run_id>."),
    ] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", min=1, help="Optional limit on processed frames."),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="Override the configured log level."),
    ] = None,
) -> None:
    """Process a recorded video into detections, tracks, features, annotated video, and a manifest."""
    configure_logging(level=log_level or "INFO", fmt="json")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Pipeline runs are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or production runs."
        )
    config_path = _resolve_config_path(config, "configs/default.yaml")
    try:
        preset_config = _load_preset_by_name(preset) if preset is not None else None
        loaded = load_config(config_path, preset=preset_config)
        configure_logging(
            level=log_level or loaded.config.logging.level,
            fmt=loaded.config.logging.format,
        )
        result = run_ingestion(
            video_path=video,
            camera_id=camera_id,
            loaded_config=loaded,
            start_time=start_time,
            output_dir=output_dir,
            max_frames=max_frames,
        )
    except (
        ConfigError,
        VideoError,
        PerceptionError,
        ValueError,
        OSError,
        RuntimeError,
    ) as exc:
        logger.error("run failed", extra={"context": {"error": str(exc)}})
        _fail(str(exc))
    typer.echo(f"Run {result.run_id} completed: {result.processed_frames} frames")
    typer.echo(f"Output: {result.output_dir}")
    typer.echo(f"Manifest: {result.manifest_path}")
    if result.detections_path is not None:
        typer.echo(f"Detections: {result.detections_path}")
    if result.features_path is not None:
        typer.echo(f"Features: {result.features_path}")
    if result.events_path is not None:
        typer.echo(f"Events: {result.events_path} ({result.event_count})")
    if result.clips_dir is not None:
        typer.echo(f"Evidence clips: {result.clips_dir}")
    if result.annotated_video_path is not None:
        typer.echo(f"Annotated video: {result.annotated_video_path}")


@app.command("export-schemas")
def export_schemas_command(
    out: Annotated[
        Path,
        typer.Option("--out", help="Directory for exported JSON Schemas."),
    ] = Path("schemas"),
) -> None:
    """Write deterministic JSON Schemas for all public contracts."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Schema export writes files to disk and is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or development exports."
        )
    written = export_schemas(out)
    typer.echo(f"Exported {len(written)} schemas to {out}")


@app.command("validate-config")
def validate_config_command(
    path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="YAML config to validate."),
    ],
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="Named tuning preset to apply before validation."),
    ] = None,
) -> None:
    """Validate a YAML config and its referenced zones/workstations."""
    try:
        preset_config = _load_preset_by_name(preset) if preset is not None else None
        loaded = load_config(path, preset=preset_config)
    except ConfigError as exc:
        _fail(str(exc))
    zone_count = len(loaded.zones.zones) if loaded.zones is not None else 0
    typer.echo(f"Valid config: {loaded.path}")
    typer.echo(f"Camera: {loaded.config.camera.id}")
    typer.echo(f"Zones: {zone_count}")
    typer.echo(f"Workstations: {len(loaded.workstations)}")
    typer.echo(f"Config hash: {loaded.config_hash}")


@app.command()
def serve(
    host: Annotated[str | None, typer.Option("--host", help="Bind host; defaults to LUMEN_HOST.")] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", min=1, max=65535, help="Bind port; defaults to LUMEN_PORT."),
    ] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Reload on code changes.")] = False,
) -> None:
    """Serve the FastAPI application."""
    import uvicorn

    settings = _load_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    if settings.is_public_demo:
        _fail(
            "The Lumen API is disabled in public demonstration mode because it exposes "
            "write endpoints. Set LUMEN_DEMO_MODE=normal to serve the API."
        )
    resolved_host = host or settings.host
    if settings.allow_insecure_local_api and (
        settings.deployment_profile != "local"
        or settings.trusted_proxy_headers
        or not is_loopback_host(resolved_host)
        or not is_loopback_host(settings.host)
    ):
        _fail(
            "LUMEN_ALLOW_INSECURE_LOCAL_API=1 requires LUMEN_DEPLOYMENT_PROFILE=local, "
            "LUMEN_TRUSTED_PROXY_HEADERS=0, and a loopback --host and LUMEN_HOST."
        )
    if not settings.has_auth_configured and (
        not is_loopback_host(resolved_host) or not is_loopback_host(settings.host)
    ):
        _fail(
            f"Refusing to bind {resolved_host!r} without authentication configuration. "
            "Set LUMEN_AUTH_SECRET or LUMEN_API_KEY (or role keys), or bind a loopback host such as 127.0.0.1."
        )
    if settings.auth_startup_required:
        try:
            auth_db = Database(settings.effective_auth_database_url)
            auth_db.create_all()
            try:
                ensure_auth_startup(settings, AuthService(auth_db, settings))
            finally:
                auth_db.dispose()
        except (AuthStartupError, StorageError) as exc:
            _fail(str(exc))
    uvicorn.run(
        "lumen.api.app:create_app",
        factory=True,
        host=resolved_host,
        port=port or settings.port,
        reload=reload,
        log_level=settings.log_level.lower(),
    )


@app.command()
def dashboard(
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8501,
) -> None:
    """Launch the Streamlit review dashboard with the current interpreter."""
    settings = _load_settings()
    script = "app.py" if settings.is_public_demo else "compose_app.py"
    app_path = Path(__file__).resolve().parent / "dashboard" / script
    if not app_path.is_file():
        _fail(f"Dashboard app not found: {app_path}")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
    ]
    typer.echo(f"Dashboard: http://127.0.0.1:{port}")
    try:
        completed = subprocess.run(command, check=False)
    except OSError as exc:
        _fail(f"Could not start Streamlit: {exc}")
    raise typer.Exit(code=completed.returncode)


zones_app = typer.Typer(
    name="zones",
    help="Zone authoring tools.",
    no_args_is_help=True,
)
app.add_typer(zones_app, name="zones")


@zones_app.command("draw")
def zones_draw(
    video: Annotated[
        Path,
        typer.Option("--video", exists=True, dir_okay=False, readable=True, help="Source video."),
    ],
    camera_id: Annotated[str, typer.Option("--camera-id", help="Camera id for the zones file.")],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output YAML path; defaults to configs/zones/<camera>.yaml."),
    ] = None,
    kind: Annotated[
        ZoneKind,
        typer.Option("--kind", help="Initial zone kind (e.g. work_area or restricted)."),
    ] = ZoneKind.WORK_AREA,
    append: Annotated[
        bool,
        typer.Option(
            "--append",
            help="Load existing zones from --out so new zones are appended instead of overwritten.",
        ),
    ] = False,
) -> None:
    """Draw native-pixel zone polygons on the first video frame."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Zone drawing writes YAML files and is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local zone authoring."
        )
    safe_camera = "".join(char if char.isalnum() or char in "-_" else "_" for char in camera_id)
    out_path = out or Path("configs/zones") / f"{safe_camera or 'camera'}.yaml"
    typer.echo(
        "Left-click points, right-click/Enter to finish a zone, k to cycle kind, "
        "s to save, q to cancel."
    )
    try:
        zones = draw_zones_interactive(
            video_path=video,
            camera_id=camera_id,
            out_path=out_path,
            initial_kind=kind,
            append=append,
        )
    except (ZoneError, VideoError, OSError, RuntimeError) as exc:
        _fail(str(exc))
    if zones is None:
        typer.echo("Zone drawing cancelled; no file written.")
        return
    typer.echo(f"Saved {len(zones.zones)} zone(s) to {out_path}")
    typer.echo(
        "Reference the file from a run config with context.zones_file, then rerun without "
        "changing the model."
    )


camera_app = typer.Typer(
    name="camera",
    help="Camera quality diagnostics.",
    no_args_is_help=True,
)
app.add_typer(camera_app, name="camera")


@camera_app.command("check")
def camera_check(
    video: Annotated[
        Path,
        typer.Option("--video", exists=True, dir_okay=False, readable=True, help="Recorded video."),
    ],
    target_fps: Annotated[
        float,
        typer.Option("--target-fps", min=0.1, max=120.0, help="Sampling rate for analysis."),
    ] = 5.0,
    max_frames: Annotated[
        int,
        typer.Option("--max-frames", min=1, help="Maximum sampled frames to analyze."),
    ] = 120,
    motion_threshold_px: Annotated[
        float,
        typer.Option(
            "--motion-threshold-px",
            min=0.001,
            help="Static-camera motion threshold in native pixels per sampled frame.",
        ),
    ] = 3.0,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print machine-readable JSON instead of text."),
    ] = False,
) -> None:
    """Report resolution, FPS, blur, lighting, global motion, and a static/moving verdict."""
    try:
        result = check_video(
            video,
            target_fps=target_fps,
            max_frames=max_frames,
            motion_threshold_px=motion_threshold_px,
        )
    except (VideoError, ValueError, OSError) as exc:
        _fail(str(exc))
    if json_output:
        typer.echo(json.dumps(result.as_dict(), indent=2, sort_keys=True))
        return
    typer.echo(f"Video: {result.path}")
    typer.echo(f"Resolution: {result.width}x{result.height}")
    typer.echo(f"Source FPS: {result.source_fps:.2f}")
    typer.echo(f"Duration: {result.duration_s:.2f} s ({result.source_frames} frames)")
    typer.echo(
        f"Analyzed: {result.analyzed_frames} frames at {result.sampled_fps:.2f} FPS"
    )
    typer.echo(f"Laplacian variance (blur): {result.laplacian_variance:.2f}")
    typer.echo(f"Brightness: {result.brightness:.2f} / 255")
    typer.echo(f"Contrast (std): {result.contrast:.2f}")
    if result.motion_median_px is None:
        typer.echo("Global motion: not enough frames to estimate")
    else:
        typer.echo(
            "Global motion: "
            f"median {result.motion_median_px:.2f} px, "
            f"p95 {result.motion_p95_px:.2f} px, "
            f"max {result.motion_max_px:.2f} px, "
            f"{result.frames_with_motion}/{result.analyzed_frames} frames over threshold"
        )
    typer.echo(
        f"Verdict: {result.verdict} (threshold {result.motion_threshold_px:.2f} px)"
    )
    typer.echo("Recommendations:")
    for note in result.recommendations:
        typer.echo(f"- {note}")


demo_app = typer.Typer(
    name="demo",
    help="Run the offline synthetic demo or seed multi-camera Demo Mode replay runs.",
    invoke_without_command=True,
)
app.add_typer(demo_app, name="demo")


@demo_app.callback()
def demo(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            dir_okay=False,
            help="Demo run configuration; defaults to configs/demo.yaml.",
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Demo output directory; replaced only with --force."),
    ] = Path("outputs/demo"),
    force: Annotated[bool, typer.Option("--force", help="Replace a non-empty demo output.")] = False,
) -> None:
    """Run the fully synthetic offline demo with fake detector, tracker, and pose backends."""
    if ctx.invoked_subcommand is not None:
        return
    configure_logging(level="INFO", fmt="text")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Local demo runs write to operational storage and are disabled in public "
            "demonstration mode. Set LUMEN_DEMO_MODE=normal for local runs."
        )
    config_path = _resolve_config_path(config, "configs/demo.yaml")
    try:
        result = run_demo(config_path=config_path, output_dir=output_dir, force=force)
    except (DemoError, ConfigError, VideoError, PerceptionError, ValueError, OSError, RuntimeError) as exc:
        _fail(str(exc))
    run = result.run
    typer.echo(f"Demo source: {result.source_video}")
    typer.echo(f"Run {run.run_id}: {run.processed_frames} frames, {run.event_count} event(s)")
    typer.echo(f"Output: {run.output_dir}")
    typer.echo(f"Manifest: {run.manifest_path}")
    if run.features_path is not None:
        typer.echo(f"Features: {run.features_path}")
    if run.events_path is not None:
        typer.echo(f"Events: {run.events_path}")
    if run.clips_dir is not None:
        typer.echo(f"Evidence clips: {run.clips_dir}")
    typer.echo("Open the clips in a browser or video player; head blur is applied by default.")


@demo_app.command("seed")
def demo_seed(
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            dir_okay=False,
            help="Demo manifest YAML; defaults to demo/demo.yaml.",
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Output directory for seeded camera runs and demo_session.json.",
        ),
    ] = Path("outputs/demo_seed"),
    force: Annotated[
        bool,
        typer.Option("--force", help="Replace an existing non-empty seed directory."),
    ] = False,
    fallback_synthetic: Annotated[
        bool,
        typer.Option(
            "--fallback-synthetic",
            help="Render deterministic synthetic clips when a local video or model weight is missing.",
        ),
    ] = False,
    force_synthetic: Annotated[
        bool,
        typer.Option(
            "--force-synthetic",
            help="Always render deterministic synthetic clips with fake backends.",
        ),
    ] = False,
) -> None:
    """Run the pipeline per camera in ``demo/demo.yaml`` onto one shared synthetic clock."""
    configure_logging(level="INFO", fmt="text")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Manual demo seeding writes to operational storage and is disabled in public "
            "demonstration mode. Set LUMEN_DEMO_MODE=normal for local runs."
        )
    manifest_path = _resolve_config_path(manifest, "demo/demo.yaml")
    try:
        session = seed_demo_manifest(
            manifest_path=manifest_path,
            output_dir=output_dir,
            force=force,
            fallback_synthetic=fallback_synthetic,
            force_synthetic=force_synthetic,
        )
    except (DemoError, ConfigError, VideoError, PerceptionError, ValueError, OSError, RuntimeError) as exc:
        _fail(str(exc))
    typer.echo(
        f"Demo session {session.demo_id}: {len(session.cameras)} camera(s) on synthetic clock "
        f"from {session.timeline_start.isoformat()} (loop {session.loop_duration_s:.1f}s)"
    )
    for camera in session.cameras:
        source_mode = "synthetic fallback" if camera.used_synthetic_fallback else "real pipeline"
        typer.echo(
            f"- {camera.camera_id} ({camera.display_name}, {camera.area}): "
            f"run={camera.run_id}, frames={camera.processed_frames}, "
            f"events={camera.event_count}, offset=+{camera.offset_s:.1f}s [{source_mode}]"
        )
    typer.echo(f"Session index: {Path(output_dir).resolve() / 'demo_session.json'}")


@app.command()
def stream(
    source: Annotated[
        str,
        typer.Option("--source", help="RTSP/HTTP stream URI or bounded local video path."),
    ],
    camera_id: Annotated[str, typer.Option("--camera-id", help="Camera id from the config.")],
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            dir_okay=False,
            help="YAML run configuration; defaults to configs/default.yaml.",
        ),
    ] = None,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            help="Named tuning preset from configs/presets (fast, balanced, or accurate).",
        ),
    ] = None,
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", min=1, help="Stop after N processed frames."),
    ] = None,
    max_duration_s: Annotated[
        float | None,
        typer.Option("--max-duration-s", min=0.1, help="Stop after S stream seconds."),
    ] = None,
    reconnect_attempts: Annotated[
        int,
        typer.Option("--reconnect-attempts", min=0, help="Reconnect retries on transient read drops."),
    ] = 3,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Exact output directory; defaults to outputs/<run_id>."),
    ] = None,
    start_time: Annotated[
        str | None,
        typer.Option(
            "--start-time",
            help="Optional ISO 8601 start time override; live streams default to current UTC.",
        ),
    ] = None,
) -> None:
    """Process a live RTSP/HTTP stream or bounded video source into events and evidence."""
    configure_logging(level="INFO", fmt="json")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Pipeline runs are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for local or production runs."
        )
    config_path = _resolve_config_path(config, "configs/default.yaml")
    try:
        preset_config = _load_preset_by_name(preset) if preset is not None else None
        loaded = load_config(config_path, preset=preset_config)
        configure_logging(
            level=loaded.config.logging.level,
            fmt=loaded.config.logging.format,
        )
        report = run_stream(
            source=source,
            camera_id=camera_id,
            loaded_config=loaded,
            output_dir=output_dir,
            max_frames=max_frames,
            max_duration_s=max_duration_s,
            reconnect_attempts=reconnect_attempts,
            start_time=start_time,
        )
    except (
        ConfigError,
        VideoError,
        PerceptionError,
        ValueError,
        OSError,
        RuntimeError,
    ) as exc:
        logger.error("stream failed", extra={"context": {"error": str(exc)}})
        _fail(str(exc))
    result = report.result
    typer.echo(
        f"Stream {result.run_id} completed: {result.processed_frames} frames in "
        f"{report.elapsed_s:.2f}s ({report.processing_fps:.2f} FPS)"
    )
    typer.echo(f"Events: {result.event_count}")
    typer.echo(f"Output: {result.output_dir}")


@app.command()
def bench(
    video: Annotated[
        Path,
        typer.Option("--video", exists=True, dir_okay=False, readable=True, help="Recorded video."),
    ],
    presets: Annotated[
        str,
        typer.Option(
            "--presets",
            help="Comma-separated preset names from configs/presets.",
        ),
    ] = "fast,balanced,accurate",
    devices: Annotated[
        str,
        typer.Option(
            "--devices",
            help=(
                "Comma-separated device overrides such as cpu,cuda. Each preset runs once per "
                "device so the report can compare CPU and GPU FPS; empty keeps preset devices."
            ),
        ),
    ] = "",
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            dir_okay=False,
            help="Base YAML configuration; defaults to configs/default.yaml.",
        ),
    ] = None,
    coco_gt: Annotated[
        Path | None,
        typer.Option(
            "--coco-gt",
            exists=True,
            dir_okay=False,
            readable=True,
            help="COCO person detection ground truth (also used for phone metrics if no --phone-gt).",
        ),
    ] = None,
    mot_gt: Annotated[
        Path | None,
        typer.Option(
            "--mot-gt",
            exists=True,
            dir_okay=False,
            readable=True,
            help="MOT gt.txt person tracking ground truth.",
        ),
    ] = None,
    phone_gt: Annotated[
        Path | None,
        typer.Option(
            "--phone-gt",
            exists=True,
            dir_okay=False,
            readable=True,
            help="COCO phone ground truth; may contain only a cell-phone category.",
        ),
    ] = None,
    phone_classes: Annotated[
        str,
        typer.Option(
            "--phone-classes",
            help="Comma-separated detector class names treated as phones.",
        ),
    ] = "cell phone,phone",
    out: Annotated[
        Path,
        typer.Option("--out", help="Markdown benchmark report path."),
    ] = Path("reports/bench.md"),
    max_frames: Annotated[
        int | None,
        typer.Option("--max-frames", min=1, help="Optional limit on processed frames."),
    ] = None,
    score_threshold: Annotated[
        float,
        typer.Option("--score-threshold", min=0.0, max=1.0),
    ] = 0.25,
    match_iou: Annotated[
        float,
        typer.Option("--match-iou", min=0.01, max=1.0),
    ] = 0.5,
    mot_class: Annotated[
        int,
        typer.Option("--mot-class", min=0),
    ] = 1,
    mot_min_visibility: Annotated[
        float,
        typer.Option("--mot-min-visibility", min=0.0, max=1.0),
    ] = 0.0,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="Override the configured log level."),
    ] = None,
) -> None:
    """Benchmark named presets on one clip and write reports/bench.md."""
    configure_logging(level=log_level or "INFO", fmt="json")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Benchmark runs write artifacts and reports and are disabled in public "
            "demonstration mode. Set LUMEN_DEMO_MODE=normal for local benchmarks."
        )
    names = [name.strip() for name in presets.split(",") if name.strip()]
    if not names:
        _fail("At least one preset name is required.")
    if len(names) != len(set(names)):
        _fail("Preset names must be unique.")
    device_names = tuple(name.strip() for name in devices.split(",") if name.strip())
    phone_class_names = frozenset(
        name.strip() for name in phone_classes.split(",") if name.strip()
    )
    if not phone_class_names:
        _fail("At least one phone class name is required.")
    config_path = _resolve_config_path(config, "configs/default.yaml")
    try:
        preset_configs = {name: _load_preset_by_name(name) for name in names}
        loaded = load_config(config_path)
        result = run_bench(
            video_path=video,
            base=loaded,
            presets=preset_configs,
            coco_gt=coco_gt,
            mot_gt=mot_gt,
            phone_gt=phone_gt,
            score_threshold=score_threshold,
            match_iou=match_iou,
            mot_class=mot_class,
            mot_min_visibility=mot_min_visibility,
            phone_classes=phone_class_names,
            max_frames=max_frames,
            devices=device_names,
        )
        report_path = write_bench_report(result, out)
    except (
        ConfigError,
        VideoError,
        PerceptionError,
        EvalError,
        ValueError,
        OSError,
        RuntimeError,
    ) as exc:
        _fail(str(exc))
    for item in result.results:
        typer.echo(
            f"{item.preset}: {item.runtime.processed_frames} frames, "
            f"{item.runtime.processing_fps or 0.0:.2f} FPS, device {item.manifest.device}"
        )
    typer.echo(f"Report: {report_path}")


@app.command()
def purge(
    older_than_days: Annotated[int, typer.Option("--older-than-days", min=0)] = 30,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report without deleting.")] = False,
    reconcile_only: Annotated[
        bool,
        typer.Option(
            "--reconcile-only",
            help="Retry pending or failed evidence deletions from the outbox without purging new events.",
        ),
    ] = False,
    run_id: Annotated[str | None, typer.Option(help="Limit outbox reconciliation to this run.")] = None,
) -> None:
    """Delete old events and evidence files, and write an audit summary."""
    settings = _load_settings()
    if run_id is not None and not reconcile_only:
        _fail("--run-id requires --reconcile-only. To purge a fake run, use purge-workflow-test.")
    if run_id is not None and dry_run:
        _fail("Outbox reconciliation writes changes and cannot be run with --dry-run.")
    if settings.is_public_demo:
        _fail(
            "Repository purge is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal to manage operational storage."
        )
    try:
        repository = Repository.from_url(settings.effective_database_url)
    except StorageError as exc:
        _fail(str(exc))
    if reconcile_only:
        try:
            repository.initialize()
            reconciled = (
                repository.reconcile_evidence_deletions()
                if run_id is None
                else repository.reconcile_evidence_deletions(run_id=run_id, limit=None)
            )
        except (StorageError, ValueError, OSError) as exc:
            _fail(str(exc))
        finally:
            repository.dispose()
        typer.echo(
            f"Reconciled {reconciled.processed} outbox item(s): "
            f"deleted={reconciled.deleted}, missing={reconciled.missing_files}, "
            f"failed={reconciled.failed}, skipped_referenced={reconciled.skipped_referenced}"
        )
        if run_id is not None and (
            reconciled.failed or reconciled.skipped_referenced or reconciled.skipped_unsafe
        ):
            raise typer.Exit(code=1)
        return
    try:
        repository.initialize()
        result = repository.purge(older_than_days, dry_run=dry_run, actor="local")
    except (StorageError, ValueError, OSError) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()
    prefix = "Would delete" if result.dry_run else "Deleted"
    typer.echo(
        f"{prefix} {result.events} event(s), {result.clips} clip(s), "
        f"{result.keyframes} keyframe(s)"
    )
    if result.missing_files:
        typer.echo(f"Missing files: {result.missing_files}")
    if result.unsafe_paths:
        typer.echo(f"Skipped unsafe paths: {result.unsafe_paths}")
    typer.echo(f"Cutoff: {result.cutoff.isoformat()}")
    if result.dry_run:
        typer.echo("Dry run only; no database rows or files were changed.")
    else:
        typer.echo("Audit summary written.")


@app.command("purge-workflow-test")
def purge_workflow_test(
    run_id: Annotated[str, typer.Argument(help="Exact fake-backend run ID.")],
    camera_id: Annotated[str, typer.Option(help="Expected camera ID.")],
    started_at: Annotated[str, typer.Option(help="Expected ISO 8601 start time, to the second.")],
    apply: Annotated[bool, typer.Option("--apply", help="Apply the verified purge. Defaults to preview.")] = False,
) -> None:
    """Purge one verified fake-backend recording and its exclusively owned files."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Repository purge is disabled in public demonstration mode.")
    try:
        repository = Repository.from_url(settings.effective_database_url, read_only=not apply)
        try:
            result = repository.purge_workflow_test(
                run_id, camera_id=camera_id, started_at=datetime.fromisoformat(started_at),
                output_dir=settings.output_dir, apply=apply,
            )
        finally:
            repository.dispose()
    except (StorageError, ValueError, OSError) as exc:
        _fail(str(exc))
    action = "Purged" if apply else "Would purge"
    typer.echo(f"{action} {run_id}: {result.events} event(s), {result.clips} clip record(s).")
    for path in result.files:
        typer.echo(f"  {path}")
    if result.shared_source:
        typer.echo("Source retained because another run references it.")
    if result.reconciliation is not None:
        report = result.reconciliation
        typer.echo(f"Outbox: {report.deleted} deleted, {report.missing_files} already absent.")
        if report.failed or report.skipped_referenced or report.skipped_unsafe:
            _fail(f"Outbox could not delete every file. Inspect entries for {run_id}.")


@app.command("purge-run-artifacts")
def purge_run_artifacts(
    older_than_days: Annotated[int, typer.Option("--older-than-days", min=0)] = 30,
    apply: Annotated[
        bool, typer.Option("--apply/--dry-run", help="Delete listed files or preview them.")
    ] = False,
) -> None:
    """Preview or remove annotated videos and JSONL exports from old runs."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Repository purge is disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal to manage operational storage."
        )
    try:
        repository = Repository.from_url(settings.effective_database_url, read_only=not apply)
    except StorageError as exc:
        _fail(str(exc))
    try:
        result = repository.purge_run_artifacts(older_than_days, dry_run=not apply)
    except (StorageError, ValueError, OSError) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()

    prefix = "Deleted" if apply else "Would delete"
    typer.echo(f"{prefix} {len(result.files)} run artifact(s).")
    for path in result.files:
        typer.echo(f"  {path}")
    for message in result.skipped:
        typer.echo(f"Skipped {message}", err=True)
    for message in result.errors:
        typer.echo(f"Error: {message}", err=True)
    typer.echo(f"Cutoff: {result.cutoff.isoformat()}")
    if result.errors:
        raise typer.Exit(code=1)


eval_app = typer.Typer(
    name="eval",
    help="Offline evaluation reports and review-based precision.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")


@eval_app.command("report")
def eval_report(
    run_dir: Annotated[
        Path,
        typer.Option(
            "--run-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Completed run directory containing manifest.json.",
        ),
    ],
    coco_gt: Annotated[
        Path | None,
        typer.Option(
            "--coco-gt",
            exists=True,
            dir_okay=False,
            readable=True,
            help="COCO detection ground-truth JSON.",
        ),
    ] = None,
    mot_gt: Annotated[
        Path | None,
        typer.Option(
            "--mot-gt",
            exists=True,
            dir_okay=False,
            readable=True,
            help="MOT gt.txt tracking ground truth.",
        ),
    ] = None,
    events_gt: Annotated[
        Path | None,
        typer.Option(
            "--events-gt",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Lumen event annotation JSON.",
        ),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Markdown report path."),
    ] = Path("reports/eval_report.md"),
    score_threshold: Annotated[
        float,
        typer.Option("--score-threshold", min=0.0, max=1.0),
    ] = 0.25,
    match_iou: Annotated[
        float,
        typer.Option("--match-iou", min=0.01, max=1.0),
    ] = 0.5,
    event_iou: Annotated[
        float,
        typer.Option("--event-iou", min=0.0, max=1.0),
    ] = 0.3,
    mot_class: Annotated[
        int,
        typer.Option("--mot-class", min=0),
    ] = 1,
    mot_min_visibility: Annotated[
        float,
        typer.Option("--mot-min-visibility", min=0.0, max=1.0),
    ] = 0.0,
    include_reviews: Annotated[
        bool,
        typer.Option(
            "--include-reviews",
            help="Include confirmed/dismissed review precision for this run.",
        ),
    ] = False,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Override the configured database URL."),
    ] = None,
) -> None:
    """Evaluate one completed run and write a Markdown report."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Evaluation reports write files and are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for offline evaluation."
        )
    repository: Repository | None = None
    try:
        if include_reviews:
            repository = Repository.from_url(
                database_url or settings.effective_database_url
            )
            repository.initialize()
        result = evaluate_run(
            run_dir,
            coco_gt=coco_gt,
            mot_gt=mot_gt,
            events_gt=events_gt,
            score_threshold=score_threshold,
            match_iou=match_iou,
            event_iou=event_iou,
            mot_class=mot_class,
            mot_min_visibility=mot_min_visibility,
            repository=repository,
            include_reviews=include_reviews,
        )
        report_path = write_report(result, out)
    except (EvalError, StorageError, ValueError, OSError) as exc:
        _fail(str(exc))
    finally:
        if repository is not None:
            repository.dispose()

    typer.echo(f"Run: {result.manifest.run_id}")
    typer.echo(f"Detection: {'evaluated' if result.detection else 'not evaluated'}")
    typer.echo(f"Tracking: {'evaluated' if result.tracking else 'not evaluated'}")
    typer.echo(f"Events: {'evaluated' if result.events else 'not evaluated'}")
    typer.echo(f"Reviews: {'included' if result.reviews else 'not included'}")
    typer.echo(f"Report: {report_path}")


@eval_app.command("pick-and-place")
def eval_pick_and_place(
    observations: Annotated[Path, typer.Option("--observations", exists=True, dir_okay=False)],
    labels: Annotated[Path, typer.Option("--labels", exists=True, dir_okay=False)],
    min_iou: Annotated[float, typer.Option("--min-iou", min=0.0, max=1.0)] = 0.30,
) -> None:
    """Score pick-and-place replay intervals from local observation and label files."""
    try:
        report = evaluate_pick_and_place(observations, labels, min_iou)
    except (OSError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(report, indent=2))


@eval_app.command("track-component")
def eval_track_component(
    video: Annotated[Path, typer.Option("--video", exists=True, dir_okay=False)],
    weights: Annotated[Path, typer.Option("--weights", exists=True, dir_okay=False)],
    bbox: Annotated[tuple[int, int, int, int], typer.Option("--bbox", help="Native X1 Y1 X2 Y2.")],
    start: Annotated[float, typer.Option("--start", min=0)],
    end: Annotated[float, typer.Option("--end", min=0)],
    fps: Annotated[float, typer.Option("--fps", min=0)] = 10.0,
    device: Annotated[
        str, typer.Option("--device", help="Inference device, such as 0 or cpu.")
    ] = "",
    pose_weights: Annotated[
        Path | None, typer.Option("--pose-weights", exists=True, dir_okay=False)
    ] = None,
    outline: Annotated[
        bool, typer.Option("--outline", help="Include each tracked mask outline.")
    ] = False,
    foreground: Annotated[
        tuple[int, int] | None, typer.Option("--foreground", help="Native X Y inside the part.")
    ] = None,
    background: Annotated[
        tuple[int, int] | None, typer.Option("--background", help="Native X Y outside the part.")
    ] = None,
) -> None:
    """Track one component from a box prompt using a local SAM 2 checkpoint."""
    try:
        frames = track_component(
            video,
            weights,
            bbox,
            start_s=start,
            end_s=end,
            fps=fps,
            device=device,
            pose_weights=pose_weights,
            include_outline=outline,
            foreground=foreground,
            background=background,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(frames, indent=2))


@eval_app.command("track-panel")
def eval_track_panel(
    video: Annotated[Path, typer.Option("--video", exists=True, dir_okay=False)],
    weights: Annotated[Path, typer.Option("--weights", exists=True, dir_okay=False)],
    pose_weights: Annotated[Path, typer.Option("--pose-weights", exists=True, dir_okay=False)],
    source: Annotated[
        tuple[int, int, int, int],
        typer.Option("--source", help="Native source region X1 Y1 X2 Y2."),
    ],
    start: Annotated[float, typer.Option("--start", min=0)],
    end: Annotated[float, typer.Option("--end", min=0)],
    fps: Annotated[float, typer.Option("--fps", min=0)] = 10.0,
    device: Annotated[str, typer.Option("--device")] = "",
    confidence: Annotated[float, typer.Option("--confidence", min=0, max=1)] = 0.25,
    outline: Annotated[
        bool, typer.Option("--outline", help="Include detected panel outlines.")
    ] = False,
) -> None:
    """Track one detected panel from a workstation source region without a box prompt."""
    try:
        frames = track_detected_panel(
            video,
            weights,
            pose_weights,
            source,
            start_s=start,
            end_s=end,
            fps=fps,
            device=device,
            confidence=confidence,
            include_outline=outline,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(frames, indent=2))


@eval_app.command("detect-pick-and-place")
def eval_detect_pick_and_place(
    track: Annotated[Path, typer.Option("--track", exists=True, dir_okay=False)],
    destination: Annotated[
        tuple[int, int, int, int], typer.Option("--destination", help="Native X1 Y1 X2 Y2.")
    ],
    labels: Annotated[Path | None, typer.Option("--labels", exists=True, dir_okay=False)] = None,
    min_iou: Annotated[float, typer.Option("--min-iou", min=0.0, max=1.0)] = 0.30,
    absolute_release: Annotated[
        bool,
        typer.Option("--absolute-release", help="Use the original fixed wrist-distance cutoff."),
    ] = False,
) -> None:
    """Detect one transfer from a component track with wrist distances."""
    try:
        report = evaluate_component_track(
            track,
            destination,
            labels,
            min_iou,
            absolute_release=absolute_release,
        )
    except (OSError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps(report, indent=2))


@eval_app.command("work-pauses")
def eval_work_pauses(
    video: Annotated[Path, typer.Option("--video", exists=True, dir_okay=False)],
    config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    pose_weights: Annotated[Path, typer.Option("--pose-weights", exists=True, dir_okay=False)],
    start: Annotated[float, typer.Option("--start", min=0)],
    end: Annotated[float, typer.Option("--end", min=0)],
    fps: Annotated[float, typer.Option("--fps", min=4)] = 6.0,
    device: Annotated[str, typer.Option("--device")] = "",
    labels: Annotated[Path | None, typer.Option("--labels", exists=True, dir_okay=False)] = None,
    report_path: Annotated[Path | None, typer.Option("--report", dir_okay=False)] = None,
    review_video: Annotated[Path | None, typer.Option("--review-video", dir_okay=False)] = None,
    review_dir: Annotated[Path | None, typer.Option("--review-dir", file_okay=False)] = None,
) -> None:
    """Detect and review visible work pauses at one fixed assembly workstation."""
    try:
        if review_video is not None and review_video.suffix.lower() != ".mp4":
            raise ValueError("the review video path must end in .mp4")
        outputs = [path.resolve() for path in (report_path, review_video) if path is not None]
        inputs = [path.resolve() for path in (video, config, pose_weights, labels) if path is not None]
        if len(set(outputs)) != len(outputs) or set(outputs).intersection(inputs):
            raise ValueError("output paths must be distinct from each other and all inputs")
        settings = BenchPauseConfig.model_validate_json(config.read_text(encoding="utf-8-sig"))
        reference = (
            BenchPauseLabels.model_validate_json(labels.read_text(encoding="utf-8-sig"))
            if labels is not None
            else None
        )
        started_at = utcnow()
        report = replay_bench_pauses(
            video, settings, pose_weights,
            start_s=start, end_s=end, fps=fps, device=device, labels=reference,
        )
        if review_video is not None:
            render_work_pause_replay(video, report, review_video)
        if review_dir is not None:
            report["review"] = save_work_pause_review(
                video, config, report, review_dir,
                pose_weights=pose_weights, device=device, started_at=started_at,
            )
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (ImportError, OSError, RuntimeError, StorageError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))


@eval_app.command("reviews")
def eval_reviews(
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Restrict precision to one run."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional Markdown output path."),
    ] = None,
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Override the configured database URL."),
    ] = None,
) -> None:
    """Show per-rule precision from confirmed and dismissed reviews."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail(
            "Evaluation review metrics are disabled in public demonstration mode. "
            "Set LUMEN_DEMO_MODE=normal for offline evaluation."
        )
    repository: Repository | None = None
    try:
        repository = Repository.from_url(
            database_url or settings.effective_database_url
        )
        repository.initialize()
        result = evaluate_reviews(repository, run_id=run_id)
    except (StorageError, ValueError, OSError) as exc:
        _fail(str(exc))
    finally:
        if repository is not None:
            repository.dispose()

    typer.echo(render_review_table(result))
    if out is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            text = (
                "# Review precision\n\n"
                "Precision is confirmed / (confirmed + dismissed). Pending and uncertain "
                "reviews are excluded from the denominator.\n\n"
                f"{render_review_table(result)}\n"
            )
            out.write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            _fail(str(exc))
        typer.echo(f"Report: {out}")


@app.command("train-from-reviews")
def train_from_reviews(
    model: Annotated[str, typer.Option("--model", help="phone, ppe, or person.")],
    job: Annotated[
        Path | None, typer.Option("--job", help="Job folder. Set by the dashboard."),
    ] = None,
) -> None:
    """Train one model from reviewed events and compare it with the current one."""
    from lumen.dashboard.model_training import run_job
    from lumen.eval.review_learning import RECIPES

    if model not in RECIPES:
        _fail(f"--model must be one of: {', '.join(RECIPES)}")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Training is disabled in public demonstration mode.")
    repository = Repository.from_url(settings.effective_database_url)
    try:
        repository.initialize()
        result = run_job(repository, model, job)
    except (ConfigError, StorageError, ValueError, OSError, RuntimeError) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()
    typer.echo(result.step)


@app.command("compare-models")
def compare_models(
    model: Annotated[str, typer.Option("--model", help="phone, ppe, or person.")],
    candidate: Annotated[
        str | None,
        typer.Option("--candidate", help="File name in the models folder. Without it, only the current model."),
    ] = None,
    runtime: Annotated[bool, typer.Option(help="Also measure speed and graphics memory.")] = True,
    event_labels: Annotated[
        Path | None, typer.Option("--event-labels", help="Event label file for two runs of one recording."),
    ] = None,
    current_run: Annotated[Path | None, typer.Option("--current-run", help="Run folder, current model.")] = None,
    candidate_run: Annotated[Path | None, typer.Option("--candidate-run", help="Run folder, new model.")] = None,
    labelled: Annotated[
        list[str] | None,
        typer.Option("--labelled", help="Completely labelled seconds, such as 0-600. Can be repeated."),
    ] = None,
) -> None:
    """Compare a model with the one in use on the same test images. It never switches a model."""
    from lumen.dashboard.model_comparison import EventInputs, run_comparison
    from lumen.eval.review_learning import RECIPES

    if model not in RECIPES:
        _fail(f"--model must be one of: {', '.join(RECIPES)}")
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Comparing models is disabled in public demonstration mode.")
    repository = Repository.from_url(settings.effective_database_url)
    try:
        repository.initialize()
        events = None
        if event_labels is not None:
            if current_run is None or candidate_run is None:
                _fail("--event-labels needs --current-run and --candidate-run.")
            events = EventInputs.parse(event_labels, current_run, candidate_run, labelled or [])
        result = run_comparison(
            repository, model, candidate, runtime=runtime, events=events,
            progress=lambda step, share: typer.echo(f"{share:4.0%}  {step}"),
        )
    except (ConfigError, StorageError, ValueError, OSError, RuntimeError) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()
    typer.echo(f"{result.comparison_id}: {result.decision.reason}")
    typer.echo("Open Train Models to see it. No model was switched.")


@app.command("shadow-models")
def shadow_models(
    model: Annotated[str, typer.Option("--model", help="phone, ppe, or person.")],
    candidate: Annotated[str, typer.Option("--candidate", help="File name in the models folder.")],
    run: Annotated[
        list[str] | None, typer.Option("--run", help="A finished recording. Can be repeated. Default: the newest."),
    ] = None,
    start: Annotated[float, typer.Option("--start", min=0, help="First second of each recording.")] = 0.0,
    seconds: Annotated[float, typer.Option("--seconds", min=1, max=3600, help="Length of the stretch.")] = 120.0,
    recordings: Annotated[int, typer.Option("--recordings", min=1, max=20, help="Most recordings to use.")] = 3,
    gpu_mb: Annotated[int, typer.Option("--gpu-mb", min=64, help="Most graphics memory for the models.")] = 1000,
    memory_mb: Annotated[int, typer.Option("--memory-mb", min=512, help="Most memory for the process.")] = 4000,
    frame_ms: Annotated[float, typer.Option("--frame-ms", min=1, help="Slowest allowed time for a picture.")] = 500.0,
    timeout: Annotated[float, typer.Option("--timeout", min=1, help="Most seconds for everything.")] = 1800.0,
) -> None:
    """Show where another model would differ on finished recordings. It has the lowest rank and changes nothing."""
    from lumen.cli_auth import _cli_actor
    from lumen.dashboard.shadow_evaluation import run_shadow, summary_lines
    from lumen.eval.shadow import Budget

    settings = _load_settings()
    repository = Repository.from_url(settings.effective_database_url)
    try:
        repository.initialize()
        result = run_shadow(
            _cli_actor(), repository, model, candidate, run,
            budget=Budget(
                start_s=start, seconds=seconds, recordings=recordings, gpu_mb=gpu_mb, memory_mb=memory_mb,
                frame_ms=frame_ms, timeout_s=timeout,
            ),
            progress=lambda step, share: typer.echo(f"{share:4.0%}  {step}"),
        )
    except (ConfigError, StorageError, ValueError, OSError, RuntimeError) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()
    for line in summary_lines(result):
        typer.echo(line)


@app.command("report-worker")
def report_worker_command(
    once: Annotated[bool, typer.Option("--once", help="Do one round and end.")] = False,
    every: Annotated[float, typer.Option("--every", min=5, max=3600, help="Seconds between two rounds.")] = 60.0,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would happen. Makes and sends nothing.")] = False,
    at: Annotated[
        str | None, typer.Option("--at", help="With --dry-run: the time to act as if, such as 2026-11-03T02:00 (UTC)."),
    ] = None,
) -> None:
    """Make scheduled reports when they are due. See docs/REPORT_SCHEDULES.md."""
    from datetime import UTC
    from time import sleep

    from lumen.cli_auth import _open_auth_service
    from lumen.dashboard import report_worker

    if at is not None and not dry_run:
        _fail("--at only works with --dry-run.")
    settings = _load_settings()
    if not dry_run and (not settings.report_schedules or settings.is_public_demo):
        _fail("Report schedules are off. Set LUMEN_REPORT_SCHEDULES=true.")
    repository = Repository.from_url(settings.effective_database_url)
    database, auth = _open_auth_service(settings)
    try:
        repository.initialize()
        if dry_run:
            moment = datetime.fromisoformat(at) if at else datetime.now(UTC)
            moment = moment.astimezone(UTC) if moment.tzinfo else moment.replace(tzinfo=UTC)
            for line in report_worker.dry_run(repository, auth, settings, moment)[1]:
                typer.echo(line)
            return
        worker = report_worker.Worker(repository, auth, settings)
        while True:
            try:
                result = worker.tick()
            except (StorageError, sqlite3.OperationalError):
                if once:
                    raise
                # Somebody else holds the file for a moment. Nothing is lost, so the next round does it.
                typer.echo("The database is busy. Trying again on the next round.")
                sleep(every)
                continue
            if once or result.planned or result.results or result.removed:
                typer.echo(f"{datetime.now():%Y-%m-%d %H:%M} {' '.join(result.lines())}")
            if once:
                return
            sleep(every)
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    except (ConfigError, StorageError, ValueError, OSError, sqlite3.Error) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()
        database.dispose()


@app.command("label-recording")
def label_recording_command(
    run: Annotated[str, typer.Option("--run", help="The finished recording that was labelled.")],
    model: Annotated[str, typer.Option("--model", help="phone, ppe, or person.")],
    event_labels: Annotated[
        Path, typer.Option("--event-labels", exists=True, dir_okay=False, help="Event label file of this recording."),
    ],
    labelled: Annotated[
        list[str], typer.Option("--labelled", help="Completely labelled seconds, such as 0-600. Can be repeated."),
    ],
    by_chance: Annotated[
        bool, typer.Option("--by-chance/--picked", help="Whether the recording was chosen by chance or a fixed plan."),
    ] = False,
) -> None:
    """Count a labelled recording for model drift. Only recordings chosen by chance can show a change in quality."""
    from lumen.cli_auth import _cli_actor
    from lumen.dashboard.model_drift import authorized_drift_reader
    from lumen.eval.annotations import load_event_annotations
    from lumen.eval.errors import EvalError
    from lumen.eval.review_learning import RECIPES

    if model not in RECIPES:
        _fail(f"--model must be one of: {', '.join(RECIPES)}")
    settings = _load_settings()
    repository = Repository.from_url(settings.effective_database_url)
    try:
        repository.initialize()
        stretches = [tuple(float(part) for part in text.split("-")) for text in labelled]
        if any(len(item) != 2 for item in stretches):
            _fail("--labelled needs seconds such as 0-600.")
        result = authorized_drift_reader(_cli_actor(), repository).add_labels(
            run, model, load_event_annotations(event_labels), stretches, by_chance=by_chance)
    except (ConfigError, StorageError, EvalError, ValueError, OSError, PermissionError) as exc:
        _fail(str(exc))
    finally:
        repository.dispose()
    typer.echo(f"{result.found} found, {result.missed} missed, {result.false} false in {result.hours:.2f} labelled hours.")
    if not by_chance:
        typer.echo("It was picked, not chosen by chance, so it does not count for a change in quality.")


@data_app.command("export-reviews")
def data_export_reviews(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="New folder. Defaults to review-training/ in the output folder."),
    ] = None,
    database_url: Annotated[
        str | None, typer.Option("--database-url", help="Override the configured database URL."),
    ] = None,
) -> None:
    """Turn reviewed events into labelled training images on this computer."""
    settings = _load_settings()
    if settings.is_public_demo:
        _fail("Review exports are disabled in public demonstration mode.")
    repository: Repository | None = None
    try:
        repository = Repository.from_url(database_url or settings.effective_database_url)
        repository.initialize()
        output = settings.effective_output_dir
        result = export_for_training(
            repository, out or new_export_dir(output),
            sides=read_sides(output / "review-training/split.json"),
            base=settings.data_root / "external/review_base", cache=output / "model-comparisons",
        )
    except (StorageError, ValueError, OSError) as exc:
        _fail(str(exc))
    finally:
        if repository is not None:
            repository.dispose()
    typer.echo(result.summary())


if __name__ == "__main__":
    app()
