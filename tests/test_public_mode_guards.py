"""Regression tests for public-mode guards on direct Python entrypoints."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from lumen.config import (
    ConfigError,
    get_settings,
    load_config,
    load_preset,
    public_demo_seed_scope,
)
from lumen.context.draw import draw_zones_interactive
from lumen.context.zones import ZoneError
from lumen.dashboard.upload_runner import execute_uploaded_run
from lumen.demo import DEFAULT_DEMO_MANIFEST, DemoError, run_demo, seed_demo_manifest
from lumen.demo.public import PUBLIC_DEMO_CAMERA_COUNT, ensure_public_demo
from lumen.eval import EvalError, evaluate_run, write_report
from lumen.eval.bench import run_bench, write_bench_report
from lumen.ingestion.stream import StreamRunSpec, run_multi_stream, run_stream
from lumen.pipeline.run import run_ingestion
from lumen.storage import Repository
from tests.helpers import UTC_START, make_manifest

ROOT = Path(__file__).resolve().parents[1]


def _configure_public_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str | None = "public",
) -> Path:
    operational_db = tmp_path / "operational.db"
    if mode is None:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DEMO_MODE", mode)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{operational_db.as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    return operational_db


@pytest.mark.parametrize("mode", ["public", None])
def test_direct_pipeline_entrypoints_refuse_public_and_missing_modes(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
) -> None:
    operational_db = _configure_public_env(tmp_path, monkeypatch, mode=mode)
    loaded = load_config(config_path)
    out_dir = tmp_path / "forbidden_run"
    bench_report = tmp_path / "reports" / "bench.md"
    eval_report_path = tmp_path / "reports" / "eval.md"
    zones_path = tmp_path / "zones.yaml"

    try:
        with pytest.raises(ConfigError, match="public demonstration mode"):
            run_ingestion(
                video_path=synthetic_video,
                camera_id="cam01",
                loaded_config=loaded,
                output_dir=out_dir,
                max_frames=2,
                probe_container=False,
            )

        with pytest.raises(DemoError, match="public demonstration mode"):
            run_demo(
                config_path=ROOT / "configs" / "demo.yaml",
                output_dir=tmp_path / "demo_direct",
            )

        with pytest.raises(ConfigError, match="public demonstration mode"):
            run_stream(
                source="rtsp://127.0.0.1/should-not-connect",
                camera_id="cam01",
                loaded_config=loaded,
                output_dir=out_dir,
            )

        with pytest.raises(ConfigError, match="public demonstration mode"):
            run_multi_stream(
                [StreamRunSpec(source="rtsp://127.0.0.1/s1", camera_id="cam01", loaded_config=loaded)]
            )

        with pytest.raises(DemoError, match="public demonstration mode"):
            seed_demo_manifest(
                manifest_path=ROOT / DEFAULT_DEMO_MANIFEST,
                output_dir=tmp_path / "seed_direct",
                force_synthetic=True,
            )

        preset = load_preset(ROOT / "configs" / "presets" / "fast.yaml")
        with pytest.raises(EvalError, match="public demonstration mode"):
            run_bench(
                video_path=synthetic_video,
                base=loaded,
                presets={"fast": preset},
                max_frames=2,
            )

        with pytest.raises(EvalError, match="public demonstration mode"):
            write_bench_report(AnyObject(), bench_report)  # type: ignore[arg-type]

        with pytest.raises(ZoneError, match="public demonstration mode"):
            draw_zones_interactive(
                video_path=synthetic_video,
                camera_id="cam01",
                out_path=zones_path,
            )

        repo = Repository.from_url(f"sqlite:///{operational_db.as_posix()}")
        try:
            with pytest.raises(ConfigError, match="public demonstration mode"):
                execute_uploaded_run(
                    video_path=synthetic_video,
                    loaded_config=loaded,
                    repository=repo,
                    output_dir=out_dir,
                    use_fake_backend=True,
                )

            run_dir = tmp_path / "completed_run"
            run_dir.mkdir()
            manifest = make_manifest().model_copy(
                update={"finished_at": UTC_START + timedelta(seconds=5)}
            )
            (run_dir / "manifest.json").write_text(
                manifest.model_dump_json(), encoding="utf-8"
            )
            with pytest.raises(EvalError, match="read-only repository"):
                evaluate_run(
                    run_dir,
                    repository=repo,
                    include_reviews=True,
                )

            eval_res = evaluate_run(run_dir)
            with pytest.raises(EvalError, match="public demonstration mode"):
                write_report(eval_res, eval_report_path)
        finally:
            repo.dispose()
    finally:
        get_settings.cache_clear()

    assert not out_dir.exists()
    assert not bench_report.exists()
    assert not eval_report_path.exists()
    assert not zones_path.exists()
    assert not (tmp_path / "demo_direct").exists()
    assert not (tmp_path / "seed_direct").exists()


class AnyObject:
    """Dummy sentinel for write_bench_report guard test."""


def test_direct_pipeline_entrypoints_fail_closed_on_invalid_demo_mode(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_public_env(tmp_path, monkeypatch, mode="pub lic")
    loaded = load_config(config_path)
    try:
        with pytest.raises(ValidationError, match="LUMEN_DEMO_MODE"):
            run_ingestion(
                video_path=synthetic_video,
                camera_id="cam01",
                loaded_config=loaded,
                output_dir=tmp_path / "out",
                probe_container=False,
            )
        with pytest.raises(ValidationError, match="LUMEN_DEMO_MODE"):
            run_demo(
                config_path=ROOT / "configs" / "demo.yaml",
                output_dir=tmp_path / "demo_invalid",
            )
        with pytest.raises(ValidationError, match="LUMEN_DEMO_MODE"):
            run_stream(
                source=synthetic_video,
                camera_id="cam01",
                loaded_config=loaded,
                output_dir=tmp_path / "stream_invalid",
            )
    finally:
        get_settings.cache_clear()


def test_public_demo_seed_scope_blocks_operational_targets_and_allows_ensure_public_demo(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operational_db = _configure_public_env(tmp_path, monkeypatch, mode="public")
    settings = get_settings()
    loaded = load_config(config_path)
    outside_dir = tmp_path / "operational_run"
    try:
        with public_demo_seed_scope(settings):
            # Writing outside the isolated demo directory is still blocked.
            with pytest.raises(ConfigError, match="outside the isolated demo directory"):
                run_ingestion(
                    video_path=synthetic_video,
                    camera_id="cam01",
                    loaded_config=loaded,
                    output_dir=outside_dir,
                    probe_container=False,
                )

            # Non-synthetic or forced seeding into operational paths is blocked.
            with pytest.raises(DemoError, match="controlled synthetic initialization"):
                seed_demo_manifest(
                    manifest_path=ROOT / DEFAULT_DEMO_MANIFEST,
                    output_dir=outside_dir,
                    force_synthetic=False,
                    database_url=f"sqlite:///{operational_db.as_posix()}",
                )

            # Writing to operational repository inside scope is blocked when write_db=True.
            db_cfg = loaded.config.model_copy(
                update={"output": loaded.config.output.model_copy(update={"write_db": True})}
            )
            loaded_db = loaded
            from lumen.config import with_config

            loaded_db = with_config(loaded, db_cfg)
            op_repo = Repository.from_url(f"sqlite:///{operational_db.as_posix()}")
            try:
                with pytest.raises(ConfigError, match="isolated demo repository"):
                    run_ingestion(
                        video_path=synthetic_video,
                        camera_id="cam01",
                        loaded_config=loaded_db,
                        output_dir=settings.public_demo_paths.output_dir / "cam01",
                        repository=op_repo,
                        probe_container=False,
                    )
            finally:
                op_repo.dispose()

        # Legitimate controlled public-demo seeding workflow continues to work.
        bootstrap = ensure_public_demo(settings)
        assert bootstrap.seeded is True
        assert len(bootstrap.session.cameras) == PUBLIC_DEMO_CAMERA_COUNT
        assert not operational_db.exists()
    finally:
        get_settings.cache_clear()


def test_public_demo_seed_scope_rejects_forged_settings_targeting_active_operational_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operational_db = _configure_public_env(tmp_path, monkeypatch, mode="public")
    operational_out = tmp_path / "outputs"
    try:
        from lumen.config import Settings

        forged_db_settings = Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "custom_demo",
            demo_database_url=f"sqlite:///{operational_db.as_posix()}",
            database_url=f"sqlite:///{(tmp_path / 'decoy.db').as_posix()}",
            output_dir=tmp_path / "decoy_outputs",
        )
        with (
            pytest.raises(ConfigError, match="active operational database"),
            public_demo_seed_scope(forged_db_settings),
        ):
            pass

        forged_out_settings = Settings(
            demo_mode="public",
            demo_output_dir=operational_out / "nested_demo",
            database_url=f"sqlite:///{(tmp_path / 'decoy.db').as_posix()}",
            output_dir=tmp_path / "decoy_outputs",
        )
        with (
            pytest.raises(ConfigError, match="active LUMEN_OUTPUT_DIR"),
            public_demo_seed_scope(forged_out_settings),
        ):
            pass

        from lumen.demo.public import PublicDemoError

        with pytest.raises(PublicDemoError, match="bootstrap failed safely"):
            ensure_public_demo(forged_db_settings)
    finally:
        get_settings.cache_clear()
    assert not operational_db.exists()
    assert not operational_out.exists()


def test_public_demo_seed_scope_isolation_and_run_ingestion_hardening(
    synthetic_video: Path,
    config_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from lumen.config import current_public_demo_seed_scope
    from lumen.ingestion.stream import StreamReader

    operational_db = _configure_public_env(tmp_path, monkeypatch, mode="public")
    settings = get_settings()
    loaded = load_config(config_path)
    try:
        with pytest.raises(ConfigError, match="public demonstration mode"):
            StreamReader("rtsp://127.0.0.1:554/stream")

        with public_demo_seed_scope(settings) as outer_scope:
            assert current_public_demo_seed_scope() == outer_scope
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert pool.submit(current_public_demo_seed_scope).result() is None

            # Symlinked output directory inside demo root is rejected.
            real_sub = tmp_path / "outside_target"
            real_sub.mkdir()
            settings.public_demo_paths.output_dir.mkdir(parents=True, exist_ok=True)
            symlink_cam = settings.public_demo_paths.output_dir / "cam_symlink"
            symlink_cam.symlink_to(real_sub)
            with pytest.raises(ConfigError, match="symlink"):
                run_ingestion(
                    video_path=synthetic_video,
                    camera_id="cam01",
                    loaded_config=loaded,
                    output_dir=symlink_cam,
                    probe_container=False,
                )

            # Stream URIs are rejected even inside seed scope.
            with pytest.raises(ConfigError, match="Stream ingestion is disabled"):
                run_ingestion(
                    video_path="rtsp://127.0.0.1/live",
                    camera_id="cam01",
                    loaded_config=loaded,
                    output_dir=settings.public_demo_paths.output_dir / "cam01",
                    probe_container=False,
                )

            # Operational repository cannot be attached even when write_db=False.
            op_repo = Repository.from_url(f"sqlite:///{operational_db.as_posix()}")
            try:
                with pytest.raises(ConfigError, match="non-isolated repository"):
                    run_ingestion(
                        video_path=synthetic_video,
                        camera_id="cam01",
                        loaded_config=loaded,
                        output_dir=settings.public_demo_paths.output_dir / "cam01",
                        repository=op_repo,
                        probe_container=False,
                    )
            finally:
                op_repo.dispose()
        assert current_public_demo_seed_scope() is None
    finally:
        get_settings.cache_clear()


def test_public_demo_bootstrap_rejects_symlinked_lock_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lumen.demo.public import (
        PublicDemoError,
        _bootstrap_lock_path,
        _ensure_private_lock_dir,
    )

    _configure_public_env(tmp_path, monkeypatch, mode="public")
    settings = get_settings()
    lock_path = _bootstrap_lock_path(settings.public_demo_paths)
    os.close(_ensure_private_lock_dir(lock_path.parent))
    target_file = tmp_path / "sensitive.txt"
    target_file.write_text("do-not-touch", encoding="utf-8")
    if lock_path.exists() or lock_path.is_symlink():
        lock_path.unlink()
    lock_path.symlink_to(target_file)
    try:
        with pytest.raises(PublicDemoError, match="symlink"):
            ensure_public_demo(settings)
        assert target_file.read_text(encoding="utf-8") == "do-not-touch"
    finally:
        lock_path.unlink(missing_ok=True)
        get_settings.cache_clear()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is required")
def test_public_demo_bootstrap_rejects_non_regular_lock_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lumen.demo.public import (
        PublicDemoError,
        _bootstrap_lock_path,
        _ensure_private_lock_dir,
    )

    _configure_public_env(tmp_path, monkeypatch, mode="public")
    settings = get_settings()
    lock_path = _bootstrap_lock_path(settings.public_demo_paths)
    os.close(_ensure_private_lock_dir(lock_path.parent))
    if lock_path.exists() or lock_path.is_symlink():
        lock_path.unlink()
    os.mkfifo(lock_path)
    try:
        with pytest.raises(PublicDemoError, match="regular file"):
            ensure_public_demo(settings)
    finally:
        lock_path.unlink(missing_ok=True)
        get_settings.cache_clear()


def test_read_only_database_cannot_be_downgraded_on_repository(tmp_path: Path) -> None:
    from lumen.storage.db import Database

    db_url = f"sqlite:///{(tmp_path / 'ro.db').as_posix()}"
    init_repo = Repository.from_url(db_url)
    init_repo.initialize()
    init_repo.dispose()

    ro_db = Database(db_url, read_only=True)
    try:
        repo = Repository(ro_db, read_only=False)
        assert repo.read_only is True
    finally:
        ro_db.dispose()
