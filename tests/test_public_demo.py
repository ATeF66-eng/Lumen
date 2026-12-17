"""Isolated public-demo bootstrap, validation, and same-origin media adapter tests."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import lumen.demo.public as public_demo
from lumen.config import Settings
from lumen.dashboard.media import StreamlitMediaAdapter
from lumen.demo.public import (
    PUBLIC_DEMO_CAMERA_COUNT,
    PUBLIC_DEMO_OWNER_MARKER,
    PublicDemoError,
    ensure_public_demo,
    public_demo_is_ready,
    validate_public_demo_session,
)
from lumen.demo.scenario import DemoError
from lumen.demo.seed import (
    DEFAULT_DEMO_MANIFEST,
    DemoSeedCameraResult,
    DemoSeedSession,
    seed_demo_manifest,
)
from lumen.storage import Repository
from lumen.storage.models import RunRow
from tests.helpers import make_manifest

ROOT = Path(__file__).resolve().parents[1]


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "demo_mode": "public",
        "demo_auto_seed": True,
        "demo_output_dir": tmp_path / "demo_public",
        "database_url": f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        "output_dir": tmp_path / "operational_outputs",
    }
    base.update(overrides)
    return Settings(**base)


def _assert_seeded_dataset(settings: Settings, result: Any) -> None:
    paths = settings.public_demo_paths
    assert result.seeded is True
    assert result.output_dir == paths.output_dir
    assert result.session_path == paths.session_path
    assert paths.session_path.is_file()
    assert paths.database_path.is_file()

    session = validate_public_demo_session(
        paths.session_path,
        output_dir=paths.output_dir,
        database_url=paths.database_url,
        expected_cameras=PUBLIC_DEMO_CAMERA_COUNT,
        expected_demo_id="demo-site-v1",
    )
    assert len(session.cameras) == PUBLIC_DEMO_CAMERA_COUNT == 4
    assert {camera.camera_id for camera in session.cameras} == {
        "cam01",
        "cam02",
        "cam03",
        "cam04",
    }
    assert all(camera.used_synthetic_fallback for camera in session.cameras)
    assert all(camera.processed_frames > 0 for camera in session.cameras)
    for camera in session.cameras:
        annotated = Path(camera.output_dir) / str(camera.annotated_video)
        assert annotated.is_file()
        assert annotated.stat().st_size > 0
        assert annotated.suffix == ".mp4"

    repository = Repository.from_url(paths.database_url, read_only=True)
    try:
        runs = repository.list_runs(limit=50)
        assert len(runs) == PUBLIC_DEMO_CAMERA_COUNT
        assert {run.manifest.camera_id for run in runs} == {
            camera.camera_id for camera in session.cameras
        }
    finally:
        repository.dispose()

    assert public_demo_is_ready(settings) is True
    # Public mode never creates or opens the operational database.
    assert not Path(settings.database_url.removeprefix("sqlite:///")).exists()


def test_ensure_public_demo_seeds_four_synthetic_cameras(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    result = ensure_public_demo(settings)

    _assert_seeded_dataset(settings, result)


def test_ensure_public_demo_is_idempotent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = ensure_public_demo(settings)
    marker_before = settings.public_demo_session_path.read_text(encoding="utf-8")
    mtime_before = settings.public_demo_session_path.stat().st_mtime_ns

    second = ensure_public_demo(settings)

    assert first.seeded is True
    assert second.seeded is False
    assert second.session.seeded_at == first.session.seeded_at
    assert settings.public_demo_session_path.read_text(encoding="utf-8") == marker_before
    assert settings.public_demo_session_path.stat().st_mtime_ns == mtime_before

    repository = Repository.from_url(settings.effective_database_url, read_only=True)
    try:
        assert len(repository.list_runs(limit=50)) == PUBLIC_DEMO_CAMERA_COUNT
    finally:
        repository.dispose()


def test_concurrent_bootstrap_runs_seed_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    paths = settings.public_demo_paths
    now = datetime.now(UTC)
    cameras: list[DemoSeedCameraResult] = [
        DemoSeedCameraResult(
            camera_id=f"cam0{index + 1}",
            display_name=f"Camera {index + 1}",
            area="Demo Area",
            run_id=f"demo-run-{index + 1}",
            output_dir=str(paths.output_dir / f"cam0{index + 1}"),
            annotated_video="annotated.mp4",
            loop_length_s=25.0,
            offset_s=float(index),
            timeline_start=now,
            duration_s=25.0,
            processed_frames=1,
            event_count=0,
            used_synthetic_fallback=True,
        )
        for index in range(PUBLIC_DEMO_CAMERA_COUNT)
    ]
    session = DemoSeedSession(
        demo_id="demo-site-v1",
        title="Concurrent demo",
        manifest_path="demo/demo.yaml",
        timeline_start=now,
        loop_duration_s=25.0,
        seeded_at=now,
        database_url=paths.database_url,
        cameras=cameras,
    )
    state: dict[str, DemoSeedSession | None] = {"session": None}
    seed_calls: list[int] = []

    def fake_seed(**_: Any) -> DemoSeedSession:
        seed_calls.append(1)
        for camera in cameras:
            camera_dir = Path(camera.output_dir)
            camera_dir.mkdir(parents=True, exist_ok=True)
            (camera_dir / "annotated.mp4").write_bytes(b"video")
        time.sleep(0.2)
        state["session"] = session
        public_demo._write_session_marker(paths, session)
        return session

    monkeypatch.setattr(public_demo, "seed_demo_manifest", fake_seed)
    monkeypatch.setattr(public_demo, "_reset_public_repository", lambda *_, **__: None)
    monkeypatch.setattr(public_demo, "_validate_repository_runs", lambda *_, **__: None)
    monkeypatch.setattr(
        public_demo,
        "_existing_session_is_valid",
        lambda *_, **__: state["session"],
    )

    barrier = threading.Barrier(2)
    results: list[public_demo.PublicDemoBootstrapResult] = []
    errors: list[BaseException] = []

    def bootstrap() -> None:
        barrier.wait(timeout=10)
        try:
            results.append(ensure_public_demo(settings))
        except BaseException as exc:  # pragma: no cover - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=bootstrap) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == []
    assert len(seed_calls) == 1
    assert len(results) == 2
    assert {result.seeded for result in results} == {True, False}
    assert paths.session_path.is_file()


def test_ensure_public_demo_rebuilds_invalid_marker_without_stale_runs(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        demo_database_url=(
            f"sqlite:///{(tmp_path / 'custom-demo' / 'demo.sqlite').as_posix()}"
        ),
    )
    ensure_public_demo(settings)
    settings.public_demo_session_path.write_text("{not-json", encoding="utf-8")

    result = ensure_public_demo(settings)

    assert result.seeded is True
    repository = Repository.from_url(settings.effective_database_url, read_only=True)
    try:
        # Rebuilding an external isolated database must not accumulate stale runs.
        assert len(repository.list_runs(limit=50)) == PUBLIC_DEMO_CAMERA_COUNT
    finally:
        repository.dispose()
    assert public_demo_is_ready(settings) is True


def test_validate_public_demo_session_rejects_count_and_video_mismatches(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    result = ensure_public_demo(settings)
    session = result.session

    with pytest.raises(PublicDemoError, match="exactly 4 cameras"):
        validate_public_demo_session(
            session.model_copy(update={"cameras": session.cameras[:3]}),
            output_dir=settings.public_demo_paths.output_dir,
        )

    missing_video = session.cameras[0].model_copy(update={"annotated_video": None})
    with pytest.raises(PublicDemoError, match="missing an annotated video"):
        validate_public_demo_session(
            session.model_copy(
                update={"cameras": [missing_video, *session.cameras[1:]]}
            ),
            output_dir=settings.public_demo_paths.output_dir,
        )

    escaped = session.cameras[0].model_copy(update={"annotated_video": "../../escape.mp4"})
    with pytest.raises(PublicDemoError, match="escaped"):
        validate_public_demo_session(
            session.model_copy(update={"cameras": [escaped, *session.cameras[1:]]}),
            output_dir=settings.public_demo_paths.output_dir,
        )


def test_bootstrap_failure_is_safe_and_leaves_no_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    secret = str(tmp_path / "private" / "operational.db")

    def fail(**_: Any) -> None:
        raise RuntimeError(f"failed while touching {secret}")

    monkeypatch.setattr(public_demo, "seed_demo_manifest", fail)

    with pytest.raises(PublicDemoError) as excinfo:
        ensure_public_demo(settings)

    message = str(excinfo.value)
    assert "failed safely" in message
    assert secret not in message
    assert "operational storage was used" in message
    assert not settings.public_demo_session_path.exists()
    assert not Path(settings.database_url.removeprefix("sqlite:///")).exists()
    assert public_demo_is_ready(settings) is False


def test_public_demo_ready_is_false_outside_public_mode(tmp_path: Path) -> None:
    settings = Settings(
        demo_mode="normal",
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "outputs",
    )
    assert public_demo_is_ready(settings) is False


def test_public_demo_media_adapter_allowlists_only_demo_mp4s(tmp_path: Path) -> None:
    allowed_root = tmp_path / "demo_public"
    allowed_root.mkdir()
    allowed = allowed_root / "cam01" / "annotated.mp4"
    allowed.parent.mkdir()
    allowed.write_bytes(b"video")
    empty = allowed_root / "empty.mp4"
    empty.write_bytes(b"")
    text = allowed_root / "notes.txt"
    text.write_bytes(b"not video")
    other_mp4 = allowed_root / "cam02" / "evidence.mp4"
    other_mp4.parent.mkdir()
    other_mp4.write_bytes(b"other video")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"video")

    adapter = StreamlitMediaAdapter(
        allowed_root=allowed_root,
        allowed_files=[allowed],
    )
    assert adapter.allowed_root == allowed_root.resolve()
    assert adapter.is_allowed(allowed) is True
    assert adapter.is_allowed(empty) is False
    assert adapter.is_allowed(text) is False
    assert adapter.is_allowed(other_mp4) is False
    assert adapter.is_allowed(outside) is False
    assert adapter.is_allowed(allowed_root / "missing.mp4") is False

    root_only = StreamlitMediaAdapter(allowed_root=allowed_root)
    assert root_only.is_allowed(other_mp4) is True


def test_public_demo_media_adapter_returns_same_origin_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_root = tmp_path / "demo_public"
    clip = allowed_root / "cam01" / "annotated.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"video")
    calls: list[tuple[str, str, str]] = []

    class FakeManager:
        def add(self, path: str, mimetype: str, coordinates: str) -> str:
            calls.append((path, mimetype, coordinates))
            return "/media/registered.mp4"

    class FakeRuntime:
        media_file_mgr = FakeManager()

    monkeypatch.setattr(
        "streamlit.runtime.get_instance",
        lambda: FakeRuntime(),
    )

    adapter = StreamlitMediaAdapter(
        allowed_root=allowed_root,
        allowed_files=[clip],
    )
    url = adapter.register(clip, coordinates="lumen-public-wall-cam01-run-1")

    assert url == "media/registered.mp4"
    assert url is not None and not url.startswith("/")
    assert calls == [
        (str(clip.resolve()), "video/mp4", "lumen-public-wall-cam01-run-1"),
    ]


def test_public_demo_media_adapter_refuses_unallowlisted_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed_root = tmp_path / "demo_public"
    allowed_root.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"video")
    called = False

    class FakeManager:
        def add(self, path: str, mimetype: str, coordinates: str) -> str:
            nonlocal called
            called = True
            return "/media/should-not-happen.mp4"

    class FakeRuntime:
        media_file_mgr = FakeManager()

    monkeypatch.setattr("streamlit.runtime.get_instance", lambda: FakeRuntime())
    adapter = StreamlitMediaAdapter(allowed_root=allowed_root)

    assert adapter.register(outside, coordinates="outside") is None
    assert adapter.register(allowed_root / "missing.mp4", coordinates="missing") is None
    assert called is False


def test_session_marker_is_published_only_after_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)

    def reject(*_: Any, **__: Any) -> None:
        raise RuntimeError("post-generation validation failed")

    monkeypatch.setattr(public_demo, "_validate_repository_runs", reject)

    with pytest.raises(PublicDemoError):
        ensure_public_demo(settings)

    assert not settings.public_demo_session_path.exists()
    assert public_demo_is_ready(settings) is False


@pytest.mark.parametrize(
    "unsafe_dir",
    [Path("/tmp"), Path("/var"), Path("/usr"), ROOT, Path.home()],
)
def test_shared_or_protected_dir_deletion_is_blocked_at_all_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_dir: Path,
) -> None:
    canary = tmp_path / "keep_me.txt"
    canary.write_text("do not delete", encoding="utf-8")

    # Layer 1: Settings / public_demo_paths rejects the path.
    with pytest.raises(ValueError):
        _settings(tmp_path, demo_output_dir=unsafe_dir)

    # Layer 2: Even if Settings validation is bypassed, ensure_public_demo fails closed.
    bypassed = Settings.model_construct(
        demo_mode="public",
        demo_auto_seed=True,
        demo_output_dir=unsafe_dir,
        demo_database_url=f"sqlite:///{(tmp_path / 'isolated.db').as_posix()}",
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "operational_outputs",
    )
    monkeypatch.setattr(
        Settings,
        "public_demo_paths",
        property(
            lambda self: public_demo.PublicDemoPaths(
                output_dir=unsafe_dir.resolve(),
                database_url=f"sqlite:///{(tmp_path / 'isolated.db').as_posix()}",
                database_path=(tmp_path / "isolated.db").resolve(),
                session_path=unsafe_dir.resolve() / "demo_session.json",
            )
        ),
    )
    with pytest.raises(PublicDemoError):
        ensure_public_demo(bypassed)

    # Layer 3: Direct seed_demo_manifest(..., force=True) also refuses unsafe directories.
    with pytest.raises(DemoError, match="refusing demo seed output"):
        seed_demo_manifest(
            manifest_path=ROOT / DEFAULT_DEMO_MANIFEST,
            output_dir=unsafe_dir,
            force=True,
            force_synthetic=True,
            database_url=f"sqlite:///{(tmp_path / 'seed_direct.db').as_posix()}",
        )

    assert canary.read_text(encoding="utf-8") == "do not delete"


def test_unowned_nonempty_output_dir_fails_closed_and_preserves_files(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    demo_dir = settings.public_demo_paths.output_dir
    demo_dir.mkdir(parents=True)
    unrelated_file = demo_dir / "user_notes.txt"
    unrelated_file.write_text("important unrelated data", encoding="utf-8")
    unrelated_subdir = demo_dir / "custom_folder"
    unrelated_subdir.mkdir()
    nested_file = unrelated_subdir / "keep.txt"
    nested_file.write_text("keep nested", encoding="utf-8")
    adjacent_file = tmp_path / "adjacent.txt"
    adjacent_file.write_text("adjacent file", encoding="utf-8")

    with pytest.raises(PublicDemoError, match="ownership"):
        ensure_public_demo(settings)

    assert unrelated_file.read_text(encoding="utf-8") == "important unrelated data"
    assert nested_file.read_text(encoding="utf-8") == "keep nested"
    assert adjacent_file.read_text(encoding="utf-8") == "adjacent file"
    assert not settings.public_demo_paths.database_path.exists()
    assert not settings.public_demo_session_path.exists()
    assert public_demo_is_ready(settings) is False


def test_forged_or_mismatched_ownership_marker_fails_closed(
    tmp_path: Path,
) -> None:
    other_settings = _settings(tmp_path / "other")
    ensure_public_demo(other_settings)

    settings = _settings(tmp_path / "target")
    target_dir = settings.public_demo_paths.output_dir
    target_dir.mkdir(parents=True)
    unrelated = target_dir / "unrelated.txt"
    unrelated.write_text("must survive", encoding="utf-8")

    # Copy ownership marker from a different directory -> output_dir mismatch must fail closed.
    copied_marker = (
        other_settings.public_demo_paths.output_dir / PUBLIC_DEMO_OWNER_MARKER
    ).read_text(encoding="utf-8")
    (target_dir / PUBLIC_DEMO_OWNER_MARKER).write_text(copied_marker, encoding="utf-8")

    with pytest.raises(PublicDemoError, match="does not match"):
        ensure_public_demo(settings)
    assert unrelated.read_text(encoding="utf-8") == "must survive"

    # Corrupt ownership marker JSON -> fail closed.
    (target_dir / PUBLIC_DEMO_OWNER_MARKER).write_text("{corrupt", encoding="utf-8")
    with pytest.raises(PublicDemoError, match="ownership marker is invalid"):
        ensure_public_demo(settings)
    assert unrelated.read_text(encoding="utf-8") == "must survive"


def test_owned_rebuild_deletes_only_owned_artifacts_and_preserves_unrelated_files(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    first = ensure_public_demo(settings)
    assert first.seeded is True
    paths = settings.public_demo_paths
    assert (paths.output_dir / PUBLIC_DEMO_OWNER_MARKER).is_file()

    # Add unrelated files inside and adjacent to the owned public-demo directory.
    unrelated_inside = paths.output_dir / "operator_readme.txt"
    unrelated_inside.write_text("keep inside", encoding="utf-8")
    unrelated_dir = paths.output_dir / "extra_dir"
    unrelated_dir.mkdir()
    unrelated_nested = unrelated_dir / "artifact.txt"
    unrelated_nested.write_text("keep nested", encoding="utf-8")
    adjacent_file = tmp_path / "adjacent_keep.txt"
    adjacent_file.write_text("keep adjacent", encoding="utf-8")

    # Invalidate the session marker and delete one owned clip to force a rebuild.
    paths.session_path.write_text("{broken", encoding="utf-8")
    (paths.output_dir / "cam01" / "annotated.mp4").unlink()

    rebuilt = ensure_public_demo(settings)
    assert rebuilt.seeded is True
    assert unrelated_inside.read_text(encoding="utf-8") == "keep inside"
    assert unrelated_nested.read_text(encoding="utf-8") == "keep nested"
    assert adjacent_file.read_text(encoding="utf-8") == "keep adjacent"
    assert public_demo_is_ready(settings) is True


def test_symlinked_camera_subdir_fails_closed_on_rebuild(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    ensure_public_demo(settings)
    paths = settings.public_demo_paths

    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    victim_file = victim_dir / "precious.txt"
    victim_file.write_text("never delete", encoding="utf-8")

    # Replace cam01 with a symlink pointing outside and invalidate session to trigger rebuild.
    for child in (paths.output_dir / "cam01").iterdir():
        if child.is_dir():
            for nested in child.iterdir():
                nested.unlink()
            child.rmdir()
        else:
            child.unlink()
    (paths.output_dir / "cam01").rmdir()
    (paths.output_dir / "cam01").symlink_to(victim_dir)
    paths.session_path.write_text("{broken", encoding="utf-8")

    with pytest.raises(PublicDemoError, match="symlink"):
        ensure_public_demo(settings)

    assert victim_file.read_text(encoding="utf-8") == "never delete"


def test_validate_public_demo_session_rejects_extra_or_duplicate_db_runs(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    result = ensure_public_demo(settings)
    paths = settings.public_demo_paths

    # Insert an unexpected 5th run directly into the isolated DB.
    writable = Repository.from_url(paths.database_url)
    try:
        writable.save_run(
            make_manifest(run_id="unexpected-extra-run", camera_id="cam05"),
            output_dir=paths.output_dir / "cam05",
            events=[],
        )
    finally:
        writable.dispose()

    readonly = Repository.from_url(paths.database_url, read_only=True)
    try:
        with pytest.raises(PublicDemoError, match="unexpected extra pipeline runs"):
            validate_public_demo_session(
                result.session,
                output_dir=paths.output_dir,
                database_url=paths.database_url,
                repository=readonly,
                expected_demo_id="demo-site-v1",
                expected_camera_ids=["cam01", "cam02", "cam03", "cam04"],
            )
    finally:
        readonly.dispose()

    assert public_demo_is_ready(settings) is False

    # ensure_public_demo detects the extra run and rebuilds back to exact 4 runs.
    rebuilt = ensure_public_demo(settings)
    assert rebuilt.seeded is True
    assert public_demo_is_ready(settings) is True

    # Replace cam04's run with a duplicate cam01 run (still 4 rows total, duplicate camera).
    writable = Repository.from_url(paths.database_url)
    try:
        from sqlalchemy import delete

        cam04_run = next(c.run_id for c in rebuilt.session.cameras if c.camera_id == "cam04")
        with writable._database.session() as db_session:
            db_session.execute(delete(RunRow).where(RunRow.run_id == cam04_run))
        writable.save_run(
            make_manifest(run_id="duplicate-cam01-run", camera_id="cam01"),
            output_dir=paths.output_dir / "cam01",
            events=[],
        )
    finally:
        writable.dispose()

    readonly = Repository.from_url(paths.database_url, read_only=True)
    try:
        with pytest.raises(PublicDemoError, match="duplicate camera runs"):
            validate_public_demo_session(
                rebuilt.session,
                output_dir=paths.output_dir,
                database_url=paths.database_url,
                repository=readonly,
                expected_demo_id="demo-site-v1",
                expected_camera_ids=["cam01", "cam02", "cam03", "cam04"],
            )
    finally:
        readonly.dispose()

    assert public_demo_is_ready(settings) is False


def test_ensure_public_demo_resolves_default_manifest_independent_of_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside_cwd = tmp_path / "elsewhere"
    outside_cwd.mkdir()
    monkeypatch.chdir(outside_cwd)
    settings = _settings(tmp_path)

    result = ensure_public_demo(settings)

    _assert_seeded_dataset(settings, result)
    assert Path(result.session.manifest_path) == (ROOT / DEFAULT_DEMO_MANIFEST).resolve()
    assert public_demo_is_ready(settings) is True
