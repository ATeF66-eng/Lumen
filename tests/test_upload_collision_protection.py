"""Regression tests for Finding 08: shared collision-safe upload persistence."""

from __future__ import annotations

import os
import stat
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from lumen.config import get_settings
from lumen.dashboard.app_pages import draw_zones, upload_run
from lumen.dashboard.upload_runner import (
    PersistedUpload,
    persist_uploaded_file,
    sanitize_upload_filename,
    upload_content_signature,
)


@pytest.fixture(autouse=True)
def _local_development_media(monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_RAW_UPLOAD", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_simultaneous_identical_name_and_size_uploads_preserve_both_payloads(
    tmp_path: Path,
) -> None:
    uploads_dir = tmp_path / "uploads"
    payload_a = b"A" * 4096
    payload_b = b"B" * 4096
    assert len(payload_a) == len(payload_b)

    barrier = threading.Barrier(2)
    results: list[PersistedUpload] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker(data: bytes) -> None:
        barrier.wait(timeout=10)
        try:
            persisted = persist_uploaded_file(
                "camera_clip.mp4",
                data,
                uploads_dir=uploads_dir,
            )
        except BaseException as exc:  # pragma: no cover
            with lock:
                errors.append(exc)
            return
        with lock:
            results.append(persisted)

    threads = [
        threading.Thread(target=worker, args=(payload_a,)),
        threading.Thread(target=worker, args=(payload_b,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert errors == []
    assert len(results) == 2
    first, second = results
    assert first.upload_id != second.upload_id
    assert first.path != second.path
    assert first.path.is_file() and second.path.is_file()

    # Both payloads remain intact and independently addressable.
    by_sha = {item.sha256: item for item in results}
    assert len(by_sha) == 2
    for item in results:
        expected = payload_a if item.sha256 == upload_content_signature("x.mp4", payload_a).split(":")[2] else payload_b
        assert item.path.read_bytes() == expected
        if os.name != "nt":
            assert stat.S_IMODE(item.path.stat().st_mode) == 0o600


def test_upload_content_signature_distinguishes_same_name_and_size_different_content() -> None:
    payload_a = b"12345678" * 16
    payload_b = b"abcdefgh" * 16
    assert len(payload_a) == len(payload_b)

    sig_a = upload_content_signature("same.mp4", payload_a)
    sig_b = upload_content_signature("same.mp4", payload_b)
    assert sig_a != sig_b

    # Same content with distinct file_id also differs if Streamlit assigns one.
    sig_a_id1 = upload_content_signature("same.mp4", payload_a, file_id="id-1")
    sig_a_id2 = upload_content_signature("same.mp4", payload_a, file_id="id-2")
    assert sig_a_id1 != sig_a_id2


def test_exclusive_creation_never_overwrites_existing_file_on_id_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(mode=0o700, parents=True)

    # Force the first generated upload_id to collide with an existing file, then succeed on second.
    ids = iter(["deadbeefdeadbeef" * 2, "cafebabecafebabe" * 2])
    monkeypatch.setattr(
        "lumen.dashboard.upload_runner.uuid4",
        lambda: SimpleNamespace(hex=next(ids)),
    )

    first = persist_uploaded_file("clip.mp4", b"original-bytes", uploads_dir=uploads_dir)
    # Re-create exact same collision condition by fixing timestamp and colliding first id.
    monkeypatch.setattr(
        "lumen.dashboard.upload_runner.datetime",
        SimpleNamespace(
            now=lambda _tz=None: SimpleNamespace(
                strftime=lambda _fmt: first.path.name.split("_")[0]
            )
        ),
    )
    ids2 = iter([first.upload_id + "0" * 16, "11112222333344445555666677778888"])
    monkeypatch.setattr(
        "lumen.dashboard.upload_runner.uuid4",
        lambda: SimpleNamespace(hex=next(ids2)),
    )

    second = persist_uploaded_file("clip.mp4", b"new-bytes", uploads_dir=uploads_dir)
    assert second.path != first.path
    assert first.path.read_bytes() == b"original-bytes"
    assert second.path.read_bytes() == b"new-bytes"


def test_sanitize_upload_filename_and_symlink_dir_rejection(tmp_path: Path) -> None:
    assert sanitize_upload_filename("../../etc/passwd\x00.mp4") == "passwd.mp4"
    assert sanitize_upload_filename("..\\..\\secret.avi") == "secret.avi"
    assert sanitize_upload_filename(".hidden.exe") == "hidden.mp4"
    assert sanitize_upload_filename("...") == "uploaded_video.mp4"

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_uploads"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        persist_uploaded_file("clip.mp4", b"data", uploads_dir=sym_dir)
    assert list(real_dir.iterdir()) == []


def test_upload_run_and_draw_zones_share_persistence_and_track_content_signatures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify both pages route through persist_uploaded_file & upload_content_signature.
    upload_run_src = Path(upload_run.__file__).read_text(encoding="utf-8")
    draw_zones_src = Path(draw_zones.__file__).read_text(encoding="utf-8")
    assert "persist_uploaded_file" in upload_run_src
    assert "upload_content_signature" in upload_run_src
    assert "persist_uploaded_file" in draw_zones_src
    assert "upload_content_signature" in draw_zones_src
    assert 'f"{uploaded.name}:{uploaded.size}"' not in upload_run_src
    assert 'f"{uploaded.name}:{uploaded.size}"' not in draw_zones_src

    # Verify session-state tracking in upload_run stores distinct files for identical name+size.
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        session_state: dict[str, object] = {}
        payload_1 = b"X" * 256
        payload_2 = b"Y" * 256

        for payload in (payload_1, payload_2):
            fake_uploaded = MagicMock()
            fake_uploaded.name = "identical.mp4"
            fake_uploaded.size = len(payload)
            fake_uploaded.file_id = "same-widget-id"
            fake_uploaded.getvalue.return_value = payload

            sig = upload_content_signature(
                fake_uploaded.name,
                fake_uploaded.getvalue(),
                file_id=fake_uploaded.file_id,
            )
            saved_raw = session_state.get(upload_run._UPLOAD_PATH_KEY)
            if session_state.get(upload_run._UPLOAD_SIG_KEY) != sig or not (
                isinstance(saved_raw, str) and Path(saved_raw).is_file()
            ):
                persisted = persist_uploaded_file(
                    fake_uploaded.name,
                    fake_uploaded.getvalue(),
                    uploads_dir=tmp_path / "outputs" / "uploads",
                )
                session_state[upload_run._UPLOAD_SIG_KEY] = sig
                session_state[upload_run._UPLOAD_PATH_KEY] = str(persisted.path)
                session_state[upload_run._UPLOAD_ID_KEY] = persisted.upload_id

        files = sorted((tmp_path / "outputs" / "uploads").glob("*_identical.mp4"))
        assert len(files) == 2
        assert {f.read_bytes() for f in files} == {payload_1, payload_2}
        if os.name == "posix":
            assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in files)
    finally:
        get_settings.cache_clear()


def test_persist_uploaded_file_rejects_symlinked_ancestors_and_nested_symlinks(
    tmp_path: Path,
) -> None:
    victim = tmp_path / "victim_target"
    victim.mkdir()

    # 1. Symlinked parent directory.
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        persist_uploaded_file("clip.mp4", b"data", uploads_dir=sym_parent / "uploads")
    assert list(victim.iterdir()) == []

    # 2. Multiple nested symlinked ancestors (a / sym_b / c / d / uploads).
    mid_target = tmp_path / "mid_target"
    (mid_target / "c" / "d").mkdir(parents=True)
    nested_root = tmp_path / "a"
    nested_root.mkdir()
    (nested_root / "sym_b").symlink_to(mid_target)
    with pytest.raises(ValueError, match="symlink"):
        persist_uploaded_file(
            "clip.mp4",
            b"data",
            uploads_dir=nested_root / "sym_b" / "c" / "d" / "uploads",
        )
    assert list((mid_target / "c" / "d").iterdir()) == []

    # 3. Lexical traversal symlink/../uploads.
    with pytest.raises(ValueError, match="symlink|traversal"):
        persist_uploaded_file("clip.mp4", b"data", uploads_dir=sym_parent / ".." / "uploads")


def test_persist_uploaded_file_detects_directory_replacement_between_validation_and_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploads_dir = tmp_path / "uploads_race"
    uploads_dir.mkdir(mode=0o700)
    victim = tmp_path / "victim_dir"
    victim.mkdir()

    real_os_open = os.open
    attempted = False
    blocked = False

    def swap_dir_on_file_create(path: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
        nonlocal attempted, blocked
        if (
            not attempted
            and isinstance(path, str)
            and path.endswith("_clip.mp4")
            and "dir_fd" in kwargs
        ):
            attempted = True
            backup_dir = tmp_path / "uploads_backup"
            try:
                uploads_dir.rename(backup_dir)
            except PermissionError:
                if os.name != "nt":
                    raise
                blocked = True
            else:
                uploads_dir.symlink_to(victim, target_is_directory=True)
        return real_os_open(path, flags, mode, **kwargs)

    monkeypatch.setattr(os, "open", swap_dir_on_file_create)
    if os.name == "nt":
        uploaded = persist_uploaded_file("clip.mp4", b"payload", uploads_dir=uploads_dir)
        assert blocked
        assert uploaded.path.read_bytes() == b"payload"
    else:
        with pytest.raises(ValueError, match="replaced|symlink"):
            persist_uploaded_file("clip.mp4", b"payload", uploads_dir=uploads_dir)

    assert list(victim.iterdir()) == []


def test_concurrent_uploads_creating_nested_dir_simultaneously(tmp_path: Path) -> None:
    uploads_dir = tmp_path / "nested" / "deep" / "uploads"
    barrier = threading.Barrier(4)
    results: list[PersistedUpload] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait(timeout=10)
        try:
            res = persist_uploaded_file(
                "concurrent.mp4",
                f"payload-{idx}".encode(),
                uploads_dir=uploads_dir,
            )
        except BaseException as exc:  # pragma: no cover
            with lock:
                errors.append(exc)
            return
        with lock:
            results.append(res)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)

    assert errors == []
    assert len(results) == 4
    assert len({r.upload_id for r in results}) == 4
    assert all(r.path.is_file() for r in results)
    if os.name != "nt":
        assert all(stat.S_IMODE(r.path.stat().st_mode) == 0o600 for r in results)


def test_session_state_committed_only_after_video_validation_and_safe_cleanup(
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    from lumen.dashboard.upload_runner import (
        cleanup_uploaded_file,
        commit_validated_upload,
        probe_uploaded_video,
    )
    from lumen.ingestion.video import VideoError

    uploads_dir = tmp_path / "outputs" / "uploads"
    valid_bytes = synthetic_video.read_bytes()
    session_state: dict[str, object] = {}

    # 1. Invalid video with no prior selection leaves no stale paths and cleans up file.
    invalid_bytes = b"not-a-valid-video-container"
    bad_sig = upload_content_signature("broken.mp4", invalid_bytes, file_id="bad-1")
    with pytest.raises(VideoError):
        commit_validated_upload(
            session_state,
            name="broken.mp4",
            data=invalid_bytes,
            sig=bad_sig,
            uploads_dir=uploads_dir,
            sig_key=upload_run._UPLOAD_SIG_KEY,
            path_key=upload_run._UPLOAD_PATH_KEY,
            id_key=upload_run._UPLOAD_ID_KEY,
            mirror_keys=(
                (draw_zones._UPLOAD_SIG_KEY, draw_zones._UPLOAD_PATH_KEY, draw_zones._UPLOAD_ID_KEY),
            ),
            validator=probe_uploaded_video,
        )
    assert upload_run._UPLOAD_PATH_KEY not in session_state
    assert upload_run._UPLOAD_SIG_KEY not in session_state
    assert draw_zones._UPLOAD_PATH_KEY not in session_state
    assert list(uploads_dir.iterdir()) == []

    # 2. Valid upload updates both upload_run and draw_zones session state.
    good_sig = upload_content_signature("good.mp4", valid_bytes, file_id="good-1")
    good_path, good_meta = commit_validated_upload(
        session_state,
        name="good.mp4",
        data=valid_bytes,
        sig=good_sig,
        uploads_dir=uploads_dir,
        sig_key=upload_run._UPLOAD_SIG_KEY,
        path_key=upload_run._UPLOAD_PATH_KEY,
        id_key=upload_run._UPLOAD_ID_KEY,
        mirror_keys=(
            (draw_zones._UPLOAD_SIG_KEY, draw_zones._UPLOAD_PATH_KEY, draw_zones._UPLOAD_ID_KEY),
        ),
        validator=probe_uploaded_video,
    )
    assert good_path.is_file()
    assert (good_meta.width, good_meta.height) == (320, 240)
    assert session_state[upload_run._UPLOAD_SIG_KEY] == good_sig
    assert session_state[upload_run._UPLOAD_PATH_KEY] == str(good_path)
    assert session_state[draw_zones._UPLOAD_PATH_KEY] == str(good_path)
    good_upload_id = session_state[upload_run._UPLOAD_ID_KEY]

    # 3. Subsequent invalid upload does NOT replace the previous valid selection.
    bad_sig_2 = upload_content_signature("broken2.mp4", invalid_bytes, file_id="bad-2")
    with pytest.raises(VideoError):
        commit_validated_upload(
            session_state,
            name="broken2.mp4",
            data=invalid_bytes,
            sig=bad_sig_2,
            uploads_dir=uploads_dir,
            sig_key=upload_run._UPLOAD_SIG_KEY,
            path_key=upload_run._UPLOAD_PATH_KEY,
            id_key=upload_run._UPLOAD_ID_KEY,
            mirror_keys=(
                (draw_zones._UPLOAD_SIG_KEY, draw_zones._UPLOAD_PATH_KEY, draw_zones._UPLOAD_ID_KEY),
            ),
            validator=probe_uploaded_video,
        )
    assert session_state[upload_run._UPLOAD_SIG_KEY] == good_sig
    assert session_state[upload_run._UPLOAD_PATH_KEY] == str(good_path)
    assert session_state[upload_run._UPLOAD_ID_KEY] == good_upload_id
    assert session_state[draw_zones._UPLOAD_SIG_KEY] == good_sig
    assert session_state[draw_zones._UPLOAD_PATH_KEY] == str(good_path)
    assert list(uploads_dir.iterdir()) == [good_path]

    # 4. Cleanup refuses symlinks and unrelated files outside uploads_dir.
    outside_file = tmp_path / "unrelated.mp4"
    outside_file.write_bytes(b"keep-me")
    with pytest.raises(ValueError, match="outside"):
        cleanup_uploaded_file(outside_file, uploads_dir=uploads_dir)
    assert outside_file.read_bytes() == b"keep-me"

    symlink_upload = uploads_dir / "sym_bad.mp4"
    symlink_upload.symlink_to(outside_file)
    with pytest.raises(ValueError, match="symlink"):
        cleanup_uploaded_file(symlink_upload, uploads_dir=uploads_dir)
    assert outside_file.read_bytes() == b"keep-me"
