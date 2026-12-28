"""Deterministic regression tests for PR #7 finding F-06.

Covers:
1. Descriptor-backed API clip delivery (``GET /clips/{clip_id}``) and
   ``PrivateMediaResponse``: pinned descriptor behavior, ``pathsend``
   suppression, HEAD/Range handling, symlink/FIFO/dir/empty rejection,
   raw-upload exclusion, privacy lock, camera scope, and deterministic
   file/ancestor replacement races.
2. Descriptor-relative live evidence publication (``publish_files_relative``
   and ``PublishedEvidence``) across ``Repository.append_live_event()``:
   directory-swap redirection prevention, identity-checked rollback,
   descriptor leak checks on success and failure, partial failure rollback,
   DB commit failure & lost-commit reconciliation, idempotent retries, and
   fail-closed behavior when ``dir_fd`` primitives are unavailable.
"""

from __future__ import annotations

import errno
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lumen.api.app import create_app
from lumen.auth import AuthService, Role
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import Settings
from lumen.schemas import RunStatus, TimestampSource
from lumen.storage import Repository, StorageError, secure_files
from lumen.storage.secure_files import (
    API_PRIVATE_MEDIA_HEADERS,
    PrivateMediaResponse,
    PublishedEvidence,
    open_confined_regular_file,
    publish_files_relative,
)
from tests.helpers import make_event, make_manifest, seed_run

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX dir_fd and O_NOFOLLOW regression tests require POSIX",
)


def _api_client(
    repository: Repository,
    tmp_path: Path,
    *,
    privacy_locked: bool = False,
    auth_enabled: bool = False,
) -> tuple[TestClient, Settings, AuthService | None]:
    settings_kwargs: dict[str, object] = {
        "output_dir": tmp_path / "outputs",
        "database_url": repository.database_url,
        "demo_mode": "normal",
        "deployment_profile": "production" if privacy_locked else "local",
        "auth_enabled": auth_enabled,
        "allow_insecure_local_api": not auth_enabled,
    }
    if auth_enabled:
        settings_kwargs["auth_secret"] = "f06-test-signing-secret-000000000001"
    settings = Settings(**settings_kwargs)
    auth_service: AuthService | None = None
    if auth_enabled:
        auth_service = AuthService(repository.database, settings)
        if not auth_service.has_active_admin():
            auth_service.bootstrap_admin(username="admin", password="F06AdminPassword!123")
    app = create_app(repository=repository, settings=settings, auth_service=auth_service)
    client = TestClient(app, client=("127.0.0.1", 50000))
    return client, settings, auth_service


def _run_asgi(
    response: PrivateMediaResponse,
    *,
    method: str = "GET",
    headers: list[tuple[bytes, bytes]] | None = None,
    extensions: dict[str, object] | None = None,
) -> tuple[int, dict[str, str], bytes, list[str]]:
    import asyncio

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": "/clips/event-1",
        "raw_path": b"/clips/event-1",
        "query_string": b"",
        "headers": headers or [],
        "extensions": extensions or {},
    }
    sent_types: list[str] = []
    status_code = 0
    resp_headers: dict[str, str] = {}
    body = bytearray()

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        sent_types.append(message["type"])
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    asyncio.run(response(scope, receive, send))
    return status_code, resp_headers, bytes(body), sent_types


def _fd_is_closed(fd: int) -> bool:
    try:
        os.fstat(fd)
    except OSError as exc:
        return exc.errno == errno.EBADF
    return False


# ---------------------------------------------------------------------------
# A. API Clip Delivery & PrivateMediaResponse tests
# ---------------------------------------------------------------------------


def test_api_clip_delivery_security_invariants(repository: Repository, tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    run_cam1 = outputs / "run-cam1"
    run_cam2 = outputs / "run-cam2"
    seed_run(
        repository,
        run_cam1,
        [make_event(event_id="evt-1", run_id="run-cam1", camera_id="cam01", clip_path="clips/evt-1.mp4")],
        run_id="run-cam1",
        camera_id="cam01",
    )
    seed_run(
        repository,
        run_cam2,
        [make_event(event_id="evt-2", run_id="run-cam2", camera_id="cam02", clip_path="clips/evt-2.mp4")],
        run_id="run-cam2",
        camera_id="cam02",
    )
    (run_cam1 / "clips" / "evt-1.mp4").write_bytes(b"cam1-clip-bytes")
    (run_cam2 / "clips" / "evt-2.mp4").write_bytes(b"cam2-clip-bytes")

    client, _, auth_service = _api_client(repository, tmp_path, auth_enabled=True)
    assert auth_service is not None
    # Unauthenticated request rejected.
    assert client.get("/clips/evt-1").status_code == 401

    reviewer = auth_service.create_user(
        username="reviewer", password="F06ReviewerPassword!123", role=Role.REVIEWER,
    )
    auth_service.set_camera_grants(
        user_id=reviewer.user_id,
        camera_ids=frozenset({"cam01"}),
        actor=AuthContext(
            user_id="system",
            username="admin",
            display_name="Admin",
            role=Role.ADMIN,
            permissions=frozenset({Permission.USERS_WRITE}),
            auth_method="session",
            actor_label="test",
        ),
    )
    token = auth_service.authenticate_password(
        identifier="reviewer", password="F06ReviewerPassword!123", auth_method="api",
    ).token
    headers = {"Authorization": f"Bearer {token}"}

    # Authorized in-scope clip succeeds with strict private headers.
    ok = client.get("/clips/evt-1", headers=headers)
    assert ok.status_code == 200
    assert ok.content == b"cam1-clip-bytes"
    assert ok.headers["cache-control"] == "private, no-store"
    assert ok.headers["cross-origin-resource-policy"] == "same-origin"
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["content-type"] == "video/mp4"
    assert ok.headers["accept-ranges"] == "bytes"
    assert ok.headers["content-length"] == str(len(b"cam1-clip-bytes"))

    # Byte range delivery works.
    partial = client.get("/clips/evt-1", headers={**headers, "Range": "bytes=5-8"})
    assert partial.status_code == 206
    assert partial.content == b"clip"
    assert partial.headers["content-range"] == f"bytes 5-8/{len(b'cam1-clip-bytes')}"

    # Out-of-scope camera clip returns 404.
    assert client.get("/clips/evt-2", headers=headers).status_code == 404

    # Privacy-locked API rejects delivery.
    locked_client, _, _ = _api_client(repository, tmp_path, privacy_locked=True, auth_enabled=True)
    assert locked_client.get("/clips/evt-1", headers=headers).status_code == 404


def test_api_clip_rejects_raw_uploads_symlinks_fifo_dir_and_empty(
    repository: Repository, tmp_path: Path,
) -> None:
    outputs = tmp_path / "outputs"
    run_dir = outputs / "run-1"
    raw_dir = outputs / "uploads" / "raw-run"
    raw_dir.mkdir(parents=True)
    raw_file = raw_dir / "raw.mp4"
    raw_file.write_bytes(b"RAW-SECRET")
    external = tmp_path / "sentinel.mp4"
    external.write_bytes(b"EXTERNAL-SENTINEL")

    seed_run(
        repository,
        run_dir,
        [make_event(event_id="evt-1", run_id="run-1", clip_path="clips/evt-1.mp4")],
        run_id="run-1",
    )
    seed_run(
        repository,
        raw_dir,
        [make_event(event_id="evt-raw", run_id="raw-run", clip_path="raw.mp4")],
        run_id="raw-run",
    )
    clip_path = run_dir / "clips" / "evt-1.mp4"
    client, _, _ = _api_client(repository, tmp_path)

    # Raw upload excluded.
    assert client.get("/clips/evt-raw").status_code == 404

    # Empty file rejected.
    clip_path.write_bytes(b"")
    assert client.get("/clips/evt-1").status_code == 404

    # Symlink leaf rejected (including pointing into raw uploads/).
    clip_path.unlink()
    clip_path.symlink_to(external)
    assert client.get("/clips/evt-1").status_code == 404
    clip_path.unlink()
    clip_path.symlink_to(raw_file)
    assert client.get("/clips/evt-1").status_code == 404

    # Directory rejected.
    clip_path.unlink()
    clip_path.mkdir()
    assert client.get("/clips/evt-1").status_code == 404

    # FIFO rejected without blocking.
    clip_path.rmdir()
    os.mkfifo(clip_path)
    assert client.get("/clips/evt-1").status_code == 404

    # Symlink parent directory rejected.
    clip_path.unlink()
    clips_dir = run_dir / "clips"
    clips_backup = run_dir / "clips-real"
    clips_dir.rename(clips_backup)
    clips_dir.symlink_to(tmp_path)
    assert client.get("/clips/evt-1").status_code == 404
    assert external.read_bytes() == b"EXTERNAL-SENTINEL"


def test_api_clip_deterministic_leaf_swap_never_serves_sentinel(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = tmp_path / "outputs"
    run_dir = outputs / "run-1"
    seed_run(
        repository,
        run_dir,
        [make_event(event_id="evt-1", run_id="run-1", clip_path="clips/evt-1.mp4")],
        run_id="run-1",
    )
    clip_path = run_dir / "clips" / "evt-1.mp4"
    clip_path.write_bytes(b"ORIGINAL-CLIP-CONTENT")
    sentinel = tmp_path / "sentinel.bin"
    sentinel.write_bytes(b"OUTSIDE-SENTINEL-SECRET")

    real_open_leaf = secure_files._open_leaf_from_dir_fd
    swapped = False

    def swap_before_open(directory_fd: int, name: str, path_label: Path, *, reject_empty: bool):
        nonlocal swapped
        if not swapped and name == "evt-1.mp4":
            swapped = True
            clip_path.unlink()
            clip_path.symlink_to(sentinel)
        return real_open_leaf(directory_fd, name, path_label, reject_empty=reject_empty)

    monkeypatch.setattr(secure_files, "_open_leaf_from_dir_fd", swap_before_open)
    client, _, _ = _api_client(repository, tmp_path)
    response = client.get("/clips/evt-1")
    assert swapped
    assert response.status_code == 404
    assert b"OUTSIDE-SENTINEL-SECRET" not in response.content
    assert sentinel.read_bytes() == b"OUTSIDE-SENTINEL-SECRET"


def test_api_clip_deterministic_ancestor_swap_never_serves_sentinel(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = tmp_path / "outputs"
    run_dir = outputs / "run-1"
    seed_run(
        repository,
        run_dir,
        [make_event(event_id="evt-1", run_id="run-1", clip_path="clips/evt-1.mp4")],
        run_id="run-1",
    )
    clips_dir = run_dir / "clips"
    (clips_dir / "evt-1.mp4").write_bytes(b"ORIGINAL")
    outside_dir = tmp_path / "outside-clips"
    outside_dir.mkdir()
    sentinel = outside_dir / "evt-1.mp4"
    sentinel.write_bytes(b"OUTSIDE-DIR-SENTINEL")

    real_open_dir = secure_files.open_dir_nofollow
    swapped = False

    def swap_parent_after_root_open(directory: Path, *, create: bool = False, mode: int = 0o750):
        nonlocal swapped
        fd = real_open_dir(directory, create=create, mode=mode)
        if not swapped and directory == run_dir:
            swapped = True
            clips_dir.rename(run_dir / "clips-moved")
            clips_dir.symlink_to(outside_dir)
        return fd

    monkeypatch.setattr(secure_files, "open_dir_nofollow", swap_parent_after_root_open)
    client, _, _ = _api_client(repository, tmp_path)
    response = client.get("/clips/evt-1")
    assert swapped
    assert response.status_code == 404
    assert b"OUTSIDE-DIR-SENTINEL" not in response.content
    assert sentinel.read_bytes() == b"OUTSIDE-DIR-SENTINEL"


def test_pinned_response_serves_original_inode_after_replace_and_strips_pathsend(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run-1"
    clips_dir = run_dir / "clips"
    clips_dir.mkdir(parents=True)
    clip = clips_dir / "evt-1.mp4"
    original = b"PINNED-ORIGINAL-BYTES-0123456789"
    clip.write_bytes(original)

    fd, info = open_confined_regular_file(run_dir, ("clips", "evt-1.mp4"), reject_empty=True)
    # Replace the path on disk with a completely different file after opening fd.
    replacement = clips_dir / "replacement.tmp"
    replacement.write_bytes(b"ATTACKER-REPLACED-SENTINEL-BYTES")
    replacement.replace(clip)

    response = PrivateMediaResponse.from_fd(
        fd, info, "video/mp4", headers=API_PRIVATE_MEDIA_HEADERS,
    )
    status_code, headers, body, sent_types = _run_asgi(
        response,
        method="GET",
        extensions={"http.response.pathsend": {}},
    )
    assert status_code == 200
    assert body == original
    assert b"ATTACKER-REPLACED-SENTINEL-BYTES" not in body
    assert headers["cache-control"] == "private, no-store"
    assert headers["content-type"] == "video/mp4"
    assert "http.response.pathsend" not in sent_types
    assert _fd_is_closed(fd)

    # HEAD request also closes the pinned descriptor and serves exact headers.
    fd_head, info_head = open_confined_regular_file(run_dir, ("clips", "evt-1.mp4"))
    head_resp = PrivateMediaResponse.from_fd(
        fd_head, info_head, "video/mp4", headers=API_PRIVATE_MEDIA_HEADERS,
    )
    status_code, headers, body, _ = _run_asgi(head_resp, method="HEAD")
    assert status_code == 200
    assert body == b""
    assert headers["content-length"] == str(len(b"ATTACKER-REPLACED-SENTINEL-BYTES"))
    assert _fd_is_closed(fd_head)

    # Calling the fallback streaming path directly (Windows / older Starlette parity)
    # handles GET, Range (206), 416, 400, HEAD and closes the descriptor.
    for method, req_headers, expected_status, expected_body in (
        ("GET", [(b"range", b"bytes=0-7")], 206, b"ATTACKER"),
        ("GET", [(b"range", b"bytes=99999-")], 416, b""),
        ("GET", [(b"range", b"invalid")], 400, b""),
        ("HEAD", [], 200, b""),
    ):
        fd_fb, info_fb = open_confined_regular_file(run_dir, ("clips", "evt-1.mp4"))
        fb_resp = PrivateMediaResponse.from_fd(
            fd_fb, info_fb, "video/mp4", headers=API_PRIVATE_MEDIA_HEADERS,
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(secure_files, "_HAS_FILE_RESPONSE_OPEN_HOOK", False)
            sc, hdrs, data, _ = _run_asgi(fb_resp, method=method, headers=req_headers)
        assert sc == expected_status
        assert data == expected_body
        if expected_status == 206:
            assert hdrs["content-range"] == f"bytes 0-7/{len(b'ATTACKER-REPLACED-SENTINEL-BYTES')}"
        assert _fd_is_closed(fd_fb)


# ---------------------------------------------------------------------------
# B. Live Publication & Rollback Deterministic Tests
# ---------------------------------------------------------------------------


def _track_fds(monkeypatch: pytest.MonkeyPatch) -> tuple[set[int], set[int]]:
    opened: set[int] = set()
    closed: set[int] = set()
    real_open = os.open
    real_close = os.close

    def tracked_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.add(fd)
        return fd

    def tracked_close(fd):
        closed.add(fd)
        opened.discard(fd)
        return real_close(fd)

    monkeypatch.setattr(secure_files.os, "open", tracked_open)
    monkeypatch.setattr(secure_files.os, "close", tracked_close)
    return opened, closed


def test_publish_files_relative_pins_dir_fd_against_directory_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    staging = tmp_path / "staging"
    staging.mkdir()
    staged_clip = staging / "evt-1.mp4"
    staged_clip.write_bytes(b"NEW-LIVE-CLIP")

    attacker_dir = tmp_path / "attacker-target"
    attacker_dir.mkdir()
    sentinel = attacker_dir / "evt-1.mp4"
    sentinel.write_bytes(b"DO-NOT-OVERWRITE")

    real_replace = os.replace
    swapped = False
    moved_dir = root_dir / "live_001" / "clips-original"

    def swap_clips_dir_before_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        nonlocal swapped
        if not swapped:
            swapped = True
            clips_dir = root_dir / "live_001" / "clips"
            clips_dir.rename(moved_dir)
            clips_dir.symlink_to(attacker_dir)
        return real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    opened, _ = _track_fds(monkeypatch)
    monkeypatch.setattr(secure_files.os, "replace", swap_clips_dir_before_replace)

    handle = publish_files_relative(
        root_dir=root_dir,
        run_name="live_001",
        staging_dir=staging,
        files={"clips/evt-1.mp4": staged_clip},
    )
    assert swapped
    # Attacker sentinel was NEVER overwritten; file landed in the original pinned inode.
    assert sentinel.read_bytes() == b"DO-NOT-OVERWRITE"
    assert (moved_dir / "evt-1.mp4").read_bytes() == b"NEW-LIVE-CLIP"
    # While handle is open, one destination dir_fd is retained.
    assert len(opened) == 1

    # Rollback removes only from the pinned original inode, never touching sentinel.
    handle.rollback()
    assert not (moved_dir / "evt-1.mp4").exists()
    assert sentinel.read_bytes() == b"DO-NOT-OVERWRITE"
    handle.close()
    assert len(opened) == 0


def test_rollback_skips_substituted_file_and_closes_all_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    staging = tmp_path / "staging"
    staging.mkdir()
    clip = staging / "evt-1.mp4"
    frame = staging / "evt-1_start.jpg"
    clip.write_bytes(b"CLIP-BYTES")
    frame.write_bytes(b"FRAME-BYTES")

    opened, _ = _track_fds(monkeypatch)
    handle = publish_files_relative(
        root_dir=root_dir,
        run_name="live_002",
        staging_dir=staging,
        files={"clips/evt-1.mp4": clip, "keyframes/evt-1_start.jpg": frame},
    )
    published_clip = root_dir / "live_002" / "clips" / "evt-1.mp4"
    published_frame = root_dir / "live_002" / "keyframes" / "evt-1_start.jpg"
    assert published_clip.read_bytes() == b"CLIP-BYTES"
    assert published_frame.read_bytes() == b"FRAME-BYTES"

    # Substitute the published clip with a different file before rollback.
    published_clip.unlink()
    published_clip.write_bytes(b"SUBSTITUTED-KEEP-ME")

    handle.rollback()
    assert published_clip.read_bytes() == b"SUBSTITUTED-KEEP-ME"
    assert not published_frame.exists()

    # Double rollback is a safe no-op.
    handle.rollback()
    handle.close()
    assert handle.closed
    assert len(opened) == 0
    # Double close is a safe no-op.
    handle.close()


def test_partial_publish_failure_rolls_back_only_owned_files_and_closes_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    existing_dir = root_dir / "live_003" / "clips"
    existing_dir.mkdir(parents=True)
    existing = existing_dir / "existing.mp4"
    existing.write_bytes(b"EXISTING-FILE")

    staging = tmp_path / "staging"
    staging.mkdir()
    clip = staging / "evt-1.mp4"
    frame = staging / "evt-1_start.jpg"
    clip.write_bytes(b"CLIP-1")
    frame.write_bytes(b"FRAME-1")

    real_replace = os.replace
    calls = 0

    def fail_second(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.ENOSPC, "simulated disk full")
        return real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    opened, _ = _track_fds(monkeypatch)
    monkeypatch.setattr(secure_files.os, "replace", fail_second)

    with pytest.raises(OSError, match="simulated disk full"):
        publish_files_relative(
            root_dir=root_dir,
            run_name="live_003",
            staging_dir=staging,
            files={"clips/evt-1.mp4": clip, "keyframes/evt-1_start.jpg": frame},
        )
    assert not (existing_dir / "evt-1.mp4").exists()
    assert not (root_dir / "live_003" / "keyframes" / "evt-1_start.jpg").exists()
    assert existing.read_bytes() == b"EXISTING-FILE"
    assert len(opened) == 0


def test_repository_append_live_event_commit_failure_lost_commit_and_idempotency(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "live_" + "a" * 32
    run_dir = tmp_path / "outputs" / run_id
    staging = tmp_path / "staging"
    staging.mkdir(parents=True)
    initial = make_manifest(run_id=run_id, status=RunStatus.RUNNING).model_copy(
        update={"timestamp_source": TimestampSource.CLI},
    )
    event = make_event(
        event_id=f"evt_{run_id}_0001",
        run_id=run_id,
        clip_path=f"clips/evt_{run_id}_0001.mp4",
    ).model_copy(update={"timestamp_source": TimestampSource.CLI, "model_info": initial.models})
    repository.save_run(initial, run_dir, live_key_id="camera-key")

    existing_dir = run_dir / "clips"
    existing_dir.mkdir(parents=True, exist_ok=True)
    existing = existing_dir / "keep.mp4"
    existing.write_bytes(b"KEEP-EXISTING")

    staged = staging / f"evt_{run_id}_0001.mp4"
    staged.write_bytes(b"TX-CLIP")
    opened, _ = _track_fds(monkeypatch)
    original_tx = repository.database.write_session

    # 1. Commit failure rolls back ONLY files published by this transaction and closes fds.
    @contextmanager
    def failing_commit():
        with original_tx() as session:
            yield session
            raise StorageError("commit boom")

    with monkeypatch.context() as patch:
        patch.setattr(repository.database, "write_session", failing_commit)
        with pytest.raises(StorageError, match="commit boom"):
            repository.append_live_event(
                event,
                run_dir,
                "camera-key",
                "digest-1",
                lambda: publish_files_relative(
                    root_dir=run_dir.parent,
                    run_name=run_dir.name,
                    staging_dir=staging,
                    files={f"clips/evt_{run_id}_0001.mp4": staged},
                ),
            )
    assert repository.get_event(event.event_id) is None
    assert not (existing_dir / f"evt_{run_id}_0001.mp4").exists()
    assert existing.read_bytes() == b"KEEP-EXISTING"
    assert len(opened) == 0

    # 2. Lost commit response (receipt exists in DB) keeps published files and closes fds.
    staged.write_bytes(b"TX-CLIP-2")

    @contextmanager
    def ambiguous_commit():
        with original_tx() as session:
            yield session
        raise StorageError("lost ack after commit")

    with monkeypatch.context() as patch:
        patch.setattr(repository.database, "write_session", ambiguous_commit)
        with pytest.raises(StorageError, match="lost ack after commit"):
            repository.append_live_event(
                event,
                run_dir,
                "camera-key",
                "digest-1",
                lambda: publish_files_relative(
                    root_dir=run_dir.parent,
                    run_name=run_dir.name,
                    staging_dir=staging,
                    files={f"clips/evt_{run_id}_0001.mp4": staged},
                ),
            )
    assert repository.get_event(event.event_id) is not None
    assert (existing_dir / f"evt_{run_id}_0001.mp4").read_bytes() == b"TX-CLIP-2"
    assert len(opened) == 0

    # 3. Idempotent retry never calls publish_evidence.
    called = False

    def should_not_run():
        nonlocal called
        called = True
        return PublishedEvidence([], [])

    assert repository.append_live_event(event, run_dir, "camera-key", "digest-1", should_not_run)
    assert not called
    assert not repository.append_live_event(event, run_dir, "camera-key", "other-digest", should_not_run)
    assert not called


def test_closed_publication_handle_rejects_rollback() -> None:
    handle = PublishedEvidence([], [])
    handle.close()
    with pytest.raises(OSError) as exc_info:
        handle.rollback()
    assert exc_info.value.errno == errno.EBADF


def test_publish_files_relative_fails_closed_without_dir_fd_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    staging = tmp_path / "staging"
    staging.mkdir()
    clip = staging / "evt-1.mp4"
    clip.write_bytes(b"CLIP")

    monkeypatch.setattr(secure_files, "posix_dir_fd_supported", lambda: False)
    with pytest.raises(OSError) as exc_info:
        publish_files_relative(
            root_dir=root_dir,
            run_name="live_004",
            staging_dir=staging,
            files={"clips/evt-1.mp4": clip},
        )
    assert exc_info.value.errno == errno.ENOTSUP
    assert not (root_dir / "live_004" / "clips" / "evt-1.mp4").exists()


def test_publish_files_relative_handles_not_implemented_replace_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    staging = tmp_path / "staging"
    staging.mkdir()
    clip = staging / "evt-1.mp4"
    clip.write_bytes(b"CLIP")

    opened, _ = _track_fds(monkeypatch)

    def unsupported_replace(*args, **kwargs):
        raise NotImplementedError("dir_fd replace unavailable")

    monkeypatch.setattr(secure_files.os, "replace", unsupported_replace)
    with pytest.raises(OSError) as exc_info:
        publish_files_relative(
            root_dir=root_dir,
            run_name="live_005",
            staging_dir=staging,
            files={"clips/evt-1.mp4": clip},
        )
    assert exc_info.value.errno == errno.ENOTSUP
    assert not (root_dir / "live_005" / "clips" / "evt-1.mp4").exists()
    assert len(opened) == 0


def test_publish_files_relative_rejects_fifo_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    staging = tmp_path / "staging"
    staging.mkdir()
    fifo = staging / "evt-1.mp4"
    os.mkfifo(fifo)

    opened, _ = _track_fds(monkeypatch)
    with pytest.raises(secure_files.UnsafeEvidencePathError):
        publish_files_relative(
            root_dir=root_dir,
            run_name="live_006",
            staging_dir=staging,
            files={"clips/evt-1.mp4": fifo},
        )
    assert not (root_dir / "live_006" / "clips" / "evt-1.mp4").exists()
    assert len(opened) == 0


def test_camera_wall_media_reexports_shared_primitives() -> None:
    from lumen.dashboard import camera_wall_media

    assert camera_wall_media.PrivateMediaResponse is secure_files.PrivateMediaResponse
    assert camera_wall_media.PRIVATE_MEDIA_HEADERS is secure_files.PRIVATE_MEDIA_HEADERS
