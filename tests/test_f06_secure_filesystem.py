"""Deterministic regression tests for PR #7 finding F-06.

Covers:
1. Descriptor-backed API clip delivery (``GET /clips/{clip_id}``) and
   ``PrivateMediaResponse``: pinned descriptor behavior, ``pathsend``
   suppression, HEAD/Range handling, symlink/FIFO/dir/empty rejection,
   raw-upload exclusion, privacy lock, camera scope, and deterministic
   file/ancestor replacement races.
2. Descriptor-relative anonymous live evidence publication
   (``stage_anonymous_file``, ``publish_files_at``, and ``PublishedEvidence``)
   across ``Repository.append_live_event()``: directory-swap redirection
   prevention, root-swap after pin, no-overwrite guarantees, identity-checked
   LIFO rollback, descriptor leak checks on success, failure, and
   ``BaseException``, partial failure rollback, short/interrupted/zero writes,
   DB commit failure & lost-commit reconciliation, idempotent retries, CI 3.11
   ``os.stat(..., dir_fd=..., follow_symlinks=False)`` detection, Linux
   ``open_dir_nofollow`` ignoring mutable ``TMPDIR`` shortcuts, FIFO rejection,
   and fail-closed behavior when ``dir_fd``/``O_TMPFILE`` primitives are
   unavailable.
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
    StagedFile,
    UnsafeEvidencePathError,
    open_anonymous_evidence_file,
    open_confined_regular_file,
    open_dir_nofollow,
    publish_files_at,
    stage_anonymous_file,
    validate_unnormalized_root,
    verified_proc_fd_path,
)
from tests.helpers import make_event, make_manifest, seed_run

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX dir_fd and O_NOFOLLOW regression tests require POSIX",
)

# Gate only real Linux O_TMPFILE execution on OS capability (not on our own
# detection helper) so CI detection regressions on Linux fail loudly.
_requires_anonymous_staging = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "O_TMPFILE"),
    reason="anonymous O_TMPFILE staging requires Linux with O_TMPFILE",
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


def test_detect_posix_dir_fd_support_handles_py311_missing_lstat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate CPython 3.11 on Linux where os.lstat is falsely absent from os.supports_dir_fd.
    base_dir_fd = {os.open, os.mkdir, os.unlink, os.stat}
    monkeypatch.setattr(secure_files.os, "supports_dir_fd", set(base_dir_fd))
    monkeypatch.setattr(secure_files.os, "supports_follow_symlinks", {os.stat, os.link})
    assert secure_files._detect_posix_dir_fd_support() is True

    # Missing os.stat in supports_dir_fd must fail closed.
    monkeypatch.setattr(secure_files.os, "supports_dir_fd", {os.open, os.mkdir, os.unlink})
    assert secure_files._detect_posix_dir_fd_support() is False

    # Missing os.stat in supports_follow_symlinks must fail closed.
    monkeypatch.setattr(secure_files.os, "supports_dir_fd", set(base_dir_fd))
    monkeypatch.setattr(secure_files.os, "supports_follow_symlinks", {os.link})
    assert secure_files._detect_posix_dir_fd_support() is False


def test_open_dir_nofollow_linux_ignores_mutable_tempdir_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux-only walk-from-root check")
    real_target = tmp_path / "real-tmp"
    real_target.mkdir()
    sym_tmp = tmp_path / "sym-tmp"
    sym_tmp.symlink_to(real_target)
    child = sym_tmp / "live_out"
    real_child = real_target / "live_out"
    real_child.mkdir()
    monkeypatch.setenv("TMPDIR", str(sym_tmp))

    with pytest.raises(UnsafeEvidencePathError):
        validate_unnormalized_root(child)

    with pytest.raises(UnsafeEvidencePathError):
        open_dir_nofollow(child, create=False)

    # Confirm the walk starts at "/" with O_DIRECTORY | O_NOFOLLOW.
    seen_root_calls: list[tuple[object, int]] = []
    real_open = os.open

    def spy_open(path, flags, *args, **kwargs):
        if "dir_fd" not in kwargs or kwargs["dir_fd"] is None:
            seen_root_calls.append((path, flags))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(secure_files.os, "open", spy_open)
    fd = open_dir_nofollow(real_child, create=False)
    try:
        assert seen_root_calls
        root_path, root_flags = seen_root_calls[0]
        assert Path(root_path) == Path("/")
        assert root_flags & os.O_DIRECTORY
        assert root_flags & os.O_NOFOLLOW
    finally:
        os.close(fd)


@_requires_anonymous_staging
def test_stage_anonymous_file_has_no_names_and_handles_short_eintr_zero_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    root_fd = open_dir_nofollow(root_dir, create=False)
    opened, _ = _track_fds(monkeypatch)
    seen_flags: list[tuple[object, int, int]] = []
    real_open = secure_files.os.open
    real_write = os.write

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        if (flags & os.O_TMPFILE) == os.O_TMPFILE:
            seen_flags.append((path, flags, mode))
        return real_open(path, flags, mode, *args, **kwargs)

    write_calls = 0

    def choppy_write(fd, data):
        nonlocal write_calls
        write_calls += 1
        if write_calls == 1:
            raise InterruptedError("simulated signal")
        if write_calls == 2:
            raise OSError(errno.EINTR, "simulated EINTR")
        return real_write(fd, bytes(data)[:3])

    monkeypatch.setattr(secure_files.os, "open", spy_open)
    monkeypatch.setattr(secure_files.os, "write", choppy_write)
    payload = b"0123456789ABCDEF"
    try:
        with open_anonymous_evidence_file(root_fd, payload, mode=0o600) as staged:
            assert seen_flags == [(".", os.O_TMPFILE | os.O_RDWR | os.O_NOFOLLOW, 0o600)]
            assert not (seen_flags[0][1] & os.O_EXCL)
            assert list(root_dir.iterdir()) == []
            assert staged.st_size == len(payload)
            assert os.fstat(staged.fd).st_nlink == 0
            assert os.pread(staged.fd, len(payload), 0) == payload
            assert verified_proc_fd_path(staged, require_unlinked=True) == f"/proc/self/fd/{staged.fd}"
        assert len(opened) == 0

        # Zero-byte write fails closed with EIO and closes the anonymous fd.
        monkeypatch.setattr(secure_files.os, "write", lambda fd, data: 0)
        with pytest.raises(OSError) as exc_info:
            stage_anonymous_file(root_fd, b"payload", mode=0o600)
        assert exc_info.value.errno == errno.EIO
        assert list(root_dir.iterdir()) == []
        assert len(opened) == 0
    finally:
        os.close(root_fd)


@_requires_anonymous_staging
def test_stage_anonymous_file_handles_unsupported_filesystem_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    root_fd = open_dir_nofollow(root_dir, create=False)
    real_open = os.open
    try:
        for err in (errno.EOPNOTSUPP, errno.EINVAL, errno.EISDIR):
            hits = 0

            def fail_tmpfile(path, flags, mode=0o777, *args, _err=err, **kwargs):
                nonlocal hits
                if (flags & os.O_TMPFILE) == os.O_TMPFILE:
                    hits += 1
                    raise OSError(_err, "O_TMPFILE unsupported")
                return real_open(path, flags, mode, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(secure_files.os, "open", fail_tmpfile)
                with pytest.raises(OSError) as exc_info:
                    stage_anonymous_file(root_fd, b"payload")
                assert exc_info.value.errno == errno.ENOTSUP
            assert hits == 1
            assert list(root_dir.iterdir()) == []
    finally:
        os.close(root_fd)


@_requires_anonymous_staging
def test_publish_files_at_pins_dir_fd_against_directory_and_root_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    moved_root = tmp_path / "outputs-original"
    attacker_root = tmp_path / "attacker-root"
    attacker_root.mkdir()
    attacker_root_sentinel = attacker_root / "sentinel.mp4"
    attacker_root_sentinel.write_bytes(b"ROOT-SENTINEL-KEEP")

    attacker_dir = tmp_path / "attacker-target"
    attacker_dir.mkdir()
    sentinel = attacker_dir / "evt-1.mp4"
    sentinel.write_bytes(b"DO-NOT-OVERWRITE")

    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    # Swap the root directory path on disk AFTER pinning root_fd.
    root_dir.rename(moved_root)
    root_dir.symlink_to(attacker_root)

    staged = stage_anonymous_file(root_fd, b"NEW-LIVE-CLIP")
    assert list(moved_root.iterdir()) == []
    assert list(attacker_root.iterdir()) == [attacker_root_sentinel]

    real_link = os.link
    swapped = False
    moved_clips = moved_root / "live_001" / "clips-original"

    def swap_clips_dir_before_link(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
        nonlocal swapped
        if not swapped:
            swapped = True
            clips_dir = moved_root / "live_001" / "clips"
            clips_dir.rename(moved_clips)
            clips_dir.symlink_to(attacker_dir)
        return real_link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(secure_files.os, "link", swap_clips_dir_before_link)

    handle = publish_files_at(
        root_fd=root_fd,
        run_name="live_001",
        files={"clips/evt-1.mp4": staged},
    )
    assert swapped
    # Attacker sentinels were NEVER touched; file landed in the original pinned inode.
    assert attacker_root_sentinel.read_bytes() == b"ROOT-SENTINEL-KEEP"
    assert sentinel.read_bytes() == b"DO-NOT-OVERWRITE"
    assert (moved_clips / "evt-1.mp4").read_bytes() == b"NEW-LIVE-CLIP"
    # Borrowed root_fd + staged.fd remain open, plus all opened destination
    # dir_fds (target_fd and clips_fd) retained until handle.close().
    assert not _fd_is_closed(root_fd)
    assert not _fd_is_closed(staged.fd)
    assert len(opened) == 4

    # Rollback removes only from the pinned original inode, never touching sentinels.
    handle.rollback()
    assert not (moved_clips / "evt-1.mp4").exists()
    assert sentinel.read_bytes() == b"DO-NOT-OVERWRITE"
    assert attacker_root_sentinel.read_bytes() == b"ROOT-SENTINEL-KEEP"
    handle.close()
    # Borrowed fds are still open until caller closes them.
    assert len(opened) == 2
    os.close(staged.fd)
    os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_publish_files_at_never_overwrites_existing_or_dangling_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    clips_dir = root_dir / "live_ow" / "clips"
    clips_dir.mkdir(parents=True)
    existing = clips_dir / "existing.mp4"
    existing.write_bytes(b"KEEP-EXISTING")
    dangling = clips_dir / "dangling.mp4"
    dangling_target = tmp_path / "never-created.mp4"
    dangling.symlink_to(dangling_target)

    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        with open_anonymous_evidence_file(root_fd, b"NEW-1") as s1, pytest.raises(FileExistsError):
            publish_files_at(root_fd=root_fd, run_name="live_ow", files={"clips/existing.mp4": s1})
        with open_anonymous_evidence_file(root_fd, b"NEW-2") as s2, pytest.raises(FileExistsError):
            publish_files_at(root_fd=root_fd, run_name="live_ow", files={"clips/dangling.mp4": s2})
        assert existing.read_bytes() == b"KEEP-EXISTING"
        assert dangling.is_symlink()
        assert not dangling_target.exists()
    finally:
        os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_rollback_skips_substituted_file_and_closes_all_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()

    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    with (
        open_anonymous_evidence_file(root_fd, b"CLIP-BYTES") as clip,
        open_anonymous_evidence_file(root_fd, b"FRAME-BYTES") as frame,
    ):
        handle = publish_files_at(
            root_fd=root_fd,
            run_name="live_002",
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
        # Double close is a safe no-op.
        handle.close()
    os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_partial_publish_failure_lifo_rollback_and_base_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    existing_dir = root_dir / "live_003" / "clips"
    existing_dir.mkdir(parents=True)
    existing = existing_dir / "existing.mp4"
    existing.write_bytes(b"EXISTING-FILE")

    real_link = os.link
    real_unlink = os.unlink
    unlink_order: list[str] = []

    def spy_unlink(path, *, dir_fd=None):
        unlink_order.append(str(path))
        return real_unlink(path, dir_fd=dir_fd)

    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    for exc_to_raise in (OSError(errno.ENOSPC, "simulated disk full"), KeyboardInterrupt("cancel")):
        unlink_order.clear()
        calls = 0

        def fail_third(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True, _err=exc_to_raise):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise _err
            return real_link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

        with monkeypatch.context() as patch:
            patch.setattr(secure_files.os, "link", fail_third)
            patch.setattr(secure_files.os, "unlink", spy_unlink)
            with (
                open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
                open_anonymous_evidence_file(root_fd, b"FRAME-1") as frame1,
                open_anonymous_evidence_file(root_fd, b"FRAME-2") as frame2,
            ):
                with pytest.raises(type(exc_to_raise)):
                    publish_files_at(
                        root_fd=root_fd,
                        run_name="live_003",
                        files={
                            "clips/evt-1.mp4": clip,
                            "keyframes/evt-1_start.jpg": frame1,
                            "keyframes/evt-1_end.jpg": frame2,
                        },
                    )
                # Borrowed fds are still open until ExitStack closes them.
                assert not _fd_is_closed(root_fd)
                assert not _fd_is_closed(clip.fd)
        assert unlink_order == ["evt-1_start.jpg", "evt-1.mp4"]
        assert not (existing_dir / "evt-1.mp4").exists()
        assert not (root_dir / "live_003" / "keyframes" / "evt-1_start.jpg").exists()
        assert not (root_dir / "live_003" / "keyframes" / "evt-1_end.jpg").exists()
        assert existing.read_bytes() == b"EXISTING-FILE"
        assert len(opened) == 1  # only root_fd
    os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_partial_publish_identity_mismatch_never_unlinks_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    real_link = os.link
    calls = 0

    def swap_after_second_link(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
        nonlocal calls
        calls += 1
        real_link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)
        if calls == 2:
            os.unlink(dst, dir_fd=dst_dir_fd)
            sub_fd = os.open(dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=dst_dir_fd)
            os.write(sub_fd, b"SUBSTITUTED-NEVER-UNLINK")
            os.close(sub_fd)

    opened, _ = _track_fds(monkeypatch)
    monkeypatch.setattr(secure_files.os, "link", swap_after_second_link)
    root_fd = open_dir_nofollow(root_dir, create=False)
    with (
        open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
        open_anonymous_evidence_file(root_fd, b"FRAME-1") as frame,
        pytest.raises(OSError) as exc_info,
    ):
        publish_files_at(
            root_fd=root_fd,
            run_name="live_sub",
            files={"clips/evt-1.mp4": clip, "keyframes/evt-1_start.jpg": frame},
        )
    os.close(root_fd)
    assert exc_info.value.errno == errno.ELOOP
    assert not (root_dir / "live_sub" / "clips" / "evt-1.mp4").exists()
    assert (root_dir / "live_sub" / "keyframes" / "evt-1_start.jpg").read_bytes() == b"SUBSTITUTED-NEVER-UNLINK"
    assert len(opened) == 0


@_requires_anonymous_staging
def test_partial_publish_post_link_lstat_eio_rolls_back_orphan_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    real_lstat_at = secure_files._lstat_at
    real_unlink = os.unlink
    failed_once = False
    unlink_order: list[str] = []

    def fail_first_post_link_lstat(name: str, dir_fd: int) -> os.stat_result:
        nonlocal failed_once
        if not failed_once and name == "evt-1.mp4":
            failed_once = True
            raise OSError(errno.EIO, "transient post-link stat error")
        return real_lstat_at(name, dir_fd)

    def spy_unlink(path, *, dir_fd=None):
        unlink_order.append(str(path))
        return real_unlink(path, dir_fd=dir_fd)

    opened, _ = _track_fds(monkeypatch)
    monkeypatch.setattr(secure_files, "_lstat_at", fail_first_post_link_lstat)
    monkeypatch.setattr(secure_files.os, "unlink", spy_unlink)
    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
            open_anonymous_evidence_file(root_fd, b"FRAME-1") as frame,
            pytest.raises(OSError) as exc_info,
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_eio",
                files={"clips/evt-1.mp4": clip, "keyframes/evt-1_start.jpg": frame},
            )
        assert exc_info.value.errno == errno.EIO
        assert failed_once
        assert unlink_order == ["evt-1.mp4"]
        assert not (root_dir / "live_eio" / "clips" / "evt-1.mp4").exists()
        assert not (root_dir / "live_eio" / "keyframes" / "evt-1_start.jpg").exists()
        assert len(opened) == 1  # borrowed root_fd only

        # Retry with fresh anonymous files succeeds because no orphan remains.
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-RETRY") as clip2,
            open_anonymous_evidence_file(root_fd, b"FRAME-RETRY") as frame2,
        ):
            handle = publish_files_at(
                root_fd=root_fd,
                run_name="live_eio",
                files={"clips/evt-1.mp4": clip2, "keyframes/evt-1_start.jpg": frame2},
            )
            assert (root_dir / "live_eio" / "clips" / "evt-1.mp4").read_bytes() == b"CLIP-RETRY"
            assert (root_dir / "live_eio" / "keyframes" / "evt-1_start.jpg").read_bytes() == b"FRAME-RETRY"
            handle.close()
    finally:
        os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_partial_publish_link_succeeds_then_raises_base_exception_rolls_back_lifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    real_link = os.link
    real_unlink = os.unlink
    unlink_order: list[str] = []
    calls = 0

    def link_then_interrupt(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
        nonlocal calls
        calls += 1
        real_link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)
        if calls == 2:
            raise KeyboardInterrupt("interrupted right after second link succeeded")

    def spy_unlink(path, *, dir_fd=None):
        unlink_order.append(str(path))
        return real_unlink(path, dir_fd=dir_fd)

    opened, _ = _track_fds(monkeypatch)
    monkeypatch.setattr(secure_files.os, "link", link_then_interrupt)
    monkeypatch.setattr(secure_files.os, "unlink", spy_unlink)
    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
            open_anonymous_evidence_file(root_fd, b"FRAME-1") as frame,
            pytest.raises(KeyboardInterrupt, match="interrupted right after second link"),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_intr",
                files={"clips/evt-1.mp4": clip, "keyframes/evt-1_start.jpg": frame},
            )
        assert not _fd_is_closed(root_fd)
    finally:
        os.close(root_fd)
    assert unlink_order == ["evt-1_start.jpg", "evt-1.mp4"]
    assert not (root_dir / "live_intr" / "clips" / "evt-1.mp4").exists()
    assert not (root_dir / "live_intr" / "keyframes" / "evt-1_start.jpg").exists()
    assert len(opened) == 0


@_requires_anonymous_staging
def test_partial_publish_handoff_retains_all_fds_and_close_is_fd_reuse_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    sentinel = tmp_path / "reused-sentinel.bin"
    sentinel.write_bytes(b"SENTINEL")

    real_open = os.open
    real_close = os.close
    opened: set[int] = set()
    close_calls: dict[int, int] = {}
    target_fd_box: list[int] = []
    reused_fd_box: list[int] = []
    interrupted = False

    def spy_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.add(fd)
        return fd

    def spy_close(fd):
        nonlocal interrupted
        close_calls[fd] = close_calls.get(fd, 0) + 1
        result = real_close(fd)
        opened.discard(fd)
        if not interrupted and target_fd_box and fd == target_fd_box[0]:
            interrupted = True
            # Immediately reopen an unrelated file to simulate kernel FD reuse
            # right after target_fd was closed, then interrupt close().
            reused_fd = real_open(sentinel, os.O_RDONLY)
            reused_fd_box.append(reused_fd)
            raise KeyboardInterrupt("interrupted right after real close")
        return result

    real_open_subdir = secure_files.open_or_create_subdir_nofollow

    def capture_target_fd(parent_fd: int, name: str, *, mode: int = 0o750) -> int:
        fd = real_open_subdir(parent_fd, name, mode=mode)
        if name == "live_handoff":
            target_fd_box.append(fd)
        return fd

    monkeypatch.setattr(secure_files.os, "open", spy_open)
    monkeypatch.setattr(secure_files.os, "close", spy_close)
    monkeypatch.setattr(secure_files, "open_or_create_subdir_nofollow", capture_target_fd)

    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
            open_anonymous_evidence_file(root_fd, b"FRAME-1") as frame,
        ):
            close_calls.clear()
            handle = publish_files_at(
                root_fd=root_fd,
                run_name="live_handoff",
                files={"clips/evt-1.mp4": clip, "a/b/evt-1_start.jpg": frame},
            )
            # All opened destination dir FDs (target_fd, clips, a, b) are retained
            # until handle.close(); no early close runs during handoff.
            assert not interrupted
            assert close_calls == {}
            assert len(handle._owned_dir_fds) == 4
            dst_fds = list(handle._owned_dir_fds)
            with pytest.raises(KeyboardInterrupt, match="interrupted right after real close"):
                handle.close()
            # Calling close() again never retries the released/reused FD.
            handle.close()
    finally:
        os.close(root_fd)

    assert interrupted
    # Every destination FD was attempted and closed exactly once even after
    # target_fd's close raised KeyboardInterrupt.
    for fd in dst_fds:
        assert close_calls[fd] == 1
    assert reused_fd_box
    reused_fd = reused_fd_box[0]
    try:
        assert reused_fd == target_fd_box[0]
        assert os.pread(reused_fd, 8, 0) == b"SENTINEL"
    finally:
        real_close(reused_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_append_live_event_callback_interrupt_rolls_back_immediately_while_locked(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "live_" + "e" * 32
    outputs = tmp_path / "outputs"
    outputs.mkdir(parents=True)
    run_dir = outputs / run_id
    initial = make_manifest(run_id=run_id, status=RunStatus.RUNNING).model_copy(
        update={"timestamp_source": TimestampSource.CLI},
    )
    event = make_event(
        event_id=f"evt_{run_id}_0001",
        run_id=run_id,
        clip_path=f"clips/evt_{run_id}_0001.mp4",
    ).model_copy(update={"timestamp_source": TimestampSource.CLI, "model_info": initial.models})
    repository.save_run(initial, run_dir, live_key_id="camera-key")

    opened, _ = _track_fds(monkeypatch)
    write_session_calls = 0
    in_write_session = False
    unlinked_while_locked = False
    original_write_session = repository.database.write_session
    real_unlink = os.unlink

    @contextmanager
    def spy_write_session(*, read_committed: bool = False):
        nonlocal write_session_calls, in_write_session
        write_session_calls += 1
        if write_session_calls > 1:
            raise StorageError("DB unavailable during callback failure must not be queried")
        in_write_session = True
        try:
            with original_write_session(read_committed=read_committed) as session:
                yield session
        finally:
            in_write_session = False

    def spy_unlink(path, *, dir_fd=None):
        nonlocal unlinked_while_locked
        if in_write_session:
            unlinked_while_locked = True
        return real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(repository.database, "write_session", spy_write_session)
    monkeypatch.setattr(secure_files.os, "unlink", spy_unlink)
    root_fd = open_dir_nofollow(outputs, create=False)
    try:
        with open_anonymous_evidence_file(root_fd, b"TX-INTERRUPT") as staged:
            def publish_then_interrupt(publication: PublishedEvidence) -> PublishedEvidence:
                publish_files_at(
                    root_fd=root_fd,
                    run_name=run_dir.name,
                    files={f"clips/evt_{run_id}_0001.mp4": staged},
                    publication=publication,
                )
                raise KeyboardInterrupt("cancelled after link before callback return")

            with pytest.raises(KeyboardInterrupt, match="cancelled after link"):
                repository.append_live_event(
                    event, run_dir, "camera-key", "digest-1", publish_then_interrupt,
                )
    finally:
        os.close(root_fd)

    # Rolled back immediately inside the serialized write_session with NO second DB lookup.
    assert write_session_calls == 1
    assert unlinked_while_locked
    assert repository.get_event(event.event_id) is None
    assert not (run_dir / f"clips/evt_{run_id}_0001.mp4").exists()
    assert len(opened) == 0


def test_postgresql_write_session_read_committed_before_advisory_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from lumen.storage.db import Database

    db = Database("sqlite:///:memory:")
    db._memory_write_lock = None
    executed: list[str] = []
    fake_session = MagicMock()
    fake_session.execute.side_effect = lambda stmt: executed.append(str(stmt))
    monkeypatch.setattr(db.engine.dialect, "name", "postgresql")
    monkeypatch.setattr(db, "_session_factory", lambda: fake_session)

    with db.write_session(read_committed=True):
        pass

    assert executed[0] == "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"
    assert "pg_advisory_xact_lock" in executed[1]

    executed.clear()
    with db.write_session():
        pass
    assert not any("SET TRANSACTION ISOLATION LEVEL" in sql for sql in executed)
    assert any("pg_advisory_xact_lock" in sql for sql in executed)
    db.dispose()


@_requires_anonymous_staging
def test_verified_proc_fd_path_rejects_procfs_source_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    real_stat = os.stat
    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        with open_anonymous_evidence_file(root_fd, b"ORIGINAL-DATA") as staged:
            proc_target = f"/proc/self/fd/{staged.fd}"
            orig_info = real_stat(proc_target, follow_symlinks=True)

            def fake_stat_wrong_ino(path, *args, **kwargs):
                if path == proc_target:
                    return os.stat_result((
                        orig_info.st_mode,
                        orig_info.st_ino + 1,
                        orig_info.st_dev,
                        orig_info.st_nlink,
                        orig_info.st_uid,
                        orig_info.st_gid,
                        orig_info.st_size,
                        orig_info.st_atime,
                        orig_info.st_mtime,
                        orig_info.st_ctime,
                    ))
                return real_stat(path, *args, **kwargs)

            monkeypatch.setattr(secure_files.os, "stat", fake_stat_wrong_ino)
            with pytest.raises(UnsafeEvidencePathError, match="procfs descriptor link identity mismatch"):
                verified_proc_fd_path(staged, require_unlinked=True)
            with pytest.raises(UnsafeEvidencePathError):
                publish_files_at(
                    root_fd=root_fd,
                    run_name="live_proc_sub",
                    files={"clips/evt-1.mp4": staged},
                )
            assert not (root_dir / "live_proc_sub").exists()
    finally:
        os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_publish_files_at_target_fd_registration_interrupt_leaves_to_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    opened, _ = _track_fds(monkeypatch)
    tracked_close = secure_files.os.close
    close_calls: dict[int, int] = {}

    def spy_close(fd):
        close_calls[fd] = close_calls.get(fd, 0) + 1
        return tracked_close(fd)

    monkeypatch.setattr(secure_files.os, "close", spy_close)

    class InterruptAfterAppendList(list):
        def append(self, value):
            super().append(value)
            raise KeyboardInterrupt("interrupted right after append")

    class InterruptBeforeAppendList(list):
        def append(self, value):
            raise KeyboardInterrupt("interrupted before append")

    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        # Case 1: append succeeded before raising -> left to handle, closed once by handle.close().
        pub_after = PublishedEvidence([], [])
        pub_after._owned_dir_fds = InterruptAfterAppendList()
        close_calls.clear()
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
            pytest.raises(KeyboardInterrupt, match="after append"),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_reg_after",
                files={"clips/evt-1.mp4": clip},
                publication=pub_after,
            )
        assert len(pub_after._owned_dir_fds) == 1
        target_fd = pub_after._owned_dir_fds[0]
        assert close_calls.get(target_fd, 0) == 0
        pub_after.close()
        assert close_calls[target_fd] == 1

        # Case 2: append failed before registering -> closed once immediately by _close_if_unowned.
        pub_before = PublishedEvidence([], [])
        pub_before._owned_dir_fds = InterruptBeforeAppendList()
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-2") as clip2,
            pytest.raises(KeyboardInterrupt, match="before append"),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_reg_before",
                files={"clips/evt-2.mp4": clip2},
                publication=pub_before,
            )
        assert pub_before._owned_dir_fds == []
        pub_before.close()

        # Case 3: child subdir append succeeded before raising -> left to handle, closed once.
        class InterruptAfterSecondAppendList(list):
            def append(self, value):
                super().append(value)
                if len(self) == 2:
                    raise KeyboardInterrupt("interrupted right after subdir append")

        pub_subdir = PublishedEvidence([], [])
        pub_subdir._owned_dir_fds = InterruptAfterSecondAppendList()
        close_calls.clear()
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-3") as clip3,
            pytest.raises(KeyboardInterrupt, match="after subdir append"),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_reg_subdir",
                files={"clips/evt-3.mp4": clip3},
                publication=pub_subdir,
            )
        assert len(pub_subdir._owned_dir_fds) == 2
        for fd in pub_subdir._owned_dir_fds:
            assert close_calls.get(fd, 0) == 0
        owned_snapshot = list(pub_subdir._owned_dir_fds)
        pub_subdir.close()
        for fd in owned_snapshot:
            assert close_calls[fd] == 1
    finally:
        tracked_close(root_fd)
    assert len(opened) == 0


def test_open_dir_nofollow_parent_close_interrupt_transfers_child_and_is_fd_reuse_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "a" / "b" / "c"
    target.mkdir(parents=True)
    sentinel = tmp_path / "parent-reused.bin"
    sentinel.write_bytes(b"SENTINEL")

    real_open = os.open
    real_close = os.close
    opened: set[int] = set()
    close_calls: dict[int, int] = {}
    reused_fd_box: list[int] = []
    closed_parent_box: list[int] = []
    interrupted = False

    def spy_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.add(fd)
        return fd

    def spy_close(fd):
        nonlocal interrupted
        close_calls[fd] = close_calls.get(fd, 0) + 1
        result = real_close(fd)
        opened.discard(fd)
        if not interrupted:
            interrupted = True
            closed_parent_box.append(fd)
            reused_fd = real_open(sentinel, os.O_RDONLY)
            reused_fd_box.append(reused_fd)
            raise KeyboardInterrupt("interrupted right after real parent close")
        return result

    monkeypatch.setattr(secure_files.os, "open", spy_open)
    monkeypatch.setattr(secure_files.os, "close", spy_close)

    with pytest.raises(KeyboardInterrupt, match="after real parent close"):
        open_dir_nofollow(target, create=False)

    assert interrupted
    parent_fd = closed_parent_box[0]
    reused_fd = reused_fd_box[0]
    try:
        # Parent FD was never double-closed; child FD was closed cleanly.
        assert close_calls[parent_fd] == 1
        assert reused_fd == parent_fd
        assert os.pread(reused_fd, 8, 0) == b"SENTINEL"
        assert len(opened) == 0
    finally:
        real_close(reused_fd)


@_requires_anonymous_staging
def test_append_live_event_reconciliation_conflict_and_lookup_failure(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lumen.storage.models import LiveEventReceiptRow

    outputs = tmp_path / "outputs"
    outputs.mkdir(parents=True)
    run_id = "live_" + "9" * 32
    run_dir = outputs / run_id
    initial = make_manifest(run_id=run_id, status=RunStatus.RUNNING).model_copy(
        update={"timestamp_source": TimestampSource.CLI},
    )
    event = make_event(
        event_id=f"evt_{run_id}_0001",
        run_id=run_id,
        clip_path=f"clips/evt_{run_id}_0001.mp4",
    ).model_copy(update={"timestamp_source": TimestampSource.CLI, "model_info": initial.models})
    repository.save_run(initial, run_dir, live_key_id="camera-key")

    original_tx = repository.database.write_session
    opened, _ = _track_fds(monkeypatch)

    # 1. Reconciliation lookup failure preserves published evidence and closes all FDs.
    tx_calls: list[bool] = []

    @contextmanager
    def fail_tx_and_lookup(*, read_committed: bool = False):
        tx_calls.append(read_committed)
        if len(tx_calls) == 1:
            with original_tx(read_committed=read_committed) as session:
                yield session
                raise StorageError("ambiguous commit")
        raise StorageError("reconciliation lookup unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(repository.database, "write_session", fail_tx_and_lookup)
        root_fd = open_dir_nofollow(outputs, create=False)
        try:
            with (
                open_anonymous_evidence_file(root_fd, b"KEEP-ON-LOOKUP-ERR") as staged,
                pytest.raises(StorageError, match="ambiguous commit"),
            ):
                repository.append_live_event(
                    event,
                    run_dir,
                    "camera-key",
                    "digest-1",
                    lambda publication: publish_files_at(
                        root_fd=root_fd,
                        run_name=run_dir.name,
                        files={f"clips/evt_{run_id}_0001.mp4": staged},
                        publication=publication,
                    ),
                )
        finally:
            os.close(root_fd)
    assert tx_calls == [False, True]
    preserved_clip = run_dir / f"clips/evt_{run_id}_0001.mp4"
    assert preserved_clip.read_bytes() == b"KEEP-ON-LOOKUP-ERR"
    preserved_stat = preserved_clip.stat()
    assert len(opened) == 0

    # 1b. Once DB recovers with receipt still absent, retry safely borrows the
    #     matching preserved file (same inode, never deleted/altered) and commits.
    root_fd = open_dir_nofollow(outputs, create=False)
    try:
        with open_anonymous_evidence_file(root_fd, b"KEEP-ON-LOOKUP-ERR") as staged:
            assert repository.append_live_event(
                event,
                run_dir,
                "camera-key",
                "digest-1",
                lambda publication: publish_files_at(
                    root_fd=root_fd,
                    run_name=run_dir.name,
                    files={f"clips/evt_{run_id}_0001.mp4": staged},
                    publication=publication,
                    allow_reuse_identical=True,
                ),
            )
    finally:
        os.close(root_fd)
    assert repository.get_event(event.event_id) is not None
    after_stat = preserved_clip.stat()
    assert (after_stat.st_dev, after_stat.st_ino) == (preserved_stat.st_dev, preserved_stat.st_ino)
    assert preserved_clip.read_bytes() == b"KEEP-ON-LOOKUP-ERR"
    assert len(opened) == 0

    # 1c. Subsequent retry is idempotent and never calls publish_evidence.
    called = False

    def should_not_publish(pub: PublishedEvidence) -> PublishedEvidence:
        nonlocal called
        called = True
        return pub

    assert repository.append_live_event(event, run_dir, "camera-key", "digest-1", should_not_publish)
    assert not called

    # 2. Existing receipt with conflicting digest/run_id preserves published evidence.
    event2_id = f"evt_{run_id}_0002"
    clip2 = f"clips/{event2_id}.mp4"
    event2 = event.model_copy(update={
        "event_id": event2_id,
        "evidence": event.evidence.model_copy(update={"clip_path": clip2}),
    })
    tx_calls = []

    @contextmanager
    def conflicting_receipt_after_lost_commit(*, read_committed: bool = False):
        tx_calls.append(read_committed)
        if len(tx_calls) == 1:
            with original_tx(read_committed=read_committed) as session:
                yield session
                # Mutate the receipt to simulate a conflicting row committed for event_id.
                row = session.get(LiveEventReceiptRow, event2_id)
                row.digest = "different-digest"
            raise StorageError("lost ack after conflicting commit")
        with original_tx(read_committed=read_committed) as session:
            yield session

    with monkeypatch.context() as patch:
        patch.setattr(repository.database, "write_session", conflicting_receipt_after_lost_commit)
        root_fd = open_dir_nofollow(outputs, create=False)
        try:
            with (
                open_anonymous_evidence_file(root_fd, b"KEEP-ON-CONFLICT") as staged,
                pytest.raises(StorageError, match="lost ack after conflicting commit"),
            ):
                repository.append_live_event(
                    event2,
                    run_dir,
                    "camera-key",
                    "digest-2",
                    lambda publication: publish_files_at(
                        root_fd=root_fd,
                        run_name=run_dir.name,
                        files={clip2: staged},
                        publication=publication,
                    ),
                )
        finally:
            os.close(root_fd)
    assert tx_calls == [False, True]
    assert (run_dir / clip2).read_bytes() == b"KEEP-ON-CONFLICT"
    assert len(opened) == 0


@_requires_anonymous_staging
def test_publish_files_at_reuse_identical_security_and_partial_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    clips_dir = root_dir / "live_reuse" / "clips"
    clips_dir.mkdir(parents=True)

    payload = b"A" * 70000 + b"TAIL-BYTES"
    good = clips_dir / "good.mp4"
    good.write_bytes(payload)
    os.chmod(good, 0o600)
    good_stat = good.stat()

    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        # 1. Standalone default (allow_reuse_identical=False) still rejects EEXIST.
        with (
            open_anonymous_evidence_file(root_fd, payload) as staged,
            pytest.raises(FileExistsError),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_reuse",
                files={"clips/good.mp4": staged},
            )

        # 2. allow_reuse_identical=True without caller-owned publication fails closed.
        with (
            open_anonymous_evidence_file(root_fd, payload) as staged,
            pytest.raises(UnsafeEvidencePathError),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_reuse",
                files={"clips/good.mp4": staged},
                allow_reuse_identical=True,
            )

        # 3. Matching multi-chunk file is borrowed (NOT enrolled in rollback),
        #    while a newly linked second file IS rolled back on partial failure.
        real_link = os.link
        link_calls = 0

        def fail_third_link(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
            nonlocal link_calls
            link_calls += 1
            if link_calls == 3:
                raise OSError(errno.ENOSPC, "disk full on third entry")
            return real_link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks)

        with monkeypatch.context() as patch:
            patch.setattr(secure_files.os, "link", fail_third_link)
            pub = PublishedEvidence([], [])
            try:
                with (
                    open_anonymous_evidence_file(root_fd, payload) as s_good,
                    open_anonymous_evidence_file(root_fd, b"NEW-FRAME") as s_new,
                    open_anonymous_evidence_file(root_fd, b"THIRD-FAIL") as s_third,
                    pytest.raises(OSError, match="disk full on third entry"),
                ):
                    publish_files_at(
                        root_fd=root_fd,
                        run_name="live_reuse",
                        files={
                            "clips/good.mp4": s_good,
                            "keyframes/new_start.jpg": s_new,
                            "keyframes/new_end.jpg": s_third,
                        },
                        publication=pub,
                        allow_reuse_identical=True,
                    )
                assert [entry.name for entry in pub.entries] == ["new_start.jpg", "new_end.jpg"]
                pub.rollback()
            finally:
                pub.close()

        # Borrowed file is untouched (same inode & bytes); newly linked file removed.
        after_good = good.stat()
        assert (after_good.st_dev, after_good.st_ino) == (good_stat.st_dev, good_stat.st_ino)
        assert good.read_bytes() == payload
        assert not (root_dir / "live_reuse" / "keyframes" / "new_start.jpg").exists()

        # 4. Reject symlink, dangling symlink, FIFO, hardlink, unsafe modes,
        #    different bytes (in 2nd chunk), different size, foreign UID, and
        #    metadata change during verification.
        target_outside = tmp_path / "outside.mp4"
        target_outside.write_bytes(payload)
        os.chmod(target_outside, 0o600)

        bad_cases: list[tuple[str, bytes]] = []

        sym = clips_dir / "sym.mp4"
        sym.symlink_to(target_outside)
        bad_cases.append(("clips/sym.mp4", payload))

        dangling = clips_dir / "dangling.mp4"
        dangling.symlink_to(tmp_path / "missing.mp4")
        bad_cases.append(("clips/dangling.mp4", payload))

        fifo = clips_dir / "fifo.mp4"
        os.mkfifo(fifo)
        bad_cases.append(("clips/fifo.mp4", payload))

        hl_src = tmp_path / "hl_src.mp4"
        hl_src.write_bytes(payload)
        os.chmod(hl_src, 0o600)
        hl_dst = clips_dir / "hardlink.mp4"
        os.link(hl_src, hl_dst)
        bad_cases.append(("clips/hardlink.mp4", payload))

        for bad_mode in (0o644, 0o640, 0o700, 0o4600):
            m_path = clips_dir / f"mode_{bad_mode:o}.mp4"
            m_path.write_bytes(payload)
            os.chmod(m_path, bad_mode)
            bad_cases.append((f"clips/mode_{bad_mode:o}.mp4", payload))

        diff_second_chunk = clips_dir / "diff_chunk.mp4"
        diff_second_chunk.write_bytes(b"A" * 70000 + b"TAIL-BYTEX")
        os.chmod(diff_second_chunk, 0o600)
        bad_cases.append(("clips/diff_chunk.mp4", payload))

        diff_size = clips_dir / "diff_size.mp4"
        diff_size.write_bytes(payload + b"!")
        os.chmod(diff_size, 0o600)
        bad_cases.append(("clips/diff_size.mp4", payload))

        for rel, data in bad_cases:
            pub = PublishedEvidence([], [])
            try:
                with (
                    open_anonymous_evidence_file(root_fd, data) as s_bad,
                    pytest.raises(FileExistsError),
                ):
                    publish_files_at(
                        root_fd=root_fd,
                        run_name="live_reuse",
                        files={rel: s_bad},
                        publication=pub,
                        allow_reuse_identical=True,
                    )
                assert pub.entries == ()
            finally:
                pub.close()

        # Foreign UID rejected.
        with monkeypatch.context() as patch:
            patch.setattr(secure_files.os, "geteuid", lambda: os.getuid() + 1)
            pub = PublishedEvidence([], [])
            try:
                with (
                    open_anonymous_evidence_file(root_fd, payload) as s_uid,
                    pytest.raises(FileExistsError),
                ):
                    publish_files_at(
                        root_fd=root_fd,
                        run_name="live_reuse",
                        files={"clips/good.mp4": s_uid},
                        publication=pub,
                        allow_reuse_identical=True,
                    )
            finally:
                pub.close()

        # Metadata mutation between initial check and post-read recheck rejected.
        real_lstat_at = secure_files._lstat_at
        lstat_calls = 0

        def mutated_recheck(name: str, dir_fd: int) -> os.stat_result:
            nonlocal lstat_calls
            info = real_lstat_at(name, dir_fd)
            if name == "good.mp4":
                lstat_calls += 1
                if lstat_calls == 2:
                    return os.stat_result((
                        info.st_mode,
                        info.st_ino,
                        info.st_dev,
                        info.st_nlink,
                        info.st_uid,
                        info.st_gid,
                        info.st_size,
                        info.st_atime,
                        info.st_mtime + 1,
                        info.st_ctime,
                    ))
            return info

        with monkeypatch.context() as patch:
            patch.setattr(secure_files, "_lstat_at", mutated_recheck)
            pub = PublishedEvidence([], [])
            try:
                with (
                    open_anonymous_evidence_file(root_fd, payload) as s_mut,
                    pytest.raises(FileExistsError),
                ):
                    publish_files_at(
                        root_fd=root_fd,
                        run_name="live_reuse",
                        files={"clips/good.mp4": s_mut},
                        publication=pub,
                        allow_reuse_identical=True,
                    )
            finally:
                pub.close()

        # Every rejected entry remains intact and untouched.
        assert good.read_bytes() == payload
        assert sym.is_symlink()
        assert dangling.is_symlink()
        assert hl_dst.stat().st_nlink == 2
        assert target_outside.read_bytes() == payload
    finally:
        os.close(root_fd)
    assert len(opened) == 0


@_requires_anonymous_staging
def test_append_live_event_reconciliation_rollback_runs_under_lock_before_retry(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir(parents=True)
    run_id = "live_" + "d" * 32
    run_dir = outputs / run_id
    clip_rel = f"clips/evt_{run_id}_0001.mp4"
    initial = make_manifest(run_id=run_id, status=RunStatus.RUNNING).model_copy(
        update={"timestamp_source": TimestampSource.CLI},
    )
    event = make_event(
        event_id=f"evt_{run_id}_0001",
        run_id=run_id,
        clip_path=clip_rel,
    ).model_copy(update={"timestamp_source": TimestampSource.CLI, "model_info": initial.models})
    repository.save_run(initial, run_dir, live_key_id="camera-key")

    original_tx = repository.database.write_session
    real_unlink = os.unlink
    opened, _ = _track_fds(monkeypatch)
    tx_calls: list[bool] = []
    in_reconciliation_lock = False
    unlinked_under_lock = False
    retry_ran = False
    retry_succeeded = False

    def spy_unlink(path, *, dir_fd=None):
        nonlocal unlinked_under_lock
        if in_reconciliation_lock:
            unlinked_under_lock = True
        return real_unlink(path, dir_fd=dir_fd)

    @contextmanager
    def overlapping_write_session(*, read_committed: bool = False):
        nonlocal in_reconciliation_lock, retry_ran, retry_succeeded
        tx_calls.append(read_committed)
        call_index = len(tx_calls)
        if call_index == 1:
            with original_tx(read_committed=read_committed) as session:
                yield session
                raise StorageError("first commit failed")
        elif call_index == 2:
            in_reconciliation_lock = True
            try:
                with original_tx(read_committed=read_committed) as session:
                    yield session
            finally:
                in_reconciliation_lock = False
            # Simulate a concurrent retry immediately after reconciliation releases
            # its serialized lock (if rollback had happened after lock exit, this
            # retry would borrow the file, commit, and the first request would
            # unlink the committed file!).
            retry_ran = True
            retry_root_fd = open_dir_nofollow(outputs, create=False)
            try:
                with open_anonymous_evidence_file(retry_root_fd, b"RECOVER-ME") as retry_staged:
                    retry_succeeded = repository.append_live_event(
                        event,
                        run_dir,
                        "camera-key",
                        "digest-1",
                        lambda publication: publish_files_at(
                            root_fd=retry_root_fd,
                            run_name=run_dir.name,
                            files={clip_rel: retry_staged},
                            publication=publication,
                            allow_reuse_identical=True,
                        ),
                    )
            finally:
                os.close(retry_root_fd)
        else:
            with original_tx(read_committed=read_committed) as session:
                yield session

    monkeypatch.setattr(repository.database, "write_session", overlapping_write_session)
    monkeypatch.setattr(secure_files.os, "unlink", spy_unlink)
    root_fd = open_dir_nofollow(outputs, create=False)
    try:
        with (
            open_anonymous_evidence_file(root_fd, b"RECOVER-ME") as staged,
            pytest.raises(StorageError, match="first commit failed"),
        ):
            repository.append_live_event(
                event,
                run_dir,
                "camera-key",
                "digest-1",
                lambda publication: publish_files_at(
                    root_fd=root_fd,
                    run_name=run_dir.name,
                    files={clip_rel: staged},
                    publication=publication,
                    allow_reuse_identical=True,
                ),
            )
    finally:
        os.close(root_fd)

    assert tx_calls[:2] == [False, True]
    assert unlinked_under_lock
    assert retry_ran
    assert retry_succeeded
    assert repository.get_event(event.event_id) is not None
    assert (run_dir / clip_rel).read_bytes() == b"RECOVER-ME"
    assert len(opened) == 0


@_requires_anonymous_staging
def test_partial_publish_constructor_error_closes_target_fd_without_reconstructing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    opened, _ = _track_fds(monkeypatch)
    ctor_calls = 0
    subdir_calls = 0
    real_open_subdir = secure_files.open_or_create_subdir_nofollow

    def fail_ctor(*args, **kwargs):
        nonlocal ctor_calls
        ctor_calls += 1
        raise KeyboardInterrupt("constructor cancelled")

    def spy_subdir(*args, **kwargs):
        nonlocal subdir_calls
        subdir_calls += 1
        return real_open_subdir(*args, **kwargs)

    monkeypatch.setattr(secure_files, "PublishedEvidence", fail_ctor)
    monkeypatch.setattr(secure_files, "open_or_create_subdir_nofollow", spy_subdir)
    root_fd = open_dir_nofollow(root_dir, create=False)
    try:
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP-1") as clip,
            pytest.raises(KeyboardInterrupt, match="constructor cancelled"),
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_ctor",
                files={"clips/evt-1.mp4": clip},
            )
    finally:
        os.close(root_fd)

    assert ctor_calls == 1
    assert subdir_calls == 0
    assert not (root_dir / "live_ctor" / "clips" / "evt-1.mp4").exists()
    assert len(opened) == 0


@_requires_anonymous_staging
def test_repository_append_live_event_commit_failure_lost_commit_and_idempotency(
    repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_id = "live_" + "a" * 32
    outputs = tmp_path / "outputs"
    outputs.mkdir(parents=True)
    run_dir = outputs / run_id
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

    opened, _ = _track_fds(monkeypatch)
    original_tx = repository.database.write_session

    # 1. Commit failure rolls back ONLY files published by this transaction and closes fds.
    fail_once = False

    @contextmanager
    def failing_commit(*, read_committed: bool = False):
        nonlocal fail_once
        with original_tx(read_committed=read_committed) as session:
            yield session
            if not fail_once:
                fail_once = True
                raise StorageError("commit boom")

    with monkeypatch.context() as patch:
        patch.setattr(repository.database, "write_session", failing_commit)
        root_fd = open_dir_nofollow(outputs, create=False)
        try:
            with (
                open_anonymous_evidence_file(root_fd, b"TX-CLIP") as staged,
                pytest.raises(StorageError, match="commit boom"),
            ):
                repository.append_live_event(
                    event,
                    run_dir,
                    "camera-key",
                    "digest-1",
                    lambda publication: publish_files_at(
                        root_fd=root_fd,
                        run_name=run_dir.name,
                        files={f"clips/evt_{run_id}_0001.mp4": staged},
                        publication=publication,
                    ),
                )
        finally:
            os.close(root_fd)
    assert repository.get_event(event.event_id) is None
    assert not (existing_dir / f"evt_{run_id}_0001.mp4").exists()
    assert existing.read_bytes() == b"KEEP-EXISTING"
    assert len(opened) == 0

    # 2. Lost commit response (receipt exists in DB) keeps published files and closes fds.
    lost_once = False

    @contextmanager
    def ambiguous_commit(*, read_committed: bool = False):
        nonlocal lost_once
        with original_tx(read_committed=read_committed) as session:
            yield session
        if not lost_once:
            lost_once = True
            raise StorageError("lost ack after commit")

    with monkeypatch.context() as patch:
        patch.setattr(repository.database, "write_session", ambiguous_commit)
        root_fd = open_dir_nofollow(outputs, create=False)
        try:
            with (
                open_anonymous_evidence_file(root_fd, b"TX-CLIP-2") as staged,
                pytest.raises(StorageError, match="lost ack after commit"),
            ):
                repository.append_live_event(
                    event,
                    run_dir,
                    "camera-key",
                    "digest-1",
                    lambda publication: publish_files_at(
                        root_fd=root_fd,
                        run_name=run_dir.name,
                        files={f"clips/evt_{run_id}_0001.mp4": staged},
                        publication=publication,
                    ),
                )
        finally:
            os.close(root_fd)
    assert repository.get_event(event.event_id) is not None
    assert (existing_dir / f"evt_{run_id}_0001.mp4").read_bytes() == b"TX-CLIP-2"
    assert len(opened) == 0

    # 3. Idempotent retry never calls publish_evidence.
    called = False

    def should_not_run(publication: PublishedEvidence):
        nonlocal called
        called = True
        return publication

    assert repository.append_live_event(event, run_dir, "camera-key", "digest-1", should_not_run)
    assert not called
    assert not repository.append_live_event(event, run_dir, "camera-key", "other-digest", should_not_run)
    assert not called


def test_save_run_live_rejects_symlinks_without_resolving_and_keeps_non_live_unchanged(
    repository: Repository, tmp_path: Path,
) -> None:
    real_dir = tmp_path / "real-out"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym-out"
    sym_dir.symlink_to(real_dir)

    live_id = "live_" + "b" * 32
    live_manifest = make_manifest(run_id=live_id, status=RunStatus.RUNNING).model_copy(
        update={"timestamp_source": TimestampSource.CLI},
    )
    with pytest.raises(UnsafeEvidencePathError):
        repository.save_run(live_manifest, sym_dir / live_id, live_key_id="camera-key")
    assert repository.get_run(live_id) is None

    with pytest.raises(UnsafeEvidencePathError):
        repository.save_run(live_manifest, Path("relative/live"), live_key_id="camera-key")
    assert repository.get_run(live_id) is None

    # Non-live registration keeps existing .resolve() behavior unchanged.
    non_live = make_manifest(run_id="non-live-sym")
    repository.save_run(non_live, sym_dir / "non-live-sym")
    stored = repository.get_run("non-live-sym")
    assert stored is not None
    assert stored.output_dir == (real_dir / "non-live-sym").resolve()


def test_closed_publication_handle_rejects_rollback() -> None:
    handle = PublishedEvidence([], [])
    handle.close()
    with pytest.raises(OSError) as exc_info:
        handle.rollback()
    assert exc_info.value.errno == errno.EBADF


def test_publish_files_at_fails_closed_without_dir_fd_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    fake_staged = StagedFile(0, 0, 0, 0)
    monkeypatch.setattr(secure_files, "posix_dir_fd_supported", lambda: False)
    with pytest.raises(OSError) as exc_info:
        publish_files_at(
            root_fd=0,
            run_name="live_004",
            files={"clips/evt-1.mp4": fake_staged},
        )
    assert exc_info.value.errno == errno.ENOTSUP
    with pytest.raises(OSError) as exc_info2:
        stage_anonymous_file(0, b"CLIP")
    assert exc_info2.value.errno == errno.ENOTSUP
    with pytest.raises(OSError) as exc_info3:
        verified_proc_fd_path(fake_staged)
    assert exc_info3.value.errno == errno.ENOTSUP
    assert not (root_dir / "live_004" / "clips" / "evt-1.mp4").exists()


@_requires_anonymous_staging
def test_publish_files_at_handles_not_implemented_link_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)

    def unsupported_link(*args, **kwargs):
        raise NotImplementedError("dir_fd link unavailable")

    monkeypatch.setattr(secure_files.os, "link", unsupported_link)
    try:
        with (
            open_anonymous_evidence_file(root_fd, b"CLIP") as staged,
            pytest.raises(OSError) as exc_info,
        ):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_005",
                files={"clips/evt-1.mp4": staged},
            )
    finally:
        os.close(root_fd)
    assert exc_info.value.errno == errno.ENOTSUP
    assert not (root_dir / "live_005" / "clips" / "evt-1.mp4").exists()
    assert len(opened) == 0


@_requires_anonymous_staging
def test_publish_files_at_rejects_fifo_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_dir = tmp_path / "outputs"
    root_dir.mkdir()
    fifo = tmp_path / "evt-1.mp4"
    os.mkfifo(fifo)

    opened, _ = _track_fds(monkeypatch)
    root_fd = open_dir_nofollow(root_dir, create=False)
    fifo_fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fifo_fd)
        fake_staged = StagedFile(fifo_fd, info.st_dev, info.st_ino, info.st_size)
        with pytest.raises(secure_files.UnsafeEvidencePathError):
            publish_files_at(
                root_fd=root_fd,
                run_name="live_006",
                files={"clips/evt-1.mp4": fake_staged},
            )
    finally:
        os.close(fifo_fd)
        os.close(root_fd)
    assert not (root_dir / "live_006" / "clips" / "evt-1.mp4").exists()
    assert len(opened) == 0


def test_camera_wall_media_reexports_shared_primitives() -> None:
    from lumen.dashboard import camera_wall_media

    assert camera_wall_media.PrivateMediaResponse is secure_files.PrivateMediaResponse
    assert camera_wall_media.PRIVATE_MEDIA_HEADERS is secure_files.PRIVATE_MEDIA_HEADERS
