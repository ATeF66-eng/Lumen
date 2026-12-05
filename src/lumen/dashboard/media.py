"""Loopback HTTP Byte-Range media server for synchronized HTML video replay (D1).

Browsers block ``file://`` URLs inside Streamlit HTML components and require HTTP
``206 Partial Content`` byte-range responses to scrub ``<video>.currentTime`` cleanly.
This helper binds strictly to ``127.0.0.1`` on an ephemeral port and serves only
explicitly allowlisted ``.mp4`` paths produced by local pipeline runs.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import re
import threading
from collections.abc import Iterable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

logger = logging.getLogger(__name__)


class StreamlitMediaAdapter:
    """Allowlisted adapter over Streamlit's built-in same-origin ``/media`` endpoint.

    Streamlit Community Cloud terminates TLS at its proxy. A loopback URL cannot
    work from the visitor's browser, so public mode registers only the validated
    demo MP4 files with Streamlit's media manager and returns a relative
    ``media/<id>`` URL. The browser resolves it against the current Streamlit
    app origin, including Community Cloud's ``/~/+/`` iframe prefix.
    """

    def __init__(
        self,
        *,
        allowed_root: Path,
        allowed_files: Iterable[Path] | None = None,
    ) -> None:
        self.allowed_root = Path(allowed_root).resolve()
        self.allowed_files = (
            frozenset(Path(path).resolve() for path in allowed_files)
            if allowed_files is not None
            else None
        )

    def is_allowed(self, path: Path) -> bool:
        """Return true only for allowlisted, non-empty MP4 files beneath the demo root."""
        try:
            resolved = Path(path).resolve()
        except OSError:
            return False
        if not resolved.is_relative_to(self.allowed_root):
            return False
        if self.allowed_files is not None and resolved not in self.allowed_files:
            return False
        if resolved.suffix.lower() != ".mp4":
            return False
        try:
            return resolved.is_file() and resolved.stat().st_size > 0
        except OSError:
            return False

    def register(self, path: Path, *, coordinates: str) -> str | None:
        """Register ``path`` with Streamlit and return a same-origin media URL."""
        if not self.is_allowed(path):
            return None
        if not coordinates.strip():
            return None
        try:
            from streamlit import runtime

            manager = runtime.get_instance().media_file_mgr
            url = manager.add(str(Path(path).resolve()), "video/mp4", coordinates)
        except Exception:
            logger.exception(
                "streamlit same-origin media registration failed",
                extra={"context": {"coordinates": coordinates}},
            )
            return None
        if not url:
            return None
        # Community Cloud serves the app under a path prefix such as ``/~/+/``.
        # A root-absolute ``/media/<id>`` URL escapes that prefix and returns the
        # HTML shell instead of the video, so keep the path relative.
        return url.removeprefix("/")


class LocalMediaServer:
    """Allowlisted loopback HTTP Range server for local dashboard playback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[str, Path] = {}
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(HTTPStatus.NO_CONTENT)
                self._write_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_HEAD(self) -> None:  # noqa: N802
                self._serve(send_body=False)

            def do_GET(self) -> None:  # noqa: N802
                self._serve(send_body=True)

            def _write_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Range")
                self.send_header(
                    "Access-Control-Expose-Headers",
                    "Content-Length, Content-Range, Accept-Ranges",
                )

            def _serve(self, *, send_body: bool) -> None:
                path_part = self.path.split("?", 1)[0]
                if not path_part.startswith("/media/"):
                    self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                    return
                token = path_part[len("/media/") :]
                target = server_ref.lookup(token)
                if target is None or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Media not registered")
                    return

                size = target.stat().st_size
                ctype = mimetypes.guess_type(target.name)[0] or "video/mp4"
                range_header = self.headers.get("Range")
                start, end = 0, max(0, size - 1)
                partial = False
                if range_header:
                    match = _RANGE_RE.match(range_header.strip())
                    if not match:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self._write_cors_headers()
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    raw_start, raw_end = match.groups()
                    if raw_start and raw_end:
                        start, end = int(raw_start), min(int(raw_end), size - 1)
                    elif raw_start:
                        start = int(raw_start)
                        end = max(start, size - 1)
                    elif raw_end:
                        suffix = int(raw_end)
                        start = max(0, size - suffix)
                        end = max(0, size - 1)
                    if size == 0 or start > end or start >= size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self._write_cors_headers()
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    partial = True

                length = max(0, end - start + 1) if size > 0 else 0
                self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
                self._write_cors_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-store")
                if partial:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()

                if not send_body or length == 0:
                    return
                with target.open("rb") as handle:
                    handle.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = handle.read(min(65536, remaining))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                        remaining -= len(chunk)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="lumen-demo-media",
            daemon=True,
        )
        self._thread.start()

    def register(self, path: Path) -> str:
        """Allowlist a local video path and return its loopback HTTP URL."""
        resolved = Path(path).resolve()
        stat = resolved.stat()
        key_material = f"{resolved.as_posix()}:{stat.st_mtime_ns}:{os.getpid()}".encode()
        token = hashlib.sha256(key_material).hexdigest()[:20] + resolved.suffix.lower()
        with self._lock:
            self._files[token] = resolved
        return f"http://127.0.0.1:{self.port}/media/{token}"

    def lookup(self, token: str) -> Path | None:
        """Return the registered path for ``token``, or ``None`` if unknown."""
        with self._lock:
            return self._files.get(token)

    def close(self) -> None:
        """Shut down the loopback server."""
        self._httpd.shutdown()
        self._httpd.server_close()
