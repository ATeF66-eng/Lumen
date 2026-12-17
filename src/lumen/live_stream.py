"""Shared wire format for the worker and the authenticated dashboard proxy."""

from collections.abc import AsyncIterator

import anyio

from lumen.ingestion.latest_frame import LatestFrameBuffer

BOUNDARY = "lumen-frame"
CONTENT_TYPE = f"multipart/x-mixed-replace; boundary={BOUNDARY}"
MEDIA_HEADERS = {
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "X-Accel-Buffering": "no",
}


async def mjpeg_frames(frames: LatestFrameBuffer[bytes]) -> AsyncIterator[bytes]:
    """Read the newest JPEG after each send, so slow viewers never queue frames."""
    cursor = 0
    while not frames.closed:
        item = await anyio.to_thread.run_sync(frames.wait, cursor, 0.25, abandon_on_cancel=True)
        if item is None:
            continue
        cursor, jpeg = item
        yield (
            f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
            f"Content-Length: {len(jpeg)}\r\n\r\n"
        ).encode() + jpeg + b"\r\n"
