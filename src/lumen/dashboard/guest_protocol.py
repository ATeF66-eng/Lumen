"""Messages between the dashboard and a visitor-detection process, and checks on uploaded pictures.

One message is a small JSON object and an optional picture, each after its 4-byte length. Pictures
travel as plain bytes. The dashboard never decodes them: it only reads the size in the JPEG header.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

_MAX_META = 64_000
#: Upper limit for one picture in either direction.
MAX_PAYLOAD = 4_000_000

#: JPEG quality of the pictures sent back, matching what the browser sends for each profile.
JPEG_QUALITY = {"low": 55, "medium": 70, "high": 78}


def write_message(stream: BinaryIO, meta: dict[str, Any], payload: bytes = b"") -> None:
    """Write one message completely."""
    head = json.dumps(meta).encode()
    stream.write(struct.pack(">I", len(head)) + head + struct.pack(">I", len(payload)) + payload)
    stream.flush()


def _part(stream: BinaryIO, limit: int) -> bytes | None:
    head = stream.read(4)
    if len(head) < 4:
        return None
    length = struct.unpack(">I", head)[0]
    if length > limit:
        raise ValueError("message is too large")
    data = stream.read(length)
    return data if len(data) == length else None


def read_message(stream: BinaryIO) -> tuple[dict[str, Any], bytes] | None:
    """Return the next message, or None when the other side is gone."""
    head = _part(stream, _MAX_META)
    if head is None:
        return None
    meta = json.loads(head)
    if not isinstance(meta, dict):
        raise ValueError("message is not an object")
    payload = _part(stream, MAX_PAYLOAD)
    return None if payload is None else (meta, payload)


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Read width and height from a JPEG header without decoding the picture."""
    if not data.startswith(b"\xff\xd8"):
        return None
    at, end = 2, len(data)
    while at + 4 <= end:
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        length = int.from_bytes(data[at + 2:at + 4], "big")
        if length < 2 or marker in {0xD8, 0xD9, 0xDA}:
            return None
        # Every start-of-frame marker except the tables that share the range.
        if 0xC0 <= marker <= 0xCF and marker not in {0xC4, 0xC8, 0xCC}:
            if length < 8 or at + 9 > end:
                return None
            height = int.from_bytes(data[at + 5:at + 7], "big")
            width = int.from_bytes(data[at + 7:at + 9], "big")
            return (width, height) if width and height else None
        at += 2 + length
    return None
