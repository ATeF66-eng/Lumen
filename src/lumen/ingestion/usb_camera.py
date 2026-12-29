"""Read a Windows camera device by its DirectShow identifier."""

from __future__ import annotations

import re
import shutil
import subprocess
from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np

from lumen.config import get_settings
from lumen.ingestion.latest_frame import LatestFrameBuffer
from lumen.ingestion.live import CapturedFrame
from lumen.ingestion.video import VideoError

WIDTH, HEIGHT, CAPTURE_FPS = 960, 540, 30
_FRAME_BYTES = WIDTH * HEIGHT * 3
_DEVICE = re.compile(r'"(.+)" \((video|audio|none)\)\s*$')
_ALTERNATIVE = re.compile(r'Alternative name "(.+)"\s*$')


@dataclass(frozen=True)
class CameraDevice:
    label: str
    identifier: str

    @property
    def camera_id(self) -> str:
        return "usb-" + sha256(self.identifier.casefold().encode()).hexdigest()[:20]


def _ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise VideoError("Install FFmpeg with DirectShow support and add it to the Windows PATH.")
    return executable


def list_cameras() -> tuple[CameraDevice, ...]:
    command = [_ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoError("Windows camera discovery did not complete.") from exc
    if "Unknown input format" in result.stderr:
        raise VideoError("The installed FFmpeg build needs DirectShow support.")
    cameras = []
    label = None
    for line in result.stderr.splitlines():
        if match := _DEVICE.search(line):
            label = match[1] if match[2] == "video" else None
        elif label and (match := _ALTERNATIVE.search(line)):
            cameras.append(CameraDevice(label, match[1]))
            label = None
    return tuple(cameras)


def encode_preview(image: np.ndarray) -> str:
    """Encode a native-size preview that authenticated sessions can share."""
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 76])
    return b64encode(jpeg).decode("ascii") if ok else ""


class UsbCapture:
    """Continuously drain video, retaining one frame even while inference is busy."""

    def __init__(self, device: CameraDevice, stop: Event) -> None:
        self._device = device
        self.stop = stop
        self.frames: LatestFrameBuffer[CapturedFrame] = LatestFrameBuffer()

    def _command(self) -> list[str]:
        filters = (
            f"fps={CAPTURE_FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2"
        )
        return [
            _ffmpeg(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-fflags",
            "nobuffer",
            "-probesize",
            "32",
            "-analyzeduration",
            "1",
            "-f",
            "dshow",
            "-rtbufsize",
            "8M",
            "-i",
            f"video={self._device.identifier}",
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            filters,
            "-pix_fmt",
            "bgr24",
            "-c:v",
            "rawvideo",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]

    def __enter__(self) -> UsbCapture:
        if get_settings().privacy_locked:
            raise VideoError("Live camera capture is disabled pending owner approval.")
        try:
            self._process = subprocess.Popen(
                self._command(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise VideoError("Could not open the selected Windows camera.") from exc
        self._reader = Thread(target=self._read_frames, name="lumen-usb-reader", daemon=True)
        self._reader.start()
        return self

    def _read_frames(self) -> None:
        stream = self._process.stdout
        assert stream is not None
        try:
            while not self.stop.is_set() and len(data := stream.read(_FRAME_BYTES)) == _FRAME_BYTES:
                image = np.frombuffer(data, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3))
                self.frames.publish(CapturedFrame(image, monotonic(), CAPTURE_FPS, 0))
        finally:
            self.frames.close()

    def __exit__(self, *_: object) -> None:
        self.frames.close()
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._reader.join()
        if self._process.stdout is not None:
            self._process.stdout.close()
