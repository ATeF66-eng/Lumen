"""Offline tests for RTSP StreamReader, reconnects, and concurrent multi-stream runs."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import get_settings, load_config
from lumen.ingestion.stream import (
    StreamReader,
    StreamRunSpec,
    is_stream_uri,
    run_multi_stream,
    run_stream,
)
from lumen.ingestion.video import VideoError
from lumen.perception import FakeDetector, FakePose, FakeTracker
from lumen.schemas import TimestampSource


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


class _FakeCapture:
    """In-memory VideoCapture double that simulates a transient disconnect before recovering."""

    def __init__(
        self,
        *,
        width: int = 320,
        height: int = 240,
        fps: float = 10.0,
        drop_on_read: int | None = None,
    ) -> None:
        self._width = width
        self._height = height
        self._fps = fps
        self._drop_on_read = drop_on_read
        self._reads = 0
        self._opened = True

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV VideoCapture contract
        return self._opened

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        self._reads += 1
        if self._drop_on_read is not None and self._reads == self._drop_on_read:
            self._drop_on_read = None
            return False, None
        frame = np.full((self._height, self._width, 3), 80, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self._opened = False


def _write_stream_config(
    directory: Path,
    base_payload: dict[str, Any],
    *,
    camera_id: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(base_payload)
    payload["camera"]["id"] = camera_id
    payload["ingestion"]["target_fps"] = 10.0
    payload["perception"]["pose"] = {"enabled": True, "backend": "fake"}
    path = directory / f"{camera_id}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_capture_error_hides_network_source():
    def fail(uri):
        raise RuntimeError(uri)

    with pytest.raises(VideoError, match="^cannot open network stream$"):
        StreamReader("rtsp://example.invalid/private?query", capture_factory=fail)


def test_network_decode_error_does_not_echo_source():
    class BrokenCapture(_FakeCapture):
        def read(self):
            raise RuntimeError("private path")

    with StreamReader("rtsp://example.invalid/private", capture_factory=lambda _: BrokenCapture()) as reader:
        with pytest.raises(VideoError, match="^network stream decode failed$"):
            next(reader.iter_sampled(10))
        assert reader.termination_reason == "decode_exception"


def test_is_stream_uri_detects_network_protocols() -> None:
    assert is_stream_uri("rtsp://camera.local/stream1")
    assert is_stream_uri("https://example.com/feed.mjpg")
    assert not is_stream_uri("data/workingzone/full.mp4")
    assert not is_stream_uri(Path("video.mp4"))


def test_stream_reader_reconnects_after_transient_read_failure(caplog) -> None:
    attempts = 0

    def factory(_uri: str) -> _FakeCapture:
        nonlocal attempts
        assert _uri == "rtsp://camera.local/bay1"
        attempts += 1
        return _FakeCapture(fps=0.0, drop_on_read=2 if attempts == 1 else None)

    with StreamReader(
        "rtsp://camera.local/bay1",
        reconnect_attempts=2,
        reconnect_backoff_s=0.0,
        fallback_fps=10.0,
        capture_factory=factory,
    ) as reader:
        samples = list(reader.iter_sampled(target_fps=10.0, max_frames=3))

    assert attempts == 2
    assert caplog.records[-1].context["source"] == "stream://redacted"
    assert len(samples) == 3
    assert reader.metadata.fps == 10.0
    assert [sample.frame_index for sample in samples] == [0, 1, 2]


def test_run_stream_and_multi_stream_offline(
    tmp_path: Path, config_payload: dict[str, Any]
) -> None:
    cfg_a = load_config(_write_stream_config(tmp_path / "cfgs", config_payload, camera_id="cam_a"))
    cfg_b = load_config(_write_stream_config(tmp_path / "cfgs", config_payload, camera_id="cam_b"))

    single = run_stream(
        source="rtsp://127.0.0.1:8554/cam_a",
        camera_id="cam_a",
        loaded_config=cfg_a,
        output_dir=tmp_path / "out_single",
        max_frames=4,
        reconnect_backoff_s=0.0,
        capture_factory=lambda _src: _FakeCapture(fps=10.0),
        detector=FakeDetector(),
        tracker=FakeTracker(),
        pose_estimator=FakePose(),
    )
    assert single.result.processed_frames == 4
    assert single.processing_fps > 0.0
    manifest_text = single.result.manifest_path.read_text(encoding="utf-8")
    assert "127.0.0.1" not in manifest_text
    assert single.source == "stream://redacted"
    assert single.source in manifest_text
    assert TimestampSource.CLI.value in manifest_text

    summary = run_multi_stream(
        [
            StreamRunSpec(
                source="rtsp://127.0.0.1:8554/cam_a",
                camera_id="cam_a",
                loaded_config=cfg_a,
                output_dir=tmp_path / "multi_a",
            ),
            StreamRunSpec(
                source="rtsp://127.0.0.1:8554/cam_b",
                camera_id="cam_b",
                loaded_config=cfg_b,
                output_dir=tmp_path / "multi_b",
            ),
        ],
        max_workers=2,
        max_frames=3,
        reconnect_backoff_s=0.0,
        capture_factory=lambda _src: _FakeCapture(fps=10.0),
        detector_factory=lambda _spec: FakeDetector(),
        tracker_factory=lambda _spec: FakeTracker(),
        pose_factory=lambda _spec: FakePose(),
    )
    assert len(summary.streams) == 2
    assert sum(item.result.processed_frames for item in summary.streams) == 6
    assert summary.aggregate_fps > 0.0


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def test_stream_cli_help() -> None:
    result = CliRunner().invoke(
        app,
        ["stream", "--help"],
        env={"COLUMNS": "120", "NO_COLOR": "1", "TERM": "dumb"},
    )
    assert result.exit_code == 0
    assert "--reconnect-attempts" in _ANSI_ESCAPE.sub("", result.output)


def test_stream_reader_stops_cleanly_at_file_eof_without_reconnecting(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    for _ in range(5):
        writer.write(np.full((240, 320, 3), 50, dtype=np.uint8))
    writer.release()

    with StreamReader(video_path, reconnect_attempts=3, reconnect_backoff_s=0.0) as reader:
        samples = list(reader.iter_sampled(target_fps=10.0))

    assert len(samples) == 5
