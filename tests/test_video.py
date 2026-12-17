"""Video decoding, sampling, resize mapping, and timestamp provenance tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from lumen.ingestion.camera import (
    TimestampMapper,
    parse_iso_datetime,
    resolve_timestamp_anchor,
)
from lumen.ingestion.video import VideoError, VideoReader, read_video_metadata
from lumen.schemas import TimestampSource


def test_video_metadata(synthetic_video: Path) -> None:
    metadata = read_video_metadata(synthetic_video)
    assert metadata.width == 320
    assert metadata.height == 240
    assert metadata.fps == pytest.approx(10.0)
    assert metadata.frame_count == 30
    assert metadata.duration_s == pytest.approx(3.0)


def test_sampling_and_resize_mapping(synthetic_video: Path) -> None:
    with VideoReader(synthetic_video) as reader:
        samples = list(reader.iter_sampled(target_fps=5.0, max_inference_width=160))

    assert len(samples) == 15
    assert samples[0].frame_index == 0
    assert samples[0].video_time_s == pytest.approx(0.0)
    assert samples[1].frame_index == 2
    assert samples[1].video_time_s == pytest.approx(0.2)
    assert samples[-1].video_time_s == pytest.approx(2.8)
    assert samples[0].image.shape == (120, 160, 3)
    assert samples[0].original.shape == (240, 320, 3)
    assert samples[0].inference_size == (160, 120)
    assert samples[0].native_size == (320, 240)
    assert samples[0].scale_x == pytest.approx(0.5)
    assert samples[0].scale_y == pytest.approx(0.5)


def test_max_frames_limits_processed_frames(synthetic_video: Path) -> None:
    with VideoReader(synthetic_video) as reader:
        samples = list(reader.iter_sampled(target_fps=5.0, max_inference_width=0, max_frames=3))
    assert len(samples) == 3
    assert samples[0].image.shape == samples[0].original.shape


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoError, match="does not exist"):
        VideoReader(tmp_path / "missing.mp4")


def test_reader_cannot_be_iterated_twice(synthetic_video: Path) -> None:
    reader = VideoReader(synthetic_video)
    try:
        list(reader.iter_sampled(target_fps=5.0))
        with pytest.raises(VideoError, match="only be iterated once"):
            list(reader.iter_sampled(target_fps=5.0))
    finally:
        reader.close()


def test_cli_start_time_wins(synthetic_video: Path) -> None:
    container_time = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)
    anchor = resolve_timestamp_anchor(
        "2026-01-01T08:00:00Z",
        synthetic_video,
        container_creation_time=container_time,
        probe_container=False,
    )
    assert anchor.source is TimestampSource.CLI
    assert anchor.wall_clock == datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
    mapper = TimestampMapper(anchor)
    assert mapper.at(1.5) == datetime(2026, 1, 1, 8, 0, 1, 500000, tzinfo=UTC)


def test_container_metadata_is_second_choice(synthetic_video: Path) -> None:
    container_time = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)
    anchor = resolve_timestamp_anchor(
        None,
        synthetic_video,
        container_creation_time=container_time,
        probe_container=False,
    )
    assert anchor.source is TimestampSource.CONTAINER_METADATA
    assert anchor.wall_clock == container_time


def test_relative_timestamp_when_no_anchor(
    synthetic_video: Path, caplog: pytest.LogCaptureFixture
) -> None:
    anchor = resolve_timestamp_anchor(None, synthetic_video, probe_container=False)
    assert anchor.source is TimestampSource.VIDEO_RELATIVE
    assert anchor.wall_clock is None
    assert anchor.warning is not None
    assert "no wall-clock timestamp" in caplog.text
    assert TimestampMapper(anchor).at(1.0) is None


def test_naive_container_time_is_ignored(synthetic_video: Path) -> None:
    anchor = resolve_timestamp_anchor(
        None,
        synthetic_video,
        container_creation_time=datetime(2026, 1, 1, 9, 0, 0),
        probe_container=False,
    )
    assert anchor.source is TimestampSource.VIDEO_RELATIVE


def test_start_time_requires_timezone() -> None:
    with pytest.raises(ValueError, match="timezone"):
        parse_iso_datetime("2026-01-01T08:00:00")
    parsed = parse_iso_datetime("2026-01-01T08:00:00Z")
    assert parsed.tzinfo is UTC


def test_window_seek_preserves_source_sampling(synthetic_video: Path) -> None:
    import numpy as np

    with VideoReader(synthetic_video) as reader:
        full = list(reader.iter_sampled(target_fps=4, max_inference_width=0))
    with VideoReader(synthetic_video) as reader:
        window = list(reader.iter_sampled(target_fps=4, max_inference_width=0, start_s=1.07))
    expected = [sample for sample in full if sample.video_time_s >= 1.07]

    assert [sample.frame_index for sample in window] == [sample.frame_index for sample in expected]
    for actual, reference in zip(window, expected, strict=True):
        np.testing.assert_array_equal(actual.original, reference.original)
