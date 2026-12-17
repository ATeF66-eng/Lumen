"""Camera check, motion estimation, and optional preprocessing tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from lumen.camera.check import check_video
from lumen.camera.motion import MotionMonitor, estimate_motion
from lumen.camera.preprocess import Preprocessor
from lumen.config import PreprocessConfig


def _pattern_frame(shift: int = 0) -> np.ndarray:
    frame = np.full((240, 320, 3), 35, dtype=np.uint8)
    rng = np.random.default_rng(7)
    for _ in range(40):
        x = int(rng.integers(0, 260))
        y = int(rng.integers(0, 200))
        cv2.rectangle(
            frame,
            (x + shift, y),
            (x + shift + 20, y + 16),
            (220, 220, 220),
            -1,
        )
    return frame


def test_camera_check_distinguishes_static_and_shifted_clips(
    static_pattern_video: Path,
    shifted_pattern_video: Path,
) -> None:
    static = check_video(
        static_pattern_video,
        target_fps=10.0,
        max_frames=20,
        motion_threshold_px=3.0,
    )
    assert static.width == 320
    assert static.height == 240
    assert static.source_fps == pytest.approx(10.0)
    assert static.duration_s == pytest.approx(1.5)
    assert static.analyzed_frames == 15
    assert static.laplacian_variance > 0.0
    assert 0.0 < static.brightness < 255.0
    assert static.contrast > 0.0
    assert static.verdict == "static"
    assert static.frames_with_motion == 0
    assert static.motion_median_px == pytest.approx(0.0, abs=0.5)

    moving = check_video(
        shifted_pattern_video,
        target_fps=10.0,
        max_frames=20,
        motion_threshold_px=3.0,
    )
    assert moving.verdict == "moving"
    assert moving.frames_with_motion >= 13
    assert moving.motion_median_px is not None
    assert moving.motion_median_px > 3.0
    assert moving.motion_p95_px is not None
    assert moving.motion_p95_px >= moving.motion_median_px
    assert any("fix the mount" in note for note in moving.recommendations)
    assert "moving" in moving.as_dict()["verdict"]


def test_camera_check_json_shape(static_pattern_video: Path) -> None:
    result = check_video(static_pattern_video, target_fps=10.0, max_frames=5)
    payload = result.as_dict()
    assert set(payload) == {
        "path",
        "width",
        "height",
        "source_fps",
        "duration_s",
        "source_frames",
        "analyzed_frames",
        "sampled_fps",
        "laplacian_variance",
        "brightness",
        "contrast",
        "motion_median_px",
        "motion_p95_px",
        "motion_max_px",
        "motion_threshold_px",
        "frames_with_motion",
        "verdict",
        "recommendations",
    }
    assert payload["sampled_fps"] == pytest.approx(10.0)
    assert isinstance(payload["recommendations"], list)


def test_camera_check_rejects_invalid_options(static_pattern_video: Path) -> None:
    with pytest.raises(ValueError, match="target_fps"):
        check_video(static_pattern_video, target_fps=0.0)
    with pytest.raises(ValueError, match="max_frames"):
        check_video(static_pattern_video, max_frames=0)
    with pytest.raises(ValueError, match="motion_threshold_px"):
        check_video(static_pattern_video, motion_threshold_px=0.0)


def test_motion_monitor_reports_aggregate_stats() -> None:
    monitor = MotionMonitor(threshold_px=3.0)
    assert monitor.update(_pattern_frame(0)) is None
    assert monitor.update(_pattern_frame(0)) is not None
    assert monitor.update(_pattern_frame(6)) is not None
    summary = monitor.summary()
    assert summary.frames_analyzed == 2
    assert summary.frames_with_motion == 1
    assert summary.threshold_px == pytest.approx(3.0)
    assert summary.expected_static is True
    assert summary.exceeded is False
    assert summary.median_motion_px is not None
    assert summary.p95_motion_px is not None
    assert summary.max_motion_px is not None

    monitor.update(_pattern_frame(12))
    assert monitor.summary().frames_with_motion == 2
    assert monitor.summary().exceeded is True

    monitor.reset()
    assert monitor.summary().frames_analyzed == 0
    assert monitor.summary().exceeded is False


def test_estimate_motion_handles_mismatched_frames() -> None:
    assert estimate_motion(_pattern_frame(0), np.zeros((10, 10, 3), dtype=np.uint8)) is None
    assert estimate_motion(_pattern_frame(0), _pattern_frame(1)) is not None


def test_motion_monitor_matches_pairwise_estimates_when_native_size_changes() -> None:
    first = _pattern_frame(0)
    shifted = _pattern_frame(6)
    larger = cv2.resize(first, (640, 480))
    larger_shifted = cv2.resize(shifted, (640, 480))
    monitor = MotionMonitor(threshold_px=3.0, max_width=160)

    assert monitor.update(first) is None
    assert monitor.update(shifted) == estimate_motion(first, shifted, max_width=160)
    assert monitor.update(larger) is None
    assert monitor.update(larger_shifted) == estimate_motion(larger, larger_shifted, max_width=160)
    assert monitor.summary().frames_analyzed == 2


def test_preprocessing_is_off_by_default() -> None:
    config = PreprocessConfig()
    assert config.enabled is False
    frame = _pattern_frame(0)
    assert Preprocessor(config).apply(frame) is frame


def test_stabilization_restores_reference_space() -> None:
    preprocessor = Preprocessor(PreprocessConfig(stabilize=True))
    reference = _pattern_frame(0)
    shifted = _pattern_frame(6)
    aligned_reference = preprocessor.apply(reference)
    aligned_shifted = preprocessor.apply(shifted)

    assert aligned_reference is reference
    assert aligned_shifted is not shifted
    assert aligned_shifted.shape == reference.shape
    raw_error = float(np.abs(reference.astype(np.float64) - shifted.astype(np.float64)).mean())
    aligned_error = float(
        np.abs(reference.astype(np.float64) - aligned_shifted.astype(np.float64)).mean()
    )
    assert aligned_error < raw_error * 0.1


def test_preprocessing_steps_are_deterministic() -> None:
    config = PreprocessConfig(
        enhance=True,
        denoise=True,
        sharpen=True,
        deinterlace=True,
    )
    frame = _pattern_frame(2)
    first = Preprocessor(config).apply(frame)
    second = Preprocessor(config).apply(frame)
    assert np.array_equal(first, second)
    assert first is not frame


def test_preprocess_config_rejects_invalid_stabilizer_bounds() -> None:
    with pytest.raises(ValueError, match="stabilize_min_inliers"):
        PreprocessConfig(stabilize=True, stabilize_max_corners=4, stabilize_min_inliers=5)
