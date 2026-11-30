"""Motion-only tracklet stitching tests."""

from __future__ import annotations

import numpy as np
import pytest

from lumen.config import TrackerConfig, TrackStitchingConfig
from lumen.perception.base import PerceptionError
from lumen.perception.factory import build_tracker
from lumen.perception.fake import FakeTracker
from lumen.perception.stitching import TrackStitcher
from lumen.schemas import Detection, ModelInfo

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")


def person(bbox: tuple[float, float, float, float]) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=0.9,
        track_id=None,
        model=MODEL,
    )


class _ScriptedTracker:
    """Return scripted track ids so stitching logic is tested without a real tracker."""

    def __init__(self, ids: list[list[int]]) -> None:
        self._ids = ids
        self._calls = 0
        self.reset_calls = 0
        self._model_info = MODEL

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    def update(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
        video_time_s: float | None = None,
    ) -> list[Detection]:
        del frame, video_time_s
        ids = self._ids[min(self._calls, len(self._ids) - 1)]
        self._calls += 1
        return [
            detection.model_copy(update={"track_id": track_id})
            for detection, track_id in zip(detections, ids, strict=True)
        ]

    def reset(self) -> None:
        self.reset_calls += 1


def _stitcher(ids: list[list[int]], **overrides: object) -> TrackStitcher:
    settings = {
        "enabled": True,
        "max_gap_s": 2.0,
        "max_dist_person_heights": 1.5,
        "min_size_similarity": 0.5,
        **overrides,
    }
    config = TrackStitchingConfig.model_validate(settings)
    return TrackStitcher(_ScriptedTracker(ids), config)


def _update(
    stitcher: TrackStitcher,
    time_s: float,
    bbox: tuple[float, float, float, float],
) -> Detection:
    result = stitcher.update([person(bbox)], video_time_s=time_s)
    assert len(result) == 1
    return result[0]


def _first_two_frames(stitcher: TrackStitcher) -> None:
    first = _update(stitcher, 0.0, (10.0, 10.0, 30.0, 110.0))
    second = _update(stitcher, 0.5, (20.0, 10.0, 40.0, 110.0))
    assert first.track_id == 1
    assert second.track_id == 1


def test_stitching_merges_a_motion_consistent_gap() -> None:
    stitcher = _stitcher([[1], [1], [2]])
    _first_two_frames(stitcher)

    merged = _update(stitcher, 1.5, (40.0, 10.0, 60.0, 110.0))

    assert merged.track_id == 1
    assert merged.stitched_from == 2


def test_stitching_rejects_a_distant_new_track() -> None:
    stitcher = _stitcher([[1], [1], [2]])
    _first_two_frames(stitcher)

    rejected = _update(stitcher, 1.5, (400.0, 10.0, 420.0, 110.0))

    assert rejected.track_id == 2
    assert rejected.stitched_from is None


def test_stitching_rejects_a_different_box_size() -> None:
    stitcher = _stitcher([[1], [1], [2]])
    _first_two_frames(stitcher)

    rejected = _update(stitcher, 1.5, (20.0, 10.0, 80.0, 110.0))

    assert rejected.track_id == 2
    assert rejected.stitched_from is None


def test_stitching_rejects_a_gap_longer_than_the_limit() -> None:
    stitcher = _stitcher([[1], [1], [2]])
    _first_two_frames(stitcher)

    rejected = _update(stitcher, 3.0, (70.0, 10.0, 90.0, 110.0))

    assert rejected.track_id == 2
    assert rejected.stitched_from is None


def test_stitching_instances_do_not_share_state_across_cameras() -> None:
    camera_a = _stitcher([[1], [2]])
    camera_b = _stitcher([[2]])

    _update(camera_a, 0.0, (10.0, 10.0, 30.0, 110.0))
    merged = _update(camera_a, 1.0, (30.0, 10.0, 50.0, 110.0))
    isolated = _update(camera_b, 1.0, (30.0, 10.0, 50.0, 110.0))

    assert merged.track_id == 1
    assert merged.stitched_from == 2
    assert isolated.track_id == 2
    assert isolated.stitched_from is None


def test_stitching_reset_clears_history() -> None:
    stitcher = _stitcher([[1], [2]])
    _update(stitcher, 0.0, (10.0, 10.0, 30.0, 110.0))

    stitcher.reset()
    fresh = _update(stitcher, 1.0, (20.0, 10.0, 40.0, 110.0))

    assert fresh.track_id == 2
    assert fresh.stitched_from is None


def test_stitching_requires_video_time() -> None:
    stitcher = _stitcher([[1]])
    with pytest.raises(PerceptionError, match="video_time_s"):
        stitcher.update([person((10.0, 10.0, 30.0, 110.0))])


def test_factory_wraps_tracker_only_when_stitching_is_enabled() -> None:
    plain = build_tracker(TrackerConfig(backend="fake"))
    stitched = build_tracker(
        TrackerConfig(
            backend="fake",
            stitching=TrackStitchingConfig(enabled=True),
        )
    )

    assert isinstance(plain, FakeTracker)
    assert isinstance(stitched, TrackStitcher)
    assert stitched.model_info is not None
    assert stitched.model_info.name == "fake-tracker"


def test_stitching_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError):
        TrackStitchingConfig(max_gap_s=0.0)
    with pytest.raises(ValueError):
        TrackStitchingConfig(max_dist_person_heights=0.0)
    with pytest.raises(ValueError):
        TrackStitchingConfig(min_size_similarity=0.0)
