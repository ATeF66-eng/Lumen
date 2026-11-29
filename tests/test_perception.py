"""Perception Protocol implementations: deterministic fakes and ByteTrack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lumen.config import DetectorConfig, TrackerConfig
from lumen.perception.base import PerceptionError
from lumen.perception.detector import model_content_version, resolve_device
from lumen.perception.factory import build_detector, build_tracker
from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.schemas import Detection, ModelInfo

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")


def person(bbox: tuple[float, float, float, float], confidence: float = 0.9) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=confidence,
        track_id=None,
        model=MODEL,
    )


def phone(bbox: tuple[float, float, float, float]) -> Detection:
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=bbox,
        confidence=0.8,
        track_id=None,
        model=MODEL,
    )


def test_fake_detector_returns_person_in_input_pixels() -> None:
    detector = FakeDetector()
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    detections = detector.detect(frame, frame_index=0, camera_id="cam01")
    assert len(detections) == 1
    assert detections[0].class_name == "person"
    assert detections[0].track_id is None
    assert detections[0].model.name == "fake-detector"
    x1, y1, x2, y2 = detections[0].bbox
    assert 0 <= x1 < x2 <= 160
    assert 0 <= y1 < y2 <= 120


def test_fake_detector_script_can_be_empty() -> None:
    detector = FakeDetector(script={2: [person((10.0, 10.0, 30.0, 60.0))]})
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    assert detector.detect(frame, frame_index=0, camera_id="cam01") == []
    assert len(detector.detect(frame, frame_index=2, camera_id="cam01")) == 1


def test_fake_tracker_assigns_stable_ids_and_leaves_phones_untracked() -> None:
    tracker = FakeTracker()
    first = tracker.update([person((10.0, 10.0, 50.0, 100.0)), phone((20.0, 20.0, 30.0, 30.0))])
    second = tracker.update([person((12.0, 10.0, 52.0, 100.0))])
    assert first[0].track_id == 1
    assert first[1].class_name == "cell phone"
    assert first[1].track_id is None
    assert second[0].track_id == 1


def test_fake_tracker_assigns_a_new_id_for_a_distant_person() -> None:
    tracker = FakeTracker(max_age=0)
    first = tracker.update([person((10.0, 10.0, 50.0, 100.0))])
    second = tracker.update([person((200.0, 10.0, 240.0, 100.0))])
    assert first[0].track_id == 1
    assert second[0].track_id == 2


def test_fake_tracker_reset_starts_ids_again() -> None:
    tracker = FakeTracker()
    tracker.update([person((10.0, 10.0, 50.0, 100.0))])
    tracker.reset()
    result = tracker.update([person((10.0, 10.0, 50.0, 100.0))])
    assert result[0].track_id == 1


def test_factory_builds_fake_backends() -> None:
    detector = build_detector(DetectorConfig(backend="fake"))
    tracker = build_tracker(TrackerConfig(backend="fake"))
    assert detector.model_info.name == "fake-detector"
    assert tracker.model_info is not None
    assert tracker.model_info.name == "fake-tracker"


def test_factory_rejects_unimplemented_botsort() -> None:
    with pytest.raises(PerceptionError, match="not implemented"):
        build_tracker(TrackerConfig(backend="botsort"))


def test_resolve_device_auto_returns_a_real_device() -> None:
    assert resolve_device("auto") in {"cpu", "cuda:0"}
    assert resolve_device("cpu") == "cpu"


def test_model_content_version_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    path.write_bytes(b"not-a-real-checkpoint")
    first = model_content_version(path)
    second = model_content_version(path)
    assert first is not None
    assert first.startswith("sha256:")
    assert len(first) == len("sha256:") + 12
    assert first == second
    assert model_content_version(tmp_path / "missing.pt") is None


def test_bytetrack_assigns_a_stable_id_and_preserves_phones() -> None:
    pytest.importorskip("ultralytics")
    tracker = build_tracker(TrackerConfig(backend="bytetrack"))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    track_ids: list[int | None] = []
    for index in range(5):
        detections = [
            person((10.0 + index * 2, 20.0, 50.0 + index * 2, 100.0)),
            phone((100.0, 30.0, 120.0, 60.0)),
        ]
        result = tracker.update(detections, frame=frame)
        persons = [detection for detection in result if detection.class_name == "person"]
        phones = [detection for detection in result if detection.class_name == "cell phone"]
        assert len(persons) == 1
        assert len(phones) == 1
        assert phones[0].track_id is None
        track_ids.append(persons[0].track_id)
    assert track_ids[0] is not None
    assert len(set(track_ids)) == 1
