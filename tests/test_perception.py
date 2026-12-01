"""Perception Protocol implementations: deterministic fakes and ByteTrack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lumen.config import DetectorConfig, TrackerConfig
from lumen.perception.base import PerceptionError
from lumen.perception.detector import model_content_version, resolve_device, resolve_half
from lumen.perception.edge import filter_edge_persons, touches_frame_edge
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


def phone(bbox: tuple[float, float, float, float], confidence: float = 0.8) -> Detection:
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=bbox,
        confidence=confidence,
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


def test_edge_filter_is_off_by_default() -> None:
    detections = [person((0.0, 20.0, 30.0, 80.0), confidence=0.1)]
    assert (
        filter_edge_persons(
            detections,
            frame_size=(320, 240),
            min_confidence=None,
            margin_px=8,
        )
        == detections
    )


@pytest.mark.parametrize(
    "bbox",
    [
        (0.0, 100.0, 30.0, 200.0),  # left border
        (100.0, 0.0, 140.0, 40.0),  # top border
        (290.0, 100.0, 320.0, 200.0),  # right border
        (100.0, 200.0, 140.0, 240.0),  # bottom border
        (8.0, 100.0, 40.0, 200.0),  # exactly the left margin
        (280.0, 100.0, 312.0, 200.0),  # exactly the right margin
    ],
)
def test_edge_filter_drops_low_confidence_border_persons(
    bbox: tuple[float, float, float, float],
) -> None:
    detection = person(bbox, confidence=0.5)
    result = filter_edge_persons(
        [detection],
        frame_size=(320, 240),
        min_confidence=0.65,
        margin_px=8,
    )
    assert result == []


@pytest.mark.parametrize("confidence", [0.65, 0.8])
def test_edge_filter_keeps_border_person_at_or_above_threshold(confidence: float) -> None:
    detection = person((0.0, 100.0, 30.0, 200.0), confidence=confidence)
    result = filter_edge_persons(
        [detection],
        frame_size=(320, 240),
        min_confidence=0.65,
        margin_px=8,
    )
    assert result == [detection]


@pytest.mark.parametrize(
    "bbox",
    [
        (100.0, 100.0, 140.0, 200.0),  # interior
        (8.5, 100.0, 40.0, 200.0),  # just outside the margin
    ],
)
def test_edge_filter_keeps_interior_person(bbox: tuple[float, float, float, float]) -> None:
    detection = person(bbox, confidence=0.1)
    result = filter_edge_persons(
        [detection],
        frame_size=(320, 240),
        min_confidence=0.65,
        margin_px=8,
    )
    assert result == [detection]


def test_edge_filter_leaves_non_person_detections() -> None:
    edge_person = person((0.0, 20.0, 30.0, 80.0), confidence=0.1)
    edge_phone = phone((0.0, 10.0, 20.0, 40.0), confidence=0.1)
    result = filter_edge_persons(
        [edge_person, edge_phone],
        frame_size=(320, 240),
        min_confidence=0.65,
        margin_px=8,
    )
    assert result == [edge_phone]


def test_touches_frame_edge_is_inclusive() -> None:
    assert touches_frame_edge((8.0, 50.0, 40.0, 100.0), (320, 240), 8.0) is True
    assert touches_frame_edge((8.5, 50.0, 40.0, 100.0), (320, 240), 8.0) is False
    assert touches_frame_edge((280.0, 50.0, 312.0, 100.0), (320, 240), 8.0) is True
    assert touches_frame_edge((280.0, 50.0, 311.5, 100.0), (320, 240), 8.0) is False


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


def test_botsort_disables_reid_and_uses_sparse_optical_flow() -> None:
    pytest.importorskip("ultralytics")
    tracker = build_tracker(
        TrackerConfig(
            backend="botsort",
            tracker_yaml="configs/trackers/botsort_lumen.yaml",
        )
    )
    assert tracker.model_info is not None
    assert tracker.model_info.name == "botsort"
    inner = tracker._tracker  # type: ignore[attr-defined]
    assert inner.args.with_reid is False
    assert inner.args.gmc_method == "sparseOptFlow"
    assert inner.encoder is None
    assert inner.gmc.method == "sparseOptFlow"


def test_botsort_overrides_unsafe_yaml_settings(tmp_path: Path) -> None:
    pytest.importorskip("ultralytics")
    path = tmp_path / "botsort-unsafe.yaml"
    path.write_text(
        "\n".join(
            [
                "tracker_type: botsort",
                "track_high_thresh: 0.25",
                "track_low_thresh: 0.1",
                "new_track_thresh: 0.25",
                "track_buffer: 30",
                "match_thresh: 0.8",
                "fuse_score: true",
                "gmc_method: none",
                "proximity_thresh: 0.5",
                "appearance_thresh: 0.8",
                "with_reid: true",
                "model: auto",
            ]
        ),
        encoding="utf-8",
    )
    tracker = build_tracker(
        TrackerConfig(backend="botsort", tracker_yaml=str(path))
    )
    inner = tracker._tracker  # type: ignore[attr-defined]
    assert inner.args.with_reid is False
    assert inner.args.model is None
    assert inner.args.gmc_method == "sparseOptFlow"
    assert inner.encoder is None
    assert inner.gmc.method == "sparseOptFlow"


def test_resolve_device_auto_returns_a_real_device() -> None:
    assert resolve_device("auto") in {"cpu", "cuda:0"}
    assert resolve_device("cpu") == "cpu"


def test_half_auto_enables_only_on_cuda() -> None:
    assert resolve_half("auto", "cpu") is False
    assert resolve_half("auto", "mps") is False
    assert resolve_half("auto", "cuda:0") is True


def test_half_explicit_overrides_are_respected() -> None:
    assert resolve_half(True, "cuda:0") is True
    assert resolve_half(False, "cuda:0") is False
    assert resolve_half(False, "cpu") is False


def test_half_true_on_cpu_fails_clearly() -> None:
    with pytest.raises(PerceptionError, match="requires a CUDA device"):
        resolve_half(True, "cpu")


def test_apply_precision_args_prefers_quantize_when_supported() -> None:
    from lumen.perception.detector import apply_precision_args

    modern: dict[str, object] = {}
    apply_precision_args(modern, half=True, use_quantize=True)
    assert modern == {"quantize": 16}

    legacy: dict[str, object] = {}
    apply_precision_args(legacy, half=True, use_quantize=False)
    assert legacy == {"half": True}

    fp32: dict[str, object] = {}
    apply_precision_args(fp32, half=False, use_quantize=True)
    assert fp32 == {}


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


def test_botsort_tracks_without_reid_and_preserves_phones() -> None:
    pytest.importorskip("ultralytics")
    tracker = build_tracker(
        TrackerConfig(
            backend="botsort",
            tracker_yaml="configs/trackers/botsort_lumen.yaml",
        )
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    track_ids: list[int | None] = []
    for index in range(5):
        result = tracker.update(
            [
                person((10.0 + index * 2, 20.0, 50.0 + index * 2, 100.0)),
                phone((100.0, 30.0, 120.0, 60.0)),
            ],
            frame=frame,
            video_time_s=index * 0.2,
        )
        persons = [detection for detection in result if detection.class_name == "person"]
        phones = [detection for detection in result if detection.class_name == "cell phone"]
        assert len(persons) == 1
        assert len(phones) == 1
        assert phones[0].track_id is None
        track_ids.append(persons[0].track_id)
    assert track_ids[0] is not None
    assert len(set(track_ids)) == 1
    inner = tracker._tracker  # type: ignore[attr-defined]
    assert inner.encoder is None
