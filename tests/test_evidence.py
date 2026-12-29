"""Evidence ring buffer, clip encoding, keyframes, and metadata tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumen.config import HeadBlurConfig
from lumen.events import EventKey, OpenedEvent
from lumen.evidence import EvidenceManager
from lumen.pipeline.annotate import annotate_frame
from lumen.schemas import (
    Detection,
    Event,
    EventEvidence,
    EventStatus,
    EventType,
    FrameResult,
    ModelInfo,
    TimestampSource,
)

MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")
START = datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC)
BBOX = (80.0, 80.0, 120.0, 160.0)


def render(image: np.ndarray, result: FrameResult) -> np.ndarray:
    return annotate_frame(image, result, HeadBlurConfig(enabled=False), apply_blur=False)


def frame_result(video_time_s: float) -> FrameResult:
    return FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=int(round(video_time_s * 10)),
        video_time_s=video_time_s,
        timestamp=START + timedelta(seconds=video_time_s),
        timestamp_source=TimestampSource.CLI,
        detections=[
            Detection(
                class_id=0,
                class_name="person",
                bbox=BBOX,
                confidence=0.9,
                track_id=1,
                model=MODEL,
            )
        ],
    )


def make_event(*, event_id: str = "evt-1", end_video_time_s: float = 1.0) -> Event:
    return Event(
        event_id=event_id,
        run_id="run-1",
        camera_id="cam01",
        event_type=EventType.ZONE_ENTRY,
        event_status=EventStatus.CLOSED,
        track_id=1,
        zone_id="assembly",
        start_video_time_s=0.6,
        end_video_time_s=end_video_time_s,
        start_timestamp=START + timedelta(seconds=0.6),
        end_timestamp=START + timedelta(seconds=end_video_time_s),
        timestamp_source=TimestampSource.CLI,
        confidence=0.9,
        confidence_basis="mean_person_detection_confidence",
        rule_id="zone_entry",
        rule_version="1.0",
        params={},
        explanation="Test observation.",
    )


def opened_event(event_id: str = "evt-1") -> OpenedEvent:
    return OpenedEvent(
        event_id=event_id,
        key=EventKey(rule_id="zone_entry", zone_id="assembly", track_id=1),
        event_type=EventType.ZONE_ENTRY,
        start_video_time_s=0.6,
        bbox=BBOX,
    )


def image() -> np.ndarray:
    return np.full((240, 320, 3), 55, dtype=np.uint8)


def test_clip_includes_pre_roll_post_roll_and_keyframes(tmp_path: Path) -> None:
    manager = EvidenceManager(
        output_dir=tmp_path,
        size=(320, 240),
        fps=5.0,
        pre_roll_s=1.0,
        post_roll_s=1.0,
        keyframes=True,
        render=render,
    )
    for time_s in (0.0, 0.2, 0.4):
        manager.observe(image(), frame_result(time_s))

    manager.observe(
        image(),
        frame_result(0.6),
        opened=(opened_event(),),
        active_event_ids=("evt-1",),
    )
    manager.observe(image(), frame_result(0.8), active_event_ids=("evt-1",))
    manager.observe(image(), frame_result(1.0), active_event_ids=("evt-1",))
    manager.mark_closed(make_event(end_video_time_s=1.0))
    for time_s in (1.2, 1.4, 1.6, 1.8, 2.0):
        manager.observe(image(), frame_result(time_s))

    evidence = manager.finalize()["evt-1"]
    assert evidence.clip_path == "clips/evt-1.mp4"
    assert evidence.start_frame == 0
    assert evidence.end_frame == 20
    assert evidence.frame_count == 11
    assert evidence.bbox == BBOX
    assert len(evidence.keyframe_paths) == 2
    assert all((tmp_path / path).exists() for path in evidence.keyframe_paths)
    assert any("Pre-roll 1.00s" in note for note in evidence.notes)
    EventEvidence.model_validate(evidence.model_dump())

    clip = tmp_path / evidence.clip_path
    assert clip.exists()
    capture = cv2.VideoCapture(str(clip))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5.0, abs=0.1)
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 11
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 240
    finally:
        capture.release()

    for path in evidence.keyframe_paths:
        keyframe = cv2.imread(str(tmp_path / path))
        assert keyframe is not None
        assert keyframe.shape == (240, 320, 3)


def test_zero_rolls_keep_only_the_opening_frame(tmp_path: Path) -> None:
    manager = EvidenceManager(
        output_dir=tmp_path,
        size=(320, 240),
        fps=5.0,
        pre_roll_s=0.0,
        post_roll_s=0.0,
        keyframes=False,
        render=render,
    )
    for time_s in (0.0, 0.2, 0.4):
        manager.observe(image(), frame_result(time_s))
    manager.observe(
        image(),
        frame_result(0.6),
        opened=(opened_event(),),
        active_event_ids=("evt-1",),
    )
    manager.mark_closed(make_event(end_video_time_s=0.6))

    evidence = manager.evidence["evt-1"]
    assert evidence.start_frame == 6
    assert evidence.end_frame == 6
    assert evidence.frame_count == 1
    assert evidence.keyframe_paths == []


def test_local_live_evidence_keeps_capture_time_when_inference_skips_frames(tmp_path: Path) -> None:
    manager = EvidenceManager(
        output_dir=tmp_path,
        size=(320, 240),
        fps=5.0,
        pre_roll_s=0.0,
        post_roll_s=0.0,
        keyframes=False,
        render=render,
        preserve_capture_timing=True,
    )
    manager.observe(image(), frame_result(0.6), opened=(opened_event(),))
    manager.observe(image(), frame_result(1.4), active_event_ids=("evt-1",))
    manager.mark_closed(make_event(end_video_time_s=1.4))
    evidence = manager.finalize()["evt-1"]

    assert evidence.frame_count == 5
    assert evidence.start_frame == 6
    assert evidence.end_frame == 14
    capture = cv2.VideoCapture(str(tmp_path / evidence.clip_path))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == evidence.frame_count
    finally:
        capture.release()


def test_finalize_closes_an_event_still_open_at_end(tmp_path: Path) -> None:
    manager = EvidenceManager(
        output_dir=tmp_path,
        size=(320, 240),
        fps=5.0,
        pre_roll_s=0.0,
        post_roll_s=2.0,
        keyframes=True,
        render=render,
    )
    manager.observe(
        image(),
        frame_result(0.6),
        opened=(opened_event(),),
        active_event_ids=("evt-1",),
    )
    evidence = manager.finalize()["evt-1"]

    assert evidence.frame_count == 1
    assert evidence.clip_path is not None
    assert (tmp_path / evidence.clip_path).exists()
    assert len(evidence.keyframe_paths) == 1


def test_keyframes_can_be_disabled(tmp_path: Path) -> None:
    manager = EvidenceManager(
        output_dir=tmp_path,
        size=(320, 240),
        fps=5.0,
        pre_roll_s=0.0,
        post_roll_s=0.0,
        keyframes=False,
        render=render,
    )
    manager.observe(
        image(),
        frame_result(0.6),
        opened=(opened_event(),),
        active_event_ids=("evt-1",),
    )
    manager.mark_closed(make_event(end_video_time_s=0.6))
    evidence = manager.evidence["evt-1"]
    assert evidence.keyframe_paths == []


def test_overlapping_events_render_each_frame_once(tmp_path: Path) -> None:
    render_calls: list[int] = []

    def counting_render(frame: np.ndarray, result: FrameResult) -> np.ndarray:
        render_calls.append(result.frame_index)
        return render(frame, result)

    manager = EvidenceManager(
        output_dir=tmp_path,
        size=(320, 240),
        fps=5.0,
        pre_roll_s=1.0,
        post_roll_s=0.0,
        keyframes=False,
        render=counting_render,
    )
    for time_s in (0.0, 0.2, 0.4):
        manager.observe(image(), frame_result(time_s))
    assert render_calls == []

    manager.observe(
        image(),
        frame_result(0.6),
        opened=(opened_event("evt-1"), opened_event("evt-2")),
        active_event_ids=("evt-1", "evt-2"),
    )
    manager.observe(image(), frame_result(0.8), active_event_ids=("evt-1", "evt-2"))
    evidence = manager.finalize()

    assert evidence["evt-1"].frame_count == 5
    assert evidence["evt-2"].frame_count == 5
    assert len(render_calls) == 5
    assert sorted(render_calls) == [0, 2, 4, 6, 8]


def test_completed_recorder_releases_images_and_can_be_drained(tmp_path):
    manager = EvidenceManager(
        output_dir=tmp_path, size=(320, 240), fps=5, pre_roll_s=0, post_roll_s=0,
        keyframes=True, render=render,
    )
    manager.observe(
        image(), frame_result(0.6), opened=(opened_event(),), active_event_ids=("evt-1",),
    )
    manager.mark_closed(make_event(end_video_time_s=0.6))
    assert manager._recorders == {}
    assert manager.take_ready()["evt-1"].frame_count == 1
    assert manager.take_ready() == {}
    assert manager.finalize() == {}


def test_close_continues_after_first_recorder_raises(tmp_path: Path) -> None:
    from lumen.evidence.clips import _Recorder

    closed: list[str] = []

    class FakeWriter:
        def __init__(self, event_id: str, *, fail: bool = False) -> None:
            self._event_id = event_id
            self._fail = fail

        def close(self) -> None:
            closed.append(self._event_id)
            if self._fail:
                raise RuntimeError("first writer close failed")

    manager = EvidenceManager(
        output_dir=tmp_path, size=(320, 240), fps=5.0, pre_roll_s=0.0, post_roll_s=0.0,
        keyframes=False, render=render,
    )
    manager._recorders["evt-1"] = _Recorder(
        event_id="evt-1", event_type=EventType.ZONE_ENTRY, track_id=1, event_start_s=0.0,
        bbox=BBOX, clip_rel_path="clips/evt-1.mp4",
        writer=FakeWriter("evt-1", fail=True),  # type: ignore[arg-type]
    )
    manager._recorders["evt-2"] = _Recorder(
        event_id="evt-2", event_type=EventType.ZONE_ENTRY, track_id=2, event_start_s=0.0,
        bbox=BBOX, clip_rel_path="clips/evt-2.mp4",
        writer=FakeWriter("evt-2"),  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match="first writer close failed"):
        manager.close()

    assert closed == ["evt-1", "evt-2"]
    assert manager._recorders == {}
