"""Head blur and annotated-video output tests."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumen.config import HeadBlurConfig
from lumen.context.zones import ZoneIndex
from lumen.perception import fake_keypoints
from lumen.pipeline.annotate import AnnotationWriter, _hud_lines, annotate_frame, blur_heads
from lumen.schemas import (
    Detection,
    EventType,
    FrameResult,
    ModelInfo,
    PhoneConfirmation,
    TimestampSource,
    Zone,
    ZoneKind,
    ZonesFile,
)

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")


def person(bbox: tuple[float, float, float, float]) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=0.9,
        track_id=1,
        model=MODEL,
    )


def frame_result(detections: list[Detection]) -> FrameResult:
    return FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=0,
        video_time_s=0.0,
        timestamp=datetime(2026, 1, 1, 8, 0, 0, tzinfo=UTC),
        timestamp_source=TimestampSource.CLI,
        detections=detections,
    )


def test_blur_heads_changes_the_head_region_only() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    config = HeadBlurConfig(enabled=True, bbox_top_fraction=0.25, kernel=31)
    blurred = blur_heads(frame, [person((40.0, 20.0, 140.0, 160.0))], config)

    assert blurred.shape == frame.shape
    assert not np.array_equal(blurred[20:55, 40:140], frame[20:55, 40:140])
    assert np.array_equal(blurred[80:160, 40:140], frame[80:160, 40:140])
    assert np.array_equal(blurred[:, 0:30], frame[:, 0:30])


def test_blur_heads_prefers_visible_face_keypoints() -> None:
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    config = HeadBlurConfig(enabled=True, bbox_top_fraction=0.25, kernel=31)
    bbox = (40.0, 20.0, 140.0, 160.0)
    pose = fake_keypoints(bbox, track_id=1)

    with_pose = blur_heads(frame, [person(bbox)], config, [pose])
    fallback = blur_heads(frame, [person(bbox)], config)

    # The face keypoints define a tighter head region than the bbox-top fallback.
    assert not np.array_equal(with_pose[25:40, 75:105], frame[25:40, 75:105])
    assert np.array_equal(with_pose[30:40, 42:60], frame[30:40, 42:60])
    assert not np.array_equal(fallback[30:40, 42:60], frame[30:40, 42:60])


def test_blur_disabled_leaves_pixels_unchanged() -> None:
    frame = np.full((100, 100, 3), 90, dtype=np.uint8)
    config = HeadBlurConfig(enabled=False)
    blurred = blur_heads(frame, [person((20.0, 20.0, 80.0, 90.0))], config)
    assert np.array_equal(blurred, frame)
    assert blurred is not frame


def test_annotate_frame_draws_person_box_and_hud() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    result = frame_result([person((50.0, 80.0, 150.0, 200.0))])
    rendered = annotate_frame(frame, result, HeadBlurConfig(enabled=False))

    assert rendered.shape == frame.shape
    green = np.all(rendered == np.array([0, 200, 0], dtype=np.uint8), axis=2)
    assert green.sum() > 0
    assert rendered[6, 6].tolist() == [20, 20, 20]
    assert not np.array_equal(rendered, frame)


def test_hud_reports_people_in_frame_from_person_detections() -> None:
    result = frame_result(
        [
            person((10.0, 20.0, 50.0, 100.0)),
            person((60.0, 20.0, 100.0, 100.0)),
            Detection(
                class_id=67,
                class_name="cell phone",
                bbox=(20.0, 30.0, 30.0, 40.0),
                confidence=0.8,
                track_id=None,
                model=MODEL,
            ),
        ]
    )

    lines = _hud_lines(result)
    assert "People in frame: 2" in lines
    assert _hud_lines(frame_result([]))[-1] == "People in frame: 0"


def test_annotation_writer_creates_a_readable_h264_video(tmp_path: Path) -> None:
    path = tmp_path / "annotated.mp4"
    size = (320, 240)
    with AnnotationWriter(path, size, fps=5.0) as writer:
        for index in range(3):
            frame = np.full((240, 320, 3), 40 + index * 20, dtype=np.uint8)
            writer.write(frame)

    assert path.exists()
    assert path.stat().st_size > 0
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        assert fourcc in {
            cv2.VideoWriter_fourcc(*"h264"),
            cv2.VideoWriter_fourcc(*"avc1"),
        }
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5.0, abs=0.1)
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            assert frame.shape == (240, 320, 3)
            frames += 1
        assert frames == 3
    finally:
        capture.release()


def test_annotation_writer_rejects_a_different_frame_size(tmp_path: Path) -> None:
    with (
        AnnotationWriter(tmp_path / "bad.mp4", (320, 240), fps=5.0) as writer,
        pytest.raises(ValueError, match="does not match"),
    ):
        writer.write(np.zeros((100, 100, 3), dtype=np.uint8))


def _zone_index() -> ZoneIndex:
    return ZoneIndex(
        ZonesFile(
            camera_id="cam01",
            resolution=(320, 240),
            zones=[
                Zone(
                    id="zone_1",
                    name="Zone 1",
                    camera_id="cam01",
                    resolution=(320, 240),
                    polygon=[(160.0, 120.0), (300.0, 120.0), (300.0, 220.0), (160.0, 220.0)],
                ),
            ],
        )
    )


def test_annotate_frame_colors_zone_and_person_green_when_inside_red_when_outside() -> None:
    zones = _zone_index()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Person foot point at (60, 180) is outside zone_1 ([160..300, 120..220]).
    outside = annotate_frame(
        frame,
        frame_result([person((40.0, 80.0, 80.0, 180.0))]),
        HeadBlurConfig(enabled=False),
        zones=zones,
    )
    assert outside[80, 60].tolist() == [0, 0, 220]
    assert outside[120, 230].tolist() == [0, 0, 220]
    assert not np.any(np.all(outside == np.array([0, 200, 0], dtype=np.uint8), axis=2))

    # Person foot point at (230, 180) is inside zone_1 -> both box and zone turn green.
    inside = annotate_frame(
        frame,
        frame_result([person((210.0, 80.0, 250.0, 180.0))]),
        HeadBlurConfig(enabled=False),
        zones=zones,
    )
    assert inside[80, 230].tolist() == [0, 200, 0]
    assert inside[120, 230].tolist() == [0, 200, 0]
    assert not np.any(np.all(inside == np.array([0, 0, 220], dtype=np.uint8), axis=2))


def test_annotate_frame_colors_mixed_inside_and_outside_people_independently() -> None:
    zones = _zone_index()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    rendered = annotate_frame(
        frame,
        frame_result(
            [
                person((40.0, 80.0, 80.0, 180.0)),   # outside -> red
                person((210.0, 80.0, 250.0, 180.0)),  # inside -> green
            ]
        ),
        HeadBlurConfig(enabled=False),
        zones=zones,
    )
    assert rendered[80, 60].tolist() == [0, 0, 220]
    assert rendered[80, 230].tolist() == [0, 200, 0]
    assert rendered[120, 230].tolist() == [0, 200, 0]


def test_annotate_frame_hides_unconfirmed_phones_when_disabled() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    raw_phone = Detection(
        class_id=67,
        class_name="phone",
        bbox=(40.0, 80.0, 70.0, 120.0),
        confidence=0.39,
        track_id=None,
        model=MODEL,
    )
    confirmed_phone = Detection(
        class_id=67,
        class_name="phone",
        bbox=(180.0, 80.0, 210.0, 120.0),
        confidence=0.65,
        track_id=None,
        model=MODEL,
        phone_confirmation=PhoneConfirmation(
            mode="hand_roi",
            person_track_id=1,
            wrist="right",
            hits=3,
            window=5,
        ),
    )

    hidden = annotate_frame(
        frame,
        frame_result([raw_phone, confirmed_phone]),
        HeadBlurConfig(enabled=False),
        draw_unconfirmed_phones=False,
    )
    assert hidden[80, 55].tolist() == [0, 0, 0]
    assert hidden[80, 195].tolist() == [0, 165, 255]

    shown = annotate_frame(
        frame,
        frame_result([raw_phone, confirmed_phone]),
        HeadBlurConfig(enabled=False),
        draw_unconfirmed_phones=True,
    )
    assert shown[80, 55].tolist() == [0, 165, 255]
    assert shown[80, 195].tolist() == [0, 165, 255]


def test_person_only_overlay_keeps_outer_boxes_and_short_status_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    first = person((40, 80, 125, 220))
    second = person((180, 80, 270, 220)).model_copy(update={"track_id": 2})
    missing_helmet = Detection(
        class_name="no_helmet", bbox=(70, 95, 100, 115), confidence=0.85, track_id=1, model=MODEL,
    )
    detected_vest = Detection(
        class_name="vest", bbox=(205, 120, 240, 170), confidence=0.9, track_id=2, model=MODEL,
    )
    phone = Detection(
        class_name="phone", bbox=(90, 140, 110, 165), confidence=0.8, model=MODEL,
        phone_confirmation=PhoneConfirmation(
            mode="person_upper", person_track_id=1, wrist="right", hits=3, window=5,
        ),
    )
    raw_phone = phone.model_copy(update={"bbox": (205, 180, 225, 200), "phone_confirmation": None})
    result = frame_result([first, second, missing_helmet, detected_vest, phone, raw_phone])
    result.keypoints = [fake_keypoints(first.bbox, track_id=1)]
    labels = []
    original = cv2.putText

    def capture_label(image, text, origin, *style):
        labels.append((text, origin))
        return original(image, text, origin, *style)

    monkeypatch.setattr(cv2, "putText", capture_label)
    rendered = annotate_frame(
        frame, result, HeadBlurConfig(enabled=False),
        draw_pose_keypoints=True, person_only_overlay=True, compact_overlay=True,
    )

    assert rendered[210, 40].tolist() == rendered[210, 180].tolist() == [0, 200, 0]
    assert not rendered[120:135, 41:124].any(), "pose and PPE boxes stay hidden"
    assert rendered[140, 100].tolist() == [0, 165, 255], "the confirmed phone is outlined"
    assert not rendered[120:209, 181:269].any()
    assert {text for text, (_, y) in labels if text.startswith("Person ") and 40 < y < 110} == {
        "Person 1 | No helmet | Phone", "Person 2",
    }
    assert [text for text, _ in labels if text.startswith("Phone candidates")] == [
        "Phone candidates: 1",
    ]

    labels.clear()
    annotate_frame(
        frame, result, HeadBlurConfig(enabled=False),
        person_only_overlay=True, compact_overlay=True, draw_unconfirmed_phones=False,
    )
    assert not any(text.startswith("Phone candidates") for text, _ in labels)
    assert any(text == "Person 1 | No helmet | Phone" for text, _ in labels)

    labels.clear()
    alerting = annotate_frame(
        frame, result, HeadBlurConfig(enabled=False), person_only_overlay=True,
        compact_overlay=True,
        alerts={1: frozenset({EventType.POSSIBLE_PHONE_USE, EventType.POSSIBLE_MISSING_PPE})},
    )
    assert alerting[220, 85].tolist() == [0, 0, 220]
    assert alerting[210, 180].tolist() == [0, 200, 0]
    assert any(text == "Person 1 PHONE USE + MISSING PPE" for text, _ in labels)
    assert any(text.endswith("Alerts: 1") for text, _ in labels)


def test_person_only_labels_do_not_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    people = [
        person((100 + 8 * i, 120, 180 + 8 * i, 220)).model_copy(update={"track_id": i + 1})
        for i in range(3)
    ]
    rows = []
    original = cv2.putText

    def capture_label(image, text, origin, *style):
        if text.startswith("Person "):
            rows.append(origin[1])
        return original(image, text, origin, *style)

    monkeypatch.setattr(cv2, "putText", capture_label)
    annotate_frame(
        np.zeros((240, 320, 3), dtype=np.uint8), frame_result(people),
        HeadBlurConfig(enabled=False), person_only_overlay=True, compact_overlay=True,
    )
    assert len(set(rows)) == 3


def test_annotate_frame_highlights_restricted_zones_distinctly() -> None:
    zones = ZoneIndex(
        ZonesFile(
            camera_id="cam01",
            resolution=(320, 240),
            zones=[
                Zone(
                    id="danger",
                    name="Danger Bay",
                    camera_id="cam01",
                    resolution=(320, 240),
                    polygon=[(180.0, 40.0), (300.0, 40.0), (300.0, 220.0), (180.0, 220.0)],
                    kind=ZoneKind.RESTRICTED,
                )
            ],
        )
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    empty = annotate_frame(
        frame,
        frame_result([]),
        HeadBlurConfig(enabled=False),
        zones=zones,
    )
    # Idle restricted zone outline is amber (BGR: 0, 140, 255).
    assert empty[40, 240].tolist() == [0, 140, 255]

    violated = annotate_frame(
        frame,
        frame_result([person((210.0, 80.0, 250.0, 180.0))]),
        HeadBlurConfig(enabled=False),
        zones=zones,
    )
    # Occupied restricted zone polygon and person box render red alert (BGR: 0, 0, 255).
    assert violated[40, 240].tolist() == [0, 0, 255]
    assert violated[80, 230].tolist() == [0, 0, 255]
