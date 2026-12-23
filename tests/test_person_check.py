"""New person tracks need independent evidence; double boxes on one person are merged."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from lumen.config import DetectorConfig, PerceptionConfig, PersonCheckConfig
from lumen.perception.factory import build_person_checker
from lumen.perception.fake import FakeDetector, fake_keypoints
from lumen.perception.filters import merge_nested_persons
from lumen.perception.person_check import PersonCheckStage, PersonNumbers
from lumen.schemas import Detection, ModelInfo

MODEL = ModelInfo(name="test-model", version="1.0", backend="test", device="cpu")
FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)
SMALL = (600.0, 300.0, 640.0, 380.0)
CLOSE_UP = (300.0, 100.0, 700.0, 700.0)


def person(
    bbox: tuple[float, float, float, float], *, confidence: float = 0.5, track_id: int | None = 1
) -> Detection:
    return Detection(
        class_id=0, class_name="person", bbox=bbox, confidence=confidence, track_id=track_id,
        model=MODEL,
    )


class CropChecker:
    """Reports a person at a fixed frame position whenever the crop around ``subject`` holds it."""

    model_info = MODEL

    def __init__(self, found, subject=SMALL, confidence: float = 0.8) -> None:
        self.calls = 0
        self._found, self._confidence = found, confidence
        reach = max(subject[2] - subject[0], subject[3] - subject[1]) * 0.75
        self._left = int(max((subject[0] + subject[2]) / 2 - reach, 0))
        self._top = int(max((subject[1] + subject[3]) / 2 - reach, 0))

    def detect(self, frame, *, frame_index, camera_id):
        self.calls += 1
        if self._found is None:
            return []
        x1, y1, x2, y2 = self._found
        box = (x1 - self._left, y1 - self._top, x2 - self._left, y2 - self._top)
        return [person(box, confidence=self._confidence, track_id=None)]


def stage(checker, *, pose_available: bool = True) -> PersonCheckStage:
    return PersonCheckStage(
        config=PersonCheckConfig(enabled=True, model="x.pt"), checker=checker,
        pose_available=pose_available,
    )


def shown(check: PersonCheckStage, detections, frames: range, poses=()) -> list[int]:
    """Return the frames on which track 1 was reported."""
    result = []
    for index in frames:
        kept, _, _ = check.process(
            frame=FRAME, detections=detections, keypoints=poses, frame_index=index, camera_id="c",
        )
        if any(item.track_id == 1 for item in kept):
            result.append(index)
    return result


def test_worker_appears_after_two_looks_and_is_not_checked_again() -> None:
    checker = CropChecker(SMALL)
    assert shown(stage(checker), [person(SMALL)], range(10)) == list(range(1, 10))
    assert checker.calls == 2


def test_barrel_stays_hidden_and_is_rechecked_only_now_and_then() -> None:
    checker = CropChecker(None)
    assert shown(stage(checker), [person(SMALL)], range(115)) == []
    assert checker.calls == 15 + 20


def test_a_passing_worker_does_not_vouch_for_a_barrel() -> None:
    worker = (605.0, 302.0, 645.0, 384.0)
    checker = CropChecker(worker)
    barrel_and_worker = [person(SMALL), person(worker, confidence=0.9, track_id=2)]
    assert shown(stage(checker), barrel_and_worker, range(20)) == []


def test_confident_detection_is_shown_at_once() -> None:
    checker = CropChecker(None)
    assert shown(stage(checker), [person(SMALL, confidence=0.9)], range(3)) == [0, 1, 2]
    assert checker.calls == 0


def test_close_up_hand_is_hidden_even_if_the_crop_check_calls_it_a_person() -> None:
    checker = CropChecker(CLOSE_UP, subject=CLOSE_UP, confidence=0.94)
    assert shown(stage(checker), [person(CLOSE_UP, confidence=0.6)], range(20)) == []


def test_close_up_person_needs_body_points_or_a_clear_crop() -> None:
    subject = person(CLOSE_UP, confidence=0.7)
    pose = fake_keypoints(subject.bbox, track_id=1)
    checker = CropChecker(None)
    assert shown(stage(checker), [subject], range(5), poses=[pose]) == [2, 3, 4]

    clear = CropChecker(CLOSE_UP, subject=CLOSE_UP, confidence=0.6)
    assert shown(stage(clear), [subject], range(4)) == [1, 2, 3]
    vague = CropChecker(CLOSE_UP, subject=CLOSE_UP, confidence=0.39)
    assert shown(stage(vague), [subject], range(20)) == []


def test_hidden_person_loses_its_pose_and_other_detections_pass_through() -> None:
    subject = person(SMALL)
    untracked = person(SMALL, track_id=None)
    phone = subject.model_copy(update={"class_name": "phone"})
    pose = fake_keypoints(subject.bbox, track_id=1)
    kept, poses, _ = stage(CropChecker(None)).process(
        frame=FRAME, detections=[subject, untracked, phone], keypoints=[pose], frame_index=0,
        camera_id="c",
    )
    assert kept == [untracked, phone]
    assert poses == []


@pytest.mark.parametrize("order", [1, -1])
def test_double_box_keeps_the_larger_one(order: int) -> None:
    # The seated worker boxed twice in 4_tr43.mp4.
    full = person((178.0, 118.0, 260.0, 263.0), confidence=0.53, track_id=None)
    visible = person((177.0, 119.0, 243.0, 202.0), confidence=0.60, track_id=None)
    assert merge_nested_persons([full, visible][::order]) == [full]


def test_merge_keeps_different_people_and_other_classes() -> None:
    behind = person((100.0, 100.0, 200.0, 400.0))
    shorter_in_front = person((110.0, 180.0, 190.0, 400.0))
    child = person((130.0, 100.0, 170.0, 200.0))
    phone = behind.model_copy(update={"class_name": "phone"})
    detections = [behind, shorter_in_front, child, phone]
    assert merge_nested_persons(detections) == detections


def test_configuration_and_factory() -> None:
    with pytest.raises(ValidationError, match="person_check.model"):
        PerceptionConfig(person_check=PersonCheckConfig(enabled=True))
    detector = DetectorConfig(backend="fake")
    assert build_person_checker(PersonCheckConfig(), detector) is None
    enabled = PersonCheckConfig(enabled=True, backend="fake")
    assert isinstance(build_person_checker(enabled, detector), FakeDetector)


def test_people_are_numbered_in_order_and_withheld_boxes_use_no_number() -> None:
    numbers = PersonNumbers()
    first, second = person(SMALL, track_id=18), person(CLOSE_UP, track_id=41)
    withheld = person(SMALL, track_id=1)
    numbers.assign([first])
    numbers.assign([second, first])
    shown = numbers.detections([first, second, withheld, person(SMALL, track_id=None)])
    assert [item.track_id for item in shown] == [1, 2, 1_000_001, None]
    assert numbers.keypoints([fake_keypoints(SMALL, track_id=41)])[0].track_id == 2
    joined = first.model_copy(update={"stitched_from": 2})
    assert numbers.detections([joined])[0].stitched_from == 1_000_002
