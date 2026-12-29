"""Reviewed events become training images only with labels the reviewer decided."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from lumen.config import get_settings
from lumen.eval import export_review_training
from lumen.events import EventKey, OpenedEvent
from lumen.evidence import EvidenceManager
from lumen.schemas import (
    DetectionRecord,
    DismissalReason,
    Event,
    EventEvidence,
    EventType,
    FrameResult,
    ModelInfo,
    PhoneConfirmation,
    ReviewStatus,
    TimestampSource,
    TrainingFrame,
)
from lumen.storage import Repository
from lumen.storage.repository import InvalidReviewError
from tests.helpers import make_manifest

MODEL = ModelInfo(name="fake")
RUN = "run-1"
PERSON = (400.0, 200.0, 600.0, 800.0)
PHONE = (480.0, 400.0, 520.0, 440.0)


def detection(name: str, box, *, track: int | None = None, owner: int | None = None, frame: int = 5):
    return DetectionRecord(
        class_name=name, bbox=box, confidence=0.8, track_id=track, model=MODEL,
        phone_confirmation=None if owner is None else PhoneConfirmation(
            mode="person_upper", person_track_id=owner, wrist="left", hits=1, window=1,
        ),
        run_id=RUN, camera_id="cam01", frame_index=frame, video_time_s=frame / 10,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
    )


def event(event_type: EventType, **params) -> Event:
    return Event(
        event_id="evt-1", run_id=RUN, camera_id="cam01", event_type=event_type, track_id=1,
        start_video_time_s=0.1, end_video_time_s=2.0,
        timestamp_source=TimestampSource.VIDEO_RELATIVE, confidence_basis="test",
        rule_id=event_type.value, rule_version="1.0", params=params, explanation="Test.",
        evidence=EventEvidence(
            training_frames=[TrainingFrame(path="keyframes/evt-1_clean.jpg", frame_index=5)]
        ),
    )


@pytest.fixture
def review(tmp_path: Path, repository: Repository):
    """Store one event, review it, export it, and return the result with the label lines."""

    def run(item, detections, status=ReviewStatus.DISMISSED, reason=None):
        root = tmp_path / RUN
        (root / "keyframes").mkdir(parents=True)
        cv2.imwrite(str(root / "keyframes/evt-1_clean.jpg"), np.full((900, 1200, 3), 90, np.uint8))
        (root / "detections.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in detections), encoding="utf-8"
        )
        repository.save_run(make_manifest(run_id=RUN), events=[item], output_dir=root)
        repository.review_event("evt-1", status, note="Checked.", dismissal_reason=reason)
        result = export_review_training(repository, tmp_path / "export")
        labels = [
            line for path in sorted((tmp_path / "export").rglob("labels/*.txt"))
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        return result, labels

    return run


PHONE_FRAME = [detection("person", PERSON, track=1), detection("phone", PHONE, owner=1)]


@pytest.fixture(autouse=True)
def _local_development_media(monkeypatch):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DEVELOPMENT_REVIEW_EXPORT", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (ReviewStatus.CONFIRMED, None, 1),
        (ReviewStatus.DISMISSED, DismissalReason.PHONE_NOT_USED, 1),
        (ReviewStatus.DISMISSED, DismissalReason.PHONE_OF_SOMEONE_ELSE, 1),
        (ReviewStatus.DISMISSED, DismissalReason.TABLET, 0),
        (ReviewStatus.DISMISSED, DismissalReason.NOTHING_THERE, 0),
    ],
)
def test_phone_label_follows_the_review(review, tmp_path, status, reason, expected) -> None:
    result, labels = review(event(EventType.POSSIBLE_PHONE_USE), PHONE_FRAME, status, reason)
    assert result.images == {"phone": 1}
    assert len(labels) == expected
    image = cv2.imread(str(next((tmp_path / "export").rglob("*.jpg"))))
    # The crop the phone model sees: 0.75 of the height, padded 0.15 on each side.
    assert image.shape[:2] == (450, 260)
    if labels:
        index, x, y, width, height = map(float, labels[0].split())
        assert index == 0
        assert (x * 260 + 370, y * 450 + 200) == pytest.approx((500, 420), abs=0.01)
        assert (width * 260, height * 450) == pytest.approx((40, 40), abs=0.01)


def test_unreviewed_second_phone_is_never_taught_as_background(review) -> None:
    second = detection("phone", (420.0, 500.0, 450.0, 530.0))
    result, _ = review(
        event(EventType.POSSIBLE_PHONE_USE), [*PHONE_FRAME, second], reason=DismissalReason.TABLET,
    )
    assert result.images == {}
    assert result.out_dir is None
    assert result.skipped == {"another possible phone is in the image": 1}


PPE_FRAME = [
    detection("person", PERSON, track=1),
    detection("no_helmet", (450.0, 200.0, 550.0, 280.0), track=1),
    detection("vest", (420.0, 300.0, 580.0, 520.0), track=1),
]


@pytest.mark.parametrize(
    ("status", "reason", "classes"),
    [
        (ReviewStatus.CONFIRMED, None, ["1", "2"]),
        (ReviewStatus.DISMISSED, DismissalReason.PPE_NOT_REQUIRED, ["1", "2"]),
        (ReviewStatus.DISMISSED, DismissalReason.PPE_WORN, ["0", "2"]),
    ],
)
def test_worn_ppe_corrects_only_the_reviewed_item(review, status, reason, classes) -> None:
    _, labels = review(
        event(EventType.POSSIBLE_MISSING_PPE, missing_items=["helmet"]), PPE_FRAME, status, reason,
    )
    assert [line.split()[0] for line in labels] == classes


def test_partly_visible_missing_ppe_is_left_out(review) -> None:
    result, _ = review(
        event(EventType.POSSIBLE_MISSING_PPE, missing_items=["helmet", "vest"]),
        PPE_FRAME[:2], ReviewStatus.CONFIRMED,
    )
    assert result.images == {}


@pytest.mark.parametrize(("left", "images"), [(615.0, {"ppe": 1}), (560.0, {})])
def test_ppe_image_is_left_out_only_when_a_neighbour_is_clearly_in_it(review, left, images) -> None:
    neighbour = detection("person", (left, 200.0, left + 200.0, 800.0), track=2)
    result, _ = review(
        event(EventType.POSSIBLE_MISSING_PPE, missing_items=["helmet"]),
        [*PPE_FRAME, neighbour], ReviewStatus.CONFIRMED,
    )
    assert result.images == images


def test_not_a_person_needs_no_other_person_nearby(review) -> None:
    result, labels = review(
        event(EventType.ZONE_ENTRY), PHONE_FRAME[:1], reason=DismissalReason.NOT_A_PERSON,
    )
    assert result.images == {"person": 1}
    assert labels == []


def test_not_a_person_with_a_real_person_nearby_is_left_out(review) -> None:
    other = detection("person", (620.0, 200.0, 700.0, 800.0), track=2)
    result, _ = review(
        event(EventType.ZONE_ENTRY), [PHONE_FRAME[0], other], reason=DismissalReason.NOT_A_PERSON,
    )
    assert result.skipped == {"another person is in the image": 1}


def test_dismissal_without_a_reason_is_left_out(review) -> None:
    result, _ = review(event(EventType.POSSIBLE_PHONE_USE), PHONE_FRAME)
    assert result.skipped == {"no reason was chosen": 1}


def test_reason_must_fit_the_event_and_a_new_review_clears_it(
    tmp_path: Path, repository: Repository,
) -> None:
    repository.save_run(
        make_manifest(run_id=RUN), events=[event(EventType.POSSIBLE_PHONE_USE)], output_dir=tmp_path,
    )
    for status, reason in (
        (ReviewStatus.CONFIRMED, DismissalReason.TABLET),
        (ReviewStatus.DISMISSED, DismissalReason.PPE_WORN),
    ):
        with pytest.raises(InvalidReviewError):
            repository.review_event("evt-1", status, note="x", dismissal_reason=reason)
    _, audit = repository.review_event(
        "evt-1", ReviewStatus.DISMISSED, note="x", dismissal_reason=DismissalReason.TABLET,
    )
    assert audit.new_value["dismissal_reason"] == "tablet"
    updated, _ = repository.review_event("evt-1", ReviewStatus.CONFIRMED, note="x")
    assert updated.dismissal_reason is None


def test_purge_deletes_the_clean_images(tmp_path: Path, repository: Repository) -> None:
    clean = tmp_path / "keyframes/evt-1_clean.jpg"
    clean.parent.mkdir()
    clean.write_bytes(b"image")
    repository.save_run(
        make_manifest(run_id=RUN), events=[event(EventType.POSSIBLE_PHONE_USE)], output_dir=tmp_path,
    )
    repository.purge(0, now=datetime(2100, 1, 1, tzinfo=UTC))
    assert not clean.exists()


def test_evidence_keeps_the_clearest_unannotated_frames(tmp_path: Path) -> None:
    manager = EvidenceManager(
        output_dir=tmp_path, size=(320, 240), fps=10, pre_roll_s=0, post_roll_s=0,
        keyframes=False, training_frames=2, render=lambda image, _: np.zeros_like(image),
    )
    opened = OpenedEvent(
        event_id="evt-1", key=EventKey(rule_id="zone_entry", track_id=1),
        event_type=EventType.ZONE_ENTRY, start_video_time_s=0.0,
    )
    for index in range(40):
        person = detection("person", (10.0, 10.0, 60.0, 200.0), track=1, frame=index)
        # The second starting at frame 10 is the weakest of the four that are looked at.
        person = person.model_copy(update={"confidence": {0: 0.6, 10: 0.3, 20: 0.9}.get(index, 0.5)})
        manager.observe(
            np.full((240, 320, 3), 90, np.uint8),
            FrameResult(
                run_id=RUN, camera_id="cam01", frame_index=index, video_time_s=index / 10,
                timestamp_source=TimestampSource.VIDEO_RELATIVE,
                detections=[{key: getattr(person, key) for key in (
                    "class_name", "bbox", "confidence", "track_id", "model")}],
            ),
            opened=(opened,) if index == 0 else (), active_event_ids=("evt-1",),
        )
    frames = manager.finalize()["evt-1"].training_frames
    assert [frame.frame_index for frame in frames] == [0, 20]
    assert cv2.imread(str(tmp_path / frames[0].path)).mean() == pytest.approx(90, abs=2)
