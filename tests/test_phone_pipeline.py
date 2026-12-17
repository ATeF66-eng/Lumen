"""Pipeline integration tests for full-frame, tiled, hand-ROI, and auto phone detection."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from lumen.config import get_settings, load_config
from lumen.perception.fake import FAKE_DETECTOR_MODEL, FakeDetector, FakePose, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.schemas import Detection, DetectionRecord, FrameResult, RunManifest

PERSON_BBOX = (100.0, 50.0, 140.0, 150.0)
PHONE_BBOX = (128.0, 98.0, 138.0, 108.0)


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


def person_detection() -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=PERSON_BBOX,
        confidence=0.9,
        model=FAKE_DETECTOR_MODEL,
    )


def phone_detection() -> Detection:
    return Detection(
        class_id=67,
        class_name="cell phone",
        bbox=PHONE_BBOX,
        confidence=0.8,
        model=FAKE_DETECTOR_MODEL,
    )


def phone_payload(
    config_payload: dict[str, Any],
    *,
    mode: str,
    pose_enabled: bool,
    every_n_frames: int = 1,
) -> dict[str, Any]:
    payload = copy.deepcopy(config_payload)
    payload["ingestion"] = {"target_fps": 10.0, "max_inference_width": 0}
    payload["perception"] = {
        "detector": {
            "backend": "fake",
            "model": "fake-detector",
            "classes": ["person", "cell phone"],
        },
        "tracker": {"backend": "fake"},
        "pose": {
            "enabled": pose_enabled,
            "backend": "fake",
            "model": "fake-pose",
        },
        "phone_detection": {
            "mode": mode,
            "tile_size": 160,
            "overlap": 0.25,
            "every_n_frames": every_n_frames,
        },
        "features": {"enabled": False},
    }
    payload["events"] = {"possible_phone_use": {"enabled": False}}
    return payload


def run_phone_case(
    tmp_path: Path,
    video_path: Path,
    config_payload: dict[str, Any],
    *,
    mode: str,
    pose_enabled: bool,
    every_n_frames: int = 1,
    frames: int = 5,
    main_phones: bool = False,
) -> tuple[Path, list[FrameResult]]:
    payload = phone_payload(
        config_payload,
        mode=mode,
        pose_enabled=pose_enabled,
        every_n_frames=every_n_frames,
    )
    config_path = tmp_path / f"{mode}-{pose_enabled}-{every_n_frames}.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    script = {
        index: [person_detection(), *([phone_detection()] if main_phones else [])]
        for index in range(frames)
    }
    phone_targets = {index: [phone_detection()] for index in range(frames)}
    result = run_ingestion(
        video_path=video_path,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / f"run-{mode}-{pose_enabled}-{every_n_frames}",
        max_frames=frames,
        probe_container=False,
        detector=FakeDetector(script, phone_targets=phone_targets),
        tracker=FakeTracker(),
        pose_estimator=FakePose() if pose_enabled else None,
    )
    frames_read = [
        FrameResult.model_validate_json(line)
        for line in result.frames_path.read_text(encoding="utf-8").splitlines()  # type: ignore[union-attr]
        if line
    ]
    return result.output_dir, frames_read


def phones(frame: FrameResult) -> list[Detection]:
    return [item for item in frame.detections if item.class_name == "cell phone"]


def test_full_frame_attaches_confirmation_without_changing_raw_phone(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    output_dir, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="full_frame",
        pose_enabled=True,
        main_phones=True,
    )

    assert len(frames) == 5
    assert [len(phones(frame)) for frame in frames] == [1] * 5
    confirmations = [phones(frame)[0].phone_confirmation for frame in frames]
    assert [confirmation is None for confirmation in confirmations] == [
        True,
        True,
        False,
        False,
        False,
    ]
    for index, confirmation in enumerate(confirmations[2:], start=3):
        assert confirmation is not None
        assert confirmation.mode == "full_frame"
        assert confirmation.person_track_id == 1
        assert confirmation.wrist == "right"
        assert confirmation.hits == index
        assert confirmation.window == 5
    for frame in frames:
        detection = phones(frame)[0]
        assert detection.class_name == "cell phone"
        assert detection.bbox == pytest.approx(PHONE_BBOX)
        assert detection.confidence == pytest.approx(0.8)
        assert "phone" not in frame.stage_timings_ms

    manifest = RunManifest.model_validate_json(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.counts["phones"] == 5
    records = [
        DetectionRecord.model_validate_json(line)
        for line in (output_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    phone_records = [record for record in records if record.class_name == "cell phone"]
    assert [record.phone_confirmation is None for record in phone_records] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert phone_records[-1].phone_confirmation is not None
    assert phone_records[-1].phone_confirmation.mode == "full_frame"


def test_tiled_mode_maps_merges_and_confirms_phone_across_tiles(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    output_dir, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="tiled",
        pose_enabled=True,
    )

    assert [len(phones(frame)) for frame in frames] == [1] * 5
    for frame in frames:
        assert phones(frame)[0].bbox == pytest.approx(PHONE_BBOX)
        assert phones(frame)[0].phone_confirmation is not None or frame.frame_index < 2
    confirmed = phones(frames[2])[0].phone_confirmation
    assert confirmed is not None
    assert confirmed.mode == "tiled"
    assert confirmed.hits == 3
    assert confirmed.wrist == "right"
    assert all("phone" in frame.stage_timings_ms for frame in frames)

    assert not list(output_dir.rglob("*.jpg"))
    assert not list(output_dir.rglob("*.png"))
    assert not (output_dir / "crops").exists()


def test_hand_roi_mode_uses_native_wrist_crop_without_writing_it(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    output_dir, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="hand_roi",
        pose_enabled=True,
    )

    assert [len(phones(frame)) for frame in frames] == [1] * 5
    assert phones(frames[0])[0].bbox == pytest.approx(PHONE_BBOX)
    confirmed = phones(frames[2])[0].phone_confirmation
    assert confirmed is not None
    assert confirmed.mode == "hand_roi"
    assert confirmed.wrist == "right"
    assert confirmed.hits == 3
    assert all("phone" in frame.stage_timings_ms for frame in frames)

    assert not list(output_dir.rglob("*.jpg"))
    assert not list(output_dir.rglob("*.png"))
    assert not (output_dir / "crops").exists()


def test_auto_mode_falls_back_to_tiled_without_pose(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    _, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="auto",
        pose_enabled=False,
    )

    assert [len(phones(frame)) for frame in frames] == [1] * 5
    assert all(phones(frame)[0].phone_confirmation is None for frame in frames)
    assert all("phone" in frame.stage_timings_ms for frame in frames)


def test_auto_mode_uses_hand_roi_when_pose_is_available(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    _, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="auto",
        pose_enabled=True,
    )

    assert [len(phones(frame)) for frame in frames] == [1] * 5
    confirmation = phones(frames[2])[0].phone_confirmation
    assert confirmation is not None
    assert confirmation.mode == "hand_roi"
    assert all("phone" in frame.stage_timings_ms for frame in frames)


def test_phone_pass_cadence_skips_frames_and_confirms_in_processed_frames_only(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    _, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="tiled",
        pose_enabled=True,
        every_n_frames=2,
    )

    assert [len(phones(frame)) for frame in frames] == [1, 0, 1, 0, 1]
    assert "phone" not in frames[1].stage_timings_ms
    assert "phone" not in frames[3].stage_timings_ms
    confirmation = phones(frames[4])[0].phone_confirmation
    assert confirmation is not None
    assert confirmation.hits == 3


def test_phone_pass_cadence_keeps_main_path_phones_unconfirmed_on_skipped_frames(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    _, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="tiled",
        pose_enabled=True,
        every_n_frames=2,
        main_phones=True,
    )

    assert [len(phones(frame)) for frame in frames] == [1] * 5
    assert phones(frames[1])[0].phone_confirmation is None
    assert phones(frames[3])[0].phone_confirmation is None
    assert phones(frames[0])[0].phone_confirmation is None
    confirmation = phones(frames[4])[0].phone_confirmation
    assert confirmation is not None


def test_dedicated_phone_detector_works_with_person_only_main_detector(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    payload = phone_payload(
        config_payload,
        mode="full_frame",
        pose_enabled=True,
    )
    payload["perception"]["detector"]["classes"] = ["person"]
    payload["perception"]["phone_detection"]["model"] = "fake-phone.pt"
    payload["perception"]["phone_detection"]["backend"] = "fake"
    payload["perception"]["phone_detection"]["class_names"] = ["phone"]
    config_path = tmp_path / "dedicated-phone.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    custom_phone = Detection(
        class_id=0,
        class_name="phone",
        bbox=PHONE_BBOX,
        confidence=0.85,
        model=FAKE_DETECTOR_MODEL,
    )
    script = {index: [person_detection()] for index in range(5)}
    phone_targets = {index: [custom_phone] for index in range(5)}
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "run-dedicated-phone",
        max_frames=5,
        probe_container=False,
        detector=FakeDetector(script),
        tracker=FakeTracker(),
        pose_estimator=FakePose(),
        phone_detector=FakeDetector({}, phone_targets=phone_targets),
    )
    frames_read = [
        FrameResult.model_validate_json(line)
        for line in result.frames_path.read_text(encoding="utf-8").splitlines()  # type: ignore[union-attr]
        if line
    ]
    found = [
        [d for d in frame.detections if d.class_name == "phone"]
        for frame in frames_read
    ]
    assert [len(items) for items in found] == [1] * 5
    assert found[0][0].phone_confirmation is None
    assert found[2][0].phone_confirmation is not None
    assert found[2][0].phone_confirmation.mode == "full_frame"
    assert all("phone" in frame.stage_timings_ms for frame in frames_read)


def test_person_upper_mode_confirms_without_writing_crops(
    synthetic_video: Path,
    config_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    output_dir, frames = run_phone_case(
        tmp_path,
        synthetic_video,
        config_payload,
        mode="person_upper",
        pose_enabled=True,
    )

    assert [len(phones(frame)) for frame in frames] == [1] * 5
    confirmed = phones(frames[2])[0].phone_confirmation
    assert confirmed is not None
    assert confirmed.mode == "person_upper"
    assert confirmed.person_track_id == 1
    assert confirmed.hits == 3
    assert all("phone" in frame.stage_timings_ms for frame in frames)
    assert not list(output_dir.rglob("*.jpg"))
    assert not (output_dir / "crops").exists()
