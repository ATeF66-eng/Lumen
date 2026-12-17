"""Unit and pipeline tests for person-crop PPE detection, missing_ppe rule, and rendering."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from lumen.config import (
    ConfigError,
    EventsConfig,
    HeadBlurConfig,
    MissingPpeConfig,
    PpeConfig,
    get_settings,
    load_config,
)
from lumen.context.zones import ZoneIndex
from lumen.events import EventEngine, MissingPpeRule, build_rules
from lumen.ingestion.camera import TimestampAnchor, TimestampMapper
from lumen.perception.base import PhoneDetector
from lumen.perception.ppe import PpeDetectionStage, person_ppe_region
from lumen.pipeline import annotate_frame
from lumen.pipeline.annotate import _ppe_tags_by_track
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    Detection,
    EventType,
    FrameResult,
    ModelInfo,
    TimestampSource,
    Zone,
    ZonesFile,
)

MODEL = ModelInfo(name="fake-ppe-detector", version="1.0", backend="fake", device="cpu")


@pytest.fixture(autouse=True)
def _normal_demo_mode(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


class _StubPpeDetector(PhoneDetector):
    model_info = MODEL
    classes = ("helmet", "no_helmet", "vest", "no_vest")

    def __init__(self, responses: list[Detection]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[tuple[int, int], tuple[int, int, int, int] | None]] = []

    def detect_phones(
        self,
        frame: np.ndarray,
        *,
        confidence: float,
        class_names: tuple[str, ...],
        region: tuple[int, int, int, int] | None = None,
        frame_index: int = 0,
        camera_id: str = "",
    ) -> list[Detection]:
        del confidence, class_names, frame_index, camera_id
        self.calls.append((frame.shape[:2], region))
        return list(self._responses)


def _person(track_id: int | None = 1, bbox: tuple[float, float, float, float] = (40.0, 40.0, 120.0, 200.0)) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        bbox=bbox,
        confidence=0.9,
        track_id=track_id,
        model=ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu"),
    )


def _ppe_det(name: str, bbox: tuple[float, float, float, float], conf: float = 0.8, track_id: int | None = None) -> Detection:
    return Detection(
        class_id=0,
        class_name=name,
        bbox=bbox,
        confidence=conf,
        track_id=track_id,
        model=MODEL,
    )


def _frame(detections: list[Detection], idx: int = 0) -> FrameResult:
    return FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=idx,
        video_time_s=idx * 0.2,
        timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        detections=detections,
    )


def test_ppe_config_requires_model_for_yolo_when_enabled(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"]["detector"]["backend"] = "yolo"
    payload["perception"]["ppe"] = {"enabled": True, "model": None}
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="perception.ppe.model"):
        load_config(config_path)


def test_person_ppe_region_pads_headroom_and_clamps() -> None:
    region = person_ppe_region(
        (40.0, 20.0, 120.0, 200.0),
        pad_x=0.15,
        pad_top=0.18,
        pad_bottom=0.05,
        frame_size=(320, 240),
    )
    assert region == (28, 0, 132, 209)


def test_ppe_stage_translates_selects_best_per_group_and_tags_track() -> None:
    stub = _StubPpeDetector(
        [
            _ppe_det("helmet", (10.0, 5.0, 40.0, 30.0), conf=0.85),
            _ppe_det("no_helmet", (10.0, 5.0, 40.0, 30.0), conf=0.40),
            _ppe_det("no_vest", (12.0, 45.0, 60.0, 110.0), conf=0.78),
            _ppe_det("helmet", (12.0, 6.0, 38.0, 28.0), conf=0.20),  # below confidence=0.3
        ]
    )
    stage = PpeDetectionStage(config=PpeConfig(enabled=True, confidence=0.3), ppe_detector=stub)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections, _ = stage.process(
        frame=frame,
        detections=[_person(track_id=7), _person(track_id=None)],
        frame_index=0,
        camera_id="cam01",
    )
    assert len(stub.calls) == 1
    ppe_items = [d for d in detections if d.class_name != "person"]
    assert [(d.class_name, d.track_id) for d in ppe_items] == [("helmet", 7), ("no_vest", 7)]
    # Crop origin was (28, 8) since x1=40 - 0.15*80 = 28, y1=40 - 0.18*160 = 11 -> floor(11.2)=11
    assert ppe_items[0].bbox == (38.0, 16.0, 68.0, 41.0)


def test_missing_ppe_rule_explicit_negative_and_zones_only() -> None:
    zones = ZoneIndex(
        ZonesFile(
            camera_id="cam01",
            resolution=(320, 240),
            zones=[
                Zone(
                    id="bay",
                    name="Bay",
                    camera_id="cam01",
                    resolution=(320, 240),
                    polygon=[(150.0, 100.0), (300.0, 100.0), (300.0, 230.0), (150.0, 230.0)],
                )
            ],
        )
    )
    rule = MissingPpeRule(
        MissingPpeConfig(enabled=True, persistence_s=0.4, zones_only=True),
        fps=5.0,
        zones=zones,
    )
    outside = _person(track_id=1, bbox=(20.0, 40.0, 80.0, 200.0))  # foot x=50 outside
    inside = _person(track_id=2, bbox=(180.0, 40.0, 240.0, 200.0))  # foot x=210 inside
    obs = rule.observe(
        _frame(
            [
                outside,
                _ppe_det("no_helmet", (30.0, 40.0, 60.0, 70.0), conf=0.8, track_id=1),
                inside,
                _ppe_det("helmet", (190.0, 40.0, 220.0, 70.0), conf=0.9, track_id=2),
                _ppe_det("no_vest", (190.0, 80.0, 230.0, 140.0), conf=0.75, track_id=2),
            ]
        )
    )
    assert len(obs) == 1
    assert obs[0].key.track_id == 2
    assert obs[0].event_type is EventType.POSSIBLE_MISSING_PPE
    assert obs[0].params["missing_items"] == ["vest"]

    engine = EventEngine(
        run_id="r1",
        camera_id="cam01",
        timestamp_mapper=TimestampMapper(
            TimestampAnchor(wall_clock=datetime(2026, 1, 1, tzinfo=UTC), source=TimestampSource.CLI)
        ),
    )
    for idx in range(3):
        engine.update(
            rule.observe(
                _frame(
                    [
                        inside,
                        _ppe_det("no_vest", (190.0, 80.0, 230.0, 140.0), conf=0.75, track_id=2),
                    ],
                    idx=idx,
                )
            ),
            video_time_s=idx * 0.2,
        )
    events = engine.finalize()
    assert len(events) == 1
    assert events[0].event_type is EventType.POSSIBLE_MISSING_PPE


def test_build_rules_omits_missing_ppe_when_ppe_disabled() -> None:
    rules = build_rules(
        config=EventsConfig(possible_missing_ppe=MissingPpeConfig(enabled=True)),
        zones=None,
        workstations=[],
        fps=5.0,
        pose_enabled=False,
        ppe_enabled=False,
    )
    assert "possible_missing_ppe" not in {r.rule_id for r in rules}


def test_annotate_frame_renders_ppe_badges_and_colors() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        _person(track_id=1, bbox=(180.0, 70.0, 280.0, 230.0)),
        _ppe_det("helmet", (210.0, 75.0, 250.0, 105.0), conf=0.9, track_id=1),
        _ppe_det("no_vest", (200.0, 130.0, 260.0, 185.0), conf=0.8, track_id=1),
    ]
    assert _ppe_tags_by_track(detections) == {1: "H:OK V:NO"}
    rendered = annotate_frame(
        frame, _frame(detections), HeadBlurConfig(enabled=False), draw_ppe_boxes=True
    )
    # helmet green-teal right edge (y=90, x=250) & no_vest red bottom edge (y=185, x=230)
    assert rendered[90, 250].tolist() == [0, 200, 120]
    assert rendered[185, 230].tolist() == [0, 0, 220]

    # When draw_ppe_boxes=False & compact_overlay=True, inner sub-boxes stay hidden while badge renders.
    minimal = annotate_frame(
        frame,
        _frame(detections),
        HeadBlurConfig(enabled=False),
        draw_ppe_boxes=False,
        compact_overlay=True,
    )
    assert minimal[90, 250].tolist() == [0, 0, 0]
    assert minimal[185, 230].tolist() == [0, 0, 0]
    assert minimal[70, 230].tolist() == [0, 200, 0]


def test_run_video_with_ppe_emits_possible_missing_ppe_event(
    synthetic_video: Path, tmp_path: Path, config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"]["ppe"] = {
        "enabled": True,
        "backend": "fake",
        "confidence": 0.3,
    }
    payload["events"] = {
        "zone_entry": {"enabled": False},
        "possible_phone_use": {"enabled": False},
        "unexpected_absence": {"enabled": False},
        "possible_missing_ppe": {
            "enabled": True,
            "persistence_s": 0.4,
            "hysteresis_frames": 1,
            "cooldown_s": 0.0,
        },
    }
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(config_path)

    stub = _StubPpeDetector([_ppe_det("no_helmet", (10.0, 5.0, 40.0, 30.0), conf=0.82)])

    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=tmp_path / "out",
        max_frames=10,
        ppe_detector=stub,
        probe_container=False,
    )
    assert result.event_count == 1
    assert result.manifest_path.exists()
    manifest_text = result.manifest_path.read_text(encoding="utf-8")
    assert '"ppe":' in manifest_text
    assert "possible_missing_ppe" in (tmp_path / "out" / "events.jsonl").read_text(encoding="utf-8")
