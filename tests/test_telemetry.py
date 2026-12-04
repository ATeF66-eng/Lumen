"""Tests for KAI machine-state telemetry index and dynamic inactivity suppression."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from lumen.config import InactivityConfig, load_config
from lumen.context.telemetry import MachineStateIndex, read_machine_telemetry_file
from lumen.context.zones import ZoneIndex
from lumen.events.rules.inactivity import InactivityRule
from lumen.schemas import (
    Detection,
    EventType,
    FrameResult,
    MachineState,
    MachineStateRecord,
    MachineTelemetryFile,
    ModelInfo,
    TimestampSource,
    WorkstationProfile,
    Zone,
    ZonesFile,
)

START = datetime(2026, 12, 3, 10, 0, 0, tzinfo=UTC)
MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")


def _station() -> WorkstationProfile:
    return WorkstationProfile(
        id="press_1",
        name="Press 1",
        camera_id="cam01",
        zone_ids=["station_zone"],
        stationary_task=False,
        allowed_wait=False,
    )


def _zones() -> ZoneIndex:
    return ZoneIndex(
        ZonesFile(
            camera_id="cam01",
            resolution=(320, 240),
            zones=[
                Zone(
                    id="station_zone",
                    name="Station Zone",
                    camera_id="cam01",
                    resolution=(320, 240),
                    polygon=[(10.0, 10.0), (200.0, 10.0), (200.0, 220.0), (10.0, 220.0)],
                )
            ],
        )
    )


def _frame(idx: int, second: float) -> FrameResult:
    return FrameResult(
        run_id="run-telemetry",
        camera_id="cam01",
        frame_index=idx,
        video_time_s=second,
        timestamp=START + timedelta(seconds=second),
        timestamp_source=TimestampSource.CLI,
        detections=[
            Detection(
                class_id=0,
                class_name="person",
                bbox=(40.0, 40.0, 100.0, 180.0),
                confidence=0.95,
                track_id=1,
                model=MODEL,
            )
        ],
    )


def test_machine_state_index_bisects_sorted_timeline() -> None:
    index = MachineStateIndex(
        [
            MachineStateRecord(
                workstation_id="press_1",
                state=MachineState.WAITING,
                timestamp=START + timedelta(seconds=10),
            ),
            MachineStateRecord(
                workstation_id="press_1",
                state=MachineState.RUNNING,
                timestamp=START,
            ),
        ]
    )
    assert index.state_at("press_1", START - timedelta(seconds=1)) is None
    record = index.state_at("press_1", START + timedelta(seconds=5))
    assert record is not None
    assert record.state is MachineState.RUNNING
    assert not index.is_wait_state("press_1", START + timedelta(seconds=5))
    assert index.is_wait_state("press_1", START + timedelta(seconds=12))


def test_inactivity_rule_suppresses_during_machine_wait_and_resumes_when_running() -> None:
    telemetry = MachineStateIndex(
        [
            MachineStateRecord(
                workstation_id="press_1",
                state=MachineState.RUNNING,
                timestamp=START,
                source="kai",
            ),
            MachineStateRecord(
                workstation_id="press_1",
                state=MachineState.WAITING,
                timestamp=START + timedelta(seconds=2),
                source="kai",
            ),
            MachineStateRecord(
                workstation_id="press_1",
                state=MachineState.RUNNING,
                timestamp=START + timedelta(seconds=5),
                source="kai",
            ),
        ]
    )
    rule = InactivityRule(
        InactivityConfig(
            enabled=True,
            threshold_s=2.5,
            movement_threshold=0.05,
            cooldown_s=0.0,
            require_pose=False,
        ),
        _zones(),
        [_station()],
        fps=1.0,
        machine_states=telemetry,
    )

    # Seconds 0..1 running (< threshold 2.5s), seconds 2..4 waiting (window reset & suppressed).
    for idx in range(5):
        assert rule.observe(_frame(idx, float(idx))) == []

    # Resumes running at t=5s; after >=2.5s stationary (t=5,6,7,8), emits candidate with telemetry.
    for idx in range(5, 8):
        assert rule.observe(_frame(idx, float(idx))) == []
    obs = rule.observe(_frame(8, 8.0))
    assert len(obs) == 1
    assert obs[0].event_type is EventType.INACTIVITY_CANDIDATE
    assert obs[0].params["machine_state"] == "running"
    assert obs[0].params["machine_state_source"] == "kai"


def test_load_config_loads_machine_telemetry_file(
    tmp_path: Path, config_payload: dict[str, Any]
) -> None:
    telemetry_path = tmp_path / "telemetry.json"
    telemetry_path.write_text(
        json.dumps(
            MachineTelemetryFile(
                states=[
                    MachineStateRecord(
                        workstation_id="press_1",
                        state=MachineState.MAINTENANCE,
                        timestamp=START,
                    )
                ]
            ).model_dump(mode="json")
        ),
        encoding="utf-8",
    )
    parsed = read_machine_telemetry_file(telemetry_path)
    assert len(parsed.states) == 1

    payload = copy.deepcopy(config_payload)
    payload["context"]["machine_telemetry_file"] = telemetry_path.name
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.machine_telemetry is not None
    assert loaded.machine_telemetry.states[0].state is MachineState.MAINTENANCE
