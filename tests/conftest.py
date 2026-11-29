"""Shared deterministic fixtures. No network, no weights, no GPU."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from lumen.storage import Repository


@pytest.fixture
def database_url(tmp_path: Path) -> str:
    """A file-backed SQLite database URL, so WAL and cross-session reads are exercised."""
    return f"sqlite:///{(tmp_path / 'lumen.db').as_posix()}"


@pytest.fixture
def repository(database_url: str) -> Repository:
    """An initialized repository backed by a temporary SQLite file."""
    repo = Repository.from_url(database_url)
    repo.initialize()
    yield repo
    repo.dispose()


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """Create a 30-frame, 10 FPS, 320x240 MJPG clip."""
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writer is unavailable")
    for index in range(30):
        frame = np.full((240, 320, 3), 35, dtype=np.uint8)
        left = 20 + index * 4
        cv2.rectangle(frame, (left, 100), (left + 40, 190), (30, 180, 30), -1)
        cv2.circle(frame, (left + 20, 90), 12, (200, 180, 140), -1)
        cv2.putText(
            frame,
            f"frame {index}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def config_payload() -> dict[str, Any]:
    """Minimal valid run configuration for tests."""
    return {
        "schema_version": "1.0",
        "seed": 42,
        "camera": {
            "id": "cam01",
            "name": "Test camera",
            "location": "test bench",
            "resolution": [320, 240],
            "timezone": "UTC",
        },
        "ingestion": {
            "target_fps": 5.0,
            "max_inference_width": 160,
        },
        "perception": {
            "detector": {
                "backend": "fake",
                "model": "fake-detector",
                "classes": ["person", "cell phone"],
            },
            "tracker": {"backend": "fake"},
            "pose": {"enabled": False},
            "features": {"enabled": False},
        },
        "output": {
            "annotated_video": False,
            "write_jsonl": True,
            "write_db": False,
        },
        "context": {
            "zones_file": None,
            "workstation_files": [],
        },
    }


@pytest.fixture
def config_path(tmp_path: Path, config_payload: dict[str, Any]) -> Path:
    """Write the minimal valid config to a temporary YAML file."""
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(config_payload, sort_keys=False),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def config_copy(config_payload: dict[str, Any]) -> dict[str, Any]:
    """Deep-copyable config payload for mutation tests."""
    return copy.deepcopy(config_payload)
