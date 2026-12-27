"""Shared deterministic fixtures. No network, no weights, no GPU."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from pydantic_settings import DotEnvSettingsSource

from lumen.config import get_settings
from lumen.storage import Repository

_PROJECT_DOTENV = Path(__file__).resolve().parents[1] / ".env"


@pytest.fixture(autouse=True)
def _ignore_project_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's own .env out of the tests; .env files that tests write still load."""
    read = DotEnvSettingsSource._read_env_file

    def read_unless_project(self: DotEnvSettingsSource, file_path: Path) -> Any:
        if Path(file_path).resolve() == _PROJECT_DOTENV:
            return {}
        return read(self, file_path)

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file", read_unless_project)


@pytest.fixture(autouse=True)
def _keep_camera_health_out_of_the_real_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend cameras must not write health into the developer's own output folder."""
    monkeypatch.setenv("LUMEN_CAMERA_HEALTH_MONITORING", "false")


@pytest.fixture(autouse=True)
def _keep_the_real_outputs_out(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Tests neither read nor write what the developer's own cameras, alerts, and rules left in the output folder."""
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path_factory.mktemp("outputs")))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _forget_what_a_test_left() -> None:
    """All tests share one process. What one of them left there must not decide about the next one, whatever the order is."""
    yield
    if (words := sys.modules.get("lumen.dashboard.i18n")) is not None:
        # All page tests also share one session, and with it the language.
        words._sessions.clear()
    if (resources := sys.modules.get("lumen.dashboard.inference_resources")) is not None:
        # A pretended camera that was never stopped would keep training from starting.
        for session in list(resources._live_sessions):
            if session.running:
                resources._live_sessions.discard(session)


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
def static_pattern_video(tmp_path: Path) -> Path:
    """Create a 15-frame, 10 FPS clip with a fixed high-texture pattern."""
    return _write_pattern_clip(tmp_path / "static-pattern.avi", shift_per_frame=0)


@pytest.fixture
def shifted_pattern_video(tmp_path: Path) -> Path:
    """Create a 15-frame, 10 FPS clip whose whole pattern shifts 5 px per frame."""
    return _write_pattern_clip(tmp_path / "shifted-pattern.avi", shift_per_frame=5)


def _write_pattern_clip(path: Path, *, shift_per_frame: int, frames: int = 15) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG video writer is unavailable")
    rng = np.random.default_rng(7)
    base = [
        (int(rng.integers(0, 260)), int(rng.integers(0, 200))) for _ in range(40)
    ]
    for index in range(frames):
        frame = np.full((240, 320, 3), 35, dtype=np.uint8)
        shift = shift_per_frame * index
        for x, y in base:
            cv2.rectangle(
                frame,
                (x + shift, y),
                (x + shift + 20, y + 16),
                (220, 220, 220),
                -1,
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
