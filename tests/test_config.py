"""Configuration loading, cross-file validation, hashing, and environment tests."""

from __future__ import annotations

import copy
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from lumen.config import (
    ConfigError,
    DetectorConfig,
    PoseConfig,
    PresetConfig,
    Settings,
    apply_preset,
    get_settings,
    load_config,
    load_preset,
    with_config,
)


def write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def write_config(tmp_path: Path, payload: dict[str, Any]) -> Path:
    return write_yaml(tmp_path / "config.yaml", payload)


def zone_payload(
    *,
    camera_id: str = "cam01",
    polygon: list[list[float]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "camera_id": camera_id,
        "resolution": [320, 240],
        "zones": [
            {
                "schema_version": "1.0",
                "id": "assembly",
                "name": "Assembly area",
                "camera_id": camera_id,
                "resolution": [320, 240],
                "polygon": polygon or [[10, 10], [200, 10], [200, 200], [10, 200]],
                "kind": "work_area",
                "emit_entry": True,
                "enabled": True,
            }
        ],
    }


def workstation_payload(*, zone_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "id": "station-1",
        "name": "Assembly station 1",
        "camera_id": "cam01",
        "zone_ids": zone_ids or ["assembly"],
        "expected_occupancy": [
            {
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "start_time": "08:00",
                "end_time": "17:00",
                "timezone": "UTC",
            }
        ],
        "stationary_task": True,
        "rule_overrides": {},
    }


def test_loads_minimal_config(config_path: Path) -> None:
    loaded = load_config(config_path)
    assert loaded.config.camera.id == "cam01"
    assert loaded.zones is None
    assert loaded.workstations == ()
    assert len(loaded.config_hash) == 64


def test_config_hash_is_stable(config_path: Path) -> None:
    first = load_config(config_path)
    second = load_config(config_path)
    assert first.config_hash == second.config_hash


def test_unknown_key_is_rejected(config_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["unexpected"] = True
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="unexpected"):
        load_config(config_path)


def test_invalid_target_fps_is_rejected(config_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["ingestion"] = {"target_fps": 0, "max_inference_width": 160}
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError):
        load_config(config_path)


def test_feature_stride_must_fit_the_window(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = dict(config_payload)
    payload["perception"] = {
        "detector": {"backend": "fake"},
        "tracker": {"backend": "fake"},
        "pose": {"enabled": False},
        "features": {"enabled": True, "window_s": 1.0, "stride_s": 2.0},
    }
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="stride_s"):
        load_config(config_path)


def test_edge_filter_defaults_are_off(config_path: Path) -> None:
    detector = load_config(config_path).config.perception.detector
    assert detector.edge_min_confidence is None
    assert detector.edge_margin_px == 8


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("edge_min_confidence", 1.5),
        ("edge_min_confidence", -0.1),
        ("edge_margin_px", -1),
    ],
)
def test_invalid_edge_filter_values_are_rejected(
    config_path: Path,
    config_payload: dict[str, Any],
    field: str,
    value: float,
) -> None:
    payload = dict(config_payload)
    perception = dict(payload["perception"])
    detector = dict(perception["detector"])
    detector[field] = value
    perception["detector"] = detector
    payload["perception"] = perception
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match=field):
        load_config(config_path)


def test_person_quality_defaults_are_off(config_path: Path) -> None:
    loaded = load_config(config_path)
    detector = loaded.config.perception.detector
    assert detector.person_confidence is None
    assert detector.phone_confidence is None
    assert detector.min_box_height_px == pytest.approx(0.0)
    assert detector.min_box_area_ratio == pytest.approx(0.0)
    assert detector.min_aspect_ratio == pytest.approx(0.0)
    assert detector.max_aspect_ratio == pytest.approx(0.0)
    assert detector.ignore_regions == []
    pose = loaded.config.perception.pose
    assert pose.verify_low_confidence is False
    assert pose.verify_below_conf == pytest.approx(0.65)
    assert pose.min_visible_keypoints == 4
    assert pose.min_keypoint_visibility == pytest.approx(0.4)


def test_person_quality_values_validate(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    detector = payload["perception"]["detector"]
    detector.update(
        {
            "confidence": 0.3,
            "person_confidence": 0.4,
            "phone_confidence": 0.15,
            "min_box_height_px": 32,
            "min_box_area_ratio": 0.001,
            "min_aspect_ratio": 0.2,
            "max_aspect_ratio": 1.0,
            "ignore_regions": [[[0, 0], [100, 0], [100, 100], [0, 100]]],
        }
    )
    pose = payload["perception"]["pose"]
    pose.update(
        {
            "enabled": True,
            "verify_low_confidence": True,
            "verify_below_conf": 0.7,
            "min_visible_keypoints": 6,
            "min_keypoint_visibility": 0.5,
        }
    )
    write_config(config_path.parent, payload)
    loaded = load_config(config_path)
    detector = loaded.config.perception.detector
    assert detector.person_confidence == pytest.approx(0.4)
    assert detector.phone_confidence == pytest.approx(0.15)
    assert detector.min_box_height_px == pytest.approx(32.0)
    assert detector.min_box_area_ratio == pytest.approx(0.001)
    assert detector.min_aspect_ratio == pytest.approx(0.2)
    assert detector.max_aspect_ratio == pytest.approx(1.0)
    assert len(detector.ignore_regions) == 1
    pose = loaded.config.perception.pose
    assert pose.verify_low_confidence is True
    assert pose.verify_below_conf == pytest.approx(0.7)
    assert pose.min_visible_keypoints == 6
    assert pose.min_keypoint_visibility == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_confidence", 1.5),
        ("phone_confidence", -0.1),
        ("min_box_height_px", -1.0),
        ("min_box_area_ratio", 1.5),
        ("min_aspect_ratio", -0.1),
        ("max_aspect_ratio", -0.1),
    ],
)
def test_invalid_person_quality_values_are_rejected(
    config_path: Path, config_payload: dict[str, Any], field: str, value: Any
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"]["detector"][field] = value
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match=field):
        load_config(config_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("verify_low_confidence", True),
        ("verify_below_conf", 1.5),
        ("min_visible_keypoints", 18),
        ("min_keypoint_visibility", -0.1),
    ],
)
def test_invalid_pose_verification_values_are_rejected(
    config_path: Path, config_payload: dict[str, Any], field: str, value: Any
) -> None:
    payload = copy.deepcopy(config_payload)
    pose = payload["perception"]["pose"]
    pose.update({"enabled": True, field: value})
    if field == "verify_low_confidence":
        pose["enabled"] = False
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match=field):
        load_config(config_path)


def test_invalid_ignore_region_polygons_are_rejected(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"]["detector"]["ignore_regions"] = [[[0, 0], [10, 10]]]
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="ignore_regions"):
        load_config(config_path)

    payload = copy.deepcopy(config_payload)
    payload["perception"]["detector"]["ignore_regions"] = [
        [[0, 0], [10, 0], [10, 10], [0, 10]],
        [[0, 0], [10, 10], [10, 0], [0, 10]],
    ]
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="ignore_regions"):
        load_config(config_path)


def test_aspect_ratio_range_must_be_coherent(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"]["detector"].update(
        {"min_aspect_ratio": 1.2, "max_aspect_ratio": 1.0}
    )
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="min_aspect_ratio"):
        load_config(config_path)


def test_person_quality_preset_overrides(config_path: Path) -> None:
    base = load_config(config_path)
    preset = PresetConfig.model_validate(
        {
            "perception": {
                "detector": {
                    "person_confidence": 0.4,
                    "min_box_height_px": 32,
                },
                "pose": {"enabled": True, "verify_low_confidence": True},
            }
        }
    )
    merged = apply_preset(base.config, preset)
    assert merged.perception.detector.person_confidence == pytest.approx(0.4)
    assert merged.perception.detector.min_box_height_px == pytest.approx(32.0)
    assert merged.perception.pose.verify_low_confidence is True
    assert merged.perception.detector.confidence == base.config.perception.detector.confidence


def test_phone_detection_config_is_loaded_and_validated(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["perception"]["phone_detection"] = {
        "mode": "auto",
        "every_n_frames": 2,
        "confirmation_hits": 4,
        "confirmation_window": 6,
        "roi_factor": 0.4,
    }
    write_config(config_path.parent, payload)
    loaded = load_config(config_path)
    assert loaded.config.perception.phone_detection.mode == "auto"
    assert loaded.config.perception.phone_detection.every_n_frames == 2
    assert loaded.config.perception.phone_detection.confirmation_hits == 4
    assert loaded.config.perception.phone_detection.roi_factor == pytest.approx(0.4)

    payload["perception"]["phone_detection"]["mode"] = "hand_roi"
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="requires pose"):
        load_config(config_path)

    payload = copy.deepcopy(config_payload)
    payload["perception"]["detector"]["classes"] = ["person"]
    payload["perception"]["phone_detection"] = {"mode": "tiled"}
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="phone_detection.class_names"):
        load_config(config_path)

    payload["perception"]["pose"] = {"enabled": True, "backend": "fake", "model": "fake-pose"}
    payload["perception"]["phone_detection"] = {
        "mode": "hand_roi",
        "model": "models/fpi_phone.pt",
        "imgsz": 512,
        "half": "auto",
    }
    write_config(config_path.parent, payload)
    dedicated = load_config(config_path)
    assert dedicated.config.perception.phone_detection.model == "models/fpi_phone.pt"
    assert dedicated.config.perception.phone_detection.imgsz == 512
    assert dedicated.config.perception.phone_detection.half == "auto"


def test_config_accepts_current_schema_version(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    for version in ("1.1", "1.2", "1.3"):
        payload = copy.deepcopy(config_payload)
        payload["schema_version"] = version
        write_config(config_path.parent, payload)
        assert load_config(config_path).config.schema_version == version


def test_phone_detection_preset_overrides(config_path: Path) -> None:
    base = load_config(config_path)
    preset = PresetConfig.model_validate(
        {
            "perception": {
                "phone_detection": {
                    "mode": "tiled",
                    "class_names": ["cell phone"],
                    "confirmation_hits": 2,
                    "confirmation_window": 4,
                }
            }
        }
    )
    merged = apply_preset(base.config, preset)

    settings = merged.perception.phone_detection
    assert settings.mode == "tiled"
    assert settings.class_names == ["cell phone"]
    assert settings.confirmation_hits == 2
    assert settings.confirmation_window == 4
    assert settings.mode != base.config.perception.phone_detection.mode


def test_invalid_phone_detection_preset_is_rejected(config_path: Path) -> None:
    base = load_config(config_path)
    preset = PresetConfig.model_validate(
        {
            "perception": {
                "phone_detection": {
                    "confirmation_hits": 5,
                    "confirmation_window": 3,
                }
            }
        }
    )
    with pytest.raises(ConfigError, match="confirmation_hits"):
        apply_preset(base.config, preset)


def test_phone_use_config_rejects_inverted_upper_body_bounds(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = copy.deepcopy(config_payload)
    payload["events"] = {
        "possible_phone_use": {
            "upper_body_min_fraction": 0.8,
            "upper_body_max_fraction": 0.2,
        }
    }
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="upper_body_min_fraction"):
        load_config(config_path)


def test_tracker_and_stitching_preset_overrides(config_path: Path) -> None:
    base = load_config(config_path)
    preset = PresetConfig.model_validate(
        {
            "perception": {
                "tracker": {
                    "backend": "botsort",
                    "tracker_yaml": "configs/trackers/botsort_lumen.yaml",
                    "stitching": {
                        "enabled": True,
                        "max_gap_s": 1.0,
                        "max_dist_person_heights": 2.0,
                        "min_size_similarity": 0.6,
                    },
                }
            }
        }
    )

    merged = apply_preset(base.config, preset)

    tracker = merged.perception.tracker
    assert tracker.backend == "botsort"
    assert tracker.tracker_yaml == "configs/trackers/botsort_lumen.yaml"
    assert tracker.stitching.enabled is True
    assert tracker.stitching.max_gap_s == pytest.approx(1.0)
    assert tracker.stitching.max_dist_person_heights == pytest.approx(2.0)
    assert tracker.stitching.min_size_similarity == pytest.approx(0.6)


def test_stitching_is_off_by_default(config_path: Path) -> None:
    tracker = load_config(config_path).config.perception.tracker
    assert tracker.stitching.enabled is False
    assert tracker.stitching.max_gap_s == pytest.approx(2.0)
    assert tracker.stitching.max_dist_person_heights == pytest.approx(1.5)
    assert tracker.stitching.min_size_similarity == pytest.approx(0.5)


def test_half_defaults_to_auto(config_path: Path) -> None:
    detector = load_config(config_path).config.perception.detector
    assert detector.half == "auto"


def test_half_accepts_auto_and_explicit_booleans() -> None:
    assert DetectorConfig(half="auto").half == "auto"
    assert DetectorConfig(half="true").half is True
    assert DetectorConfig(half="false").half is False
    assert DetectorConfig(half=True).half is True
    assert DetectorConfig(half=False).half is False


def test_half_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="half must be auto, true, or false"):
        DetectorConfig(half="maybe")


def test_half_preset_override_is_optional() -> None:
    preset = PresetConfig.model_validate(
        {"perception": {"detector": {"half": "false"}}}
    )
    assert preset.perception.detector.half is False
    assert PresetConfig().perception.detector.half is None

    pose_preset = PresetConfig.model_validate({"perception": {"pose": {"half": "false"}}})
    assert pose_preset.perception.pose.half is False
    assert PoseConfig().half == "auto"


def test_camera_motion_defaults_and_preprocessing_are_off(config_path: Path) -> None:
    loaded = load_config(config_path)
    assert loaded.config.camera.expected_static is True
    assert loaded.config.camera.motion_threshold_px == pytest.approx(3.0)
    assert loaded.config.preprocess.enabled is False
    assert loaded.config.preprocess.stabilize is False
    assert loaded.config.preprocess.enhance is False
    assert loaded.config.preprocess.denoise is False
    assert loaded.config.preprocess.sharpen is False
    assert loaded.config.preprocess.deinterlace is False


def test_camera_motion_and_preprocess_values_validate(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = dict(config_payload)
    payload["camera"] = {
        **payload["camera"],
        "expected_static": False,
        "motion_threshold_px": 1.5,
    }
    payload["preprocess"] = {
        "stabilize": True,
        "enhance": True,
        "stabilize_max_corners": 200,
        "stabilize_min_inliers": 12,
    }
    write_config(config_path.parent, payload)
    loaded = load_config(config_path)
    assert loaded.config.camera.expected_static is False
    assert loaded.config.camera.motion_threshold_px == pytest.approx(1.5)
    assert loaded.config.preprocess.enabled is True
    assert loaded.config.preprocess.stabilize is True


def test_invalid_camera_motion_values_are_rejected(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = dict(config_payload)
    payload["camera"] = {**payload["camera"], "motion_threshold_px": 0.0}
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="motion_threshold_px"):
        load_config(config_path)

    payload = dict(config_payload)
    payload["preprocess"] = {
        "stabilize": True,
        "stabilize_max_corners": 4,
        "stabilize_min_inliers": 5,
    }
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="stabilize_min_inliers"):
        load_config(config_path)


def test_schema_version_1_1_config_is_accepted(
    config_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = {**config_payload, "schema_version": "1.1"}
    write_config(config_path.parent, payload)
    loaded = load_config(config_path)
    assert loaded.config.schema_version == "1.1"


def test_zones_and_workstation_are_loaded(tmp_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["context"] = {
        "zones_file": "zones/cam01.yaml",
        "workstation_files": ["workstations/station-1.yaml"],
    }
    write_yaml(tmp_path / "zones" / "cam01.yaml", zone_payload())
    write_yaml(tmp_path / "workstations" / "station-1.yaml", workstation_payload())
    config_path = write_config(tmp_path, payload)

    loaded = load_config(config_path)
    assert loaded.zones is not None
    assert loaded.zones.zones[0].id == "assembly"
    assert len(loaded.workstations) == 1
    assert loaded.workstations[0].zone_ids == ["assembly"]


def test_config_hash_changes_with_zone_geometry(
    tmp_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = dict(config_payload)
    payload["context"] = {"zones_file": "zones/cam01.yaml", "workstation_files": []}
    config_path = write_config(tmp_path, payload)
    zones_path = tmp_path / "zones" / "cam01.yaml"
    write_yaml(zones_path, zone_payload())
    first = load_config(config_path).config_hash

    write_yaml(
        zones_path,
        zone_payload(polygon=[[20, 20], [210, 20], [210, 210], [20, 210]]),
    )
    second = load_config(config_path).config_hash
    assert first != second


def test_missing_zones_file_is_rejected(config_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["context"] = {"zones_file": "zones/missing.yaml", "workstation_files": []}
    write_config(config_path.parent, payload)
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(config_path)


def test_workstation_requires_zones(tmp_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["context"] = {
        "zones_file": None,
        "workstation_files": ["workstations/station-1.yaml"],
    }
    write_yaml(tmp_path / "workstations" / "station-1.yaml", workstation_payload())
    config_path = write_config(tmp_path, payload)
    with pytest.raises(ConfigError, match="no zones file"):
        load_config(config_path)


def test_workstation_unknown_zone_is_rejected(
    tmp_path: Path, config_payload: dict[str, Any]
) -> None:
    payload = dict(config_payload)
    payload["context"] = {
        "zones_file": "zones/cam01.yaml",
        "workstation_files": ["workstations/station-1.yaml"],
    }
    write_yaml(tmp_path / "zones" / "cam01.yaml", zone_payload())
    write_yaml(
        tmp_path / "workstations" / "station-1.yaml",
        workstation_payload(zone_ids=["unknown"]),
    )
    config_path = write_config(tmp_path, payload)
    with pytest.raises(ConfigError, match="unknown zones"):
        load_config(config_path)


def test_zones_camera_mismatch_is_rejected(tmp_path: Path, config_payload: dict[str, Any]) -> None:
    payload = dict(config_payload)
    payload["context"] = {"zones_file": "zones/cam01.yaml", "workstation_files": []}
    write_yaml(tmp_path / "zones" / "cam01.yaml", zone_payload(camera_id="cam02"))
    config_path = write_config(tmp_path, payload)
    with pytest.raises(ConfigError, match="camera_id"):
        load_config(config_path)


def test_paths_resolve_relative_to_config_file(
    tmp_path: Path, config_payload: dict[str, Any]
) -> None:
    config_dir = tmp_path / "configs"
    payload = dict(config_payload)
    payload["context"] = {"zones_file": "zones/cam01.yaml", "workstation_files": []}
    write_yaml(config_dir / "zones" / "cam01.yaml", zone_payload())
    config_path = write_config(config_dir, payload)

    loaded = load_config(config_path)
    assert loaded.zones_path == (config_dir / "zones" / "cam01.yaml").resolve()


@pytest.mark.parametrize("name", ["default.yaml", "fake.yaml"])
def test_repository_configs_are_valid(name: str) -> None:
    root = Path(__file__).resolve().parents[1]
    loaded = load_config(root / "configs" / name)
    assert loaded.config.camera.id == "cam01"
    assert loaded.config.ingestion.target_fps > 0
    assert loaded.config.output.codec == "libx264"


@pytest.mark.parametrize(
    ("name", "model", "imgsz", "target_fps", "tracker", "stitching"),
    [
        ("fast", "yolo11n.pt", 640, 5.0, "bytetrack", False),
        ("balanced", "yolo11s.pt", 960, 10.0, "botsort", False),
        ("accurate", "yolo11m.pt", 1280, 10.0, "botsort", True),
    ],
)
def test_presets_apply_and_validate(
    name: str,
    model: str,
    imgsz: int,
    target_fps: float,
    tracker: str,
    stitching: bool,
) -> None:
    root = Path(__file__).resolve().parents[1]
    preset = load_preset(root / "configs" / "presets" / f"{name}.yaml")
    loaded = load_config(root / "configs" / "default.yaml", preset=preset)

    assert loaded.config.ingestion.target_fps == target_fps
    assert loaded.config.perception.detector.model == model
    assert loaded.config.perception.detector.imgsz == imgsz
    assert loaded.config.perception.detector.half == "auto"
    assert loaded.config.perception.tracker.backend == tracker
    assert loaded.config.perception.tracker.stitching.enabled is stitching
    tracker_yaml = root / loaded.config.perception.tracker.tracker_yaml
    assert tracker_yaml.is_file()
    assert loaded.config.camera.id == "cam01"
    assert loaded.config_text is not None
    assert "Effective Lumen configuration" in loaded.config_text


def test_preset_applies_only_explicit_fields(config_path: Path) -> None:
    base = load_config(config_path)
    preset = PresetConfig.model_validate(
        {"perception": {"detector": {"imgsz": 800}}}
    )
    merged = apply_preset(base.config, preset)

    assert merged.perception.detector.imgsz == 800
    assert merged.perception.detector.model == base.config.perception.detector.model
    assert merged.ingestion.target_fps == base.config.ingestion.target_fps
    assert merged.output.write_db == base.config.output.write_db


def test_empty_preset_is_rejected(config_path: Path) -> None:
    base = load_config(config_path)
    with pytest.raises(ConfigError, match="does not set any values"):
        apply_preset(base.config, PresetConfig())


def test_preset_unknown_field_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "unknown.yaml"
    path.write_text("perception:\n  detector:\n    unexpected: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unexpected"):
        load_preset(path)


def test_preset_invalid_value_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text("ingestion:\n  target_fps: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="target_fps"):
        load_preset(path)


def test_with_config_recomputes_hash_and_text(config_path: Path) -> None:
    loaded = load_config(config_path)
    config = loaded.config.model_copy(
        update={
            "ingestion": loaded.config.ingestion.model_copy(update={"target_fps": 7.5}),
        }
    )
    updated = with_config(loaded, config, comment="test override")

    assert updated.config.ingestion.target_fps == 7.5
    assert updated.config_hash != loaded.config_hash
    assert updated.config_text is not None
    assert updated.config_text.startswith("# test override\n")
    assert "target_fps: 7.5" in updated.config_text


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUMEN_API_KEY", "local-test-key")
    monkeypatch.setenv("LUMEN_DATABASE_URL", "sqlite:///./test.db")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.api_key is not None
        assert settings.api_key.get_secret_value() == "local-test-key"
        assert settings.database_url == "sqlite:///./test.db"
    finally:
        get_settings.cache_clear()


def test_settings_accept_plain_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMEN_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./plain.db")
    get_settings.cache_clear()
    try:
        assert get_settings().database_url == "sqlite:///./plain.db"
    finally:
        get_settings.cache_clear()


def test_prefixed_database_url_wins_over_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./plain.db")
    monkeypatch.setenv("LUMEN_DATABASE_URL", "sqlite:///./prefixed.db")
    get_settings.cache_clear()
    try:
        assert get_settings().database_url == "sqlite:///./prefixed.db"
    finally:
        get_settings.cache_clear()


def test_dashboard_camera_preview_flag_defaults_off_and_reads_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LUMEN_DASHBOARD_CAMERA_PREVIEW_ENABLED", raising=False)
    assert Settings(_env_file=None).dashboard_camera_preview_enabled is False

    monkeypatch.setenv("LUMEN_DASHBOARD_CAMERA_PREVIEW_ENABLED", "true")
    assert Settings(_env_file=None).dashboard_camera_preview_enabled is True


def _public_settings(tmp_path: Path, **overrides: Any) -> Any:
    base: dict[str, Any] = {
        "demo_mode": "public",
        "demo_output_dir": tmp_path / "demo_public",
        "database_url": f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        "output_dir": tmp_path / "outputs",
    }
    base.update(overrides)
    return Settings(**base)


def test_public_demo_settings_derive_isolated_storage(tmp_path: Path) -> None:
    settings = _public_settings(tmp_path)

    assert settings.demo_mode == "public"
    assert settings.is_public_demo is True
    paths = settings.public_demo_paths
    assert paths.output_dir == (tmp_path / "demo_public").resolve()
    assert paths.database_path == paths.output_dir / "lumen_demo.db"
    assert paths.session_path == paths.output_dir / "demo_session.json"
    assert settings.effective_database_url == paths.database_url
    assert settings.effective_output_dir == paths.output_dir
    # The operational database is never selected in public mode.
    assert settings.effective_database_url != settings.database_url


def test_public_demo_settings_accept_explicit_database_url(tmp_path: Path) -> None:
    explicit = tmp_path / "isolated" / "demo.sqlite"
    settings = _public_settings(
        tmp_path,
        demo_database_url=f"sqlite:///{explicit.as_posix()}",
    )
    assert settings.effective_database_url == f"sqlite:///{explicit.as_posix()}"


def test_public_demo_normalizes_relative_database_url(tmp_path: Path) -> None:
    settings = _public_settings(
        tmp_path,
        demo_database_url="sqlite:///relative-public-demo.sqlite",
    )
    expected = Path.cwd() / "relative-public-demo.sqlite"
    assert settings.public_demo_paths.database_path == expected.resolve()
    assert settings.effective_database_url == f"sqlite:///{expected.resolve().as_posix()}"


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"demo_output_dir": Path("/")}, id="filesystem-root"),
        pytest.param({"demo_output_dir": Path("/tmp")}, id="shared-tmp"),
        pytest.param({"demo_output_dir": Path("/var")}, id="shared-var"),
        pytest.param({"demo_output_dir": Path("/var/tmp")}, id="shared-var-tmp"),
        pytest.param({"demo_output_dir": Path("/usr")}, id="shared-usr"),
        pytest.param({"demo_output_dir": Path("/usr/local")}, id="inside-usr"),
        pytest.param(
            {"demo_output_dir": Path(tempfile.gettempdir())},
            id="system-tempdir",
        ),
        pytest.param({"demo_output_dir": Path.cwd()}, id="workspace-root"),
        pytest.param(
            {"demo_output_dir": Path(__file__).resolve().parents[1]},
            id="detected-repo-root",
        ),
        pytest.param(
            {"demo_output_dir": Path(__file__).resolve().parents[1] / "src"},
            id="repo-src-dir",
        ),
        pytest.param({"demo_output_dir": Path.home()}, id="home-root"),
        pytest.param(
            {"demo_database_url": "postgresql://lumen:secret@db.example/lumen"},
            id="non-sqlite-database",
        ),
        pytest.param({"demo_database_url": "sqlite:///:memory:"}, id="memory-database"),
        pytest.param({"demo_database_url": "   "}, id="blank-database"),
    ],
)
def test_public_demo_settings_fail_closed_on_unsafe_paths(
    tmp_path: Path,
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        _public_settings(tmp_path, **overrides)


def test_public_demo_rejects_symlink_paths_and_repo_root_from_other_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_dir = tmp_path / "target_dir"
    target_dir.mkdir()
    symlink_dir = tmp_path / "symlink_dir"
    symlink_dir.symlink_to(target_dir)

    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(tmp_path, demo_output_dir=symlink_dir)

    target_db = tmp_path / "target.db"
    target_db.write_bytes(b"")
    symlink_db = tmp_path / "symlink.db"
    symlink_db.symlink_to(target_db)
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(
            tmp_path,
            demo_database_url=f"sqlite:///{symlink_db.as_posix()}",
        )

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValidationError, match="repository workspace"):
        _public_settings(tmp_path, demo_output_dir=repo_root)


@pytest.mark.parametrize("direction", ["inside", "contains"])
def test_public_demo_rejects_operational_output_overlap(
    tmp_path: Path, direction: str
) -> None:
    operational = tmp_path / "outputs"
    demo_output = (
        operational / "demo_public" if direction == "inside" else tmp_path / "demo_public"
    )
    output_setting = operational if direction == "inside" else demo_output / "nested"
    with pytest.raises(ValidationError, match="must not overlap"):
        Settings(
            demo_mode="public",
            demo_output_dir=demo_output,
            database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
            output_dir=output_setting,
        )


def test_public_demo_rejects_operational_database_reuse(tmp_path: Path) -> None:
    operational = tmp_path / "operational.db"
    with pytest.raises(ValidationError, match="must not reuse"):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            demo_database_url=f"sqlite:///{operational.as_posix()}",
            database_url=f"sqlite:///{operational.as_posix()}",
            output_dir=tmp_path / "outputs",
        )


def test_public_demo_rejects_operational_database_inside_demo_output(
    tmp_path: Path,
) -> None:
    demo_output = tmp_path / "demo_public"
    with pytest.raises(ValidationError, match="must not contain"):
        Settings(
            demo_mode="public",
            demo_output_dir=demo_output,
            database_url=f"sqlite:///{(demo_output / 'operational.db').as_posix()}",
            output_dir=tmp_path / "outputs",
        )


def test_public_demo_rejects_database_under_operational_output(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="must not live under"):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            demo_database_url=f"sqlite:///{(tmp_path / 'outputs' / 'demo.db').as_posix()}",
            database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
            output_dir=tmp_path / "outputs",
        )


def test_normal_mode_leaves_operational_storage_unchanged(tmp_path: Path) -> None:
    settings = Settings(
        demo_mode="normal",
        demo_output_dir=Path("/"),
        database_url=f"sqlite:///{(tmp_path / 'operational.db').as_posix()}",
        output_dir=tmp_path / "outputs",
    )
    assert settings.is_public_demo is False
    assert settings.effective_database_url == settings.database_url
    assert settings.effective_output_dir == tmp_path / "outputs"


def test_missing_demo_mode_defaults_safely_to_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'operational.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    assert settings.demo_mode == "public"
    assert settings.is_public_demo is True
    assert settings.effective_output_dir == (tmp_path / "demo_public").resolve()
    assert settings.effective_database_url != settings.database_url


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("public", "public"),
        (" PUBLIC ", "public"),
        ("normal", "normal"),
        (" Normal ", "normal"),
    ],
)
def test_explicit_demo_mode_normalizes_valid_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
    expected: str,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", raw_value)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'operational.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    assert settings.demo_mode == expected
    assert settings.is_public_demo is (expected == "public")


@pytest.mark.parametrize(
    "invalid_value",
    [
        "",
        "   ",
        "invalid",
        "local",
        "development",
        "prod",
        "true",
        "false",
        "1",
        "0",
        "pub lic",
        "nor mal",
        "pub\tlic",
        "pub\nlic",
    ],
)
def test_invalid_demo_mode_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_value: str,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", invalid_value)
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'operational.db').as_posix()}")
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError, match="LUMEN_DEMO_MODE"):
            get_settings()
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize(
    "bad_mode",
    [None, "", "   ", "invalid", "staging", "pub lic", "nor mal", "pub\tlic", "pub\nlic"],
)
def test_container_entrypoint_fails_closed_on_missing_or_invalid_demo_mode(
    bad_mode: str | None,
) -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "deploy" / "entrypoint.sh"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LUMEN_REQUIRE_DASHBOARD_AUTH": "1",
        "LUMEN_DASHBOARD_PASSWORD": "configured-test-password",
    }
    if bad_mode is not None:
        env["LUMEN_DEMO_MODE"] = bad_mode
    result = subprocess.run(
        ["sh", str(entrypoint)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "LUMEN_DEMO_MODE" in result.stderr


def _fake_streamlit_bin(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log_path = tmp_path / "streamlit_args.txt"
    streamlit_bin = bin_dir / "streamlit"
    streamlit_bin.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > "{log_path}"\nexit 0\n',
        encoding="utf-8",
    )
    streamlit_bin.chmod(0o755)
    return bin_dir, log_path


@pytest.mark.parametrize("mode", ["normal", " Normal ", "\tNORMAL\n"])
def test_container_entrypoint_normal_mode_requires_non_blank_password(
    tmp_path: Path, mode: str
) -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "deploy" / "entrypoint.sh"
    bin_dir, log_path = _fake_streamlit_bin(tmp_path)
    base_env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "LUMEN_DEMO_MODE": mode,
        # Shared-password compatibility is explicitly local-only.
        "LUMEN_DEPLOYMENT_PROFILE": "local",
    }

    # Authenticated deployment with non-blank password succeeds.
    ok_res = subprocess.run(
        ["sh", str(entrypoint)],
        env={
            **base_env,
            "LUMEN_REQUIRE_DASHBOARD_AUTH": "1",
            "LUMEN_DASHBOARD_PASSWORD": "configured-test-password",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_res.returncode == 0, ok_res.stderr
    assert log_path.is_file()

    # Missing or blank password fails closed when auth is required or unset.
    for extra in (
        {"LUMEN_REQUIRE_DASHBOARD_AUTH": "1"},
        {"LUMEN_REQUIRE_DASHBOARD_AUTH": "1", "LUMEN_DASHBOARD_PASSWORD": ""},
        {"LUMEN_REQUIRE_DASHBOARD_AUTH": "1", "LUMEN_DASHBOARD_PASSWORD": "   "},
        {},
    ):
        fail_res = subprocess.run(
            ["sh", str(entrypoint)],
            env={**base_env, **extra},
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_res.returncode == 1
        assert "LUMEN_DASHBOARD_PASSWORD" in fail_res.stderr

    # Explicit LUMEN_REQUIRE_DASHBOARD_AUTH=0 allows local unauthenticated start with warning.
    local_res = subprocess.run(
        ["sh", str(entrypoint)],
        env={**base_env, "LUMEN_REQUIRE_DASHBOARD_AUTH": "0"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert local_res.returncode == 0, local_res.stderr
    assert "WARNING: dashboard authentication is disabled" in local_res.stderr


@pytest.mark.parametrize("mode", ["public", " PUBLIC ", "\tpublic\n"])
@pytest.mark.parametrize("require_auth", [None, "1", "0"])
def test_container_entrypoint_public_mode_starts_without_password_even_when_auth_required(
    tmp_path: Path, mode: str, require_auth: str | None
) -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "deploy" / "entrypoint.sh"
    bin_dir, log_path = _fake_streamlit_bin(tmp_path)
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "LUMEN_DEMO_MODE": mode,
    }
    if require_auth is not None:
        env["LUMEN_REQUIRE_DASHBOARD_AUTH"] = require_auth

    result = subprocess.run(
        ["sh", str(entrypoint)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "public read-only synthetic demo mode" in result.stderr
    assert log_path.is_file()


@pytest.mark.parametrize("bad_auth", ["", "   ", "true", "false", "yes", "1 0", "invalid"])
@pytest.mark.parametrize("mode", ["normal", "public"])
def test_container_entrypoint_fails_closed_on_blank_or_invalid_require_auth(
    tmp_path: Path, bad_auth: str, mode: str
) -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "deploy" / "entrypoint.sh"
    bin_dir, log_path = _fake_streamlit_bin(tmp_path)
    result = subprocess.run(
        ["sh", str(entrypoint)],
        env={
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "LUMEN_DEMO_MODE": mode,
            "LUMEN_REQUIRE_DASHBOARD_AUTH": bad_auth,
            "LUMEN_DASHBOARD_PASSWORD": "configured-test-password",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "LUMEN_REQUIRE_DASHBOARD_AUTH" in result.stderr
    assert not log_path.exists()


@pytest.mark.parametrize(
    ("dotenv_mode", "env_mode", "expected"),
    [
        ("normal", None, "normal"),
        ("normal", "public", "public"),
        ("public", "normal", "normal"),
    ],
)
def test_dotenv_and_environment_precedence_for_demo_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dotenv_mode: str,
    env_mode: str | None,
    expected: str,
) -> None:
    (tmp_path / ".env").write_text(
        f"LUMEN_DEMO_MODE={dotenv_mode}\n"
        f"LUMEN_DEMO_OUTPUT_DIR={(tmp_path / 'demo_public').as_posix()}\n"
        f"LUMEN_OUTPUT_DIR={(tmp_path / 'outputs').as_posix()}\n"
        f"LUMEN_DATABASE_URL=sqlite:///{(tmp_path / 'operational.db').as_posix()}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    if env_mode is None:
        monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("LUMEN_DEMO_MODE", env_mode)
    get_settings.cache_clear()
    try:
        assert get_settings().demo_mode == expected
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("bad_dotenv_mode", ["", "   ", "invalid", "pub lic"])
def test_invalid_dotenv_demo_mode_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_dotenv_mode: str,
) -> None:
    (tmp_path / ".env").write_text(f'LUMEN_DEMO_MODE="{bad_dotenv_mode}"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LUMEN_DEMO_MODE", raising=False)
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError, match="LUMEN_DEMO_MODE"):
            get_settings()
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize(
    ("raw_auth", "expected"),
    [("0", False), ("1", True), (" 1 ", True), (" 0\n", False)],
)
def test_settings_validates_require_dashboard_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_auth: str,
    expected: bool,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_REQUIRE_DASHBOARD_AUTH", raw_auth)
    get_settings.cache_clear()
    try:
        assert get_settings().require_dashboard_auth is expected
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("bad_auth", ["", "   ", "true", "false", "1 0", "invalid"])
def test_settings_rejects_invalid_require_dashboard_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_auth: str,
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    monkeypatch.setenv("LUMEN_DEMO_OUTPUT_DIR", str(tmp_path / "demo_public"))
    monkeypatch.setenv("LUMEN_REQUIRE_DASHBOARD_AUTH", bad_auth)
    get_settings.cache_clear()
    try:
        with pytest.raises(ValidationError, match="LUMEN_REQUIRE_DASHBOARD_AUTH"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_blank_api_keys_are_treated_as_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_API_KEY", "")
    monkeypatch.setenv("LUMEN_VIEWER_API_KEY", "   ")
    monkeypatch.setenv("LUMEN_DATABASE_URL", f"sqlite:///{(tmp_path / 'op.db').as_posix()}")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.api_key is None
        assert settings.viewer_api_key is None
        assert settings.has_auth_configured is False
    finally:
        get_settings.cache_clear()


def test_public_demo_rejects_unsafe_database_paths_symlinks_and_file_uris(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for unsafe_db in (
        "sqlite:////etc/evil_lumen.db",
        "sqlite:////usr/local/evil_lumen.db",
        "sqlite:////tmp/shared_lumen.db",
        f"sqlite:///{(repo_root / 'src' / 'evil.db').as_posix()}",
        f"sqlite:///{(repo_root / 'configs' / 'evil.db').as_posix()}",
    ):
        with pytest.raises(ValidationError):
            _public_settings(tmp_path, demo_database_url=unsafe_db)

    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    symlink_parent = tmp_path / "symlink_parent"
    symlink_parent.symlink_to(real_parent)
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(tmp_path, demo_output_dir=symlink_parent / "demo_public")
    with pytest.raises(ValidationError, match="symlink"):
        _public_settings(
            tmp_path,
            demo_database_url=f"sqlite:///{(symlink_parent / 'demo.db').as_posix()}",
        )

    demo_db = tmp_path / "demo_public" / "lumen_demo.db"
    with pytest.raises(ValidationError, match="must not contain"):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            database_url=f"sqlite:///file:{demo_db.as_posix()}?uri=true",
            output_dir=tmp_path / "outputs",
        )

    isolated_db = tmp_path / "isolated" / "demo.db"
    with pytest.raises(ValidationError, match="must not reuse"):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            demo_database_url=f"sqlite:///{isolated_db.as_posix()}",
            database_url=f"sqlite:///file:{isolated_db.as_posix()}?uri=true",
            output_dir=tmp_path / "outputs",
        )

    operational_db = tmp_path / "shared" / "op.db"
    with pytest.raises(ValidationError, match="must not reuse"):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            demo_database_url=f"sqlite:///{(tmp_path / 'shared' / 'op.db-wal').as_posix()}",
            database_url=f"sqlite:///{operational_db.as_posix()}",
            output_dir=tmp_path / "outputs",
        )

    with pytest.raises(ValidationError, match="must not reuse"):
        Settings(
            demo_mode="public",
            demo_output_dir=tmp_path / "demo_public",
            demo_database_url=f"sqlite:///{operational_db.as_posix()}",
            database_url=f"sqlite:///{(tmp_path / 'shared' / 'op.db-wal').as_posix()}",
            output_dir=tmp_path / "outputs",
        )


def test_public_demo_rejects_database_directly_in_shared_system_dir_even_when_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_tmp = Path(tempfile.gettempdir()).resolve()
    monkeypatch.chdir(system_tmp)
    with pytest.raises(ValidationError, match="shared system directory"):
        _public_settings(tmp_path, demo_database_url="sqlite:///./shared-demo.db")
