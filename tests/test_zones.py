"""Zone geometry, YAML, and zone-entry rule tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumen.config import ZoneEntryConfig
from lumen.context.zones import (
    ZoneError,
    ZoneIndex,
    read_zones_file,
    write_zones_file,
    zone_polygon,
)
from lumen.events import ZoneEntryRule
from lumen.schemas import (
    Detection,
    FrameResult,
    ModelInfo,
    TimestampSource,
    Zone,
    ZoneKind,
    ZonesFile,
)

MODEL = ModelInfo(name="fake-detector", version="1.0", backend="fake", device="cpu")
SQUARE = [(10.0, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)]


def make_zone(
    *,
    zone_id: str = "assembly",
    polygon: list[tuple[float, float]] | None = None,
    enabled: bool = True,
    emit_entry: bool = True,
    kind: ZoneKind = ZoneKind.WORK_AREA,
) -> Zone:
    return Zone(
        id=zone_id,
        name=zone_id.replace("_", " ").title(),
        camera_id="cam01",
        resolution=(320, 240),
        polygon=polygon or list(SQUARE),
        kind=kind,
        enabled=enabled,
        emit_entry=emit_entry,
    )


def make_detection(
    bbox: tuple[float, float, float, float],
    *,
    track_id: int | None = 1,
    class_name: str = "person",
) -> Detection:
    return Detection(
        class_id=0 if class_name == "person" else 67,
        class_name=class_name,
        bbox=bbox,
        confidence=0.9,
        track_id=track_id,
        model=MODEL,
    )


def make_frame(detections: list[Detection]) -> FrameResult:
    return FrameResult(
        run_id="run-1",
        camera_id="cam01",
        frame_index=0,
        video_time_s=0.0,
        timestamp=None,
        timestamp_source=TimestampSource.VIDEO_RELATIVE,
        detections=detections,
    )


def make_rule(*, enabled: bool = True) -> ZoneEntryRule:
    config = ZoneEntryConfig(
        enabled=enabled,
        debounce_frames=1,
        hysteresis_frames=0,
        cooldown_s=0.0,
    )
    return ZoneEntryRule(
        config,
        ZoneIndex(ZonesFile(camera_id="cam01", resolution=(320, 240), zones=[make_zone()])),
    )


def test_zone_index_boundary_is_inclusive() -> None:
    index = ZoneIndex(ZonesFile(camera_id="cam01", resolution=(320, 240), zones=[make_zone()]))

    assert [zone.id for zone in index.containing(10.0, 50.0)] == ["assembly"]
    assert [zone.id for zone in index.containing(100.0, 50.0)] == ["assembly"]
    assert [zone.id for zone in index.containing(50.0, 10.0)] == ["assembly"]
    assert [zone.id for zone in index.containing(50.0, 100.0)] == ["assembly"]
    assert index.containing(9.999, 50.0) == []
    assert index.containing(100.001, 50.0) == []


def test_zone_index_skips_disabled_zones() -> None:
    index = ZoneIndex(
        ZonesFile(
            camera_id="cam01",
            resolution=(320, 240),
            zones=[make_zone(enabled=False)],
        )
    )
    assert index.zones == []
    assert index.containing(50.0, 50.0) == []


def test_zone_entry_rule_uses_foot_point_not_bbox_center() -> None:
    rule = make_rule()
    # The bbox center is inside the square, but the bottom-center foot point is below it.
    overlapping = make_detection((20.0, 20.0, 120.0, 120.0))
    assert rule.observe(make_frame([overlapping])) == []

    inside = make_detection((40.0, 20.0, 80.0, 90.0))
    observations = rule.observe(make_frame([inside]))
    assert len(observations) == 1
    assert observations[0].key.zone_id == "assembly"
    assert observations[0].key.track_id == 1


def test_zone_entry_rule_ignores_missing_tracks_and_non_people() -> None:
    rule = make_rule()
    untracked = make_detection((40.0, 20.0, 80.0, 90.0), track_id=None)
    phone = make_detection((40.0, 20.0, 80.0, 90.0), class_name="cell phone")
    assert rule.observe(make_frame([untracked, phone])) == []


def test_zone_entry_rule_skips_zones_without_entry_emission() -> None:
    config = ZoneEntryConfig(enabled=True, debounce_frames=1, hysteresis_frames=0, cooldown_s=0.0)
    rule = ZoneEntryRule(
        config,
        ZoneIndex(
            ZonesFile(
                camera_id="cam01",
                resolution=(320, 240),
                zones=[make_zone(emit_entry=False)],
            )
        ),
    )
    assert rule.observe(make_frame([make_detection((40.0, 20.0, 80.0, 90.0))])) == []


def test_zone_entry_rule_respects_disabled_config() -> None:
    rule = make_rule(enabled=False)
    assert rule.observe(make_frame([make_detection((40.0, 20.0, 80.0, 90.0))])) == []


def test_overlapping_zones_emit_one_observation_each() -> None:
    config = ZoneEntryConfig(enabled=True, debounce_frames=1, hysteresis_frames=0, cooldown_s=0.0)
    first = make_zone(zone_id="first")
    second = make_zone(zone_id="second")
    rule = ZoneEntryRule(
        config,
        ZoneIndex(
            ZonesFile(camera_id="cam01", resolution=(320, 240), zones=[first, second])
        ),
    )
    observations = rule.observe(make_frame([make_detection((40.0, 20.0, 80.0, 90.0))]))
    assert [observation.key.zone_id for observation in observations] == ["first", "second"]


def test_self_intersecting_polygon_is_rejected() -> None:
    bowtie = make_zone(polygon=[(10, 10), (100, 100), (100, 10), (10, 100)])
    with pytest.raises(ZoneError, match="invalid"):
        zone_polygon(bowtie)


def test_zero_area_polygon_is_rejected() -> None:
    collinear = make_zone(polygon=[(10, 10), (20, 10), (30, 10)])
    with pytest.raises(ZoneError, match="invalid"):
        zone_polygon(collinear)


def test_zones_file_round_trip(tmp_path: Path) -> None:
    zones = ZonesFile(
        camera_id="cam01",
        resolution=(320, 240),
        zones=[make_zone(kind=ZoneKind.STATION)],
    )
    path = write_zones_file(tmp_path / "zones" / "cam01.yaml", zones)
    restored = read_zones_file(path)
    assert restored == zones
    assert "kind: station" in path.read_text(encoding="utf-8")


def test_read_zones_file_rejects_invalid_geometry(tmp_path: Path) -> None:
    path = tmp_path / "zones.yaml"
    path.write_text(
        "\n".join(
            [
                'schema_version: "1.0"',
                "camera_id: cam01",
                "resolution: [320, 240]",
                "zones:",
                '  - schema_version: "1.0"',
                "    id: bowtie",
                "    name: Bowtie",
                "    camera_id: cam01",
                "    resolution: [320, 240]",
                "    polygon:",
                "      - [10, 10]",
                "      - [100, 100]",
                "      - [100, 10]",
                "      - [10, 100]",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ZoneError, match="invalid"):
        read_zones_file(path)
