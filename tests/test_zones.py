"""Zone geometry, YAML, and zone-entry rule tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lumen.config import EventsConfig, RestrictedZoneEntryConfig, ZoneEntryConfig
from lumen.context.draw import (
    _cycle_kind,
    _Draft,
    _finish_polygon,
    _fit_display_size,
    _render_canvas,
    _to_native_point,
)
from lumen.context.zones import (
    ZoneError,
    ZoneIndex,
    read_zones_file,
    write_zones_file,
    zone_polygon,
)
from lumen.events import RestrictedZoneEntryRule, ZoneEntryRule, build_rules
from lumen.schemas import (
    Detection,
    EventType,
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


def test_zone_draw_display_scaling_fits_budget_and_preserves_native_pixels() -> None:
    display_size = _fit_display_size(1920, 1080, 1305, 691)
    assert display_size[0] <= 1305
    assert display_size[1] <= 691
    assert display_size == (1228, 691)
    assert _fit_display_size(640, 480, 1305, 691) == (640, 480)

    assert _to_native_point(0, 0, display_size=display_size, native_size=(1920, 1080)) == (0.0, 0.0)
    nx, ny = _to_native_point(
        display_size[0],
        display_size[1],
        display_size=display_size,
        native_size=(1920, 1080),
    )
    assert (nx, ny) == (1920.0, 1080.0)

    mid_x, mid_y = _to_native_point(
        display_size[0] // 2,
        display_size[1] // 2,
        display_size=display_size,
        native_size=(1920, 1080),
    )
    assert mid_x == pytest.approx(960.0, abs=2.0)
    assert mid_y == pytest.approx(540.0, abs=2.0)


def test_zone_draw_render_canvas_renders_scaled_view_with_native_zones() -> None:
    display_base = np.zeros((540, 960, 3), dtype=np.uint8)
    zone = Zone(
        id="zone_1",
        name="Zone 1",
        camera_id="cam01",
        resolution=(1920, 1080),
        polygon=[(200.0, 200.0), (1600.0, 200.0), (1600.0, 900.0), (200.0, 900.0)],
    )
    draft = _Draft(zones=[zone], points=[(400.0, 400.0), (800.0, 400.0)])
    canvas = _render_canvas(display_base, draft, "cam01", native_size=(1920, 1080))
    assert canvas.shape == (540, 960, 3)
    assert np.any(canvas > 0)


def test_restricted_zone_entry_rule_observes_restricted_zones_only() -> None:
    restricted = make_zone(zone_id="press_danger", kind=ZoneKind.RESTRICTED, emit_entry=False)
    work_area = make_zone(zone_id="bench", kind=ZoneKind.WORK_AREA, emit_entry=True)
    index = ZoneIndex(ZonesFile(camera_id="cam01", resolution=(320, 240), zones=[restricted, work_area]))
    rule = RestrictedZoneEntryRule(
        RestrictedZoneEntryConfig(enabled=True, debounce_frames=1, hysteresis_frames=0, cooldown_s=0.0),
        index,
    )

    obs = rule.observe(make_frame([make_detection((40.0, 20.0, 80.0, 90.0))]))
    assert len(obs) == 1
    assert obs[0].event_type is EventType.RESTRICTED_ZONE_ENTRY
    assert obs[0].key.rule_id == "restricted_zone_entry"
    assert obs[0].key.zone_id == "press_danger"
    assert obs[0].params["zone_kind"] == "restricted"


def test_build_rules_deduplicates_restricted_zones_from_regular_zone_entry() -> None:
    restricted = make_zone(zone_id="restricted_bay", kind=ZoneKind.RESTRICTED, emit_entry=True)
    walkway = make_zone(
        zone_id="walkway",
        kind=ZoneKind.WALKWAY,
        emit_entry=True,
        polygon=[(120, 10), (200, 10), (200, 100), (120, 100)],
    )
    index = ZoneIndex(
        ZonesFile(camera_id="cam01", resolution=(320, 240), zones=[restricted, walkway])
    )
    rules = build_rules(
        config=EventsConfig(),
        zones=index,
        workstations=[],
        fps=10.0,
        pose_enabled=False,
    )
    rule_ids = {rule.rule_id for rule in rules}
    assert {"zone_entry", "restricted_zone_entry"} <= rule_ids

    frame = make_frame([make_detection((40.0, 20.0, 80.0, 90.0))])
    emitted = [obs.event_type for rule in rules for obs in rule.observe(frame)]
    assert emitted == [EventType.RESTRICTED_ZONE_ENTRY]


def test_zone_draw_kind_cycling_and_restricted_polygon_creation() -> None:
    kind = ZoneKind.WORK_AREA
    kind = _cycle_kind(kind)
    assert kind is ZoneKind.RESTRICTED

    existing_work = make_zone(zone_id="zone_1", kind=ZoneKind.WORK_AREA)
    draft = _Draft(
        zones=[existing_work],
        points=[(100.0, 100.0), (220.0, 100.0), (220.0, 200.0), (100.0, 200.0)],
        current_kind=ZoneKind.RESTRICTED,
    )
    assert _finish_polygon(draft, "cam01", 320, 240)
    assert len(draft.zones) == 2
    created = draft.zones[1]
    assert created.id == "restricted_1"
    assert created.name == "Restricted 1"
    assert created.kind is ZoneKind.RESTRICTED

    canvas = _render_canvas(np.zeros((240, 320, 3), dtype=np.uint8), draft, "cam01")
    # Restricted outline draws pure red (BGR 0, 0, 255).
    assert canvas[100, 150].tolist() == [0, 0, 255]
