"""Spatial maps: time, movement, crowding, events, trust, and who may ask. No model and no camera runs here."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from lumen.auth.context import AuthContext, AuthorizationError
from lumen.auth.rbac import Role, permissions_for_role
from lumen.camera.history import CameraHealthReader, HealthHistory
from lumen.config import get_settings, load_config
from lumen.context.zones import ZoneIndex
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    CameraMotionStats,
    EventType,
    ReviewStatus,
    RunManifest,
    RunRuleCoverage,
    RunStatus,
    TimestampSource,
    ZonesFile,
)
from lumen.spatial import SpatialMode, SpatialQuery, SpatialReader, authorized_spatial_reader
from lumen.spatial.aggregate import Grid, SpatialAccumulator, TimeFilter
from tests.helpers import UTC_START, make_event, make_manifest

WIDTH, HEIGHT = 320, 240
#: 8 x 6 cells of 40 pixels.
GRID = Grid.fit(WIDTH, HEIGHT, 8)
MODE = SpatialMode


def at(x: float, y: float) -> list[float]:
    """Return the box of a person whose foot point is at x, y."""
    return [x - 5.0, y - 50.0, x + 5.0, y]


def standing(seconds: float, *people, fps: float = 5.0, start: float = 0.0):
    """Return pictures in which people do not move. ``people`` are (track, x, y)."""
    count = round(seconds * fps) + 1
    return [(start + index / fps, [(track, at(x, y)) for track, x, y in people]) for index in range(count)]


def collect(pictures, *, zones=None, threshold=2, cap=1.0, time_filter=None, grid=GRID) -> SpatialAccumulator:
    data = SpatialAccumulator(grid, zones, threshold)
    data.begin("run-1", time_filter or TimeFilter(), cap)
    for time_s, people in pictures:
        data.add(time_s, people)
    data.end()
    return data


def zones_file(*polygons, camera="cam01") -> ZonesFile:
    return ZonesFile(camera_id=camera, resolution=(WIDTH, HEIGHT), zones=[
        {"id": name, "name": name.title(), "camera_id": camera, "resolution": (WIDTH, HEIGHT), "polygon": points}
        for name, points in polygons
    ])


BENCH = "bench", [(0, 0), (160, 0), (160, 240), (0, 240)]


# ---------- Dwell and crowding ----------


def test_two_people_in_one_cell_for_ten_seconds() -> None:
    data = collect(standing(10, (1, 20, 100), (2, 25, 110)))
    assert data.dwell[2, 0] == pytest.approx(20)
    assert data.crowded[2, 0] == pytest.approx(10)
    assert data.dwell.sum() == pytest.approx(data.person_s) == pytest.approx(20)
    # People and time stay two different things.
    assert data.observed_s == pytest.approx(10)
    assert not data.entries.any()


def test_uneven_picture_rates_give_real_time() -> None:
    chance, times = random.Random(4), [0.0]
    while times[-1] < 30:
        times.append(min(30.0, times[-1] + chance.uniform(0.02, 0.9)))
    data = collect([(time, [(1, at(100, 100))]) for time in times])
    assert data.dwell[2, 2] == pytest.approx(30)
    assert data.interval_count == 1


def test_a_gap_is_no_exposure_and_the_last_picture_adds_nothing() -> None:
    pictures = standing(4, (1, 20, 100)) + standing(2, (1, 20, 100), start=10)
    data = collect(pictures)
    assert data.dwell[2, 0] == pytest.approx(6)
    assert data.intervals == [("run-1", 0.0, 4.0), ("run-1", 10.0, 12.0)]
    assert data.missing_s == pytest.approx(6) == pytest.approx(data.excluded_seconds["gap_between_pictures"])
    assert collect([(5.0, [(1, at(20, 100))])]).observed_s == 0


def test_a_recording_that_stops_early_says_so() -> None:
    data = SpatialAccumulator(GRID, None, 2)
    data.begin("run-1", TimeFilter(), 1.0)
    for time_s, people in standing(4, (1, 20, 100)):
        data.add(time_s, people)
    data.end(duration_s=60)
    assert data.excluded_seconds["after_the_last_picture"] == pytest.approx(56) == pytest.approx(data.missing_s)


def test_repeated_and_backward_pictures_do_not_count_twice() -> None:
    pictures = standing(10, (1, 20, 100))
    data = collect([item for picture in pictures for item in (picture, picture)] + [(3.0, [(1, at(20, 100))])])
    assert data.dwell[2, 0] == pytest.approx(10)
    assert data.excluded["repeated_or_backward_picture", "pictures"] == len(pictures) + 1


def test_a_track_twice_or_without_a_number() -> None:
    data = collect([(0.0, [(1, at(20, 100)), (1, at(300, 100)), (None, at(60, 100))]), (0.5, [])])
    assert data.person_s == pytest.approx(0.5)
    assert data.excluded["track_twice_in_one_picture", "positions"] == 1
    assert data.excluded["person_without_track", "positions"] == 1


def test_points_on_borders_belong_to_exactly_one_cell() -> None:
    data = collect([(0.0, [(1, at(40, 40)), (2, at(320, 240)), (3, at(0, 0)), (4, at(321, 10))]), (1.0, [])])
    assert data.dwell[1, 1] == data.dwell[5, 7] == data.dwell[0, 0] == pytest.approx(1)
    assert data.dwell.sum() == pytest.approx(3)
    assert data.excluded["position_outside_picture", "positions"] == 1


# ---------- Movement ----------


def walk(*places, step=0.5, track=1):
    return [(index * step, [(track, at(x, y))]) for index, (x, y) in enumerate(places)]


def test_every_new_cell_counts_once() -> None:
    data = collect(walk((20, 100), (60, 100), (100, 100), (60, 100), (100, 100)))
    assert data.entries[2].tolist() == [0, 1, 1, 0, 0, 0, 0, 0]


def test_standing_on_a_border_is_no_movement() -> None:
    data = collect(walk(*[(39 if index % 2 else 41, 100) for index in range(200)]))
    assert data.entries.sum() == 0
    # The time still belongs to the cell of every picture.
    assert data.dwell[2, 0] + data.dwell[2, 1] == pytest.approx(99.5)


def test_after_a_gap_a_track_starts_again() -> None:
    first = walk((20, 100), (60, 100))
    later = [(time + 30, people) for time, people in walk((100, 100), (60, 100))]
    # The way from 60 to 100 was not seen. The one back to 60 was, and it is a new visit.
    assert collect(first + later).entries[2, :3].tolist() == [0, 2, 0]


def test_a_track_that_was_lost_for_long_starts_again() -> None:
    pictures = [(index * 0.5, [(1, at(20, 100))] if index < 3 else []) for index in range(10)]
    data = collect([*pictures, (5.0, [(1, at(100, 100))])])
    assert data.entries.sum() == 0


def test_zone_entries_also_count_inside_one_cell() -> None:
    small = ZoneIndex(zones_file(("mat", [(15, 95), (25, 95), (25, 105), (15, 105)])))
    data = collect(walk((5, 100), (20, 100), (5, 100), (20, 100)), zones=small)
    assert data.zone_entries == {"mat": 1}
    edge = collect(walk(*[(14.9 if index % 2 else 15.1, 100) for index in range(50)]), zones=small)
    assert edge.zone_entries == {"mat": 0}
    assert edge.zone_dwell["mat"] == pytest.approx(12.5, abs=0.5)
    # Whoever is there from the start did not enter.
    assert collect(walk((20, 100), (20, 100)), zones=small).zone_entries == {"mat": 0}


# ---------- Time filters and memory ----------


def test_only_the_asked_and_trusted_time_counts() -> None:
    wanted = TimeFilter((2.05, 8.0), [(4.0, 5.0, "camera_moved"), (4.5, 6.0, "camera_unsteady")])
    data = collect(standing(20, (1, 20, 100)), time_filter=wanted)
    assert data.observed_s == pytest.approx(5.95 - 2)
    assert data.excluded_seconds == pytest.approx({"camera_moved": 1.0, "camera_unsteady": 1.0})
    # Pictures at 2.2 to 3.8 and at 6.0 to 8.0 seconds. The others were not asked for or not trusted.
    assert data.pictures == 9 + 11
    assert [(round(first, 2), last) for _, first, last in data.intervals] == [(2.05, 4.0), (6.0, 8.0)]


def test_what_was_left_out_belongs_to_the_asked_time() -> None:
    pictures = [(index * 0.5, [(None, at(20, 100)), (1, at(20, 100)), (1, at(20, 100))]) for index in range(21)]
    data = collect(pictures, time_filter=TimeFilter((0.0, 2.0)))
    assert (data.pictures, sum(data.excluded.values())) == (5, 10)


def test_memory_stays_small_with_many_interruptions(monkeypatch) -> None:
    monkeypatch.setattr("lumen.spatial.aggregate.MAX_INTERVALS", 20)
    data = SpatialAccumulator(GRID, None, 2)
    data.begin("run-1", TimeFilter(), 1.0)
    for block in range(300):
        for step in range(3):
            data.add(block * 10 + step * 0.5, [(block * 3 + step, at(20, 100))])
        assert len(data._segments) <= 3
    data.end()
    assert data.interval_count == 300
    assert len(data.intervals) == 20
    assert data.observed_s == pytest.approx(300)


# ---------- Runs ----------


def coverage(rule="possible_phone_use", *, applicable=100, evaluated=100, scope="camera", target="cam01", **more):
    state = {
        "readiness": "ready", "evaluation": "evaluated" if applicable == evaluated else "partial",
        "reason_codes": [] if applicable == evaluated else ["insufficient_observations"],
        "applicable_opportunities": applicable, "evaluated_opportunities": evaluated,
    } | more
    return RunRuleCoverage.model_validate({
        "schema_version": "1.0", "config_hash": "a" * 64, "termination_reason": "end_of_input",
        "outcome": "complete" if state["evaluation"] == "evaluated" else "incomplete",
        "rules": [{
            "rule_id": rule, "rule_version": "1.0", "intent": "required", **state,
            "targets": [{"scope": scope, "target_id": target, **state}],
        }],
    })


class Site:
    """Finished recordings on disk and in a database, without any analysis."""

    def __init__(self, repository, folder: Path) -> None:
        self.repository, self.folder = repository, folder

    def run(
        self, run_id="run-1", pictures=None, *, camera="cam01", start=UTC_START, events=(), live=False,
        written_as=None, **changes,
    ):
        pictures = standing(10, (1, 20, 100)) if pictures is None else pictures
        folder = self.folder / run_id
        folder.mkdir()
        if pictures != "none":
            (folder / "frames.jsonl").write_text("".join(
                json.dumps({
                    "run_id": written_as or run_id, "camera_id": camera, "video_time_s": time_s,
                    "detections": [
                        {"class_name": "person", "track_id": track, "bbox": box} for track, box in people
                    ] + [{"class_name": "cell phone", "track_id": None, "bbox": [1, 1, 2, 2]}],
                }) + "\n" for time_s, people in pictures
            ), encoding="utf-8")
        manifest = make_manifest(run_id=run_id, camera_id=camera, started_at=start, recorded_ml=True)
        manifest = manifest.model_copy(update={
            "outputs": {} if pictures == "none" else {"frames": "frames.jsonl"},
            "duration_s": pictures[-1][0] if pictures and pictures != "none" else 10.0,
            "video_path": f"live://camera/{camera}" if live else "clip.mp4",
            "camera_motion": CameraMotionStats(
                expected_static=True, threshold_px=8, frames_analyzed=9, frames_with_motion=0,
                median_motion_px=0.1, p95_motion_px=0.2, max_motion_px=0.3,
            ),
            **changes,
        })
        self.repository.save_run(manifest, folder, events=[
            event.model_copy(update={"run_id": run_id, "camera_id": camera}) for event in events
        ])
        return manifest

    def zones(self, run_id: str, payload: dict, zones: ZonesFile) -> str:
        """Write the configuration of a run beside it and return its hash."""
        folder = self.folder / run_id
        (folder / "zones.yaml").write_text(yaml.safe_dump(zones.model_dump(mode="json")), encoding="utf-8")
        payload["context"]["zones_file"] = "zones.yaml"
        (folder / "config.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
        return load_config(folder / "config.yaml").config_hash

    def reader(self, health=None) -> SpatialReader:
        return SpatialReader(self.repository, health=health)


@pytest.fixture(autouse=True)
def _fresh_settings():
    yield
    get_settings.cache_clear()


@pytest.fixture
def site(repository, tmp_path) -> Site:
    folder = tmp_path / "runs"
    folder.mkdir()
    return Site(repository, folder)


def ask(*runs, **options) -> SpatialQuery:
    return SpatialQuery(camera_id=options.pop("camera_id", "cam01"), run_ids=runs or ("run-1",), **{"columns": 8, **options})


def event(name: str, seconds=1.0, *, box=(15, 50, 25, 100), status=ReviewStatus.CONFIRMED,
          kind=EventType.POSSIBLE_PHONE_USE, track=1):
    item = make_event(event_id=name, event_type=kind, review_status=status, track_id=track, zone_id=None,
                      reviewed_at=None if status is ReviewStatus.PENDING else UTC_START)
    return item.model_copy(update={
        "start_video_time_s": seconds, "end_video_time_s": seconds + 1,
        "evidence": item.evidence.model_copy(update={"bbox": box}),
    })


def test_a_map_carries_its_unit_time_and_geometry(site) -> None:
    site.run(pictures=standing(10, (1, 20, 100), (2, 25, 110)))
    maps = site.reader().maps(ask())
    dwell = maps[MODE.DWELL]
    assert (dwell.unit, dwell.total, dwell.cells[2][0]) == ("person_seconds", 20, 20)
    assert (dwell.grid.columns, dwell.grid.rows, dwell.grid.width) == (8, 6, WIDTH)
    assert (dwell.denominator.value, dwell.denominator.unit) == (10, "observed_seconds")
    assert dwell.geometry.id == "run:run-1"
    assert dwell.valid_intervals[0].end == UTC_START + timedelta(seconds=10)
    crowd = maps[MODE.CONGESTION]
    assert (crowd.cells[2][0], crowd.total, crowd.occupancy_threshold) == (10, None, 2)
    assert maps[MODE.NEAR_MISSES].reasons == ("no_validated_source",)
    assert maps[MODE.NEAR_MISSES].cells is None
    text = dwell.model_dump_json()
    assert "track" not in text and str(site.folder.name) not in text and "worker" not in text


def test_what_a_run_cannot_answer_has_a_reason(site) -> None:
    motion = make_manifest(recorded_ml=True).camera_motion
    assert motion is None
    moving = CameraMotionStats(
        expected_static=True, threshold_px=8, frames_analyzed=9, frames_with_motion=9, median_motion_px=20,
        p95_motion_px=30, max_motion_px=40, exceeded=True,
    )
    site.run("summaries", "none", events=[event("e")])
    site.run("unknown-view", camera_motion=None)
    site.run("moved", camera_motion=moving)
    site.run("failed", status=RunStatus.FAILED, error="stopped")
    site.run("made-up", timestamp_source=TimestampSource.SYNTHETIC)
    reader = site.reader()
    expected = {
        "summaries": "no_tracks_recorded", "unknown-view": "camera_motion_not_measured", "moved": "camera_moved",
        "failed": "run_not_completed", "made-up": "synthetic_run",
    }
    for run_id, reason in expected.items():
        result = reader.map(MODE.DWELL, ask(run_id))
        assert (result.available, result.reasons, result.cells) == (False, (reason,), None)
        assert reader.capabilities(run_id).modes[MODE.MOVEMENT] == (reason,)
    shown = reader.map(MODE.DWELL, ask("made-up", include_synthetic=True))
    assert shown.available and shown.synthetic


def test_a_file_outside_the_run_is_never_read(site, tmp_path) -> None:
    site.run("inside")
    (tmp_path / "other.jsonl").write_text((site.folder / "inside/frames.jsonl").read_text(), encoding="utf-8")
    for index, path in enumerate(("../../other.jsonl", str(tmp_path / "other.jsonl"), "..\\..\\other.jsonl")):
        site.run(f"run-{index}", "none", outputs={"frames": path})
        assert site.reader().map(MODE.DWELL, ask(f"run-{index}")).reasons == ("no_tracks_recorded",)


def test_broken_lines_and_lines_of_another_run(site) -> None:
    site.run("other", written_as="someone-else")
    assert site.reader().map(MODE.DWELL, ask("other")).reasons == ("no_observed_time",)
    site.run()
    path = site.folder / "run-1/frames.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([*lines[:3], "{broken", '{"run_id": 3}', *lines[3:]]), encoding="utf-8")
    result = site.reader().map(MODE.DWELL, ask())
    assert result.total == 10
    assert {(item.reason, item.amount) for item in result.exclusions} == {
        ("unreadable_picture", 1), ("picture_of_another_run", 1),
    }


def test_positions_of_another_picture_size_are_refused(site) -> None:
    site.run(pictures=standing(10, (1, 1000, 700)))
    assert site.reader().map(MODE.DWELL, ask()).reasons == ("picture_size_mismatch",)


def test_a_slowly_sampled_run_is_not_all_gaps(site) -> None:
    site.run(pictures=standing(20, (1, 20, 100), fps=0.5), target_fps=0.5)
    result = site.reader().map(MODE.DWELL, ask())
    assert (result.total, result.gap_cap_s) == (20, 3)


def test_clock_time_needs_a_clock(site) -> None:
    site.run()
    site.run(
        "no-clock", timestamp_anchor=None, timestamp_source=TimestampSource.VIDEO_RELATIVE,
    )
    window = {"since": UTC_START + timedelta(seconds=2), "until": UTC_START + timedelta(seconds=5)}
    reader = site.reader()
    assert reader.map(MODE.DWELL, ask(**window)).total == 3
    assert reader.map(MODE.DWELL, ask("no-clock", **window)).reasons == ("no_reliable_clock",)
    elapsed = reader.map(MODE.DWELL, ask("no-clock", elapsed_s=(2, 5)))
    assert elapsed.total == 3 and elapsed.valid_intervals[0].start is None
    assert not reader.capabilities("no-clock").clock


def test_impossible_questions_are_refused() -> None:
    for options in (
        {"elapsed_s": (5, 2)}, {"since": UTC_START}, {"since": UTC_START, "until": UTC_START},
        {"since": datetime(2026, 1, 1), "until": datetime(2026, 1, 2)}, {"columns": 1000},
        {"gap_cap_s": float("nan")}, {"min_person_hours": 0},
        {"elapsed_s": (0, 1), "since": UTC_START, "until": UTC_START + timedelta(1)},
    ):
        with pytest.raises(ValidationError):
            ask(**options)
    with pytest.raises(ValidationError):
        ask("a", "a")
    with pytest.raises(ValidationError):
        ask("a", "b", elapsed_s=(0, 1))


# ---------- Zones ----------


def test_zones_count_only_when_they_are_the_ones_of_the_run(site, config_payload) -> None:
    payload = config_payload
    folder = site.folder / "with-zones"
    pictures = standing(10, (1, 20, 100), (2, 300, 100))
    # The hash is known only after the files exist, so the run is written twice.
    folder.mkdir()
    config_hash = site.zones("with-zones", payload, zones_file(BENCH))
    texts = {name: (folder / name).read_text(encoding="utf-8") for name in ("config.yaml", "zones.yaml")}
    for name in texts:
        (folder / name).unlink()
    folder.rmdir()
    site.run("with-zones", pictures, config_hash=config_hash,
             outputs={"frames": "frames.jsonl", "config": "config.yaml"})
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf-8")

    result = site.reader().map(MODE.DWELL, ask("with-zones"))
    assert [(zone.zone_id, zone.value) for zone in result.zones] == [("bench", 10)]
    assert result.geometry.zones == "proven"
    # Somebody drew the zone again after the run. The old positions are fine, the new zone is not.
    (folder / "zones.yaml").write_text(
        texts["zones.yaml"].replace("160.0", "310.0"), encoding="utf-8"
    )
    changed = site.reader().map(MODE.DWELL, ask("with-zones"))
    assert (changed.total, changed.zones, changed.geometry.zones) == (20, (), "not_proven")


# ---------- Several runs ----------


def health(*stretches, camera="cam01") -> CameraHealthReader:
    """``stretches`` are (session, state, first second, last second) after the start of the first run."""
    history = HealthHistory.from_export({
        "sessions": [], "transitions": [], "samples": [],
        "intervals": [
            {"session_id": session, "camera_id": camera, "source_id": "usb", "kind": "geometry", "state": state,
             "start_at": UTC_START.timestamp() + first, "end_at": UTC_START.timestamp() + last}
            for session, state, first, last in stretches
        ],
    })
    return CameraHealthReader([history], None)


def test_runs_are_only_combined_when_the_view_is_proven(site) -> None:
    site.run("a", live=True)
    site.run("b", live=True, start=UTC_START + timedelta(seconds=60))
    query = ask("b", "a")
    refused = ("same_view_not_proven_between_runs",)
    assert site.reader().map(MODE.DWELL, query).reasons == refused
    assert site.reader(health(("s1", "steady", 0, 30), ("s2", "steady", 40, 90))).map(
        MODE.DWELL, query).reasons == refused
    assert site.reader(health(("s1", "moved", 0, 90))).map(MODE.DWELL, query).reasons == refused
    # The view of another camera proves nothing.
    assert site.reader(health(("s1", "steady", 0, 90), camera="cam02")).map(
        MODE.DWELL, query).reasons == refused

    both = site.reader(health(("s1", "steady", 0, 90))).map(MODE.DWELL, query)
    assert (both.total, both.run_ids, both.geometry.kind) == (20, ("a", "b"), "watched_view")
    site.run("wide", live=True, start=UTC_START + timedelta(seconds=75), source_width=640, source_height=480)
    assert site.reader(health(("s1", "steady", 0, 90))).map(MODE.DWELL, ask("a", "wide")).reasons == (
        "runs_have_different_settings_or_sizes",)


def test_a_reused_track_number_is_not_the_same_person(site) -> None:
    site.run("a", walk((20, 100), (60, 100)), live=True)
    site.run("b", walk((140, 100), (180, 100)), live=True, start=UTC_START + timedelta(seconds=0.5))
    result = site.reader(health(("s1", "steady", 0, 90))).map(MODE.MOVEMENT, ask("a", "b"))
    # Without a new start, the way from 60 to 140 would count as an entry.
    assert result.cells[2][:5] == (0, 1, 0, 0, 1)


def test_overlapping_runs_count_the_same_time_once(site) -> None:
    site.run("a", live=True)
    site.run("b", live=True, start=UTC_START + timedelta(seconds=6))
    result = site.reader(health(("s1", "steady", 0, 90))).map(MODE.DWELL, ask("a", "b"))
    assert result.total == pytest.approx(16)
    assert ("overlapping_run", 4) in {(item.reason, item.amount) for item in result.exclusions}


def test_time_with_a_moved_camera_is_left_out_of_a_live_run(site) -> None:
    site.run(live=True)
    result = site.reader(health(("s", "steady", 0, 4), ("s", "moved", 4, 7), ("s", "steady", 7, 90))).map(
        MODE.DWELL, ask())
    assert result.total == pytest.approx(7)
    assert result.coverage.missing_s == pytest.approx(3)
    assert [(item.reason, item.amount) for item in result.exclusions] == [("camera_moved", 3)]


# ---------- Events and rates ----------


def test_confirmed_and_open_events_stay_apart(site) -> None:
    site.run(events=[
        event("a", 1), event("copy-of-a", 1), event("b", 2, status=ReviewStatus.PENDING),
        event("c", 3, status=ReviewStatus.DISMISSED), event("d", 4, box=None), event("e", 50),
        event("f", 5, box=(400, 100, 420, 200)), event("g", 10, box=(295, 50, 305, 100)),
        event("h", 6), event("not-h", 6, status=ReviewStatus.DISMISSED),
        event("i", 7, status=ReviewStatus.PENDING), event("also-i", 7),
        event("j", 1, kind=EventType.POSSIBLE_MISSING_PPE),
    ])
    maps = site.reader().maps(ask(event_type=EventType.POSSIBLE_PHONE_USE))
    confirmed = maps[MODE.CONFIRMED_EVENTS]
    # A checked copy counts instead of its unchecked twin.
    assert (confirmed.total, confirmed.cells[2][0], confirmed.cells[2][7]) == (3, 2, 1)
    assert maps[MODE.UNREVIEWED_EVENTS].total == 1
    assert {item.reason: item.amount for item in confirmed.exclusions} == {
        "duplicate_event": 3, "dismissed_event": 1, "event_without_place": 1, "event_outside_observed_time": 1,
        "event_outside_picture": 1, "conflicting_reviews": 1,
    }
    everything = site.reader().map(MODE.CONFIRMED_EVENTS, ask())
    assert everything.total == 4


def test_an_event_inside_a_gap_has_no_observed_time(site) -> None:
    pictures = standing(4, (1, 20, 100)) + standing(4, (1, 20, 100), start=20)
    site.run(pictures=pictures, events=[event("a", 10), event("b", 21)])
    assert site.reader().map(MODE.CONFIRMED_EVENTS, ask()).total == 1


def two_hours():
    return standing(3600, (1, 20, 100), (2, 100, 100), fps=1)


def test_one_event_in_two_person_hours_is_fifty_per_hundred(site) -> None:
    site.run(pictures=two_hours(), events=[event("a", 100)], rule_coverage=coverage(), target_fps=1)
    phone = {"event_type": EventType.POSSIBLE_PHONE_USE}
    rate = site.reader().map(MODE.EVENT_RATE, ask(**phone))
    assert (rate.total, rate.numerator.value, rate.denominator.value) == (50, 1, 2)
    assert rate.unit == "events_per_100_person_hours"
    # One hour in this cell, one in the next, none elsewhere.
    assert rate.cells[2][:4] == (100, None, 0, None)
    strict = site.reader().map(MODE.EVENT_RATE, ask(min_person_hours=2.5, **phone))
    assert (strict.available, strict.reasons, strict.cells) == (False, ("too_few_person_hours",), None)
    assert strict.numerator.value == 1
    assert site.reader().map(MODE.EVENT_RATE, ask()).reasons == ("choose_one_event_type",)


@pytest.mark.parametrize("found, reason", [
    (None, "rule_coverage_unknown"),
    (coverage("possible_missing_ppe"), "rule_coverage_unknown"),
    (coverage(evaluated=50), "rule_coverage_too_low"),
    (coverage(applicable=None, evaluated=None), "rule_coverage_unknown"),
    (coverage(scope="zone", target="bench"), "rule_watches_only_part_of_the_view"),
])
def test_a_rate_needs_a_rule_that_really_watched(site, found, reason) -> None:
    site.run(pictures=two_hours(), events=[event("a", 100)], rule_coverage=found, target_fps=1)
    result = site.reader().map(MODE.EVENT_RATE, ask(event_type=EventType.POSSIBLE_PHONE_USE))
    assert (result.available, result.reasons) == (False, (reason,))


def test_the_summary_has_no_cells(site) -> None:
    site.run(pictures=two_hours(), events=[event("a", 100)], rule_coverage=coverage(), target_fps=1)
    summary = site.reader().summary(ask(event_type=EventType.POSSIBLE_PHONE_USE))
    assert (summary.observed_hours, summary.person_hours) == (1, 2)
    assert summary.totals[MODE.EVENT_RATE] == 50
    assert set(summary.unavailable) == {MODE.NEAR_MISSES}
    assert len(summary.model_dump_json()) < 3000
    site.run("bad", "none")
    empty = site.reader().summary(ask("bad"))
    assert (empty.available, empty.person_hours, empty.reasons) == (False, None, ("no_tracks_recorded",))


# ---------- Who may ask ----------


def account(role: Role, *cameras: str) -> AuthContext:
    return AuthContext(
        user_id="u", username="u", display_name="U", role=role, permissions=permissions_for_role(role),
        auth_method="session", actor_label="U", camera_grants=frozenset(cameras),
    )


def test_another_camera_looks_like_no_run_at_all(site) -> None:
    site.run("mine")
    site.run("theirs", camera="cam02", events=[event("secret")])
    reader = authorized_spatial_reader(account(Role.REVIEWER, "cam01"), site.repository)
    assert reader.map(MODE.DWELL, ask("mine")).total == 10
    hidden = reader.map(MODE.DWELL, ask("theirs", camera_id="cam02"))
    missing = reader.map(MODE.DWELL, ask("nothing", camera_id="cam02"))
    assert hidden.model_copy(update={"run_ids": ()}) == missing.model_copy(update={"run_ids": ()})
    assert reader.capabilities("theirs") is None
    # A run of another camera does not slip in beside an allowed one, or under its name.
    assert reader.map(MODE.DWELL, ask("mine", "theirs")).reasons == ("run_not_found",)
    assert reader.map(MODE.DWELL, ask("theirs")).reasons == ("run_not_found",)
    # After a change of access, the next request sees the new cameras only.
    after = authorized_spatial_reader(account(Role.REVIEWER, "cam02"), site.repository)
    assert after.map(MODE.DWELL, ask("mine")).reasons == ("run_not_found",)
    assert after.map(MODE.DWELL, ask("theirs", camera_id="cam02")).total == 10
    nobody = authorized_spatial_reader(account(Role.REVIEWER), site.repository)
    assert nobody.map(MODE.DWELL, ask("mine")).reasons == ("run_not_found",)


def test_guests_have_no_maps(site) -> None:
    with pytest.raises(AuthorizationError):
        authorized_spatial_reader(account(Role.GUEST), site.repository)


# ---------- A real run of the pipeline ----------


def test_a_run_of_the_real_pipeline_can_be_read(
    static_pattern_video, config_path, tmp_path, repository, monkeypatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    # The copy of the settings inside the run points to the zones relatively, the original one finds them.
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings["context"]["zones_file"] = "zones.yaml"
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    config_path.with_name("zones.yaml").write_text(
        yaml.safe_dump(zones_file(BENCH).model_dump(mode="json")), encoding="utf-8")
    result = run_ingestion(
        video_path=static_pattern_video, camera_id="cam01", loaded_config=load_config(config_path),
        start_time="2026-05-01T08:00:00Z", output_dir=tmp_path / "real", repository=repository,
    )
    run_id = result.run_id
    manifest = RunManifest.model_validate_json(result.manifest_path.read_bytes())
    if repository.get_run(run_id) is None:
        repository.save_run(manifest, tmp_path / "real", events=[])
    reader = SpatialReader(repository)
    # The detector of the tests is a stand-in, so this must never pass as a real map.
    assert "synthetic_run" in reader.capabilities(run_id).modes[MODE.DWELL]
    shown = reader.map(MODE.DWELL, ask(run_id, include_synthetic=True))
    assert shown.available, shown.reasons
    assert shown.coverage.pictures == result.processed_frames
    assert [zone.zone_id for zone in shown.zones] == ["bench"]
    assert shown.geometry.zones == "proven"
