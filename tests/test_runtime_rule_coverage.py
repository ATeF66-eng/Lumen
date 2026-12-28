"""Isolated coverage checks through the same run path as the CLI and Upload & Run."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from lumen.cli import app as cli_app
from lumen.config import ConfigError, get_settings, load_config, with_config
from lumen.dashboard.upload_runner import execute_uploaded_run, prepare_uploaded_config
from lumen.events.coverage import RuleCoverageBlocked
from lumen.ingestion.video import VideoReader
from lumen.perception.base import PerceptionError
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.schemas import Event, RuleCoverage, RunManifest, RunStatus
from lumen.storage import Repository
from tests.helpers import make_event, seed_run

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"


@pytest.fixture(autouse=True)
def _isolated_settings(
    tmp_path: Path, database_url: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", database_url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "default-outputs"))
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


class CountingDetector(FakeDetector):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def detect(self, *args, **kwargs):
        self.calls += 1
        return super().detect(*args, **kwargs)


class CountingPose(FakePose):
    def __init__(self, *, visibility: float) -> None:
        super().__init__(visibility=visibility)
        self.calls = 0

    def estimate(self, *args, **kwargs):
        self.calls += 1
        return super().estimate(*args, **kwargs)


class CountingPpe:
    def __init__(self, *classes: str) -> None:
        self.classes = classes
        self.calls = 0

    def detect(self, _image, *, frame_index, camera_id):
        self.calls += 1
        return []


def _zone(zone_id: str, *, enabled: bool = True, left: int = 10) -> dict[str, Any]:
    return {
        "id": zone_id,
        "name": zone_id,
        "kind": "restricted",
        "enabled": enabled,
        "polygon": [[left, 140], [left + 95, 140], [left + 95, 239], [left, 239]],
    }


def _zones(path: Path, zones: list[dict[str, Any]], resolution=(320, 240)) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "camera_id": "cam01",
                "resolution": list(resolution),
                "zones": [
                    dict(zone, camera_id="cam01", resolution=list(resolution)) for zone in zones
                ],
            }
        )
    )
    return path


def _profile(
    path: Path,
    payload: dict[str, Any],
    *,
    required: tuple[str, ...] = ("restricted_zone_entry",),
    zones_path: Path | None = None,
    workstation: bool = False,
    scheduled: bool = True,
) -> Path:
    events = payload.setdefault("events", {})
    events["required_rules"] = list(required)
    if zones_path is not None:
        payload["context"]["zones_file"] = str(zones_path)
    if workstation:
        station_path = path.with_name("station.yaml")
        schedule = [{"days": ["mon"], "start_time": "06:00", "end_time": "20:00"}]
        station_path.write_text(
            yaml.safe_dump(
                {
                    "id": "station-a",
                    "name": "Station A",
                    "camera_id": "cam01",
                    "zone_ids": ["north"],
                    "expected_occupancy": schedule if scheduled else [],
                }
            )
        )
        payload["context"]["workstation_files"] = [str(station_path)]
    payload["output"]["write_db"] = True
    path.write_text(yaml.safe_dump(payload))
    return path


def _record(manifest: RunManifest, rule_id: str) -> RuleCoverage:
    assert manifest.rule_coverage is not None
    return next(rule for rule in manifest.rule_coverage.rules if rule.rule_id == rule_id)


def _blocked(
    repository: Repository, out: Path, run_id: str, detector: CountingDetector
) -> RunManifest:
    manifest = RunManifest.model_validate_json((out / "manifest.json").read_text())
    assert manifest.status is RunStatus.FAILED
    assert manifest.rule_coverage is not None
    assert manifest.rule_coverage.outcome == "blocked"
    assert manifest.rule_coverage.termination_reason == "coverage_blocked"
    assert detector.calls == manifest.processed_frames == manifest.counts["frames"] == 0
    assert all(count == 0 for count in manifest.counts.values())
    assert {path.name for path in out.iterdir()} == {"config.yaml", "manifest.json"}
    assert set(manifest.outputs) == {"config", "manifest"}
    stored = repository.get_run(run_id)
    assert stored is not None and stored.manifest == manifest
    assert repository.list_events()[1] == 0
    return manifest


@pytest.mark.parametrize("local_live", [False, True])
def test_required_restricted_zone_drives_real_construction_at_native_size(
    synthetic_video, tmp_path, config_path, config_payload, repository, local_live
):
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")])
    loaded = load_config(_profile(config_path, config_payload, zones_path=zones))
    detector = CountingDetector()

    with VideoReader(synthetic_video) as reader:
        result = run_ingestion(
            video_path="live://camera/cam01" if local_live else synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=tmp_path / "run",
            max_frames=4,
            probe_container=False,
            detector=detector,
            tracker=FakeTracker(),
            repository=repository,
            reader=reader,
        )

    assert detector.calls == result.processed_frames == 4
    manifest = RunManifest.model_validate_json(result.manifest_path.read_text())
    assert (manifest.source_width, manifest.source_height) == (320, 240)
    assert loaded.config.ingestion.max_inference_width == 160
    assert manifest.rule_coverage.outcome == "complete_with_skips"
    assert any(model.backend == "fake" for model in manifest.models)
    restricted = _record(manifest, "restricted_zone_entry")
    assert (restricted.intent, restricted.readiness, restricted.evaluation) == (
        "required",
        "ready",
        "evaluated",
    )
    assert restricted.targets[0].target_id == "north"
    assert restricted.targets[0].evaluated_opportunities == 4
    assert restricted.targets[0].candidate_count == 1
    assert all(
        rule.evaluation == "not_started"
        for rule in manifest.rule_coverage.rules if rule.rule_id != restricted.rule_id
    )
    assert all(
        t.applicable_opportunities is None
        and t.evaluated_opportunities is None
        and t.candidate_count is None
        for rule in manifest.rule_coverage.rules
        if rule.rule_id != restricted.rule_id
        for t in rule.targets
    )
    events = [
        Event.model_validate_json(line) for line in result.events_path.read_text().splitlines()
    ]
    assert [(event.rule_id, event.zone_id) for event in events] == [
        ("restricted_zone_entry", "north")
    ]
    evidence = events[0].evidence
    assert evidence.clip_path is not None
    assert (result.output_dir / evidence.clip_path).is_file()
    assert evidence.keyframe_paths
    assert all((result.output_dir / keyframe).is_file() for keyframe in evidence.keyframe_paths)
    viewer = repository.scoped_to({"cam01"})
    assert viewer.get_clip(events[0].event_id) is not None
    assert repository.scoped_to({"other-camera"}).get_clip(events[0].event_id) is None


@pytest.mark.parametrize("case", ["missing", "empty", "disabled"])
def test_required_unusable_zone_blocks_without_constructing_processing_objects(
    case, synthetic_video, tmp_path, config_path, config_payload, repository, monkeypatch
):
    definition = [_zone("north", enabled=False)] if case == "disabled" else []
    zones = None if case == "missing" else _zones(tmp_path / "zones.yaml", definition)
    config_payload["output"]["annotated_video"] = True
    loaded = load_config(_profile(config_path, config_payload, zones_path=zones))
    detector = CountingDetector()
    out = tmp_path / "run"

    def unexpected(*_args, **_kwargs):
        pytest.fail(
            "blocked attempt reached backend initialization, frame iteration, or output setup"
        )

    for name in (
        "build_tracker",
        "EvidenceManager",
        "AnnotationWriter",
        "EventEngine",
        "JsonlWriter",
    ):
        monkeypatch.setattr(f"lumen.pipeline.run.{name}", unexpected)
    monkeypatch.setattr("lumen.ingestion.video.VideoReader.iter_sampled", unexpected)
    with pytest.raises(RuleCoverageBlocked) as failure:
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=out,
            probe_container=False,
            detector=detector,
            repository=repository,
        )

    record = _record(
        _blocked(repository, out, failure.value.run_id, detector), "restricted_zone_entry"
    )
    assert record.targets[0].reason_codes == ["missing_context"]
    assert record.targets[0].target_id == ("north" if case == "disabled" else "cam01")


@pytest.mark.parametrize("auto_match", [True, False])
@pytest.mark.parametrize("camera_resolution", [[640, 480], None])
def test_required_incompatible_native_geometry_blocks_upload(
    auto_match,
    camera_resolution,
    synthetic_video,
    tmp_path,
    config_path,
    config_payload,
    repository,
):
    config_payload["camera"]["resolution"] = camera_resolution
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")], (640, 480))
    _profile(config_path, config_payload, zones_path=zones)
    loaded, notes = prepare_uploaded_config(
        config_path,
        video_resolution=(320, 240),
        auto_match_resolution=auto_match,
        use_fake_backend=True,
    )
    assert (loaded.zones is None) == auto_match
    assert bool(notes) == auto_match
    detector = CountingDetector()
    out = tmp_path / "run"

    with pytest.raises(RuleCoverageBlocked, match="640x480.*native video 320x240") as failure:
        execute_uploaded_run(
            video_path=synthetic_video,
            loaded_config=loaded,
            repository=repository,
            output_dir=out,
            use_fake_backend=True,
            detector=detector,
        )

    manifest = _blocked(repository, out, failure.value.run_id, detector)
    target = _record(manifest, "restricted_zone_entry").targets[0]
    assert (target.target_id, target.readiness, target.reason_codes) == (
        "north",
        "blocked",
        ["unsupported_target"],
    )


@pytest.mark.parametrize("override", ["replacement", "deselected", "changed_polygon"])
def test_original_targets_survive_upload_scope_changes(
    override, synthetic_video, tmp_path, config_path, config_payload, repository
):
    original = _zones(tmp_path / "original.yaml", [_zone("north"), _zone("south", left=200)])
    _profile(config_path, config_payload, zones_path=original)
    replacement = [_zone("north")]
    if override == "changed_polygon":
        replacement.append(_zone("south", left=205))
    chosen = (
        "__none__" if override == "deselected" else str(_zones(tmp_path / "new.yaml", replacement))
    )
    loaded, _ = prepare_uploaded_config(config_path, zones_choice=chosen, use_fake_backend=True)
    detector = CountingDetector()
    out = tmp_path / "run"

    with pytest.raises(RuleCoverageBlocked, match="south") as failure:
        execute_uploaded_run(
            video_path=synthetic_video,
            loaded_config=loaded,
            repository=repository,
            output_dir=out,
            use_fake_backend=True,
            detector=detector,
        )

    targets = {
        target.target_id: target
        for target in _record(
            _blocked(repository, out, failure.value.run_id, detector), "restricted_zone_entry"
        ).targets
    }
    assert targets["south"].readiness == "blocked"
    assert targets["south"].reason_codes == [
        "unsupported_target" if override == "changed_polygon" else "missing_context"
    ]
    assert targets["north"].readiness == ("blocked" if override == "deselected" else "ready")


def test_optional_incompatible_geometry_skips_and_run_continues(
    synthetic_video, tmp_path, config_path, config_payload, repository
):
    config_payload["camera"]["resolution"] = None
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")], (640, 480))
    path = _profile(config_path, config_payload, required=(), zones_path=zones)
    del config_payload["events"]["required_rules"]
    path.write_text(yaml.safe_dump(config_payload))
    detector = CountingDetector()
    result = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=load_config(path),
        output_dir=tmp_path / "run",
        max_frames=3,
        detector=detector,
        tracker=FakeTracker(),
        probe_container=False,
        repository=repository,
    )
    manifest = RunManifest.model_validate_json(result.manifest_path.read_text())
    target = _record(manifest, "restricted_zone_entry").targets[0]
    assert (target.readiness, target.evaluation, target.reason_codes) == (
        "skipped",
        "not_started",
        ["unsupported_target"],
    )
    assert manifest.status is RunStatus.COMPLETED
    assert manifest.rule_coverage.outcome == "complete_with_skips"
    assert detector.calls == result.processed_frames == 3
    assert result.event_count == 0 and result.clips_dir is None
    assert not (result.output_dir / "keyframes").exists()


def test_camera_rebinding_updates_workstation_and_shared_run_rejects_stale_camera(
    synthetic_video, tmp_path, config_path, config_payload, repository
):
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")])
    original = load_config(
        _profile(
            config_path,
            config_payload,
            required=("unexpected_absence",),
            zones_path=zones,
            workstation=True,
        )
    )
    replacement = _zones(tmp_path / "replacement.yaml", [_zone("north"), _zone("south", left=200)])
    rebound, _ = prepare_uploaded_config(
        config_path, camera_id="new-camera", zones_choice=str(replacement), use_fake_backend=True
    )
    assert rebound.workstations[0].camera_id == rebound.zones.zones[0].camera_id == "new-camera"
    assert rebound.declared_rule_scope.camera_id == "cam01"
    good = execute_uploaded_run(
        video_path=synthetic_video,
        loaded_config=rebound,
        repository=repository,
        output_dir=tmp_path / "rebound",
        use_fake_backend=True,
        max_frames=1,
    )
    manifest = RunManifest.model_validate_json(good.manifest_path.read_text())
    assert _record(manifest, "unexpected_absence").targets[0].readiness == "ready"

    stale = with_config(rebound, rebound.config, workstations=original.workstations)
    out = tmp_path / "stale"
    detector = CountingDetector()
    with pytest.raises(RuleCoverageBlocked, match="different camera") as failure:
        execute_uploaded_run(
            video_path=synthetic_video,
            loaded_config=stale,
            repository=repository,
            output_dir=out,
            detector=detector,
            use_fake_backend=True,
        )
    record = _record(
        _blocked(repository, out, failure.value.run_id, detector), "unexpected_absence"
    )
    assert record.targets[0].target_id == "station-a"


@pytest.mark.parametrize(
    ("schedule", "start_time", "code"),
    [(False, "2026-12-14T08:00:00Z", "missing_context"), (True, None, "untrusted_clock")],
)
def test_absence_requires_a_schedule_and_trusted_clock(
    schedule, start_time, code, synthetic_video, tmp_path, config_path, config_payload, repository
):
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")])
    loaded = load_config(
        _profile(
            config_path,
            config_payload,
            required=("unexpected_absence",),
            zones_path=zones,
            workstation=True,
            scheduled=schedule,
        )
    )
    out = tmp_path / "run"
    detector = CountingDetector()
    with pytest.raises(RuleCoverageBlocked) as failure:
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=out,
            start_time=start_time,
            probe_container=False,
            detector=detector,
            tracker=FakeTracker(),
            repository=repository,
        )
    record = _record(
        _blocked(repository, out, failure.value.run_id, detector), "unexpected_absence"
    )
    assert record.targets[0].reason_codes == [code]


@pytest.mark.parametrize("pose_enabled", [False, True])
def test_phone_rule_blocks_on_disabled_pose_or_unusable_wrist_metadata(
    pose_enabled, synthetic_video, tmp_path, config_path, config_payload, repository
):
    config_payload["perception"]["pose"].update(enabled=pose_enabled, backend="fake")
    loaded = load_config(_profile(config_path, config_payload, required=("possible_phone_use",)))
    detector = CountingDetector()
    pose = CountingPose(visibility=0.1) if pose_enabled else None
    out = tmp_path / "run"
    with pytest.raises(RuleCoverageBlocked, match="visible wrist") as failure:
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=out,
            probe_container=False,
            detector=detector,
            tracker=FakeTracker(),
            pose_estimator=pose,
            repository=repository,
        )
    assert pose is None or pose.calls == 0
    record = _record(
        _blocked(repository, out, failure.value.run_id, detector), "possible_phone_use"
    )
    assert record.targets[0].reason_codes == ["missing_backend"]


def test_phone_requires_model_class_not_just_configured_name(
    synthetic_video, tmp_path, config_path, config_payload, repository
):
    config_payload["perception"]["pose"].update(enabled=True, backend="fake")
    loaded = load_config(_profile(config_path, config_payload, required=("possible_phone_use",)))
    detector = CountingDetector()
    pose = CountingPose(visibility=0.95)
    out = tmp_path / "run"
    with pytest.raises(RuleCoverageBlocked, match="configured phone class") as failure:
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=out,
            probe_container=False,
            detector=detector,
            tracker=FakeTracker(),
            pose_estimator=pose,
            repository=repository,
        )
    assert pose.calls == 0
    _blocked(repository, out, failure.value.run_id, detector)


@pytest.mark.parametrize("needs_pose", [True, False])
def test_inactivity_preserves_excluded_stations_and_checks_configured_pose(
    needs_pose, synthetic_video, tmp_path, config_path, config_payload, repository
):
    config_payload["events"] = {
        "inactivity_candidate": {"enabled": True, "require_pose": needs_pose},
    }
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")])
    _profile(
        config_path,
        config_payload,
        required=("inactivity_candidate",),
        zones_path=zones,
        workstation=True,
    )
    waiting = tmp_path / "waiting.yaml"
    waiting.write_text(
        yaml.safe_dump(
            {
                "id": "waiting",
                "name": "Waiting",
                "camera_id": "cam01",
                "zone_ids": ["north"],
                "allowed_wait": True,
            }
        )
    )
    config_payload["context"]["workstation_files"].append(str(waiting))
    config_path.write_text(yaml.safe_dump(config_payload))
    loaded = load_config(config_path)
    out = tmp_path / "run"
    detector = CountingDetector()
    run_args = dict(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=out,
        probe_container=False,
        detector=detector,
        tracker=FakeTracker(),
        repository=repository,
        max_frames=1,
    )
    if needs_pose:
        with pytest.raises(RuleCoverageBlocked, match="requires visible pose") as failure:
            run_ingestion(**run_args)
        manifest = _blocked(repository, out, failure.value.run_id, detector)
    else:
        result = run_ingestion(**run_args)
        assert detector.calls == result.processed_frames == 1
        manifest = RunManifest.model_validate_json(result.manifest_path.read_text())
    targets = {t.target_id: t for t in _record(manifest, "inactivity_candidate").targets}
    assert targets["station-a"].readiness == ("blocked" if needs_pose else "ready")
    assert targets["waiting"].readiness == "skipped"
    assert targets["waiting"].reason_codes == ["no_applicable_opportunities"]
    assert targets["waiting"].evaluated_opportunities is None
    assert targets["waiting"].candidate_count is None


def test_invalid_polygon_remains_a_configuration_error(
    tmp_path, config_path, config_payload, repository
):
    zones = _zones(tmp_path / "zones.yaml", [dict(_zone("north"), polygon=[])])
    _profile(config_path, config_payload, zones_path=zones)
    with pytest.raises(ConfigError, match="polygon"):
        prepare_uploaded_config(config_path)
    assert repository.list_runs() == []


def test_cli_reports_and_persists_blocked_attempt(
    synthetic_video, tmp_path, config_path, config_payload, repository, monkeypatch
):
    _profile(config_path, config_payload)

    def unexpected(*_args, **_kwargs):
        pytest.fail("CLI preflight reached model initialization")

    monkeypatch.setattr("lumen.pipeline.run.build_detector", unexpected)
    out = tmp_path / "cli"
    result = CliRunner().invoke(
        cli_app,
        [
            "run",
            "--video",
            str(synthetic_video),
            "--camera-id",
            "cam01",
            "--config",
            str(config_path),
            "--output-dir",
            str(out),
        ],
    )
    assert result.exit_code == 1
    assert "blocked by safety preflight" in result.output
    assert "completed:" not in result.output
    run_id = repository.list_runs()[0].manifest.run_id
    _blocked(repository, out, run_id, CountingDetector())


def test_blocked_attempt_keeps_existing_run_artifacts(
    synthetic_video, tmp_path, config_path, config_payload, repository
):
    out = tmp_path / "run"
    successful = run_ingestion(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=load_config(config_path),
        output_dir=out,
        probe_container=False,
        max_frames=1,
    )
    previous_manifest = successful.manifest_path.read_bytes()
    previous_frames = successful.frames_path.read_bytes()
    loaded = load_config(_profile(config_path, config_payload))
    detector = CountingDetector()
    with pytest.raises(RuleCoverageBlocked) as failure:
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=out,
            probe_container=False,
            detector=detector,
            repository=repository,
        )
    stored = repository.get_run(failure.value.run_id)
    assert stored.output_dir.parent == out
    _blocked(repository, stored.output_dir, failure.value.run_id, detector)
    assert successful.manifest_path.read_bytes() == previous_manifest
    assert successful.frames_path.read_bytes() == previous_frames


@pytest.mark.parametrize("required", [True, False])
def test_ppe_checks_each_item_before_inference(
    required, synthetic_video, tmp_path, config_path, config_payload, repository
):
    config_payload["perception"]["ppe"] = {"backend": "fake", "enabled": True}
    config_payload["events"] = {
        "possible_missing_ppe": {
            "enabled": True,
            "zones_only": True,
            "required_items": ["helmet", "vest"],
        },
    }
    zones = _zones(tmp_path / "zones.yaml", [_zone("north")])
    loaded = load_config(
        _profile(
            config_path,
            config_payload,
            required=("possible_missing_ppe",) if required else (),
            zones_path=zones,
        )
    )
    detector = CountingDetector()
    adapter = CountingPpe("helmet", "no_helmet", "vest")
    out = tmp_path / "run"
    kwargs = dict(
        video_path=synthetic_video,
        camera_id="cam01",
        loaded_config=loaded,
        output_dir=out,
        probe_container=False,
        detector=detector,
        tracker=FakeTracker(),
        ppe_detector=adapter,
        repository=repository,
        max_frames=1,
    )
    if required:
        with pytest.raises(RuleCoverageBlocked, match="no_vest") as failure:
            run_ingestion(**kwargs)
        manifest = _blocked(repository, out, failure.value.run_id, detector)
        assert adapter.calls == 0
    else:
        result = run_ingestion(**kwargs)
        manifest = RunManifest.model_validate_json(result.manifest_path.read_text())
        assert result.processed_frames == detector.calls == adapter.calls == 1
    targets = {
        target.target_id: target for target in _record(manifest, "possible_missing_ppe").targets
    }
    assert targets["helmet"].readiness == "ready"
    assert targets["vest"].readiness == ("blocked" if required else "skipped")
    assert {target.zone_id for target in targets.values()} == {"north"}
    if not required:
        assert targets["helmet"].evaluation == "evaluated"
        assert targets["helmet"].runtime_counts["negative_class_available"] == 1
        assert targets["vest"].runtime_counts == {
            "positive_class_available": 1, "negative_class_available": 0,
        }
        assert targets["vest"].candidate_count is None


def test_optional_backend_initialization_error_still_fails_the_run(
    synthetic_video, tmp_path, config_path, config_payload, repository, monkeypatch
):
    config_payload["perception"]["pose"].update(enabled=True, backend="fake")
    loaded = load_config(_profile(config_path, config_payload, required=()))
    detector = CountingDetector()
    out = tmp_path / "run"

    def unavailable(_):
        raise PerceptionError("pose infrastructure failed")

    monkeypatch.setattr("lumen.pipeline.run.build_pose_estimator", unavailable)
    with pytest.raises(PerceptionError, match="pose infrastructure failed"):
        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=out,
            probe_container=False,
            detector=detector,
            repository=repository,
        )
    manifest = RunManifest.model_validate_json((out / "manifest.json").read_text())
    assert manifest.status is RunStatus.FAILED
    assert manifest.rule_coverage.outcome == "incomplete"
    assert manifest.rule_coverage.termination_reason == "evaluation_error"
    assert manifest.rule_coverage.video_evidence.inference_frames == 0
    assert detector.calls == 0 and repository.list_runs() == []


def test_dashboard_blocked_upload_replaces_stale_success_display(
    synthetic_video, tmp_path, config_path, config_payload, repository, monkeypatch
):
    seed_run(repository, tmp_path / "previous", [make_event()])
    prior_id = repository.list_runs()[0].manifest.run_id
    _profile(config_path, config_payload)
    monkeypatch.setattr(
        "lumen.dashboard.upload_runner.discover_run_configs", lambda *_: [config_path]
    )
    monkeypatch.setattr(
        st,
        "file_uploader",
        lambda *args, **kwargs: SimpleNamespace(
            name="sample.avi",
            size=synthetic_video.stat().st_size,
            getvalue=synthetic_video.read_bytes,
        ),
    )
    monkeypatch.setenv("LUMEN_DEVELOPMENT_RAW_UPLOAD", "1")
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)
    get_settings.cache_clear()
    try:
        app = AppTest.from_file(str(APP)).run(timeout=60)
        app.session_state["run_selector_selection"] = prior_id
        app.session_state["upload_run_last_run_id"] = prior_id
        app = app.switch_page("app_pages/upload_run.py").run(timeout=60)
        app = app.button(key="upload_run_submit_btn").click().run(timeout=60)

        assert not app.exception
        assert any("blocked by safety preflight" in error.value for error in app.error)
        assert not app.success
        assert app.session_state["run_selector_selection"] == prior_id
        blocked = repository.get_run(app.session_state["upload_run_last_run_id"])
        assert blocked is not None and blocked.manifest.rule_coverage.outcome == "blocked"
        assert blocked.manifest.run_id != prior_id
        assert repository.get_run(prior_id).manifest.status is RunStatus.COMPLETED
        app.run(timeout=60)
        assert any("blocked by safety preflight" in error.value for error in app.error)
    finally:
        get_settings.cache_clear()
