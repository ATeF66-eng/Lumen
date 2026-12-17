"""Deterministic evidence checks over generated recorded video."""

from __future__ import annotations

import cv2
import pytest

from lumen.config import get_settings, load_config
from lumen.events.runtime_coverage import RuntimeCoverage
from lumen.ingestion.video import VideoReader
from lumen.perception.fake import FakeDetector, FakePose, FakeTracker
from lumen.pipeline.run import run_ingestion
from lumen.schemas import (
    Detection,
    Event,
    ModelInfo,
    RuleCoverage,
    RuleTargetCoverage,
    RunManifest,
    RunRuleCoverage,
)
from tests.helpers import make_event
from tests.test_phone_pipeline import person_detection, phone_detection
from tests.test_runtime_rule_coverage import CountingPpe, _profile, _record, _zone, _zones


@pytest.fixture
def run_case(tmp_path, synthetic_video, config_path, config_payload, repository, monkeypatch):
    """Exercise the shared pipeline with an explicit disposable storage repository."""
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    config_payload["events"] = {
        name: {"enabled": False}
        for name in (
            "zone_entry",
            "restricted_zone_entry",
            "possible_phone_use",
            "unexpected_absence",
            "inactivity_candidate",
            "possible_missing_ppe",
        )
    }

    def run(
        rule_id,
        *,
        settings=None,
        others=None,
        zones=None,
        station=False,
        required=True,
        **overrides,
    ):
        config_payload["events"][rule_id] = {"enabled": True, **(settings or {})}
        config_payload["events"].update(others or {})
        path = _profile(
            config_path,
            config_payload,
            required=(rule_id,) if required else (),
            zones_path=_zones(tmp_path / "zones.yaml", zones) if zones else None,
            workstation=station,
        )
        args = dict(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=load_config(path),
            output_dir=tmp_path / "run",
            probe_container=False,
            repository=repository,
            detector=FakeDetector(),
            tracker=FakeTracker(),
            synthetic_input=True,
            max_frames=4,
        )
        result = run_ingestion(**(args | overrides))
        manifest = RunManifest.model_validate_json(result.manifest_path.read_bytes())
        assert repository.get_run(result.run_id).manifest == manifest
        return result, manifest, _record(manifest, rule_id)

    try:
        yield run
    finally:
        get_settings.cache_clear()


def test_unmeasured_target_and_candidate_remain_null():
    rule = RuleCoverage(
        rule_id="zone_entry",
        rule_version="1.0",
        intent="required",
        readiness="ready",
        evaluation="not_started",
        targets=[
            RuleTargetCoverage(
                scope="zone",
                target_id="zone-1",
                readiness="ready",
                evaluation="not_started",
            )
        ],
    )
    coverage = RunRuleCoverage(
        schema_version="1.0",
        outcome="unknown",
        config_hash="1" * 64,
        rules=[rule],
    )
    runtime = RuntimeCoverage(coverage, synthetic_input=False)
    kwargs = dict(
        termination="unknown",
        decoded=None,
        expected=None,
        timing="unknown",
        perception="unverified",
        events=[],
    )
    final = runtime.finish(**kwargs)
    target = final.rules[0].targets[0]
    assert target.evaluation == "partial"
    assert (target.candidate_count, target.evaluated_opportunities) == (None, None)
    assert target.runtime_counts["polygon_checks"] is None
    assert final.outcome == "incomplete"
    runtime.rules["zone_entry"].target("zone-1").count("polygon_checks", 2)
    assert target.runtime_counts["polygon_checks"] is None
    unknown_target = make_event(zone_id="not-in-scope")
    unattributed = runtime.finish(**(kwargs | {"events": [unknown_target, unknown_target]}))
    assert unattributed.unattributed_candidate_count == 1
    (candidate,) = unattributed.finalized_candidates
    assert candidate.event_id == unknown_target.event_id
    assert candidate.unattributed_reason == "missing_stable_target"
    assert candidate.targets == []
    assert unattributed.rules[0].targets[0].candidate_count is None


@pytest.mark.parametrize("inside", [True, False])
def test_zone_evaluation_and_finalization(run_case, inside):
    zone = dict(_zone("north", left=10 if inside else 210), kind="station")
    result, manifest, record = run_case("zone_entry", zones=[zone])
    target = record.targets[0]
    assert manifest.rule_coverage.outcome == "complete"
    assert target.evaluation == "evaluated"
    assert target.candidate_count == result.event_count == int(inside)
    assert target.applicable_opportunities == target.evaluated_opportunities == 4
    assert target.runtime_counts["polygon_checks"] == 4
    assert target.runtime_counts["transition_checks"] == 3
    if inside:
        event = Event.model_validate_json(result.events_path.read_text().strip())
        assert event.event_status == "open_at_end"
        (candidate,) = manifest.rule_coverage.finalized_candidates
        assert (candidate.event_id, candidate.rule_id, candidate.rule_version) == (
            event.event_id,
            "zone_entry",
            "1.0",
        )
        assert [target.target_id for target in candidate.targets] == ["north"]
    else:
        assert manifest.rule_coverage.finalized_candidates == []


def test_restricted_zone_uses_only_restricted_rule(run_case):
    _, manifest, rule = run_case(
        "restricted_zone_entry",
        zones=[_zone("north"), dict(_zone("south", left=210), kind="station")],
        others={"zone_entry": {"enabled": True}},
    )
    assert rule.targets[0].candidate_count == 1
    generic = _record(manifest, "zone_entry")
    assert generic.candidate_count == 0
    assert [(target.target_id, target.evaluation) for target in generic.targets] == [
        ("south", "evaluated"),
    ]
    assert len(manifest.rule_coverage.finalized_candidates) == 1


class PhoneCapableDetector(FakeDetector):
    @property
    def classes(self):
        return ("person", "cell phone")


class MissingWristPose(FakePose):
    def estimate(self, *args, **kwargs):
        poses = super().estimate(*args, **kwargs)
        return [
            pose.model_copy(
                update={
                    "points": [point for point in pose.points if not point.name.endswith("_wrist")],
                }
            )
            for pose in poses
        ]


@pytest.mark.parametrize("pose_type", [FakePose, MissingWristPose])
def test_phone_wrist_evidence(run_case, config_payload, pose_type):
    config_payload["perception"]["pose"] = {"backend": "fake", "enabled": True}
    config_payload["perception"]["phone_detection"] = {"mode": "full_frame"}
    _, manifest, rule = run_case(
        "possible_phone_use",
        detector=PhoneCapableDetector(),
        pose_estimator=pose_type(),
    )
    target = rule.targets[0]
    valid = pose_type is FakePose
    assert target.runtime_counts["pose_passes"] == 4
    assert target.runtime_counts["phone_passes"] == 4
    assert target.runtime_counts["usable_poses"] == 4
    assert target.runtime_counts["eligible_wrists"] == (8 if valid else 0)
    assert target.runtime_counts["confirmation_samples"] == (4 if valid else 0)
    assert target.evaluated_opportunities == (4 if valid else 0)
    assert target.candidate_count == (0 if valid else None)
    assert manifest.rule_coverage.outcome == ("complete" if valid else "incomplete")


@pytest.mark.parametrize(
    ("clock", "threshold", "occupied", "state", "vacant", "candidates"),
    [
        ("08:00", 0.3, False, "evaluated", 4, 1),
        ("08:00", 0.3, True, "evaluated", 0, 0),
        ("08:00", 2.0, False, "partial", 4, None),
        ("03:00", 0.3, False, "not_applicable", 0, None),
    ],
)
def test_absence_schedule(run_case, clock, threshold, occupied, state, vacant, candidates):
    _, manifest, rule = run_case(
        "unexpected_absence",
        zones=[_zone("north", left=10 if occupied else 210)],
        station=True,
        start_time=f"2026-12-14T{clock}:00Z",
        settings={"threshold_s": threshold},
    )
    target = rule.targets[0]
    assert target.evaluation == state
    assert target.runtime_counts["trusted_clock_samples"] == 4
    assert target.runtime_counts["scheduled_samples"] == (4 if clock == "08:00" else 0)
    assert target.runtime_counts["vacant_samples"] == vacant
    assert target.candidate_count == candidates
    assert manifest.rule_coverage.outcome == ("incomplete" if state == "partial" else "complete")


@pytest.mark.parametrize("needs_pose", [False, True])
def test_inactivity_windows(run_case, config_payload, needs_pose):
    if needs_pose:
        config_payload["perception"]["pose"] = {"backend": "fake", "enabled": True}

    class EmptyPose(FakePose):
        def estimate(self, *args, **kwargs):
            return []

    _, manifest, rule = run_case(
        "inactivity_candidate",
        zones=[_zone("north")],
        station=True,
        settings={"threshold_s": 0.3, "require_pose": needs_pose, "movement_threshold": 1.0},
        pose_estimator=EmptyPose() if needs_pose else None,
    )
    target = rule.targets[0]
    assert target.runtime_counts["movement_samples"] == 4
    assert target.runtime_counts["decision_windows"] == (0 if needs_pose else 2)
    assert target.runtime_counts["input_gaps"] == (3 if needs_pose else 0)
    assert target.candidate_count == (None if needs_pose else 1)
    assert manifest.rule_coverage.outcome == ("incomplete" if needs_pose else "complete")


class ScriptedPpe(CountingPpe):
    model_info = ModelInfo(name="scripted PPE", backend="fake")

    def __init__(self, label, *classes):
        super().__init__(*classes)
        self.label = label

    def detect(self, image, *, frame_index, camera_id):
        super().detect(image, frame_index=frame_index, camera_id=camera_id)
        label = self.label(frame_index) if callable(self.label) else self.label
        return (
            []
            if label is None
            else [
                Detection(
                    class_id=1,
                    class_name=label,
                    bbox=(4, 4, 18, 18),
                    confidence=0.96,
                    model=self.model_info,
                ),
            ]
        )


@pytest.mark.parametrize(
    ("label", "every_n", "expected", "calls", "outcome"),
    [
        ("helmet", 1, 0, 4, "complete"),
        ("no_helmet", 1, 1, 4, "complete"),
        (None, 3, None, 2, "incomplete"),
    ],
)
def test_ppe_crop_and_item_decision(
    run_case, config_payload, label, every_n, expected, calls, outcome
):
    config_payload["perception"]["ppe"] = {
        "backend": "fake",
        "enabled": True,
        "every_n_frames": every_n,
    }
    adapter = ScriptedPpe(label, "helmet", "no_helmet")
    result, manifest, rule = run_case(
        "possible_missing_ppe",
        ppe_detector=adapter,
        settings={"required_items": ["helmet"], "persistence_s": 0.2},
    )
    target = rule.targets[0]
    assert target.runtime_counts["subject_opportunities"] == 4
    assert target.runtime_counts["inference_passes"] == adapter.calls == calls
    assert target.runtime_counts["completed_negatives"] == (calls if label != "no_helmet" else 0)
    assert target.runtime_counts["missing_item_signals"] == (calls if label == "no_helmet" else 0)
    assert target.candidate_count == expected
    assert result.event_count == (expected or 0)
    assert manifest.rule_coverage.outcome == outcome


def test_ppe_attribution_spans_debounce_and_item_changes(run_case, config_payload):
    config_payload["perception"]["ppe"] = {"backend": "fake", "enabled": True}
    adapter = ScriptedPpe(
        lambda index: "no_helmet" if index == 0 else "no_vest",
        "helmet",
        "no_helmet",
        "vest",
        "no_vest",
    )
    result, manifest, rule = run_case(
        "possible_missing_ppe",
        ppe_detector=adapter,
        settings={"persistence_s": 0.2},
    )
    assert result.event_count == rule.candidate_count == 1
    assert {t.target_id: t.candidate_count for t in rule.targets} == {"helmet": 1, "vest": 1}
    assert len(manifest.rule_coverage.finalized_candidates) == 1


def test_missing_required_sibling_runtime_evidence(run_case, config_payload):
    config_payload["perception"]["ppe"] = {"backend": "fake", "enabled": True}
    adapter = ScriptedPpe("helmet", "helmet", "no_helmet")
    _, manifest, rule = run_case(
        "possible_missing_ppe",
        ppe_detector=adapter,
        zones=[_zone("north"), _zone("south", left=210)],
        settings={"required_items": ["helmet"], "zones_only": True},
    )
    targets = {t.zone_id: t for t in rule.targets}
    assert targets["north"].evaluation == "evaluated"
    assert targets["north"].candidate_count == 0
    assert targets["south"].evaluation == "partial"
    assert targets["south"].runtime_counts["subject_opportunities"] == 0
    assert targets["south"].candidate_count is None
    assert manifest.rule_coverage.outcome == "incomplete"


class CaptureReadFault:
    def __init__(self, capture, *, raises=False):
        self.capture = capture
        self.remaining = 6
        self.raises = raises

    def read(self):
        if self.remaining == 0:
            if self.raises:
                raise RuntimeError("decoder failed")
            return False, None
        self.remaining -= 1
        return self.capture.read()

    def __getattr__(self, name):
        return getattr(self.capture, name)


@pytest.mark.parametrize(
    ("max_frames", "reason", "sampled", "decoded", "end"),
    [(None, "end_of_input", 15, 30, 2.8), (4, "processing_limit", 4, 7, 0.6)],
)
def test_termination_and_provenance(run_case, max_frames, reason, sampled, decoded, end):
    _, manifest, _ = run_case(
        "restricted_zone_entry", zones=[_zone("north")], max_frames=max_frames
    )
    coverage = manifest.rule_coverage
    assert coverage.termination_reason == reason
    video = coverage.video_evidence
    assert (video.decoded_frames, video.sampled_frames, video.processed_frames) == (
        decoded,
        sampled,
        sampled,
    )
    assert video.expected_processed_frames == sampled
    assert video.last_decoded_frame == decoded - 1
    assert video.last_processed_frame == (sampled - 1) * 2
    assert video.source_frame_count == (30 if max_frames is None else None)
    assert video.timing == "verified_nominal"
    assert coverage.processing_interval.start_video_time_s == 0
    assert coverage.processing_interval.end_video_time_s == end
    assert coverage.provenance.model_dump() == {"input_kind": "synthetic", "perception": "fake"}


@pytest.mark.parametrize("raises", [False, True])
def test_decode_interrupt_after_progress(run_case, synthetic_video, raises, tmp_path):
    with VideoReader(synthetic_video) as reader:
        reader._capture = CaptureReadFault(reader._capture, raises=raises)
        if raises:
            with pytest.raises(RuntimeError, match="decoder failed"):
                run_case(
                    "restricted_zone_entry", zones=[_zone("north")], reader=reader, max_frames=None
                )
            manifest = RunManifest.model_validate_json(
                (tmp_path / "run/manifest.json").read_bytes()
            )
        else:
            _, manifest, _ = run_case(
                "restricted_zone_entry",
                zones=[_zone("north")],
                reader=reader,
                max_frames=None,
            )
    coverage = manifest.rule_coverage
    assert coverage.outcome == "incomplete"
    assert coverage.termination_reason == (
        "decode_exception" if raises else "premature_decode_failure"
    )
    assert coverage.video_evidence.processed_frames == 4
    assert coverage.video_evidence.source_frame_count is None
    assert coverage.processing_interval.end_video_time_s == 0.6


def test_evaluation_error_manifest(run_case, tmp_path, monkeypatch):
    from lumen.events.rules import RestrictedZoneEntryRule

    original = RestrictedZoneEntryRule.observe

    def fail(self, frame_result, **kwargs):
        if frame_result.frame_index == 4:
            raise RuntimeError("rule failed")
        return original(self, frame_result, **kwargs)

    monkeypatch.setattr(RestrictedZoneEntryRule, "observe", fail)
    with pytest.raises(RuntimeError, match="rule failed"):
        run_case("restricted_zone_entry", zones=[_zone("north")])
    manifest = RunManifest.model_validate_json((tmp_path / "run/manifest.json").read_bytes())
    coverage = manifest.rule_coverage
    assert manifest.status == "failed"
    assert coverage.outcome == "incomplete"
    assert coverage.termination_reason == "evaluation_error"
    assert coverage.video_evidence.processed_frames == 2
    assert coverage.video_evidence.inference_frames == 3
    target = _record(manifest, "restricted_zone_entry").targets[0]
    assert target.runtime_counts["evaluation_errors"] == 1
    assert target.candidate_count is None


def test_unverified_capture_timing_does_not_pass_temporal_coverage(
    run_case,
    synthetic_video,
    monkeypatch,
):
    with VideoReader(synthetic_video) as reader:
        capture = reader._capture

        class DivergentCapture:
            def get(self, key):
                actual = capture.get(key)
                return actual * 2 if key == cv2.CAP_PROP_POS_MSEC else actual

            def __getattr__(self, name):
                return getattr(capture, name)

        monkeypatch.setattr(reader, "_capture", DivergentCapture())
        _, manifest, rule = run_case(
            "unexpected_absence",
            zones=[_zone("north")],
            station=True,
            reader=reader,
            start_time="2026-12-14T08:00:00Z",
        )
    assert rule.targets[0].evaluation == "partial"
    assert manifest.rule_coverage.video_evidence.timing == "divergent"
    assert manifest.rule_coverage.processing_interval.end_video_time_s == pytest.approx(1.2)
    assert manifest.rule_coverage.outcome == "incomplete"


def test_failed_persistence_has_failed_disk_manifest_and_retry_counts_once(
    repository,
    run_case,
    tmp_path,
    monkeypatch,
):
    original = repository.save_run

    def fail(*args, **kwargs):
        assert not (tmp_path / "run/manifest.json").exists()
        raise RuntimeError("storage rejected the write")

    monkeypatch.setattr(repository, "save_run", fail)
    with pytest.raises(RuntimeError, match="storage rejected"):
        run_case("restricted_zone_entry", zones=[_zone("north")], run_id="retry")
    manifest = RunManifest.model_validate_json((tmp_path / "run/manifest.json").read_bytes())
    assert manifest.status == "failed"
    assert manifest.rule_coverage.outcome == "incomplete"
    assert repository.get_run("retry") is None

    monkeypatch.setattr(repository, "save_run", original)
    _, manifest, rule = run_case("restricted_zone_entry", zones=[_zone("north")], run_id="retry")
    assert manifest.status == "completed"
    assert rule.candidate_count == repository.list_events()[1] == 1
    historical_payload = manifest.model_dump(exclude={"rule_coverage"})
    assert RunManifest.model_validate(historical_payload).rule_coverage is None
    with pytest.raises(FileExistsError, match="already exists"):
        run_case("restricted_zone_entry", zones=[_zone("north")], run_id="retry")
    assert repository.get_run("retry").manifest == manifest


def test_schedule_overlap_with_no_sample_is_incomplete(run_case, config_payload):
    config_payload["ingestion"]["target_fps"] = 0.25
    _, manifest, rule = run_case(
        "unexpected_absence",
        zones=[_zone("north")],
        station=True,
        max_frames=None,
        start_time="2026-12-14T05:59:59Z",
    )
    (target,) = rule.targets
    assert target.runtime_counts["scheduled_samples"] == 0
    assert target.runtime_counts["overlapping_schedule_intervals"] == 1
    assert target.runtime_counts["observed_schedule_intervals"] == 0
    assert target.evaluation == "partial"
    assert manifest.rule_coverage.outcome == "incomplete"


def test_unusable_detector_output_is_not_a_measured_zone_negative(run_case):
    from lumen.perception.base import InferencePass

    class UnusableDetector(FakeDetector):
        last_inference_pass = InferencePass(True, False)

        def detect(self, *args, **kwargs):
            return []

    _, manifest, rule = run_case(
        "restricted_zone_entry",
        zones=[_zone("north")],
        detector=UnusableDetector(),
    )
    (target,) = rule.targets
    assert target.runtime_counts["valid_frames"] == 0
    assert target.runtime_counts["polygon_checks"] == 0
    assert target.applicable_opportunities == 4
    assert target.evaluated_opportunities == 0
    assert target.candidate_count is None
    assert manifest.rule_coverage.video_evidence.inference_frames == 0
    assert manifest.rule_coverage.outcome == "incomplete"


def test_unknown_reader_end_is_not_a_frame_limit(run_case, synthetic_video):
    with VideoReader(synthetic_video) as reader:

        class ReaderWithoutStop:
            metadata = reader.metadata
            iter_sampled = reader.iter_sampled

        _, manifest, _ = run_case(
            "restricted_zone_entry",
            zones=[_zone("north")],
            reader=ReaderWithoutStop(),
        )
    assert manifest.rule_coverage.termination_reason == "unknown"
    assert manifest.rule_coverage.video_evidence.decoded_frames is None
    assert manifest.rule_coverage.video_evidence.expected_processed_frames is None
    assert manifest.rule_coverage.outcome == "incomplete"


def test_explicit_interval_limit(run_case, synthetic_video):
    from lumen.ingestion.stream import StreamReader

    with StreamReader(synthetic_video, max_duration_s=0.65) as reader:
        _, manifest, _ = run_case(
            "restricted_zone_entry",
            zones=[_zone("north")],
            reader=reader,
            max_frames=None,
        )
    assert manifest.rule_coverage.termination_reason == "interval_limit"
    assert manifest.rule_coverage.video_evidence.processed_frames == 4
    assert manifest.rule_coverage.video_evidence.last_processed_frame == 6
    assert manifest.rule_coverage.outcome == "complete"


def test_user_interruption_keeps_partial_diagnostics(run_case, tmp_path):
    class InterruptedDetector(FakeDetector):
        def detect(self, *args, frame_index, **kwargs):
            if frame_index == 4:
                raise KeyboardInterrupt
            return super().detect(*args, frame_index=frame_index, **kwargs)

    with pytest.raises(KeyboardInterrupt):
        run_case(
            "restricted_zone_entry",
            zones=[_zone("north")],
            detector=InterruptedDetector(),
        )
    manifest = RunManifest.model_validate_json((tmp_path / "run/manifest.json").read_bytes())
    assert manifest.status == "failed"
    assert manifest.rule_coverage.termination_reason == "cancelled"
    assert manifest.rule_coverage.outcome == "incomplete"
    assert manifest.rule_coverage.video_evidence.processed_frames == 2


def test_ppe_inference_failure_is_attributed_to_the_failed_crop(
    run_case,
    config_payload,
    tmp_path,
):
    config_payload["perception"]["ppe"] = {"backend": "fake", "enabled": True}

    class FailingPpe(CountingPpe):
        def detect(self, *_args, **_kwargs):
            raise RuntimeError("crop inference broke")

    with pytest.raises(RuntimeError, match="crop inference broke"):
        run_case(
            "possible_missing_ppe",
            ppe_detector=FailingPpe("helmet", "no_helmet"),
            settings={"required_items": ["helmet"], "zones_only": True},
            zones=[_zone("north"), _zone("south", left=210)],
        )
    manifest = RunManifest.model_validate_json((tmp_path / "run/manifest.json").read_bytes())
    rule = _record(manifest, "possible_missing_ppe")
    targets = {target.zone_id: target for target in rule.targets}
    assert targets["north"].runtime_counts["extracted_crops"] == 1
    assert targets["north"].runtime_counts["inference_attempts"] == 1
    assert targets["north"].runtime_counts["inference_failed"] == 1
    assert targets["north"].evaluated_opportunities == 0
    assert targets["north"].candidate_count is None
    assert targets["south"].runtime_counts["inference_failed"] is None
    assert manifest.rule_coverage.termination_reason == "evaluation_error"
    assert manifest.rule_coverage.outcome == "incomplete"


def test_phone_association_confirmation_and_candidate(run_case, config_payload):
    config_payload["ingestion"]["max_inference_width"] = 0
    config_payload["perception"]["pose"] = {"backend": "fake", "enabled": True}
    config_payload["perception"]["phone_detection"] = {"mode": "full_frame"}
    detector = FakeDetector({i: [person_detection(), phone_detection()] for i in range(8)})
    _, manifest, rule = run_case(
        "possible_phone_use",
        detector=detector,
        pose_estimator=FakePose(),
        settings={"persistence_s": 0.2},
    )
    (target,) = rule.targets
    assert target.runtime_counts["usable_phone_detections"] == 4
    assert target.runtime_counts["associations"] == 4
    assert target.runtime_counts["confirmation_samples"] == 4
    assert target.runtime_counts["confirmed_associations"] == 2
    assert target.runtime_counts["rule_matches"] == 2
    assert target.candidate_count == 1
    (candidate,) = manifest.rule_coverage.finalized_candidates
    assert (candidate.rule_id, candidate.rule_version) == ("possible_phone_use", "2.0")
    assert [target.target_id for target in candidate.targets] == ["cam01"]
