"""Run-local evidence collected independently of candidate lifecycle decisions."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from lumen.events.lifecycle import EngineUpdate, EventKey, Observation
from lumen.perception.base import PpeCropEvidence
from lumen.schemas import (
    CoverageCandidate,
    CoverageCandidateTarget,
    CoverageInterval,
    CoverageProvenance,
    CoverageReason,
    CoverageTermination,
    CoverageVideoEvidence,
    Event,
    EventType,
    RuleCoverage,
    RuleTargetCoverage,
    RunRuleCoverage,
)

TargetKey = tuple[str, str | None]

_ZONE = (
    "subject_opportunities observations geometry_frames polygon_checks transition_checks entries "
    "initial_inside tracking_gaps"
)
_COUNTERS = {
    EventType.ZONE_ENTRY: _ZONE,
    EventType.RESTRICTED_ZONE_ENTRY: _ZONE,
    EventType.POSSIBLE_PHONE_USE: (
        "subject_opportunities pose_passes usable_poses eligible_wrists phone_passes usable_phone_detections "
        "associations confirmation_samples confirmed_associations rule_matches"
    ),
    EventType.UNEXPECTED_ABSENCE: (
        "clock_gaps observations trusted_clock_samples scheduled_samples occupied_samples vacant_samples decision_windows "
        "schedule_intervals overlapping_schedule_intervals observed_schedule_intervals"
    ),
    EventType.INACTIVITY_CANDIDATE: (
        "subject_opportunities movement_samples pose_samples wait_exclusions decision_windows movement_gaps"
    ),
    EventType.POSSIBLE_MISSING_PPE: (
        "subject_opportunities eligible_crops extracted_crops inference_attempts inference_passes usable_outputs "
        "missing_item_signals "
        "completed_negatives skipped_frame too_small crop_failed inference_failed "
        "unusable_output inference_skipped"
    ),
}
_TEMPORAL = {EventType.UNEXPECTED_ABSENCE, EventType.INACTIVITY_CANDIDATE}


@dataclass
class TargetEvidence:
    """Counters for one resolved target. Stage measurements begin with its first frame."""

    counts: Counter[str] = field(default_factory=Counter)
    frames: int = 0
    valid_frames: int = 0
    applicable: int = 0
    evaluated: int = 0
    not_applicable: bool = False

    def count(self, name: str, amount: int = 1) -> None:
        self.counts[name] += amount

    def decision(self, usable: bool = True) -> None:
        self.applicable += 1
        self.evaluated += int(usable)
        if not usable:
            self.count("input_gaps")


class RuleEvidence:
    """A rule's direct access to its resolved targets and the current stage receipts."""

    def __init__(self, record: RuleCoverage) -> None:
        self.record = record
        self.targets = {
            (target.target_id, target.zone_id): TargetEvidence()
            for target in record.targets
            if target.readiness == "ready"
        }
        self.phone: dict[int, bool] = {}
        self.ppe: dict[int, PpeCropEvidence] = {}
        self.ppe_classes: frozenset[str] | None = None
        self.untracked = 0
        self.pose_executed = False
        self.inference_valid = False
        self.zone_membership: dict[int, set[str]] = {}
        self.errors = 0

    def target(self, target_id: str, zone_id: str | None = None) -> TargetEvidence:
        return self.targets[target_id, zone_id]

    @property
    def camera(self) -> TargetEvidence:
        return self.target(self.record.targets[0].target_id)

    def begin_frame(self, *, untracked: int, pose_executed: bool, inference_valid: bool) -> None:
        self.pose_executed = pose_executed
        self.inference_valid = inference_valid
        self.untracked = untracked
        for evidence in self.targets.values():
            evidence.frames += 1
            evidence.valid_frames += int(inference_valid)
            if untracked and self.record.rule_id != EventType.UNEXPECTED_ABSENCE:
                evidence.count("untracked_persons", untracked)
                evidence.count("input_gaps", untracked)


class RuntimeCoverage:
    """Collect run progress and snapshot immutable-by-ownership manifest data."""

    def __init__(self, preflight: RunRuleCoverage, *, synthetic_input: bool) -> None:
        self.preflight = preflight
        self.synthetic_input = synthetic_input
        self.rules = {rule.rule_id: RuleEvidence(rule) for rule in preflight.rules}
        self.sampled = 0
        self.processed = 0
        self.inferred = 0
        self.first_time: float | None = None
        self.last_time: float | None = None
        self.first_presentation: float | None = None
        self.last_presentation: float | None = None
        self.last_frame: int | None = None
        self.ppe_candidates = PpeCandidateEvidence()

    def processed_frame(
        self,
        index: int,
        video_time_s: float,
        presentation_time_s: float | None = None,
    ) -> None:
        if self.first_time is None:
            self.first_time = video_time_s
            self.first_presentation = presentation_time_s
        self.last_presentation = presentation_time_s
        self.last_time = video_time_s
        self.last_frame = index
        self.processed += 1

    def finish(
        self,
        *,
        termination: CoverageTermination,
        decoded: int | None,
        expected: int | None,
        timing: str,
        perception: str,
        events: Iterable[Event],
        reported_source_frames: int | None = None,
        source_verified: bool = False,
    ) -> RunRuleCoverage:
        finalized: list[CoverageCandidate] = []
        target_counts: Counter[tuple[str, TargetKey]] = Counter()
        rule_counts: Counter[str] = Counter()
        unattributed_rules: set[str] = set()
        for event in {event.event_id: event for event in events}.values():
            rule = self.rules.get(event.rule_id)
            targets: list[CoverageCandidateTarget] = []
            if rule is None or event.rule_version != rule.record.rule_version:
                reason = "unknown_rule_version"
            else:
                keys = (
                    self.ppe_candidates.targets.get(event.event_id, set())
                    if rule.record.rule_id == EventType.POSSIBLE_MISSING_PPE
                    else _event_keys(event, rule.record)
                )
                targets = [
                    CoverageCandidateTarget(
                        scope=target.scope,
                        target_id=target.target_id,
                        zone_id=target.zone_id,
                    )
                    for target in rule.record.targets
                    if target.readiness == "ready" and (target.target_id, target.zone_id) in keys
                ]
                reason = None if targets else "missing_stable_target"
                rule_counts[event.rule_id] += 1
                for target in targets:
                    target_counts[event.rule_id, (target.target_id, target.zone_id)] += 1
            finalized.append(
                CoverageCandidate(
                    event_id=event.event_id,
                    rule_id=event.rule_id,
                    rule_version=event.rule_version,
                    targets=targets,
                    unattributed_reason=reason,
                )
            )
            if reason is not None:
                unattributed_rules.add(event.rule_id)

        interrupted = termination not in {"end_of_input", "processing_limit", "interval_limit"}
        rules = [
            _summarize_rule(
                rule,
                target_counts,
                rule_counts[rule.record.rule_id],
                self.processed,
                termination,
                interrupted,
                timing,
                rule.record.rule_id in unattributed_rules,
            )
            for rule in self.rules.values()
        ]
        unattributed = sum(candidate.unattributed_reason is not None for candidate in finalized)
        skipped = any(
            rule.intent == "optional"
            and (rule.readiness == "skipped" or any(t.readiness == "skipped" for t in rule.targets))
            for rule in rules
        )
        incomplete = (
            interrupted
            or not self.processed
            or bool(unattributed)
            or any(rule.evaluation == "partial" for rule in rules)
        )
        start, end = self.first_time, self.last_time
        if timing == "divergent":
            start, end = self.first_presentation, self.last_presentation
            if end is not None and start is not None and end < start:
                start = end = None
        payload = self.preflight.model_dump()
        payload.update(
            outcome="incomplete"
            if incomplete
            else "complete_with_skips"
            if skipped
            else "complete",
            rules=rules,
            termination_reason=termination,
            processing_interval=None
            if start is None
            else CoverageInterval(
                start_video_time_s=start,
                end_video_time_s=end,
            ),
            video_evidence=CoverageVideoEvidence(
                source_frame_count=decoded if source_verified else None,
                reported_source_frame_count=reported_source_frames,
                decoded_frames=decoded,
                sampled_frames=self.sampled,
                processed_frames=self.processed,
                inference_frames=self.inferred,
                evaluation_errors=int(termination == "evaluation_error"),
                expected_processed_frames=expected,
                last_decoded_frame=decoded - 1 if decoded else None,
                last_processed_frame=self.last_frame,
                timing=timing,
            ),
            provenance=CoverageProvenance(
                input_kind="synthetic" if self.synthetic_input else "unverified",
                perception=perception,
            ),
            finalized_candidates=finalized if finalized or self.inferred else None,
            unattributed_candidate_count=(
                unattributed if finalized or (not incomplete and self.inferred) else None
            ),
        )
        return RunRuleCoverage.model_validate(payload)


def _event_keys(event: Event, rule: RuleCoverage) -> set[TargetKey]:
    if rule.rule_id == EventType.POSSIBLE_PHONE_USE:
        return {(event.camera_id, None)}
    identity = event.workstation_id or event.zone_id
    return {(identity, None)} if identity else set()


class PpeCandidateEvidence:
    """Collect item and zone identities across each finalized composite PPE candidate."""

    def __init__(self) -> None:
        self.targets: dict[str, set[TargetKey]] = {}
        self._active: dict[str, EventKey] = {}
        self._history: deque[tuple[float, dict[EventKey, set[TargetKey]]]] = deque()
        self._history_limit = 0

    def observe(
        self,
        observations: list[Observation],
        update: EngineUpdate,
        time_s: float,
        rule: RuleEvidence,
    ) -> None:
        per_key: dict[EventKey, set[TargetKey]] = {}
        for observation in observations:
            if observation.key.rule_id != EventType.POSSIBLE_MISSING_PPE:
                continue
            items = observation.params["missing_items"]
            zones = observation.params["zone_ids"]
            per_key[observation.key] = {
                (item, zone)
                for item, zone in rule.targets
                if item in items and (zone is None or zone in zones)
            }
            policy = observation.policy
            self._history_limit = max(
                self._history_limit,
                policy.debounce_frames * (1 + policy.debounce_gap_frames),
            )
        self._history.append((time_s, per_key))
        while len(self._history) > self._history_limit:
            self._history.popleft()
        for opened in update.opened:
            if opened.key.rule_id == EventType.POSSIBLE_MISSING_PPE:
                self._active[opened.event_id] = opened.key
                self.targets[opened.event_id] = {
                    target
                    for timestamp, frame in self._history
                    if timestamp >= opened.start_video_time_s
                    for target in frame.get(opened.key, ())
                }
        for event_id in update.active:
            key = self._active.get(event_id)
            if key is not None:
                self.targets[event_id].update(per_key.get(key, ()))
        for event in update.closed:
            self._active.pop(event.event_id, None)


def _summarize_rule(
    rule: RuleEvidence,
    target_counts: Counter[tuple[str, TargetKey]],
    candidates: int,
    processed: int,
    termination: CoverageTermination,
    interrupted: bool,
    timing: str,
    unattributed: bool,
) -> RuleCoverage:
    record = rule.record
    if record.readiness != "ready" and record.intent != "optional":
        return record.model_copy(deep=True)
    targets = [
        _summarize_target(
            record.rule_id,
            target,
            rule.targets.get((target.target_id, target.zone_id)),
            target_counts[record.rule_id, (target.target_id, target.zone_id)],
            processed,
            termination,
            interrupted,
            timing,
            rule.errors,
            unattributed,
            rule.ppe_classes,
        )
        for target in record.targets
    ]
    if record.readiness != "ready":
        return record.model_copy(update={"targets": targets}, deep=True)
    active = [target for target in targets if target.readiness == "ready"]
    states = {target.evaluation for target in active}
    if "partial" in states:
        evaluation = "partial"
    else:
        evaluation = "evaluated" if "evaluated" in states else "not_applicable"
    reasons = list(dict.fromkeys(code for target in targets for code in target.reason_codes))
    measured = all(
        target.candidate_count is not None or target.evaluation == "not_applicable"
        for target in active
    )
    return RuleCoverage.model_validate(
        {
            **record.model_dump(),
            "evaluation": evaluation,
            "reason_codes": reasons,
            "candidate_count": candidates
            if candidates or measured and evaluation == "evaluated"
            else None,
            "applicable_opportunities": _sum_measured(active, "applicable_opportunities"),
            "evaluated_opportunities": _sum_measured(active, "evaluated_opportunities"),
            "targets": targets,
        }
    )


def _sum_measured(targets: list[RuleTargetCoverage], field_name: str) -> int | None:
    values = [getattr(target, field_name) for target in targets]
    return sum(values) if all(value is not None for value in values) else None


def _summarize_target(
    rule_id: EventType,
    target: RuleTargetCoverage,
    evidence: TargetEvidence | None,
    candidates: int,
    processed: int,
    termination: CoverageTermination,
    interrupted: bool,
    timing: str,
    errors: int,
    unattributed: bool,
    ppe_classes: frozenset[str] | None,
) -> RuleTargetCoverage:
    capabilities = (
        None
        if target.scope != "ppe_item" or ppe_classes is None
        else {
            "positive_class_available": int(target.target_id in ppe_classes),
            "negative_class_available": int(f"no_{target.target_id}" in ppe_classes),
        }
    )
    if evidence is None:
        return target.model_copy(update={"runtime_counts": capabilities}, deep=True)
    reasons: list[CoverageReason] = []
    if interrupted:
        reasons.append(
            "evaluation_error"
            if termination == "evaluation_error"
            else "decode_failure"
            if termination in {"premature_decode_failure", "decode_exception"}
            else "processing_interrupted"
        )
    if timing == "divergent" or rule_id in _TEMPORAL and timing != "verified_nominal":
        reasons.append("temporal_alignment_unverified")
    if unattributed:
        reasons.append("candidate_attribution_unavailable")
    if errors and "evaluation_error" not in reasons:
        reasons.append("evaluation_error")
    if evidence.counts["clock_gaps"]:
        reasons.append("untrusted_clock")
    if evidence.not_applicable and not reasons and not candidates:
        reasons.append("no_applicable_opportunities")
        evaluation = "not_applicable"
    else:
        if (
            evidence.counts["input_gaps"]
            or evidence.frames != processed
            or not evidence.evaluated
            or evidence.evaluated != evidence.applicable
        ):
            reasons.append("insufficient_observations")
        evaluation = "partial" if reasons else "evaluated"
    counters = {
        name: evidence.counts.get(name, 0 if evidence.frames else None)
        for name in ("input_gaps untracked_persons " + _COUNTERS[rule_id]).split()
    }
    counters.update(
        rule_frames=evidence.frames,
        valid_frames=evidence.valid_frames,
        evaluation_errors=errors,
    )
    counters.update(capabilities or {})
    return RuleTargetCoverage.model_validate(
        {
            **target.model_dump(),
            "evaluation": evaluation,
            "reason_codes": reasons,
            "candidate_count": candidates if candidates or evaluation == "evaluated" else None,
            "applicable_opportunities": (
                evidence.applicable if evidence.frames or evidence.applicable else None
            ),
            "evaluated_opportunities": (
                evidence.evaluated if evidence.frames or evidence.applicable else None
            ),
            "runtime_counts": counters,
        }
    )
