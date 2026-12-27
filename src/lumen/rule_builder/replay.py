"""Run two sets of rules over what a recording stored, with the engine's own rules and lifecycle.

``frames.jsonl`` holds exactly what the rules saw: boxes with their tracks, body poses, confirmed phones, helmets, and
vests. So no model runs here, and nothing is written. A signal the recording did not keep makes a rule unavailable. It
never counts as "nothing happened".
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, ValidationError

from lumen.camera.scene import Scene
from lumen.config import AppConfig, EventsConfig, LoadedConfig, with_config
from lumen.context.telemetry import MachineStateIndex
from lumen.eval.comparison import EventComparison
from lumen.events.coverage import RuleCapabilities, resolve_run_scope
from lumen.events.factory import construct_rules
from lumen.events.lifecycle import EventEngine, EventKey
from lumen.events.rules import Rule
from lumen.ingestion.camera import TimestampAnchor, TimestampMapper
from lumen.ingestion.sampling import SamplingSchedule
from lumen.rule_builder.draft import RULE_NAMES
from lumen.schemas import (
    Event,
    EventStatus,
    EventType,
    FrameResult,
    LumenModel,
    RunManifest,
)

#: Raise it when matching or evidence checks change, because older receipts mean something else then.
REPLAY_VERSION = "1"
MAX_PICTURES = 60_000
_MAX_LINE = 4_000_000
_STOP_EVERY = 50
#: A longer break between two pictures than this many normal ones is a gap.
_GAP_STEPS = 2.5
_MOST_LISTED = 500


class ReplayRejected(ValueError):
    """There is no valid answer. ``code`` says why."""

    def __init__(self, code: str, text: str) -> None:
        self.code = code
        super().__init__(text)


class ReplayCancelled(RuntimeError):
    """Somebody stopped it, or may no longer see the recording."""


class _ReplayModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReplayObservation(_ReplayModel):
    """One observation of one side."""

    start_s: float
    end_s: float
    #: The moment it was certain enough to open, which is when a message would be sent.
    opened_s: float
    #: ``cut_at_start``: it was there in the first picture. ``cut_at_end``: it was still there in the last one.
    cut_at_start: bool = False
    cut_at_end: bool = False
    items: tuple[str, ...] = ()

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class Pair(_ReplayModel):
    """The same occurrence on both sides, or an occurrence of one side."""

    rule: EventType
    kind: Literal["unchanged", "shifted", "added", "removed"]
    #: The zone or workstation, if the rule has one.
    place: str | None = None
    #: The temporary number of a person in this recording. It means nothing outside it.
    track_id: int | None = None
    baseline: ReplayObservation | None = None
    proposed: ReplayObservation | None = None
    #: An observation Lumen stored at that time, with evidence that can be opened. Never invented.
    event_id: str | None = None


class RuleReplay(_ReplayModel):
    """The result for one rule. ``None`` is unknown or off, zero is zero."""

    rule: EventType
    state: Literal["compared", "off", "no_targets", "unavailable"]
    reason: str | None = None
    baseline_on: bool
    proposed_on: bool
    baseline: int | None = None
    proposed: int | None = None
    unchanged: int | None = None
    shifted: int | None = None
    added: int | None = None
    removed: int | None = None
    baseline_seconds: float | None = None
    proposed_seconds: float | None = None
    #: How often the signal of this rule was usable in the recording, where the recording measured it.
    usable: int | None = None
    opportunities: int | None = None


class Gap(_ReplayModel):
    """Time without pictures. Nobody knows what happened then."""

    start_s: float
    end_s: float


class ReplayCoverage(_ReplayModel):
    pictures: int
    #: Pictures in which at least one person was followed.
    pictures_with_people: int
    start_s: float
    end_s: float
    recording_s: float
    #: Whether this is the whole recording.
    complete: bool
    frames_per_second: float
    gaps: tuple[Gap, ...] = ()
    #: Pictures in which detection itself failed. The recording knows only how many.
    failed_pictures: int = 0


class ReplayResult(_ReplayModel):
    """Everything one replay found."""

    version: Literal["1"] = REPLAY_VERSION
    recording_digest: str
    baseline_config: str
    proposed_config: str
    rule_versions: dict[str, str]
    coverage: ReplayCoverage
    rules: tuple[RuleReplay, ...]
    pairs: tuple[Pair, ...]
    #: Pairs that were counted but not listed.
    not_listed: int = 0
    limitations: tuple[str, ...] = ()
    #: Right and wrong, only for recordings a person labelled completely.
    labelled: EventComparison | None = None

    def of(self, rule: EventType) -> RuleReplay:
        return next(item for item in self.rules if item.rule is rule)


# ---------- What the recording kept ----------


@dataclass
class _Seen:
    """What was really there while the pictures were read."""

    people: int = 0
    with_people: int = 0
    poses: int = 0
    classes: Counter[str] = field(default_factory=Counter)


def _measured(manifest: RunManifest, rule: EventType) -> Counter[str] | None:
    """Add up what the recording measured for one rule, or ``None`` if the rule was not running then."""
    record = next((item for item in manifest.rule_coverage.rules if item.rule_id is rule), None) if (
        manifest.rule_coverage) else None
    if record is None or record.readiness != "ready":
        return None
    total: Counter[str] = Counter()
    for target in record.targets:
        total.update({name: value for name, value in (target.runtime_counts or {}).items() if value})
    return total


def recorded_capabilities(manifest: RunManifest, config: AppConfig) -> RuleCapabilities:
    """Say which signals the recording kept, from its own settings and models."""
    perception = config.perception
    names = {item.name for item in manifest.models}

    def ran(model: str | None) -> bool:
        return model is not None and Path(model).name in names

    main = set(perception.detector.classes)
    # Made-up models in tests have no file name, so the settings decide for them.
    fake = any((item.backend or "") == "fake" for item in manifest.models)
    pose = perception.pose.enabled and (fake or ran(perception.pose.model))
    phone = perception.phone_detection
    phones = tuple(name for name in phone.class_names if name in main or ran(phone.model) or fake and phone.model)
    ppe = frozenset(perception.ppe.class_names) if perception.ppe.enabled and (fake or ran(perception.ppe.model)) else frozenset()
    measured = _measured(manifest, EventType.POSSIBLE_MISSING_PPE)
    if measured is not None and manifest.rule_coverage is not None:
        for rule in manifest.rule_coverage.rules:
            for target in rule.targets if rule.rule_id is EventType.POSSIBLE_MISSING_PPE else ():
                counts = target.runtime_counts or {}
                if counts.get("negative_class_available") == 0:
                    ppe -= {f"no_{target.target_id}"}
                if counts.get("positive_class_available") == 0:
                    ppe -= {target.target_id}
    return RuleCapabilities(person="person" in main, pose=pose, wrists=pose, phone_classes=phones, ppe_classes=ppe)


def _evidence_problem(
    rule: EventType, events: EventsConfig, recorded: AppConfig, caps: RuleCapabilities,
) -> str | None:
    """Say which signal a rule needs and the recording does not have."""
    if not caps.person:
        return "The recording has no detections of people."
    if rule is EventType.POSSIBLE_MISSING_PPE:
        settings = events.possible_missing_ppe
        if not caps.ppe_classes:
            return "The recording was made without helmet and vest detection."
        for item in settings.required_items:
            wanted = {item, f"no_{item}"} if settings.require_explicit_negative else {item}
            if missing := sorted(wanted - caps.ppe_classes):
                return f"The recording did not look for: {', '.join(missing)}."
        if settings.min_confidence < recorded.perception.ppe.confidence:
            return (f"The recording kept helmets and vests from {recorded.perception.ppe.confidence:.0%} on. What was seen "
                    f"between {settings.min_confidence:.0%} and that is not known.")
    if rule is EventType.POSSIBLE_PHONE_USE:
        if not caps.pose:
            return "The recording was made without body poses."
        if not caps.phone_classes:
            return "The recording was made without phone detection."
    if rule is EventType.INACTIVITY_CANDIDATE and events.inactivity_candidate.require_pose and not caps.pose:
        return "The recording was made without body poses."
    return None


def _silent_signal(rule: EventType, seen: _Seen, manifest: RunManifest) -> str | None:
    """After reading: a signal that never came is not proof that there was nothing to see."""
    if not seen.people:
        return None
    measured = _measured(manifest, rule)
    if rule is EventType.POSSIBLE_MISSING_PPE:
        usable = measured["usable_outputs"] if measured is not None else 0
        if not usable and not any(seen.classes[name] for name in ("helmet", "no_helmet", "vest", "no_vest")):
            return "People were seen, but no helmet, vest, or missing one was ever judged in this recording."
    if rule is EventType.POSSIBLE_PHONE_USE and not seen.poses:
        return "People were seen, but never with a visible body pose."
    return None


def read_pictures(
    path: Path, manifest: RunManifest, digest: Any, *, until_s: float | None = None,
) -> Iterator[FrameResult]:
    """Read the pictures in their order. Anything odd ends the replay instead of being skipped.

    ``digest`` gets every byte of the file, also of the part after ``until_s``.
    """
    before: FrameResult | None = None
    count = 0
    with path.open("rb") as handle:
        while line := handle.readline(_MAX_LINE):
            digest.update(line)
            if not line.strip():
                continue
            try:
                frame = FrameResult.model_validate_json(line)
            except (ValidationError, ValueError):
                raise ReplayRejected("unreadable", f"Picture {count + 1} of the recording cannot be read.") from None
            if frame.run_id != manifest.run_id or frame.camera_id != manifest.camera_id:
                raise ReplayRejected("another_recording", "The file holds pictures of another recording.")
            if before is not None and (
                frame.video_time_s <= before.video_time_s or frame.frame_index <= before.frame_index
                or (frame.timestamp is not None and before.timestamp is not None and frame.timestamp <= before.timestamp)
            ):
                raise ReplayRejected(
                    "time_goes_back", f"The times of the recording go back or stand still at {frame.video_time_s:.2f} s.")
            before, count = frame, count + 1
            if until_s is not None and frame.video_time_s > until_s:
                while rest := handle.read(1 << 20):
                    digest.update(rest)
                return
            yield frame
    if count != manifest.processed_frames:
        raise ReplayRejected(
            "incomplete", f"The recording says {manifest.processed_frames:,} pictures, but {count:,} are stored.")


def recording_digest(path: Path) -> str:
    """Fingerprint of the stored pictures."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while part := handle.read(1 << 20):
            digest.update(part)
    return digest.hexdigest()


# ---------- One side ----------


@dataclass
class _Side:
    """The rules and the engine of one side. The other side never sees them."""

    rules: list[Rule]
    engine: EventEngine
    opened: dict[str, tuple[EventKey, float]] = field(default_factory=dict)
    closed: list[Event] = field(default_factory=list)

    def picture(self, frame: FrameResult) -> None:
        observations = [item for rule in self.rules for item in rule.observe(frame)]
        update = self.engine.update(observations, frame.video_time_s)
        for item in update.opened:
            self.opened[item.event_id] = item.key, frame.video_time_s
        self.closed += update.closed

    def finish(self) -> None:
        self.closed += self.engine.finalize()


def _without(events: EventsConfig, rules: set[EventType]) -> EventsConfig:
    """Turn rules off for the replay only, because their signal is missing."""
    data = events.model_dump(mode="json")
    data["required_rules"] = [rule for rule in data["required_rules"] if EventType(rule) not in rules]
    for rule in rules:
        data[rule.value]["enabled"] = False
    return EventsConfig.model_validate(data)


def _side(
    loaded: LoadedConfig, manifest: RunManifest, caps: RuleCapabilities, leave_out: set[EventType], fps: float,
) -> tuple[_Side, dict[EventType, bool], dict[str, str]]:
    config = loaded.config.model_copy(update={"events": _without(loaded.config.events, leave_out)})
    side = replace(with_config(loaded, config), declared_rule_scope=None)
    size = manifest.source_width, manifest.source_height
    scope = resolve_run_scope(side, size, manifest.timestamp_source, caps)
    if scope.blocked:
        raise ReplayRejected("rules_cannot_run", f"The engine would not start: {'; '.join(scope.blocked_details)}.")
    states = [item for item in (loaded.machine_telemetry.states if loaded.machine_telemetry else ())
              if item.camera_id in (None, manifest.camera_id)]
    rules = construct_rules(
        config=config.events, scope=scope, fps=fps, machine_states=MachineStateIndex(states) if states else None)
    anchor = TimestampAnchor(manifest.timestamp_anchor, manifest.timestamp_source)
    engine = EventEngine(
        run_id="replay", camera_id=manifest.camera_id, timestamp_mapper=TimestampMapper(anchor),
        # A live recording was judged by time and not by the number of pictures.
        live_fps=fps if manifest.video_path.startswith("live://") else None)
    ready = {item.rule_id: item.readiness == "ready" for item in scope.records}
    return _Side(rules, engine), ready, {rule.rule_id: rule.rule_version for rule in rules}


# ---------- Matching ----------

_Found = tuple[EventKey, ReplayObservation]


def _observations(side: _Side, first_s: float, start_s: float, end_s: float) -> list[_Found]:
    """Return the observations that touch the asked part."""
    found = []
    for event in side.closed:
        key, opened = side.opened[event.event_id]
        if event.end_video_time_s < start_s or event.start_video_time_s > end_s:
            continue
        found.append((key, ReplayObservation(
            start_s=event.start_video_time_s, end_s=event.end_video_time_s, opened_s=opened,
            cut_at_start=event.start_video_time_s <= max(first_s, start_s) + 1e-9,
            cut_at_end=event.event_status is EventStatus.OPEN_AT_END,
            items=tuple(event.params.get("missing_items") or ()),
        )))
    return sorted(found, key=lambda item: (item[1].start_s, item[0].rule_id, str(item[0]), item[1].end_s))


def match_observations(baseline: Sequence[_Found], proposed: Sequence[_Found], tolerance_s: float) -> list[Pair]:
    """Pair occurrences of the same rule, place, and track that overlap in time.

    The longest overlap wins, then the closest beginning, then the earlier one, so the answer never depends on order.
    """
    candidates = []
    for first, (key, one) in enumerate(baseline):
        for second, (other_key, two) in enumerate(proposed):
            overlap = min(one.end_s, two.end_s) - max(one.start_s, two.start_s)
            if key == other_key and overlap >= -tolerance_s:
                candidates.append((-round(overlap, 6), round(abs(one.start_s - two.start_s), 6), first, second))
    used: tuple[set[int], set[int]] = set(), set()
    pairs = []

    def pair(key: EventKey, kind: str, one: ReplayObservation | None, two: ReplayObservation | None) -> Pair:
        return Pair(rule=EventType(key.rule_id), kind=kind, place=key.zone_id or key.workstation_id,
                    track_id=key.track_id, baseline=one, proposed=two)

    for _, _, first, second in sorted(candidates):
        if first in used[0] or second in used[1]:
            continue
        used[0].add(first)
        used[1].add(second)
        key, one = baseline[first]
        two = proposed[second][1]
        same = all(abs(getattr(one, name) - getattr(two, name)) <= tolerance_s for name in ("start_s", "end_s", "opened_s"))
        pairs.append(pair(key, "unchanged" if same and one.items == two.items else "shifted", one, two))
    pairs += [pair(key, "removed", one, None) for index, (key, one) in enumerate(baseline) if index not in used[0]]
    pairs += [pair(key, "added", None, two) for index, (key, two) in enumerate(proposed) if index not in used[1]]
    return sorted(pairs, key=lambda item: (
        (item.baseline or item.proposed).start_s, item.rule, item.place or "", item.kind))  # type: ignore[union-attr]


# ---------- The replay ----------


def replay(
    path: Path, manifest: RunManifest, recorded: AppConfig, baseline: LoadedConfig, proposed: LoadedConfig, *,
    changed: frozenset[EventType], start_s: float = 0.0, end_s: float | None = None,
    stop: Callable[[], bool] = lambda: False, progress: Callable[[float], None] = lambda _: None,
    stored: Sequence[Event] = (),
    judge: Callable[[Sequence[Event], Sequence[Event]], EventComparison] | None = None,
) -> ReplayResult:
    """Run both sides over one recording, from its first picture on.

    ``recorded`` are the settings the recording was made with. ``changed`` are the rules the draft changes: if one of
    them cannot be judged with this recording, there is no result. ``stored`` are observations the account may open.
    """
    if end_s is not None and end_s <= start_s:
        raise ReplayRejected("empty_part", "The end of the part must be after its beginning.")
    fps = SamplingSchedule(manifest.source_fps, manifest.target_fps).effective_fps
    for side in (baseline, proposed):
        wanted = SamplingSchedule(manifest.source_fps, side.config.ingestion.target_fps).effective_fps
        if abs(wanted - fps) > 0.01:
            raise ReplayRejected(
                "other_speed", f"The recording has {fps:g} pictures per second, but these settings use {wanted:g}.")
    caps = recorded_capabilities(manifest, recorded)
    unavailable: dict[EventType, str] = {}
    for rule in EventType:
        for side in (baseline, proposed):
            events = side.config.events
            if getattr(events, rule.value).enabled and rule not in unavailable and (
                problem := _evidence_problem(rule, events, recorded, caps)
            ):
                unavailable[rule] = problem

    def refuse_changed() -> None:
        for rule in sorted(changed & unavailable.keys()):
            raise ReplayRejected("missing_signal", f"{RULE_NAMES[rule]}: {unavailable[rule]}")

    refuse_changed()
    sides, ready = [], []
    versions: dict[str, str] = {}
    for loaded in (baseline, proposed):
        side, state, found = _side(loaded, manifest, caps, set(unavailable), fps)
        sides.append(side)
        ready.append(state)
        versions |= found
    for rule in sorted(changed):
        if getattr(proposed.config.events, rule.value).enabled and not ready[1].get(rule):
            raise ReplayRejected("no_targets", f"{RULE_NAMES[rule]}: no zone or workstation of this draft fits.")
    digest = hashlib.sha256()
    seen, gaps = _Seen(), []
    first = last = None
    count = 0
    for frame in read_pictures(path, manifest, digest, until_s=end_s):
        if count % _STOP_EVERY == 0:
            if stop():
                raise ReplayCancelled("The replay was stopped.")
            progress(min(1.0, frame.video_time_s / max(end_s or manifest.duration_s, 1e-6)))
        if count >= MAX_PICTURES:
            raise ReplayRejected("too_long", f"The part is longer than {MAX_PICTURES:,} pictures. Choose an earlier end.")
        if last is not None and frame.video_time_s - last > _GAP_STEPS / fps:
            gaps.append(Gap(start_s=last, end_s=frame.video_time_s))
        first, last, count = frame.video_time_s if first is None else first, frame.video_time_s, count + 1
        followed = 0
        for item in frame.detections:
            seen.classes[item.class_name] += 1
            followed += item.class_name == "person" and item.track_id is not None
        seen.people, seen.with_people = seen.people + followed, seen.with_people + bool(followed)
        seen.poses += any(point.x is not None for pose in frame.keypoints for point in pose.points)
        for side in sides:
            side.picture(frame)
    if first is None or last is None or last < start_s:
        raise ReplayRejected("no_pictures", "The recording has no pictures in this part.")
    if stop():
        raise ReplayCancelled("The replay was stopped.")
    for side in sides:
        side.finish()
    for rule in EventType:
        on = any(getattr(side.config.events, rule.value).enabled for side in (baseline, proposed))
        if on and rule not in unavailable and (problem := _silent_signal(rule, seen, manifest)):
            unavailable[rule] = problem
    refuse_changed()
    until = last if end_s is None else min(end_s, last)
    found = [_observations(side, first, start_s, until) for side in sides]
    pairs = [item for item in match_observations(*found, 0.5 / fps) if item.rule not in unavailable]
    pairs = [_with_evidence(item, stored) for item in pairs]
    video = manifest.rule_coverage.video_evidence if manifest.rule_coverage else None
    failed = max(0, (video.processed_frames or 0) - (video.inference_frames or 0)) if video else 0
    limitations = []
    if gaps:
        limitations.append("gaps")
    if failed:
        limitations.append("failed_pictures")
    if any(side is not None and (side.cut_at_start or side.cut_at_end) for item in pairs for side in (item.baseline, item.proposed)):
        limitations.append("cut_observations")
    if video is not None and video.timing == "divergent":
        limitations.append("uneven_times")
    if unavailable:
        limitations.append("rules_not_judged")
    limitations += _other_detection(recorded, proposed.config)
    complete = start_s <= first and (end_s is None or end_s >= manifest.duration_s)
    if not complete:
        limitations.append("part_only")
    return ReplayResult(
        recording_digest=digest.hexdigest(), baseline_config=baseline.config_hash, proposed_config=proposed.config_hash,
        rule_versions=dict(sorted(versions.items())),
        coverage=ReplayCoverage(
            pictures=count, pictures_with_people=seen.with_people, start_s=max(first, start_s), end_s=until, recording_s=manifest.duration_s, complete=complete,
            frames_per_second=fps, gaps=tuple(gaps[:100]), failed_pictures=failed),
        rules=tuple(_rule_result(
            rule, baseline.config.events, proposed.config.events, ready, unavailable.get(rule), pairs, manifest)
            for rule in RULE_NAMES),
        pairs=tuple(pairs[:_MOST_LISTED]), not_listed=max(0, len(pairs) - _MOST_LISTED), limitations=tuple(limitations),
        labelled=judge(sides[0].closed, sides[1].closed) if judge is not None else None,
    )


def _other_detection(recorded: AppConfig, wanted: AppConfig) -> list[str]:
    """Say whether today's detection would give the rules something else than the recording did."""
    def parts(config: AppConfig) -> tuple[dict[str, str], str]:
        models, rest = {}, config.perception.model_dump(mode="json", exclude={"worker_id", "features"})
        for step, settings in rest.items():
            if isinstance(settings, dict):
                models[step] = Path(str(settings.pop("model", None))).name
                for name in ("device", "half", "backend"):
                    settings.pop(name, None)
        return models, str([rest, config.preprocess, config.ingestion])

    (first, one), (second, two) = parts(recorded), parts(wanted)
    return [*(["other_models"] if first != second else []), *(["other_detection_limits"] if one != two else [])]


def _rule_result(
    rule: EventType, baseline: EventsConfig, proposed: EventsConfig, ready: Sequence[Mapping[EventType, bool]],
    problem: str | None, pairs: Sequence[Pair], manifest: RunManifest,
) -> RuleReplay:
    on = getattr(baseline, rule.value).enabled, getattr(proposed, rule.value).enabled
    base = {"rule": rule, "baseline_on": on[0], "proposed_on": on[1]}
    if not any(on):
        return RuleReplay(**base, state="off")
    if problem is not None:
        return RuleReplay(**base, state="unavailable", reason=problem)
    if not any(state.get(rule) for state in ready):
        return RuleReplay(**base, state="no_targets", reason="No zone or workstation of this draft fits.")
    mine = [item for item in pairs if item.rule is rule]
    kinds = Counter(item.kind for item in mine)
    sides = [[getattr(item, name) for item in mine if getattr(item, name) is not None] for name in ("baseline", "proposed")]
    measured = _measured(manifest, rule)
    usable = opportunities = None
    if measured is not None and rule is EventType.POSSIBLE_MISSING_PPE:
        usable, opportunities = measured["usable_outputs"], measured["subject_opportunities"]
    if measured is not None and rule is EventType.POSSIBLE_PHONE_USE:
        usable, opportunities = measured["usable_poses"], measured["subject_opportunities"]
    return RuleReplay(
        **base, state="compared", baseline=len(sides[0]) if ready[0].get(rule) else None,
        proposed=len(sides[1]) if ready[1].get(rule) else None, unchanged=kinds["unchanged"], shifted=kinds["shifted"],
        added=kinds["added"], removed=kinds["removed"],
        baseline_seconds=round(sum(item.duration_s for item in sides[0]), 3) if ready[0].get(rule) else None,
        proposed_seconds=round(sum(item.duration_s for item in sides[1]), 3) if ready[1].get(rule) else None,
        usable=usable, opportunities=opportunities)


def _with_evidence(pair: Pair, stored: Sequence[Event]) -> Pair:
    """Point to an observation that was really stored at that time and place."""
    shown = pair.baseline or pair.proposed
    assert shown is not None
    near = [
        (-(min(shown.end_s, item.end_video_time_s) - max(shown.start_s, item.start_video_time_s)),
         abs(shown.start_s - item.start_video_time_s), item.event_id)
        for item in stored
        if item.event_type is pair.rule and pair.place in (None, item.zone_id or item.workstation_id)
        and item.track_id == pair.track_id
        and item.start_video_time_s <= shown.end_s and item.end_video_time_s >= shown.start_s
    ]
    return pair.model_copy(update={"event_id": min(near)[2]}) if near else pair


class Receipt(_ReplayModel):
    """Proof of one replay, bound to everything it depended on."""

    schema_version: Literal["1.0"] = "1.0"
    receipt_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    created_at: datetime
    created_by: str
    draft: str
    draft_digest: str
    camera_id: str
    #: What the draft was compared with: a configuration, and its fingerprint then.
    baseline: str
    baseline_digest: str
    run_id: str
    #: What the draft was judged on: camera, models, and findings.
    facts_digest: str
    start_s: float
    end_s: float | None
    result: ReplayResult
    #: The position of the camera and the zones at that moment. Older receipts do not name them.
    scene: Scene | None = None

    @property
    def digest(self) -> str:
        # Without a scene the fingerprint is the one older versions of Lumen wrote.
        return hashlib.sha256(self.model_dump_json(
            exclude=None if self.scene else {"scene"}).encode("utf-8")).hexdigest()
