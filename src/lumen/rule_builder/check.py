"""Say what the present engine would really do with a draft. It uses the engine's own preflight and rule factory."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Literal

from pydantic import ConfigDict

from lumen.config import AppConfig, LoadedConfig
from lumen.context.telemetry import MachineStateIndex
from lumen.events.coverage import RuleCapabilities, RuleScope, resolve_run_scope
from lumen.events.factory import construct_rules
from lumen.ingestion.sampling import SamplingSchedule
from lumen.pipeline.preflight import configured_capabilities
from lumen.rule_builder.draft import (
    FORM,
    RULE_NAMES,
    DraftContent,
    Problem,
    Revision,
    event_differences,
)
from lumen.schemas import (
    WAIT_MACHINE_STATES,
    EventType,
    LumenModel,
    RuleCoverage,
    TimestampSource,
    ensure_utc,
)

SUMMARY_VERSION = "1.0"
#: A machine state older than this says nothing about now. The engine itself never lets a state expire.
FRESH_TELEMETRY = timedelta(minutes=15)

State = Literal["off", "ready", "partly", "missing", "blocked"]


class _SummaryModel(LumenModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CameraFacts(_SummaryModel):
    """What is known about the pictures of a camera, from its newest recording."""

    camera_id: str
    width: int | None = None
    height: int | None = None
    source_fps: float | None = None
    #: Whether recordings of this camera know their real time.
    clock: bool = False
    live: bool = False
    run_id: str | None = None


class ModelFacts(_SummaryModel):
    """One model file that the configuration needs."""

    step: Literal["person", "pose", "phone", "ppe", "person_check"]
    name: str
    found: bool
    sha256: str | None = None
    #: ``None`` when the file could not say.
    classes: tuple[str, ...] | None = None


class RuleProblem(_SummaryModel):
    code: str
    text: str
    fix: str = ""


class RuleState(_SummaryModel):
    """What one rule would do."""

    rule: EventType
    state: State
    required: bool
    #: Zones, workstations, or items that would be watched.
    targets: tuple[str, ...] = ()
    problems: tuple[RuleProblem, ...] = ()
    #: Worth knowing, but no reason to stop.
    notes: tuple[str, ...] = ()


class CapabilitySummary(_SummaryModel):
    """The answer for one revision. It holds for these facts only."""

    schema_version: Literal["1.0"] = SUMMARY_VERSION
    draft: str
    draft_digest: str
    config_hash: str
    checked_at: datetime
    #: ``blocked`` must not be used. ``missing`` can run, but a changed rule would watch nothing.
    state: Literal["ready", "missing", "blocked"]
    camera: CameraFacts
    effective_fps: float | None
    models: tuple[ModelFacts, ...]
    rules: tuple[RuleState, ...]
    problems: tuple[RuleProblem, ...] = ()

    @property
    def facts_digest(self) -> str:
        """Change when the camera, a model file, or a finding is not the same any more.

        The next recording of the same camera changes nothing, and neither do words that tell how old something is.
        """
        body = self.model_dump(mode="json", exclude={
            "checked_at": True, "camera": {"run_id"}, "problems": {"__all__": {"text", "fix"}},
            "rules": {"__all__": {"notes": True, "problems": {"__all__": {"text", "fix"}}}}})
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def of(self, rule: EventType) -> RuleState:
        return next(item for item in self.rules if item.rule is rule)


# ---------- Capabilities ----------


def capabilities_of(config: AppConfig, models: Sequence[ModelFacts]) -> RuleCapabilities:
    """Take what the configuration promises, and leave out what the model files cannot give."""
    caps = configured_capabilities(config, has_phone_override=False, has_ppe_override=False)
    known = {item.step: item for item in models}

    def classes(step: str) -> frozenset[str] | None:
        """Classes of a step, nothing without its file, and ``None`` when unknown."""
        item = known.get(step)
        if item is None:
            return None
        return frozenset() if not item.found else None if item.classes is None else frozenset(item.classes)

    person, phone, ppe, pose = (classes(step) for step in ("person", "phone", "ppe", "pose"))
    main = set(config.perception.detector.classes) if person is None else (
        set(config.perception.detector.classes) & person)
    if phone is not None:
        phones = tuple(name for name in caps.phone_classes if name in phone or name in main)
    elif config.perception.phone_detection.model is None:
        phones = tuple(name for name in caps.phone_classes if name in main)
    else:
        phones = caps.phone_classes
    has_pose = caps.pose and not ("pose" in known and not known["pose"].found) and pose != frozenset()
    return replace(
        caps, person="person" in main, pose=has_pose, wrists=has_pose, phone_classes=phones,
        ppe_classes=caps.ppe_classes if ppe is None else caps.ppe_classes & ppe,
    )


_FIXES = {
    "missing_context": "Choose a zones file and a workstation that fit this rule, or draw the zones in Draw Zones.",
    "unsupported_target": "Draw the zones again on a picture of this camera at its present size.",
    "missing_backend": "Use a configuration and a model file that can see this.",
    "untrusted_clock": "Use it with a live camera, or enter the start time of a recording.",
}


def _engine_problems(scope: RuleScope, rule: EventType) -> list[RuleProblem]:
    """Use the engine's own words for each target it would not watch."""
    found: dict[str, RuleProblem] = {}
    for line in (*scope.blocked_details, *scope.skipped_details):
        if not line.startswith(f"{rule.value}, "):
            continue
        code = line[line.index("[") + 1:line.index("]")]
        text = line[line.index("] ") + 2:]
        if text == "no applicable targets":
            text = "no zone or workstation fits this rule"
        if code != "no_applicable_opportunities":
            found.setdefault(text, RuleProblem(code=code, text=f"{text[0].upper()}{text[1:]}.", fix=_FIXES.get(code, "")))
    return list(found.values())


def _state(record: RuleCoverage) -> State:
    if record.intent == "disabled":
        return "off"
    if record.readiness == "blocked":
        return "blocked"
    if record.readiness == "skipped":
        return "missing"
    left_out = [item for item in record.targets if item.readiness != "ready"
                and item.reason_codes != ["no_applicable_opportunities"]]
    return "partly" if left_out else "ready"


# ---------- Wishes the engine may not support ----------


def _watched_zones(record: RuleCoverage, loaded: LoadedConfig) -> set[str]:
    ready = [item for item in record.targets if item.readiness == "ready"]
    if record.rule_id in {EventType.UNEXPECTED_ABSENCE, EventType.INACTIVITY_CANDIDATE}:
        stations = {item.target_id for item in ready}
        return {zone for profile in loaded.workstations if profile.id in stations for zone in profile.zone_ids}
    if record.rule_id is EventType.POSSIBLE_MISSING_PPE:
        return {item.zone_id for item in ready if item.zone_id}
    return {item.target_id for item in ready if item.scope == "zone"}


def _telemetry_problem(
    loaded: LoadedConfig, station_id: str, moment: datetime,
) -> tuple[RuleProblem | None, str | None]:
    """Say whether the machine state of a workstation is known now, and what an old one would do."""
    states = [item for item in (loaded.machine_telemetry.states if loaded.machine_telemetry else ())
              if item.camera_id in (None, loaded.config.camera.id)]
    record = MachineStateIndex(states).state_at(station_id, moment)
    if record is None:
        return RuleProblem(
            code="telemetry_missing", text=f"No machine state is known for workstation {station_id}.",
            fix="Add a machine state file with this workstation to the configuration."), None
    age = moment - record.timestamp
    if age <= FRESH_TELEMETRY:
        return None, None
    problem = RuleProblem(
        code="telemetry_stale",
        text=f"The newest machine state of workstation {station_id} is {age.total_seconds() / 3600:.1f} hours old.",
        fix="Machine states must be newer than 15 minutes to decide something now.")
    silent = record.state in WAIT_MACHINE_STATES
    return problem, (
        f"The engine keeps using the last machine state of {station_id} ({record.state.value}), which is old"
        + (", so this rule would stay silent there." if silent else "."))


def _request_problems(
    content: DraftContent, loaded: LoadedConfig, scope: RuleScope | None, moment: datetime,
) -> dict[EventType, list[RuleProblem]]:
    found: dict[EventType, list[RuleProblem]] = {}

    def add(rule: EventType, code: str, text: str, fix: str = "") -> None:
        found.setdefault(rule, []).append(RuleProblem(code=code, text=text, fix=fix))

    records = {item.rule_id: item for item in scope.records} if scope else {}
    known = {zone.id for zone in loaded.zones.zones} if loaded.zones else set()
    for rule, number in Counter(item.rule for item in content.requests).items():
        if number > 1:
            same = len({item.model_dump_json() for item in content.requests if item.rule is rule}) == 1
            add(rule, "duplicate_rule" if same else "conflicting_rule",
                "This rule is asked for twice." if same else "This rule is asked for twice in different ways.",
                "The engine has one set of settings for each rule and camera. Keep one.")
    for item in content.requests:
        rule = item.rule
        if item.machine_state is not None:
            if rule is not EventType.INACTIVITY_CANDIDATE:
                add(rule, "machine_state_unsupported",
                    f"{RULE_NAMES[rule]} cannot depend on whether a machine runs.",
                    "Only possible inactivity reads machine states. Remove this wish.")
            else:
                record = records.get(rule)
                stations = [target.target_id for target in record.targets if target.readiness == "ready"] if record else []
                for station in stations:
                    problem, _ = _telemetry_problem(loaded, station, moment)
                    if problem is not None:
                        found.setdefault(rule, []).append(problem)
        if item.zone_ids is None:
            continue
        missing = sorted(set(item.zone_ids) - known)
        if missing or not item.zone_ids:
            add(rule, "zone_missing", f"Zone {', '.join(missing) or 'not chosen'} is not in the zones file.",
                "Choose a zones file that has it.")
            continue
        if rule is EventType.POSSIBLE_PHONE_USE:
            add(rule, "zone_choice_unsupported", "Possible phone use always looks at the whole picture.",
                "Remove the choice of zones.")
            continue
        if rule is EventType.POSSIBLE_MISSING_PPE and not content.events.possible_missing_ppe.zones_only:
            add(rule, "zone_choice_unsupported", "Helmets and vests are checked in the whole picture.",
                "Turn on \"Only inside zones\".")
            continue
        record = records.get(rule)
        watched = _watched_zones(record, loaded) if record else set()
        if record is not None and watched and watched != set(item.zone_ids):
            add(rule, "zone_choice_unsupported",
                f"The engine would watch {', '.join(sorted(watched))} and not only {', '.join(sorted(item.zone_ids))}.",
                "A rule watches all fitting zones of its file. Use a zones file with only the wanted ones.")
    return found


# ---------- The check ----------


def _kept_changed(content: DraftContent) -> list[str]:
    """Name settings outside the form that are not the ones of the starting configuration."""
    base, now = content.base_config, content.config
    found = [name for name in now if name not in {"camera", "events", "context"} and now[name] != base.get(name)]
    before, after = base["events"], now["events"]
    if before["required_rules"] != after["required_rules"]:
        found.append("required_rules")
    for rule, fields in FORM.items():
        found += [f"{rule.value}.{name}" for name, value in after[rule.value].items()
                  if name not in fields and name != "enabled" and value != before[rule.value].get(name)]
    return found


def check(
    revision: Revision, loaded: LoadedConfig, camera: CameraFacts, models: Sequence[ModelFacts], now: datetime,
) -> CapabilitySummary:
    """Resolve one revision against a camera and model files.

    ``loaded`` is ``revision.content.loaded()``, possibly prepared for the speed of the camera as a run would do it.
    """
    content, config = revision.content, loaded.config
    moment = ensure_utc(now)
    assert moment is not None
    general: list[RuleProblem] = []
    for item in models:
        if not item.found:
            general.append(RuleProblem(
                code="model_missing", text=f"The model file {item.name} ({item.step.replace('_', ' ')}) is not on this computer.",
                fix="Put it into the models folder, or choose another configuration."))
    if changed := _kept_changed(content):
        general.append(RuleProblem(
            code="kept_setting_changed", text=f"Settings outside the form are different: {', '.join(changed)}.",
            fix="Start a new draft from the configuration."))
    size = (camera.width, camera.height) if camera.width and camera.height else None
    if size is None:
        general.append(RuleProblem(
            code="picture_size_unknown", text="No finished recording says how large the pictures of this camera are.",
            fix="Record or upload a short video of this camera first."))
    fps = SamplingSchedule(camera.source_fps, config.ingestion.target_fps).effective_fps if camera.source_fps else None
    scope = None
    if size is not None:
        clock = TimestampSource.CLI if camera.clock else TimestampSource.VIDEO_RELATIVE
        # The draft is meant to become the configuration, so it is judged by itself and not as an override.
        scope = resolve_run_scope(
            replace(loaded, declared_rule_scope=None), size, clock, capabilities_of(config, models))
        if not scope.blocked:
            try:
                construct_rules(config=config.events, scope=scope, fps=fps or config.ingestion.target_fps)
            except (RuntimeError, ValueError) as exc:
                general.append(RuleProblem(code="engine_refuses", text=f"The engine refuses these settings: {exc}."))
    wishes = _request_problems(content, loaded, scope, moment)
    records = {item.rule_id: item for item in scope.records} if scope else {}
    touched = {item.rule for item in event_differences(
        AppConfig.model_validate(content.base_config).events, content.events) if item.rule} | {
        item.rule for item in content.requests}
    rules = []
    for rule in FORM:
        settings, record = getattr(config.events, rule.value), records.get(rule)
        problems = _engine_problems(scope, rule) if scope and settings.enabled else []
        state: State = "off" if not settings.enabled else _state(record) if record else "missing"
        if rule in wishes:
            problems += wishes[rule]
            state = "blocked"
        notes = []
        if rule is EventType.POSSIBLE_PHONE_USE and (
            settings.hysteresis_frames is not None or settings.debounce_gap_frames is not None
        ):
            notes.append("This configuration sets its breaks in pictures, so the seconds for breaks are not used.")
        if rule is EventType.INACTIVITY_CANDIDATE and settings.enabled and record and loaded.machine_telemetry:
            for target in record.targets:
                if target.readiness == "ready" and (text := _telemetry_problem(loaded, target.target_id, moment)[1]):
                    notes.append(text)
        names = {zone.id: zone.name for zone in loaded.zones.zones} if loaded.zones else {}
        names |= {profile.id: profile.name for profile in loaded.workstations}
        targets = [
            names.get(item.target_id, item.target_id) + (f" in {names.get(item.zone_id, item.zone_id)}" if item.zone_id else "")
            for item in (record.targets if record else ()) if item.readiness == "ready"]
        rules.append(RuleState(
            rule=rule, state=state, required=rule in config.events.required_rules, targets=tuple(targets),
            problems=tuple(problems), notes=tuple(notes)))
    blocked = any(item.state == "blocked" for item in rules) or any(
        item.code in {"kept_setting_changed", "engine_refuses"} for item in general)
    # The starting configuration may leave rules on that have nothing to watch. Only what the draft touches counts.
    missing = size is None or any(item.rule in touched and item.state == "missing" for item in rules) or any(
        item.code == "model_missing" for item in general)
    return CapabilitySummary(
        draft=revision.reference, draft_digest=revision.digest, config_hash=loaded.config_hash, checked_at=moment,
        state="blocked" if blocked else "missing" if missing else "ready", camera=camera, effective_fps=fps,
        models=tuple(models), rules=tuple(rules), problems=tuple(general),
    )


# ---------- In plain words ----------


def _time(seconds: float) -> str:
    return f"{seconds:g} second{'' if seconds == 1 else 's'}"


def _frames(frames: int, fps: float | None) -> str:
    text = f"{frames} picture{'' if frames == 1 else 's'} in a row"
    return f"{text} (about {frames / fps:.1f} s)" if fps else text


def _pause(seconds: float) -> str:
    return f" The same person gives no new one for {_time(seconds)} after it ended." if seconds else ""


def _names(names: Sequence[str], word: str) -> str:
    if len(names) == 1:
        return f'{word} "{names[0]}"'
    return f"one of {len(names)} {word}s ({', '.join(names)})" if names else f"a {word}"


def preview(loaded: LoadedConfig, summary: CapabilitySummary | None = None) -> dict[EventType, str]:
    """Say in plain words when each rule that is on would open an observation."""
    events, fps = loaded.config.events, summary.effective_fps if summary else None
    targets: Mapping[EventType, tuple[str, ...]] = {item.rule: item.targets for item in summary.rules} if summary else {}
    zones = [zone.name for zone in loaded.zones.zones if zone.enabled] if loaded.zones else []
    found: dict[EventType, str] = {}

    def places(rule: EventType, word: str) -> str:
        return _names(list(targets.get(rule, ())), word)

    entry, restricted, phone = events.zone_entry, events.restricted_zone_entry, events.possible_phone_use
    ppe, absence, still = events.possible_missing_ppe, events.unexpected_absence, events.inactivity_candidate
    if entry.enabled:
        found[EventType.ZONE_ENTRY] = (
            f"When a person stands in {places(EventType.ZONE_ENTRY, 'zone')} for {_frames(entry.debounce_frames, fps)}."
            + _pause(entry.cooldown_s))
    if restricted.enabled:
        found[EventType.RESTRICTED_ZONE_ENTRY] = (
            f"When a person stands in {places(EventType.RESTRICTED_ZONE_ENTRY, 'restricted zone')} for "
            f"{_frames(restricted.debounce_frames, fps)}." + _pause(restricted.cooldown_s))
    if phone.enabled:
        found[EventType.POSSIBLE_PHONE_USE] = (
            f"When a phone is seen near the visible wrist of a person for {_time(phone.persistence_s)}, anywhere in the "
            "picture." + _pause(phone.cooldown_s))
    if ppe.enabled:
        where = f"inside {_names(zones, 'zone')}" if ppe.zones_only else "anywhere in the picture"
        how = (f"clearly sees that a person {where} has no " if ppe.require_explicit_negative
               else f"does not find on a person {where} a ") + " or no ".join(ppe.required_items)
        found[EventType.POSSIBLE_MISSING_PPE] = (
            f"When the model {how} for {_time(ppe.persistence_s)}." + _pause(ppe.cooldown_s))
    if absence.enabled:
        found[EventType.UNEXPECTED_ABSENCE] = (
            f"When nobody is at {places(EventType.UNEXPECTED_ABSENCE, 'workstation')} for {_time(absence.threshold_s)} "
            "inside its planned hours.")
    if still.enabled:
        found[EventType.INACTIVITY_CANDIDATE] = (
            f"When a person at {places(EventType.INACTIVITY_CANDIDATE, 'workstation')} hardly moves for "
            f"{_time(still.threshold_s)}. Waiting for a machine does not count if its state is known."
            + _pause(still.cooldown_s))
    return found


def as_problems(summary: CapabilitySummary) -> tuple[Problem, ...]:
    """List everything in the way, general things first."""
    found = [Problem(item.code, item.text, item.fix) for item in summary.problems]
    return tuple(found + [Problem(item.code, item.text, item.fix, rule.rule) for rule in summary.rules for item in rule.problems])
