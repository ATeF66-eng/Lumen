"""Resolve the safety-rule inventory before any frame reaches perception."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from lumen.config import EventsConfig, LoadedConfig
from lumen.context.zones import ZoneError, ZoneIndex, zone_polygon
from lumen.events.rules import (
    AbsenceRule,
    InactivityRule,
    MissingPpeRule,
    PhoneUseRule,
    RestrictedZoneEntryRule,
    ZoneEntryRule,
)
from lumen.schemas import (
    TRUSTED_TIMESTAMP_SOURCES,
    CoverageReason,
    EventType,
    RuleCoverage,
    RuleTargetCoverage,
    RunRuleCoverage,
    TimestampSource,
    WorkstationProfile,
    Zone,
    ZoneKind,
    ZonesFile,
)

_RULE_TYPES = (
    ZoneEntryRule,
    RestrictedZoneEntryRule,
    PhoneUseRule,
    AbsenceRule,
    InactivityRule,
    MissingPpeRule,
)
ScopeType = Literal["camera", "zone", "workstation", "ppe_item"]
PpeItem = Literal["helmet", "vest"]


@dataclass(frozen=True)
class RuleCapabilities:
    """Configured capabilities, refined by backend metadata before processing."""

    person: bool
    pose: bool
    wrists: bool
    phone_classes: tuple[str, ...]
    ppe_classes: frozenset[str]
    track_ids: bool = True
    person_filter_supported: bool = True
    ppe_crop_usable: bool = True
    trusted_clock: bool = True


@dataclass(frozen=True)
class RuleScope:
    """Single inventory for both construction and manifest coverage."""

    records: tuple[RuleCoverage, ...]
    zones: ZoneIndex | None
    workstations: tuple[WorkstationProfile, ...]
    phone_classes: tuple[str, ...]
    blocked_details: tuple[str, ...]
    skipped_details: tuple[str, ...]

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_details)

    def coverage(self, loaded: LoadedConfig, native_size: tuple[int, int]) -> RunRuleCoverage:
        snapshot = loaded.declared_rule_scope
        context = {
            "effective_zones": loaded.zones.model_dump(mode="json") if loaded.zones else None,
            "effective_workstations": [p.model_dump(mode="json") for p in loaded.workstations],
            "declared_zones": snapshot.zones_json if snapshot else None,
            "declared_workstations": snapshot.workstations_json if snapshot else (),
            "declared_camera": snapshot.camera_id if snapshot else loaded.config.camera.id,
            "autofit_exclusions": loaded.autofit_excluded_zones_json,
            "native_size": native_size,
        }
        return RunRuleCoverage(
            schema_version="1.0",
            outcome="blocked" if self.blocked else "unknown",
            termination_reason="coverage_blocked" if self.blocked else None,
            config_hash=loaded.config_hash,
            profile_id=loaded.path.name,
            context_hash=hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest(),
            rules=list(self.records),
        )


class RuleCoverageBlocked(RuntimeError):
    """A valid run attempt stopped by required-rule preflight."""

    def __init__(self, run_id: str, coverage: RunRuleCoverage, details: tuple[str, ...]) -> None:
        self.run_id = run_id
        self.coverage = coverage
        super().__init__(f"Run {run_id} blocked by safety preflight. " + "; ".join(details))


@dataclass(frozen=True)
class _Issue:
    code: CoverageReason
    detail: str


@dataclass(frozen=True)
class _Target:
    scope: ScopeType
    id: str
    issue: _Issue | None = None
    zone_id: str | None = None

    def describe(self, rule_id: EventType) -> str:
        assert self.issue is not None
        zone = f" in zone {self.zone_id!r}" if self.zone_id else ""
        return f"{rule_id.value}, {self.scope} {self.id!r}{zone} [{self.issue.code}] {self.issue.detail}"

    def record(self, required: bool, disabled: bool) -> RuleTargetCoverage:
        issue = _Issue("disabled_by_config", "rule disabled") if disabled else self.issue
        blocked = required and issue is not None and issue.code != "no_applicable_opportunities"
        return RuleTargetCoverage(
            scope=self.scope,
            target_id=self.id,
            zone_id=self.zone_id,
            readiness="blocked" if blocked else "skipped" if issue else "ready",
            evaluation="not_started",
            reason_codes=[issue.code] if issue else [],
        )


def _entry_targets(rule_id: EventType, events: EventsConfig, zones: Sequence[Zone]) -> set[str]:
    if rule_id is EventType.RESTRICTED_ZONE_ENTRY:
        return {zone.id for zone in zones if zone.kind is ZoneKind.RESTRICTED}
    return {
        zone.id
        for zone in zones
        if zone.emit_entry
        and (zone.kind is not ZoneKind.RESTRICTED or not events.restricted_zone_entry.enabled)
    }


def _zone_issue(
    zone_id: str,
    configured: Mapping[str, Zone],
    usable: set[str],
    rejected_geometry: Mapping[str, str],
) -> _Issue | None:
    if zone_id in usable:
        return None
    if zone_id in rejected_geometry:
        return _Issue("unsupported_target", rejected_geometry[zone_id])
    if zone_id in configured and not configured[zone_id].enabled:
        return _Issue("missing_context", f"zone {zone_id!r} is disabled")
    return _Issue("missing_context", f"zone {zone_id!r} is absent or no longer applies")


def _station_issue(
    rule_id: EventType,
    old: WorkstationProfile | None,
    current: WorkstationProfile | None,
    camera_id: str,
    configured: Mapping[str, Zone],
    usable: set[str],
    rejected_geometry: Mapping[str, str],
) -> _Issue | None:
    if rule_id is EventType.INACTIVITY_CANDIDATE and (old or current) is not None:
        original = old if old is not None else current
        assert original is not None
        if not InactivityRule.applies_to(original) and (
            current is None or not InactivityRule.applies_to(current)
        ):
            return _Issue("no_applicable_opportunities", "workstation excludes inactivity")
    if current is None:
        # Give the geometry reason when auto-fit also removed the linked workstation.
        for zone_id in old.zone_ids if old else ():
            if zone_id in rejected_geometry:
                return _Issue("unsupported_target", rejected_geometry[zone_id])
        return _Issue("missing_context", "workstation was removed")
    if current.camera_id != camera_id:
        return _Issue("unsupported_target", "workstation is bound to a different camera")
    for zone_id in sorted(set(current.zone_ids) | (set(old.zone_ids) if old else set())):
        issue = _zone_issue(zone_id, configured, usable, rejected_geometry)
        if issue is not None:
            return issue
        if zone_id not in current.zone_ids:
            return _Issue("missing_context", f"workstation no longer links zone {zone_id!r}")
    if rule_id is EventType.UNEXPECTED_ABSENCE and not current.expected_occupancy:
        return _Issue("missing_context", "workstation has no occupancy schedule")
    if rule_id is EventType.INACTIVITY_CANDIDATE and not InactivityRule.applies_to(current):
        return _Issue("missing_context", "workstation no longer enables inactivity")
    return None


def _ppe_pairs(events: EventsConfig, zones: Sequence[Zone]) -> set[tuple[PpeItem, str | None]]:
    config = events.possible_missing_ppe
    zone_ids = [zone.id for zone in zones] if config.zones_only else []
    return {(item, zone_id) for item in config.required_items for zone_id in zone_ids or [None]}


def ppe_item_classes(item: PpeItem, explicit_negative: bool) -> frozenset[str]:
    """Return the model vocabulary needed for the configured PPE evidence policy."""
    return frozenset({item, f"no_{item}"} if explicit_negative else {item})


def _ppe_targets(
    config: EventsConfig,
    declared: EventsConfig,
    zones: Sequence[Zone],
    declared_zones: Sequence[Zone],
    usable: set[str],
    rejected_geometry: Mapping[str, str],
    capabilities: RuleCapabilities,
) -> list[_Target]:
    effective = _ppe_pairs(config, zones)
    intended = effective | (
        _ppe_pairs(declared, declared_zones) if declared.possible_missing_ppe.enabled else set()
    )
    # A profile without any declared zone can acquire real targets through an override.
    intended = {
        (item, zone_id)
        for item, zone_id in intended
        if (
            zone_id is not None
            or not declared.possible_missing_ppe.zones_only
            or not any(pair[0] == item and pair[1] for pair in effective)
        )
    }
    configured = {zone.id: zone for zone in zones}
    policy = config.possible_missing_ppe
    targets = []
    for item, zone_id in sorted(intended, key=lambda pair: (pair[0], pair[1] or "")):
        issue = _zone_issue(zone_id, configured, usable, rejected_geometry) if zone_id else None
        if issue is None and (
            (item, zone_id) not in effective or (policy.zones_only and not zone_id)
        ):
            issue = _Issue("missing_context", "PPE item or applicable zone is absent")
        if issue is None and not capabilities.ppe_crop_usable:
            issue = _Issue("unsupported_target", "PPE minimum crop height exceeds source height")
        if issue is None:
            missing = (
                ppe_item_classes(item, policy.require_explicit_negative) - capabilities.ppe_classes
            )
            if missing:
                issue = _Issue(
                    "missing_backend", f"PPE stage lacks classes {', '.join(sorted(missing))}"
                )
        targets.append(_Target("ppe_item", item, issue, zone_id))
    return targets


def _common_issues(config: EventsConfig, caps: RuleCapabilities) -> dict[EventType, _Issue]:
    issues = {}
    if not caps.person:
        issues.update(
            (rule, _Issue("missing_backend", "detector cannot supply person observations"))
            for rule in EventType
        )
    elif not caps.person_filter_supported:
        issues.update(
            (rule, _Issue("missing_backend", "pose cannot support configured person verification"))
            for rule in EventType
        )
    elif not caps.track_ids:
        issues.update(
            (rule, _Issue("missing_backend", "tracker cannot supply person track IDs"))
            for rule in EventType
            if rule is not EventType.UNEXPECTED_ABSENCE
        )
    if not (caps.pose and caps.wrists):
        issues[EventType.POSSIBLE_PHONE_USE] = _Issue(
            "missing_backend", "pose cannot supply visible wrist observations"
        )
    elif not caps.phone_classes:
        issues[EventType.POSSIBLE_PHONE_USE] = _Issue(
            "missing_backend", "phone stage cannot supply a configured phone class"
        )
    if not caps.trusted_clock:
        issues[EventType.UNEXPECTED_ABSENCE] = _Issue(
            "untrusted_clock", "set a recording start time or supply trusted container time"
        )
    if config.inactivity_candidate.require_pose and not caps.pose:
        issues[EventType.INACTIVITY_CANDIDATE] = _Issue(
            "missing_backend", "inactivity requires visible pose observations"
        )
    elif config.inactivity_candidate.movement_threshold == 0:
        issues[EventType.INACTIVITY_CANDIDATE] = _Issue(
            "unsupported_target", "movement_threshold must be positive for inactivity"
        )
    return issues


def resolve_rule_scope(
    *,
    config: EventsConfig,
    zones: ZoneIndex | None,
    workstations: Sequence[WorkstationProfile],
    capabilities: RuleCapabilities,
    camera_id: str,
    configured_zones: Sequence[Zone] | None = None,
    declared: EventsConfig | None = None,
    declared_zones: Sequence[Zone] | None = None,
    declared_stations: Sequence[WorkstationProfile] | None = None,
    rejected_geometry: Mapping[str, str] | None = None,
    replaced_geometry: Mapping[str, str] | None = None,
) -> RuleScope:
    """Resolve target dispositions using the same eligibility for every caller."""
    usable = {zone.id for zone in zones.zones} if zones is not None else set()
    context_zones = (
        configured_zones if configured_zones is not None else zones.zones if zones else ()
    )
    original_zones = declared_zones if declared_zones is not None else context_zones
    configured = {zone.id: zone for zone in context_zones}
    stations = {p.id: p for p in workstations}
    original_stations = (
        {p.id: p for p in declared_stations} if declared_stations is not None else stations
    )
    declared = declared or config
    rejected_geometry = dict(rejected_geometry or {})
    required_geometry_issues = {**rejected_geometry, **(replaced_geometry or {})}
    required_rules = set(config.required_rules) | set(declared.required_rules)
    common_issues = _common_issues(config, capabilities)
    records = []
    blockers = []
    skips = []

    for rule_type in _RULE_TYPES:
        rule_id = EventType(rule_type.rule_id)
        required = rule_id in required_rules
        enabled = getattr(config, rule_id.value).enabled
        original_enabled = getattr(declared, rule_id.value).enabled
        geometry_issues = required_geometry_issues if required else rejected_geometry
        rule_zones = usable - geometry_issues.keys()
        targets: list[_Target]
        if rule_id in {EventType.ZONE_ENTRY, EventType.RESTRICTED_ZONE_ENTRY}:
            eligible = _entry_targets(rule_id, config, context_zones)
            intended = eligible | (
                _entry_targets(rule_id, declared, original_zones) if original_enabled else set()
            )
            targets = [
                _Target(
                    "zone",
                    zone_id,
                    _zone_issue(zone_id, configured, rule_zones & eligible, geometry_issues),
                )
                for zone_id in sorted(intended)
            ]
        elif rule_id in {EventType.UNEXPECTED_ABSENCE, EventType.INACTIVITY_CANDIDATE}:
            targets = [
                _Target(
                    "workstation",
                    station_id,
                    _station_issue(
                        rule_id,
                        original_stations.get(station_id),
                        stations.get(station_id),
                        camera_id,
                        configured,
                        rule_zones,
                        geometry_issues,
                    ),
                )
                for station_id in sorted(
                    stations.keys() | (original_stations.keys() if original_enabled else set())
                )
            ]
        elif rule_id is EventType.POSSIBLE_MISSING_PPE:
            targets = _ppe_targets(
                config,
                declared,
                context_zones,
                original_zones,
                rule_zones,
                geometry_issues,
                capabilities,
            )
        else:
            targets = [_Target("camera", camera_id)]

        if not targets:
            targets = [
                _Target("camera", camera_id, _Issue("missing_context", "no applicable targets"))
            ]
        disabled = not enabled and not required
        global_issue = (
            _Issue("unsupported_target", "required rule was disabled by an override")
            if not enabled and required
            else common_issues.get(rule_id)
        )
        if global_issue is not None:
            targets = [_Target(t.scope, t.id, t.issue or global_issue, t.zone_id) for t in targets]

        target_records = [target.record(required, disabled) for target in targets]
        has_ready = any(t.readiness == "ready" for t in target_records)
        blocked = required and (
            not has_ready or any(t.readiness == "blocked" for t in target_records)
        )
        reasons = list(dict.fromkeys(code for t in target_records for code in t.reason_codes))
        records.append(
            RuleCoverage(
                rule_id=rule_id,
                rule_version=rule_type.rule_version,
                intent="required" if required else "disabled" if disabled else "optional",
                readiness="blocked" if blocked else "ready" if has_ready else "skipped",
                evaluation="not_started",
                reason_codes=reasons,
                targets=target_records,
            )
        )
        for target, record in zip(targets, target_records, strict=True):
            if target.issue is None or disabled:
                continue
            if blocked and (record.readiness == "blocked" or not has_ready):
                blockers.append(target.describe(rule_id))
            elif record.readiness == "skipped":
                skips.append(target.describe(rule_id))
    return RuleScope(
        tuple(records),
        zones,
        tuple(workstations),
        capabilities.phone_classes,
        tuple(blockers),
        tuple(skips),
    )


def resolve_run_scope(
    loaded: LoadedConfig,
    native_size: tuple[int, int],
    timestamp_source: TimestampSource,
    capabilities: RuleCapabilities,
) -> RuleScope:
    """Validate native geometry and resolve declared and effective run context."""
    camera_id = loaded.config.camera.id
    zones = loaded.zones
    snapshot = loaded.declared_rule_scope
    original_zones = (
        ZonesFile.model_validate_json(snapshot.zones_json).zones
        if snapshot and snapshot.zones_json
        else ()
    )
    originals = {zone.id: zone for zone in original_zones}
    excluded = (
        ZonesFile.model_validate_json(loaded.autofit_excluded_zones_json)
        if loaded.autofit_excluded_zones_json
        else None
    )
    rejected_geometry: dict[str, str] = {}
    replaced_geometry: dict[str, str] = {}
    valid_zones: list[Zone] = []
    for zone_file in (zones, excluded):
        if zone_file is None:
            continue
        for zone in zone_file.zones:
            if zone_file.camera_id != camera_id or zone.camera_id != camera_id:
                rejected_geometry[zone.id] = "zone is bound to a different camera"
            elif zone_file.resolution != native_size or zone.resolution != native_size:
                rejected_geometry[zone.id] = (
                    f"zone resolution {zone.resolution[0]}x{zone.resolution[1]} does not match "
                    f"native video {native_size[0]}x{native_size[1]}"
                )
            elif zone_file is zones and zone.enabled:
                try:
                    if not all(
                        0 <= x <= native_size[0] and 0 <= y <= native_size[1]
                        for x, y in zone.polygon
                    ):
                        rejected_geometry[zone.id] = "polygon lies outside native video bounds"
                        continue
                    polygon = zone_polygon(zone)
                    original = originals.get(zone.id)
                    if original is not None and (
                        original.resolution != zone.resolution
                        or (
                            original.polygon != zone.polygon
                            and not zone_polygon(original).equals(polygon)
                        )
                    ):
                        replaced_geometry[zone.id] = (
                            "replacement does not preserve the declared polygon"
                        )
                    valid_zones.append(zone)
                except ZoneError as exc:
                    rejected_geometry[zone.id] = str(exc)

    index = (
        ZoneIndex(zones.model_copy(update={"zones": valid_zones}))
        if zones and valid_zones
        else None
    )
    context = zones or excluded
    return resolve_rule_scope(
        config=loaded.config.events,
        zones=index,
        workstations=loaded.workstations,
        capabilities=replace(
            capabilities,
            trusted_clock=timestamp_source in TRUSTED_TIMESTAMP_SOURCES,
            ppe_crop_usable=loaded.config.perception.ppe.min_person_height_px <= native_size[1],
        ),
        camera_id=camera_id,
        configured_zones=context.zones if context else (),
        declared=EventsConfig.model_validate_json(snapshot.events_json) if snapshot else None,
        declared_zones=original_zones if snapshot else None,
        declared_stations=(
            tuple(WorkstationProfile.model_validate_json(p) for p in snapshot.workstations_json)
            if snapshot
            else None
        ),
        rejected_geometry=rejected_geometry,
        replaced_geometry=replaced_geometry,
    )
