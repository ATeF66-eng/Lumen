"""Build rules from resolved, ready targets."""

from __future__ import annotations

from collections.abc import Sequence

from lumen.config import EventsConfig
from lumen.context.telemetry import MachineStateIndex
from lumen.context.zones import ZoneIndex
from lumen.events.coverage import RuleCapabilities, RuleScope, resolve_rule_scope
from lumen.events.rules import (
    AbsenceRule,
    InactivityRule,
    MissingPpeRule,
    PhoneUseRule,
    RestrictedZoneEntryRule,
    Rule,
    ZoneEntryRule,
)
from lumen.perception.ppe import PPE_CLASSES
from lumen.schemas import EventType, WorkstationProfile


def _select_zones(zones: ZoneIndex | None, ids: set[str]) -> ZoneIndex:
    if zones is None or not ids:
        raise RuntimeError("ready safety rule has no resolved zones")
    selected = zones.select(ids)
    if len(selected.zones) != len(ids) or {zone.id for zone in selected.zones} != ids:
        raise RuntimeError("resolved safety rule zones are missing from the zone index")
    return selected


def _select_workstations(
    scope: RuleScope, ids: set[str]
) -> tuple[ZoneIndex, list[WorkstationProfile]]:
    profiles = [profile for profile in scope.workstations if profile.id in ids]
    if len(profiles) != len(ids) or {profile.id for profile in profiles} != ids:
        raise RuntimeError("resolved safety rule workstations are missing from the run")
    return _select_zones(
        scope.zones, {zone_id for p in profiles for zone_id in p.zone_ids}
    ), profiles


def construct_rules(
    *,
    config: EventsConfig,
    scope: RuleScope,
    fps: float,
    machine_states: MachineStateIndex | None = None,
) -> list[Rule]:
    """Construct exactly the rules and eligible targets accepted by preflight."""
    if scope.blocked:
        raise RuntimeError("cannot construct rules for a blocked safety scope")
    rules: list[Rule] = []
    ready = [record for record in scope.records if record.readiness == "ready"]
    for record in ready:
        targets = [target for target in record.targets if target.readiness == "ready"]
        ids = {target.target_id for target in targets}
        match record.rule_id:
            case EventType.ZONE_ENTRY:
                rules.append(ZoneEntryRule(config.zone_entry, _select_zones(scope.zones, ids)))
            case EventType.RESTRICTED_ZONE_ENTRY:
                rules.append(
                    RestrictedZoneEntryRule(
                        config.restricted_zone_entry, _select_zones(scope.zones, ids)
                    )
                )
            case EventType.POSSIBLE_PHONE_USE:
                if not scope.phone_classes:
                    raise RuntimeError("ready phone rule has no resolved classes")
                rules.append(
                    PhoneUseRule(
                        config.possible_phone_use, fps=fps, phone_classes=scope.phone_classes
                    )
                )
            case EventType.UNEXPECTED_ABSENCE:
                zones, profiles = _select_workstations(scope, ids)
                rules.append(AbsenceRule(config.unexpected_absence, zones, profiles, fps=fps))
            case EventType.INACTIVITY_CANDIDATE:
                zones, profiles = _select_workstations(scope, ids)
                rules.append(
                    InactivityRule(
                        config.inactivity_candidate,
                        zones,
                        profiles,
                        fps=fps,
                        machine_states=machine_states,
                    )
                )
            case EventType.POSSIBLE_MISSING_PPE:
                ppe = config.possible_missing_ppe
                items = [item for item in ppe.required_items if item in ids]
                if not items or set(items) != ids:
                    raise RuntimeError("ready PPE rule has inconsistent resolved items")
                ppe_zones = scope.zones
                if ppe.zones_only:
                    zone_ids = {target.zone_id for target in targets if target.zone_id is not None}
                    if {(t.target_id, t.zone_id) for t in targets} != {
                        (item, zone_id) for item in items for zone_id in zone_ids
                    }:
                        raise RuntimeError("ready PPE items do not share the resolved zone scope")
                    ppe_zones = _select_zones(scope.zones, zone_ids)
                rules.append(
                    MissingPpeRule(
                        ppe.model_copy(update={"required_items": items}), fps=fps, zones=ppe_zones
                    )
                )

    if [(r.rule_id, r.rule_version) for r in rules] != [
        (r.rule_id.value, r.rule_version) for r in ready
    ]:
        raise RuntimeError("constructed safety rules do not match the resolved inventory")
    return rules


def build_rules(
    *,
    config: EventsConfig,
    zones: ZoneIndex | None,
    workstations: Sequence[WorkstationProfile],
    fps: float,
    pose_enabled: bool,
    phone_classes: Sequence[str] = ("cell phone",),
    ppe_enabled: bool = False,
    machine_states: MachineStateIndex | None = None,
) -> list[Rule]:
    """Build rules from supplied capabilities for callers without a run envelope."""
    zone_list = zones.zones if zones else []
    camera_id = zone_list[0].camera_id if zone_list else "camera"
    scope = resolve_rule_scope(
        config=config,
        zones=zones,
        workstations=workstations,
        camera_id=camera_id,
        capabilities=RuleCapabilities(
            person=True,
            pose=pose_enabled,
            wrists=pose_enabled,
            phone_classes=tuple(phone_classes),
            ppe_classes=PPE_CLASSES if ppe_enabled else frozenset(),
        ),
    )
    return construct_rules(config=config, scope=scope, fps=fps, machine_states=machine_states)
