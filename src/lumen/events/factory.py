"""Build the enabled rule set for one run."""

from __future__ import annotations

from collections.abc import Sequence

from lumen.config import EventsConfig
from lumen.context.telemetry import MachineStateIndex
from lumen.context.zones import ZoneIndex
from lumen.events.rules import (
    AbsenceRule,
    InactivityRule,
    MissingPpeRule,
    PhoneUseRule,
    RestrictedZoneEntryRule,
    Rule,
    ZoneEntryRule,
)
from lumen.schemas import WorkstationProfile, ZoneKind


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
    """Return rules that are enabled and have the context they need.

    Rules that cannot produce observations with the available backends are omitted so a run does
    not create empty evidence directories for them. The rules still perform their own defensive
    checks; this factory only handles run-level prerequisites.
    """
    rules: list[Rule] = []
    restricted_active = (
        zones is not None
        and config.restricted_zone_entry.enabled
        and any(zone.kind is ZoneKind.RESTRICTED for zone in zones.zones)
    )
    if (
        zones is not None
        and config.zone_entry.enabled
        and any(
            zone.emit_entry and (not restricted_active or zone.kind is not ZoneKind.RESTRICTED)
            for zone in zones.zones
        )
    ):
        rules.append(
            ZoneEntryRule(
                config.zone_entry,
                zones,
                include_restricted=not restricted_active,
            )
        )
    if restricted_active and zones is not None:
        rules.append(RestrictedZoneEntryRule(config.restricted_zone_entry, zones))

    if config.possible_phone_use.enabled and pose_enabled and phone_classes:
        rules.append(
            PhoneUseRule(
                config.possible_phone_use,
                fps=fps,
                phone_classes=phone_classes,
            )
        )

    enabled_zone_ids = {zone.id for zone in zones.zones} if zones is not None else set()

    def in_enabled_zone(profile: WorkstationProfile) -> bool:
        return bool(enabled_zone_ids.intersection(profile.zone_ids))

    absence_profiles = [
        profile
        for profile in workstations
        if profile.expected_occupancy and in_enabled_zone(profile)
    ]
    if zones is not None and absence_profiles and config.unexpected_absence.enabled:
        rules.append(
            AbsenceRule(config.unexpected_absence, zones, absence_profiles, fps=fps)
        )

    inactivity_profiles = [
        profile
        for profile in workstations
        if in_enabled_zone(profile)
        and not profile.stationary_task
        and not profile.allowed_wait
        and profile.rule_overrides.get("inactivity_candidate", {}).get("enabled", True)
        is not False
    ]
    if (
        zones is not None
        and inactivity_profiles
        and config.inactivity_candidate.enabled
        and (pose_enabled or not config.inactivity_candidate.require_pose)
    ):
        rules.append(
            InactivityRule(
                config.inactivity_candidate,
                zones,
                inactivity_profiles,
                fps=fps,
                machine_states=machine_states,
            )
        )
    if (
        config.possible_missing_ppe.enabled
        and ppe_enabled
        and (zones is not None or not config.possible_missing_ppe.zones_only)
    ):
        rules.append(
            MissingPpeRule(
                config.possible_missing_ppe,
                fps=fps,
                zones=zones,
            )
        )
    return rules
