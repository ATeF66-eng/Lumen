"""Zone-entry rules: report person tracks whose foot point is inside configured zones."""

from __future__ import annotations

from collections.abc import Callable

from lumen.config import RestrictedZoneEntryConfig, ZoneEntryConfig
from lumen.context.zones import ZoneIndex, foot_point
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.schemas import EventType, FrameResult, Zone, ZoneKind


def observe_zone_entries(
    *,
    frame_result: FrameResult,
    zones: ZoneIndex,
    rule_id: str,
    rule_version: str,
    event_type: EventType,
    policy: LifecyclePolicy,
    zone_predicate: Callable[[Zone], bool],
    context_formatter: Callable[[int, Zone], str],
) -> list[Observation]:
    """Build zone-entry observations for tracked persons matching ``zone_predicate``."""
    observations: list[Observation] = []
    for detection in frame_result.detections:
        if detection.class_name != "person" or detection.track_id is None:
            continue
        foot_x, foot_y = foot_point(detection.bbox)
        for zone in zones.containing(foot_x, foot_y):
            if not zone_predicate(zone):
                continue
            observations.append(
                Observation(
                    key=EventKey(
                        rule_id=rule_id,
                        zone_id=zone.id,
                        track_id=detection.track_id,
                    ),
                    event_type=event_type,
                    policy=policy,
                    confidence=detection.confidence,
                    confidence_basis="mean_person_detection_confidence",
                    params={
                        "zone_id": zone.id,
                        "zone_name": zone.name,
                        "zone_kind": zone.kind.value,
                    },
                    context_label=context_formatter(detection.track_id, zone),
                    bbox=detection.bbox,
                    rule_version=rule_version,
                )
            )
    return observations


class ZoneEntryRule:
    """Observe person tracks inside static entry-emitting zones.

    The rule reports observations only. Debounce, hysteresis, cooldown, merging, and event export
    belong to :class:`lumen.events.lifecycle.EventEngine`.
    """

    rule_id = "zone_entry"
    rule_version = "1.0"

    def __init__(
        self,
        config: ZoneEntryConfig,
        zones: ZoneIndex,
        *,
        include_restricted: bool = True,
    ) -> None:
        """Store effective rule parameters and the prepared zone index."""
        self._config = config
        self._zones = zones
        self._include_restricted = include_restricted
        self._policy = LifecyclePolicy(
            debounce_frames=config.debounce_frames,
            hysteresis_frames=config.hysteresis_frames,
            cooldown_s=config.cooldown_s,
        )

    def _matches_zone(self, zone: Zone) -> bool:
        return zone.emit_entry and (
            self._include_restricted or zone.kind is not ZoneKind.RESTRICTED
        )

    def observe(self, frame_result: FrameResult) -> list[Observation]:
        """Return one observation per person track inside each entry-emitting zone."""
        if not self._config.enabled:
            return []
        return observe_zone_entries(
            frame_result=frame_result,
            zones=self._zones,
            rule_id=self.rule_id,
            rule_version=self.rule_version,
            event_type=EventType.ZONE_ENTRY,
            policy=self._policy,
            zone_predicate=self._matches_zone,
            context_formatter=lambda track_id, zone: (
                f"Person track {track_id} was observed with the foot point "
                f"inside zone {zone.name!r} (zone_id={zone.id})."
            ),
        )


class RestrictedZoneEntryRule:
    """Observe person tracks entering zones with ``kind: restricted``.

    This emits reviewable candidate alerts only and never triggers automated machine control
    or safety-rated interlocks.
    """

    rule_id = "restricted_zone_entry"
    rule_version = "1.0"

    def __init__(self, config: RestrictedZoneEntryConfig, zones: ZoneIndex) -> None:
        """Store restricted-zone rule parameters and the prepared zone index."""
        self._config = config
        self._zones = zones
        self._policy = LifecyclePolicy(
            debounce_frames=config.debounce_frames,
            hysteresis_frames=config.hysteresis_frames,
            cooldown_s=config.cooldown_s,
        )

    def observe(self, frame_result: FrameResult) -> list[Observation]:
        """Return one observation per person track inside each enabled restricted zone."""
        if not self._config.enabled:
            return []
        return observe_zone_entries(
            frame_result=frame_result,
            zones=self._zones,
            rule_id=self.rule_id,
            rule_version=self.rule_version,
            event_type=EventType.RESTRICTED_ZONE_ENTRY,
            policy=self._policy,
            zone_predicate=lambda zone: zone.kind is ZoneKind.RESTRICTED,
            context_formatter=lambda track_id, zone: (
                f"Person track {track_id} was observed with the foot point inside restricted zone "
                f"{zone.name!r} (zone_id={zone.id}). Reviewable candidate only; never triggers "
                f"automated machine control."
            ),
        )
