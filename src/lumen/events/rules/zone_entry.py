"""Zone-entry rule: report person tracks whose foot point is inside a configured zone."""

from __future__ import annotations

from lumen.config import ZoneEntryConfig
from lumen.context.zones import ZoneIndex
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.schemas import EventType, FrameResult


class ZoneEntryRule:
    """Observe person tracks inside static zones.

    The rule reports observations only. Debounce, hysteresis, cooldown, merging, and event export
    belong to :class:`lumen.events.lifecycle.EventEngine`.
    """

    rule_id = "zone_entry"
    rule_version = "1.0"

    def __init__(self, config: ZoneEntryConfig, zones: ZoneIndex) -> None:
        """Store effective rule parameters and the prepared zone index."""
        self._config = config
        self._zones = zones
        self._policy = LifecyclePolicy(
            debounce_frames=config.debounce_frames,
            hysteresis_frames=config.hysteresis_frames,
            cooldown_s=config.cooldown_s,
        )

    def observe(self, frame_result: FrameResult) -> list[Observation]:
        """Return one observation per person track inside each entry-emitting zone."""
        if not self._config.enabled:
            return []

        observations: list[Observation] = []
        for detection in frame_result.detections:
            if detection.class_name != "person" or detection.track_id is None:
                continue
            x1, y1, x2, y2 = detection.bbox
            foot_x = (x1 + x2) / 2.0
            foot_y = y2
            for zone in self._zones.containing(foot_x, foot_y):
                if not zone.emit_entry:
                    continue
                observations.append(
                    Observation(
                        key=EventKey(
                            rule_id=self.rule_id,
                            zone_id=zone.id,
                            track_id=detection.track_id,
                        ),
                        event_type=EventType.ZONE_ENTRY,
                        policy=self._policy,
                        confidence=detection.confidence,
                        confidence_basis="mean_person_detection_confidence",
                        params={
                            "zone_id": zone.id,
                            "zone_name": zone.name,
                            "zone_kind": zone.kind.value,
                        },
                        context_label=(
                            f"Person track {detection.track_id} was observed with the foot point "
                            f"inside zone {zone.name!r} (zone_id={zone.id})."
                        ),
                        bbox=detection.bbox,
                        rule_version=self.rule_version,
                    )
                )
        return observations
