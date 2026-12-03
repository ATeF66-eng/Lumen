"""Possible-missing-PPE rule: flag tracked persons missing required helmet or safety vest.

Like all Lumen rules, this produces reviewable candidate events only; it never triggers machine
interlocks, penalties, or automated disciplinary decisions.
"""

from __future__ import annotations

from collections import defaultdict

from lumen.config import MissingPpeConfig
from lumen.context.zones import ZoneIndex, foot_point
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.events.rules.base import debounce_frames_for_seconds
from lumen.schemas import Detection, EventType, FrameResult


def _best_by_class(
    detections: list[Detection], min_confidence: float
) -> dict[str, Detection]:
    best: dict[str, Detection] = {}
    for det in detections:
        if det.confidence < min_confidence:
            continue
        prev = best.get(det.class_name)
        if prev is None or det.confidence > prev.confidence:
            best[det.class_name] = det
    return best


class MissingPpeRule:
    """Observe tracked persons missing required helmet or safety vest."""

    rule_id = "possible_missing_ppe"
    rule_version = "1.0"

    def __init__(
        self,
        config: MissingPpeConfig,
        *,
        fps: float,
        zones: ZoneIndex | None = None,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._config = config
        self._zones = zones
        self._policy = LifecyclePolicy(
            debounce_frames=debounce_frames_for_seconds(config.persistence_s, fps),
            hysteresis_frames=config.hysteresis_frames,
            cooldown_s=config.cooldown_s,
            debounce_gap_frames=config.debounce_gap_frames,
        )

    def observe(self, frame_result: FrameResult) -> list[Observation]:
        """Return one observation per tracked person missing any required PPE item."""
        if not self._config.enabled:
            return []
        if self._config.zones_only and self._zones is None:
            return []

        ppe_by_track: dict[int, list[Detection]] = defaultdict(list)
        persons: list[Detection] = []
        for detection in frame_result.detections:
            if detection.class_name == "person":
                if detection.track_id is not None:
                    persons.append(detection)
            elif detection.track_id is not None and detection.class_name in {
                "helmet",
                "no_helmet",
                "vest",
                "no_vest",
            }:
                ppe_by_track[detection.track_id].append(detection)

        observations: list[Observation] = []
        for person in persons:
            assert person.track_id is not None
            zone_ids: list[str] = []
            if self._zones is not None:
                fx, fy = foot_point(person.bbox)
                zone_ids = [z.id for z in self._zones.containing(fx, fy)]
                if self._config.zones_only and not zone_ids:
                    continue

            best = _best_by_class(ppe_by_track.get(person.track_id, []), self._config.min_confidence)
            missing_items: list[str] = []
            missing_confs: list[float] = []
            for item in self._config.required_items:
                pos = best.get(item)
                neg = best.get(f"no_{item}")
                if self._config.require_explicit_negative:
                    is_missing = neg is not None and (pos is None or neg.confidence >= pos.confidence)
                else:
                    is_missing = pos is None or (neg is not None and neg.confidence > pos.confidence)
                if is_missing:
                    missing_items.append(item)
                    if neg is not None:
                        missing_confs.append(neg.confidence)

            if not missing_items:
                continue

            conf = (
                sum(missing_confs) / len(missing_confs)
                if missing_confs
                else person.confidence
            )
            observed = {name: round(det.confidence, 4) for name, det in sorted(best.items())}
            missing_desc = ", ".join(missing_items)
            observations.append(
                Observation(
                    key=EventKey(rule_id=self.rule_id, track_id=person.track_id),
                    event_type=EventType.POSSIBLE_MISSING_PPE,
                    policy=self._policy,
                    confidence=conf,
                    confidence_basis=(
                        "mean_negative_ppe_confidence"
                        if missing_confs
                        else "person_detection_confidence_missing_ppe"
                    ),
                    params={
                        "missing_items": missing_items,
                        "required_items": list(self._config.required_items),
                        "require_explicit_negative": self._config.require_explicit_negative,
                        "observed_ppe": observed,
                        "zone_ids": zone_ids,
                    },
                    context_label=(
                        f"Person track {person.track_id} had possible missing PPE "
                        f"({missing_desc})."
                    ),
                    bbox=person.bbox,
                    rule_version=self.rule_version,
                )
            )
        return observations
