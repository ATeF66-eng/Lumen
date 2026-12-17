"""Unexpected-absence rule.

A workstation is a candidate for ``unexpected_absence`` when it is empty for longer than the
configured threshold during a wall-clock occupancy window declared by its profile. The rule never
invents a clock: without a trusted timestamp it emits nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from lumen.config import AbsenceConfig
from lumen.context.zones import ZoneIndex
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.events.rules.base import debounce_frames_for_seconds
from lumen.events.runtime_coverage import RuleEvidence
from lumen.schemas import (
    TRUSTED_TIMESTAMP_SOURCES,
    Detection,
    EventType,
    FrameResult,
    OccupancyWindow,
    WorkstationProfile,
)

_DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _minutes(value: str) -> int:
    parsed = time.fromisoformat(value)
    return parsed.hour * 60 + parsed.minute


def occupancy_window_active(window: OccupancyWindow, timestamp: datetime) -> bool:
    """Return whether ``timestamp`` falls inside a profile's weekly occupancy window."""
    local = timestamp.astimezone(ZoneInfo(window.timezone))
    if _DAY_NAMES[local.weekday()] not in window.days:
        return False
    minute_of_day = local.hour * 60 + local.minute
    return _minutes(window.start_time) <= minute_of_day < _minutes(window.end_time)


def person_in_zones(
    detection: Detection,
    zone_ids: set[str],
    zones: ZoneIndex,
) -> bool:
    """Return whether a person's foot point is inside any of the given enabled zones."""
    x1, _y1, x2, y2 = detection.bbox
    foot_x = (x1 + x2) / 2.0
    return any(zone.id in zone_ids for zone in zones.containing(foot_x, y2))


class AbsenceRule:
    """Observe empty workstations during expected occupancy windows."""

    rule_id = "unexpected_absence"
    rule_version = "1.0"

    def __init__(
        self,
        config: AbsenceConfig,
        zones: ZoneIndex,
        workstations: tuple[WorkstationProfile, ...] | list[WorkstationProfile],
        *,
        fps: float,
    ) -> None:
        """Keep only profiles with expected occupancy and at least one enabled zone."""
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._config = config
        self._zones = zones
        enabled_zone_ids = {zone.id for zone in zones.zones}
        self._profiles = tuple(
            profile
            for profile in workstations
            if profile.expected_occupancy
            and enabled_zone_ids.intersection(profile.zone_ids)
        )
        self._policy = LifecyclePolicy(
            debounce_frames=debounce_frames_for_seconds(config.threshold_s, fps),
            hysteresis_frames=1,
            cooldown_s=0.0,
        )
        self._coverage_minutes: dict[str, set[datetime]] = {}
        self._coverage_decision_minutes: dict[str, set[datetime]] = {}
        self._coverage_vacancy: dict[str, int] = {}
        self._coverage_anchor: datetime | None = None

    def observe(
        self, frame_result: FrameResult, *, evidence: RuleEvidence | None = None,
    ) -> list[Observation]:
        """Return one observation per expected-occupancy workstation that is empty."""
        if not self._config.enabled or not self._profiles:
            return []
        timestamp = frame_result.timestamp
        if timestamp is None or frame_result.timestamp_source not in TRUSTED_TIMESTAMP_SOURCES:
            if evidence is not None:
                for target in evidence.targets.values():
                    target.count("clock_gaps")
            return []

        persons = [
            detection
            for detection in frame_result.detections
            if detection.class_name == "person"
        ]
        clock_aligned = True
        if evidence is not None:
            anchor = timestamp - timedelta(seconds=frame_result.video_time_s)
            if self._coverage_anchor is None:
                self._coverage_anchor = anchor
            clock_aligned = anchor == self._coverage_anchor
        observations: list[Observation] = []
        for profile in self._profiles:
            target = evidence.target(profile.id) if evidence is not None else None
            if target is not None:
                target.count("trusted_clock_samples")
                if not clock_aligned:
                    target.count("clock_gaps")
            if not any(
                occupancy_window_active(window, timestamp)
                for window in profile.expected_occupancy
            ):
                self._coverage_vacancy.pop(profile.id, None)
                continue
            zone_ids = set(profile.zone_ids)
            occupied = any(person_in_zones(person, zone_ids, self._zones) for person in persons)
            if target is not None:
                target.count("scheduled_samples")
                target.count("untracked_persons", evidence.untracked)
                usable = clock_aligned and evidence.inference_valid and (occupied or not evidence.untracked)
                target.decision(usable)
                if not usable:
                    self._coverage_vacancy.pop(profile.id, None)
                else:
                    target.count("observations")
                    target.count("occupied_samples" if occupied else "vacant_samples")
                    minute = timestamp.replace(second=0, microsecond=0)
                    self._coverage_minutes.setdefault(profile.id, set()).add(minute)
                    streak = 0 if occupied else self._coverage_vacancy.get(profile.id, 0) + 1
                    self._coverage_vacancy[profile.id] = streak
                    if occupied or streak >= self._policy.debounce_frames:
                        target.count("decision_windows")
                        self._coverage_decision_minutes.setdefault(profile.id, set()).add(minute)
            if occupied:
                continue
            observations.append(
                Observation(
                    key=EventKey(rule_id=self.rule_id, workstation_id=profile.id),
                    event_type=EventType.UNEXPECTED_ABSENCE,
                    policy=self._policy,
                    confidence=None,
                    confidence_basis="not_applicable",
                    params={
                        "workstation_id": profile.id,
                        "workstation_name": profile.name,
                        "zone_ids": list(profile.zone_ids),
                        "threshold_s": self._config.threshold_s,
                        "debounce_frames": self._policy.debounce_frames,
                        "expected_occupancy": [
                            window.model_dump(mode="json")
                            for window in profile.expected_occupancy
                        ],
                    },
                    context_label=(
                        f"Workstation {profile.name!r} was empty during expected occupancy."
                    ),
                    bbox=None,
                    rule_version=self.rule_version,
                )
            )
        return observations

    def finish_coverage(
        self, evidence: RuleEvidence, start: datetime, end: datetime,
    ) -> None:
        """Check the declared interval for schedule segments skipped between samples.

        Occupancy schedules use local wall-clock minutes. Walking UTC minutes also handles
        repeated or skipped local time at DST transitions, using the rule's schedule predicate.
        """
        first_minute = start.astimezone(UTC).replace(second=0, microsecond=0)
        end = end.astimezone(UTC)
        for profile in self._profiles:
            target = evidence.target(profile.id)
            seen = self._coverage_minutes.get(profile.id, set())
            decisions = self._coverage_decision_minutes.get(profile.id, set())
            target.count("schedule_intervals", len(profile.expected_occupancy))
            minute = first_minute
            in_schedule = False
            segment_observed = False
            segment_decided = False
            while minute <= end:
                scheduled = any(
                    occupancy_window_active(window, minute) for window in profile.expected_occupancy
                )
                if scheduled:
                    if not in_schedule:
                        target.count("overlapping_schedule_intervals")
                        segment_observed = False
                        segment_decided = False
                    if minute in seen and not segment_observed:
                        target.count("observed_schedule_intervals")
                        segment_observed = True
                    if minute not in seen:
                        target.count("input_gaps")
                    segment_decided |= minute in decisions
                elif in_schedule and not segment_decided:
                    target.count("input_gaps")
                minute += timedelta(minutes=1)
                in_schedule = scheduled
            if not target.counts["overlapping_schedule_intervals"]:
                target.not_applicable = True
            elif in_schedule and not segment_decided:
                target.count("input_gaps")
