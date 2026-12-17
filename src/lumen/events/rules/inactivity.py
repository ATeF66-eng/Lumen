"""Inactivity-candidate rule.

Inactivity is disabled by default and scoped to a workstation profile. A candidate is emitted only
when a tracked person stays inside the station for the full window, their normalized centroid
speed stays below the configured threshold, and the profile does not declare a stationary task or
allowed waiting. The rule never treats stillness alone as evidence about work.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median

from lumen.config import InactivityConfig
from lumen.context.telemetry import MachineStateIndex
from lumen.context.zones import ZoneIndex
from lumen.events.lifecycle import EventKey, LifecyclePolicy, Observation
from lumen.events.runtime_coverage import RuleEvidence, TargetEvidence
from lumen.schemas import (
    WAIT_MACHINE_STATES,
    Detection,
    EventType,
    FrameResult,
    Keypoints,
    MachineStateRecord,
    WorkstationProfile,
)


@dataclass(frozen=True)
class _Sample:
    video_time_s: float
    center: tuple[float, float]
    height: float
    pose_visible: bool


class InactivityRule:
    """Observe low-movement person tracks inside eligible workstation zones."""

    rule_id = "inactivity_candidate"
    rule_version = "1.0"

    def __init__(
        self,
        config: InactivityConfig,
        zones: ZoneIndex,
        workstations: tuple[WorkstationProfile, ...] | list[WorkstationProfile],
        *,
        fps: float,
        machine_states: MachineStateIndex | None = None,
    ) -> None:
        """Store eligible profiles and optional KAI machine-state telemetry index."""
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._config = config
        self._zones = zones
        self._profiles = tuple(workstations)
        self._machine_states = machine_states
        self._policy = LifecyclePolicy(
            debounce_frames=1,
            hysteresis_frames=1,
            cooldown_s=config.cooldown_s,
        )
        # A missing detection should restart the window instead of bridging the gap: the speed
        # estimate would otherwise be based on samples that do not cover the full elapsed time.
        self._max_gap_s = 1.5 / fps
        self._samples: dict[tuple[int, str], deque[_Sample]] = {}
        self._coverage_pending: set[tuple[int, str]] = set()

    def observe(
        self, frame_result: FrameResult, *, evidence: RuleEvidence | None = None,
    ) -> list[Observation]:
        """Return inactivity observations for eligible stationary tracks in station zones."""
        if not self._config.enabled or not self._profiles:
            return []
        now_s = frame_result.video_time_s
        self._drop_stale(now_s)

        keypoints_by_track = {
            keypoints.track_id: keypoints
            for keypoints in frame_result.keypoints
            if keypoints.track_id is not None
        }
        observations: list[Observation] = []
        continuing: set[tuple[int, str]] = set()
        for person in frame_result.detections:
            if person.class_name != "person" or person.track_id is None:
                continue
            height = person.bbox[3] - person.bbox[1]
            if height <= 0.0:
                continue
            x1, y1, x2, y2 = person.bbox
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            foot = ((x1 + x2) / 2.0, y2)
            keypoints = keypoints_by_track.get(person.track_id)
            sample = _Sample(
                video_time_s=now_s,
                center=center,
                height=height,
                pose_visible=self._pose_visible(keypoints),
            )

            zone_ids = {zone.id for zone in self._zones.containing(*foot)}
            profiles = [
                profile
                for profile in self._profiles
                if self.applies_to(profile)
                and zone_ids.intersection(profile.zone_ids)
            ]
            if not profiles:
                self._drop_track(person.track_id)
                continue

            for profile in profiles:
                target = evidence.target(profile.id) if evidence is not None else None
                key = (person.track_id, profile.id)
                machine_record = (
                    self._machine_states.state_at(profile.id, frame_result.timestamp)
                    if self._machine_states is not None
                    else None
                )
                if machine_record is not None and machine_record.state in WAIT_MACHINE_STATES:
                    self._samples.pop((person.track_id, profile.id), None)
                    if target is not None:
                        target.count("wait_exclusions")
                        self._coverage_pending.discard(key)
                    continue
                if target is not None:
                    continuing.add(key)
                    target.count("subject_opportunities")
                    target.count("movement_samples")
                    target.count("pose_samples", int(sample.pose_visible))
                    if key not in self._samples:
                        self._coverage_pending.add(key)
                observation = self._observe_profile(
                    person,
                    profile,
                    sample,
                    now_s,
                    machine_record=machine_record,
                    coverage=target,
                )
                if observation is not None:
                    observations.append(observation)
        if evidence is not None:
            for key in self._coverage_pending - continuing:
                evidence.target(key[1]).count("input_gaps")
                self._coverage_pending.remove(key)
        return observations

    def finish_coverage(self, evidence: RuleEvidence) -> None:
        """Record windows still awaiting their first complete decision."""
        for _, station_id in self._coverage_pending:
            evidence.target(station_id).count("input_gaps")

    def _observe_profile(
        self,
        person: Detection,
        profile: WorkstationProfile,
        sample: _Sample,
        now_s: float,
        *,
        machine_record: MachineStateRecord | None = None,
        coverage: TargetEvidence | None = None,
    ) -> Observation | None:
        track_id = person.track_id
        if track_id is None:  # pragma: no cover - guarded by observe
            return None
        samples = self._samples.setdefault((track_id, profile.id), deque())
        if samples and sample.video_time_s - samples[-1].video_time_s > self._max_gap_s:
            samples.clear()
            if coverage is not None:
                coverage.count("movement_gaps")
                coverage.count("input_gaps")
                self._coverage_pending.add((track_id, profile.id))
        samples.append(sample)
        self._prune(samples, now_s)

        window = list(samples)
        if len(window) < 2:
            return None
        window_start = window[0].video_time_s
        window_end = window[-1].video_time_s
        duration = window_end - window_start
        if duration < self._config.threshold_s:
            return None
        pose_visible_samples = sum(1 for item in window if item.pose_visible)
        if self._config.require_pose and pose_visible_samples * 2 < len(window):
            if coverage is not None:
                coverage.decision(False)
            return None
        heights = [item.height for item in window if item.height > 0.0]
        if not heights:
            return None
        person_height = median(heights)
        if person_height <= 0.0:
            return None
        path_length = sum(
            math.hypot(
                current.center[0] - previous.center[0],
                current.center[1] - previous.center[1],
            )
            for previous, current in zip(window, window[1:], strict=False)
        )
        normalized_speed = path_length / person_height / duration
        if coverage is not None:
            coverage.count("decision_windows")
            coverage.decision()
            self._coverage_pending.discard((track_id, profile.id))
        if normalized_speed >= self._config.movement_threshold:
            return None

        params = {
            "workstation_id": profile.id,
            "workstation_name": profile.name,
            "threshold_s": self._config.threshold_s,
            "movement_threshold": self._config.movement_threshold,
            "observed_normalized_speed": round(normalized_speed, 6),
            "window_start_video_time_s": round(window_start, 3),
            "window_end_video_time_s": round(window_end, 3),
            "window_duration_s": round(duration, 3),
            "sample_count": len(window),
            "pose_visible_samples": pose_visible_samples,
            "require_pose": self._config.require_pose,
            "stationary_task": profile.stationary_task,
            "allowed_wait": profile.allowed_wait,
        }
        if machine_record is not None:
            params["machine_state"] = machine_record.state.value
            params["machine_state_source"] = machine_record.source

        return Observation(
            key=EventKey(
                rule_id=self.rule_id,
                workstation_id=profile.id,
                track_id=track_id,
            ),
            event_type=EventType.INACTIVITY_CANDIDATE,
            policy=self._policy,
            confidence=None,
            confidence_basis="not_applicable",
            params=params,
            context_label=(
                f"Person track {track_id} moved {normalized_speed:.4f} person-heights/s "
                f"over {duration:.2f}s at workstation {profile.name!r}."
            ),
            bbox=person.bbox,
            rule_version=self.rule_version,
        )

    @classmethod
    def applies_to(cls, profile: WorkstationProfile) -> bool:
        """Return whether the workstation permits inactivity observations."""
        if profile.stationary_task or profile.allowed_wait:
            return False
        override = profile.rule_overrides.get(cls.rule_id, {})
        return override.get("enabled", True) is not False

    @staticmethod
    def _pose_visible(keypoints: Keypoints | None) -> bool:
        return keypoints is not None and any(
            point.visibility > 0.0 for point in keypoints.points
        )

    def _drop_track(self, track_id: int) -> None:
        for key in [key for key in self._samples if key[0] == track_id]:
            del self._samples[key]

    def _prune(self, samples: deque[_Sample], now_s: float) -> None:
        cutoff = now_s - self._config.threshold_s
        while len(samples) >= 2 and samples[1].video_time_s < cutoff:
            samples.popleft()

    def _drop_stale(self, now_s: float) -> None:
        limit = max(self._config.threshold_s * 2.0, self._config.threshold_s + 1.0)
        stale = [
            key
            for key, samples in self._samples.items()
            if samples and now_s - samples[-1].video_time_s > limit
        ]
        for key in stale:
            del self._samples[key]
