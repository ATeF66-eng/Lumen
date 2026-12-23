"""Generic event lifecycle: debounce, hysteresis, cooldown, merge, and export.

Rules report per-frame observations. The engine owns lifecycle state and produces reviewable
candidate events. It never decides intent, identity, or productivity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from lumen.ingestion.camera import TimestampMapper
from lumen.schemas import (
    Event,
    EventEvidence,
    EventStatus,
    EventType,
    ModelInfo,
    ReviewStatus,
    utcnow,
)

# The longest time one live sample may stand for, so a camera stall is not counted as observed.
_MAX_SAMPLE_S = 0.25


@dataclass(frozen=True)
class EventKey:
    """Identity of one event stream. Track ids are temporary and per-camera."""

    rule_id: str
    zone_id: str | None = None
    track_id: int | None = None
    workstation_id: str | None = None


@dataclass(frozen=True)
class LifecyclePolicy:
    """Effective lifecycle thresholds for one observation stream."""

    debounce_frames: int = 3
    hysteresis_frames: int = 3
    cooldown_s: float = 10.0
    debounce_gap_frames: int = 0


@dataclass(frozen=True)
class Observation:
    """One rule's observation for one frame."""

    key: EventKey
    event_type: EventType
    policy: LifecyclePolicy
    confidence: float | None = None
    confidence_basis: str = "not_applicable"
    params: dict[str, Any] = field(default_factory=dict)
    context_label: str = "observation"
    bbox: tuple[float, float, float, float] | None = None
    rule_version: str = "1.0"


@dataclass(frozen=True)
class OpenedEvent:
    """A newly opened event, used to start an evidence clip."""

    event_id: str
    key: EventKey
    event_type: EventType
    start_video_time_s: float
    bbox: tuple[float, float, float, float] | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EngineUpdate:
    """Events opened, observed, or closed during one frame."""

    opened: tuple[OpenedEvent, ...] = ()
    active: tuple[str, ...] = ()
    closed: tuple[Event, ...] = ()


@dataclass
class _OpenEvent:
    event_id: str
    start_video_time_s: float
    last_active_video_time_s: float
    active_frames: int
    confidence_sum: float
    confidence_count: int
    bbox: tuple[float, float, float, float] | None


@dataclass
class _State:
    key: EventKey
    event_type: EventType
    policy: LifecyclePolicy
    rule_version: str
    confidence_basis: str
    params: dict[str, Any]
    context_label: str
    active_streak: float = 0
    streak_frames: int = 0
    streak_start_video_time_s: float | None = None
    streak_confidence_sum: float = 0.0
    streak_confidence_count: int = 0
    streak_bbox: tuple[float, float, float, float] | None = None
    streak_inactive_frames: float = 0
    inactive_streak: float = 0
    cooldown_until_s: float | None = None
    open_event: _OpenEvent | None = None

    def refresh(self, observation: Observation) -> None:
        """Keep the latest rule metadata for a key."""
        self.event_type = observation.event_type
        self.policy = observation.policy
        self.rule_version = observation.rule_version
        self.confidence_basis = observation.confidence_basis
        self.params = dict(observation.params)
        self.context_label = observation.context_label

    def reset_streak(self) -> None:
        """Clear an in-progress debounce streak."""
        self.active_streak = 0
        self.streak_frames = 0
        self.streak_start_video_time_s = None
        self.streak_confidence_sum = 0.0
        self.streak_confidence_count = 0
        self.streak_bbox = None
        self.streak_inactive_frames = 0


class EventEngine:
    """Own the candidate event lifecycle for one run."""

    def __init__(
        self,
        *,
        run_id: str,
        camera_id: str,
        timestamp_mapper: TimestampMapper,
        models: list[ModelInfo] | None = None,
        live_fps: float | None = None,
    ) -> None:
        """Create an engine bound to one run's provenance.

        Policies count frames at the configured rate. Live sampling slows down under load, so
        ``live_fps`` weighs each sample by the time since the previous one. At exactly the
        configured rate every sample still counts as one frame.
        """
        self._live_fps = live_fps
        self._last_update_s: float | None = None
        self._run_id = run_id
        self._camera_id = camera_id
        self._mapper = timestamp_mapper
        self._models = list(models or [])
        self._states: dict[EventKey, _State] = {}
        self._event_sequence = 0

    def update(self, observations: list[Observation], video_time_s: float) -> EngineUpdate:
        """Consume one frame of observations and return opened/closed events."""
        step = self._frame_step(video_time_s)
        active = {observation.key: observation for observation in observations}
        opened: list[OpenedEvent] = []
        active_event_ids: list[str] = []
        closed: list[Event] = []

        for key, observation in active.items():
            state = self._states.get(key)
            if state is None:
                state = _State(
                    key=key,
                    event_type=observation.event_type,
                    policy=observation.policy,
                    rule_version=observation.rule_version,
                    confidence_basis=observation.confidence_basis,
                    params=dict(observation.params),
                    context_label=observation.context_label,
                )
                self._states[key] = state
            else:
                state.refresh(observation)

            state.inactive_streak = 0
            state.streak_inactive_frames = 0
            if state.open_event is not None:
                self._extend_open(state, video_time_s, observation)
                active_event_ids.append(state.open_event.event_id)
                continue

            if state.cooldown_until_s is not None:
                if video_time_s < state.cooldown_until_s:
                    state.reset_streak()
                    continue
                state.cooldown_until_s = None

            if state.active_streak == 0:
                state.streak_start_video_time_s = video_time_s
            # The first sample of a streak covers no elapsed time yet.
            state.active_streak += step if state.active_streak else 1
            state.streak_frames += 1
            if observation.confidence is not None:
                state.streak_confidence_sum += observation.confidence
                state.streak_confidence_count += 1
            if observation.bbox is not None:
                state.streak_bbox = observation.bbox

            if state.active_streak + 1e-6 >= state.policy.debounce_frames:
                start = state.streak_start_video_time_s
                if start is None:
                    start = video_time_s
                open_event = _OpenEvent(
                    event_id=self._next_event_id(),
                    start_video_time_s=start,
                    last_active_video_time_s=video_time_s,
                    active_frames=state.streak_frames,
                    confidence_sum=state.streak_confidence_sum,
                    confidence_count=state.streak_confidence_count,
                    bbox=state.streak_bbox,
                )
                state.open_event = open_event
                state.reset_streak()
                active_event_ids.append(open_event.event_id)
                opened.append(
                    OpenedEvent(
                        event_id=open_event.event_id,
                        key=key,
                        event_type=observation.event_type,
                        start_video_time_s=open_event.start_video_time_s,
                        bbox=open_event.bbox,
                        params=dict(observation.params),
                    )
                )

        for key, state in list(self._states.items()):
            if key in active:
                continue
            if state.open_event is not None:
                state.inactive_streak += step
                if state.inactive_streak + 1e-6 >= state.policy.hysteresis_frames:
                    closed.append(self._close(state, EventStatus.CLOSED))
                    state.open_event = None
                    state.inactive_streak = 0
                    state.cooldown_until_s = video_time_s + state.policy.cooldown_s
                    state.reset_streak()
                continue

            if (
                state.active_streak > 0
                and state.streak_inactive_frames + 1e-6 < state.policy.debounce_gap_frames
            ):
                state.streak_inactive_frames += step
            else:
                state.reset_streak()
            if state.cooldown_until_s is not None and video_time_s >= state.cooldown_until_s:
                state.cooldown_until_s = None
            if (
                state.open_event is None
                and state.active_streak == 0
                and state.cooldown_until_s is None
            ):
                del self._states[key]

        return EngineUpdate(
            opened=tuple(opened),
            active=tuple(active_event_ids),
            closed=tuple(closed),
        )

    def open_alerts(self) -> dict[int, frozenset[EventType]]:
        """Return the open event types of each tracked person."""
        alerts: dict[int, frozenset[EventType]] = {}
        for key, state in self._states.items():
            if state.open_event is not None and key.track_id is not None:
                alerts[key.track_id] = alerts.get(key.track_id, frozenset()) | {state.event_type}
        return alerts

    def _frame_step(self, video_time_s: float) -> float:
        """Return how many configured-rate frames this sample stands for."""
        previous, self._last_update_s = self._last_update_s, video_time_s
        if self._live_fps is None or previous is None:
            return 1
        return max(0.0, min(video_time_s - previous, _MAX_SAMPLE_S)) * self._live_fps

    def finalize(self) -> list[Event]:
        """Close all still-open events at end of video as ``open_at_end``."""
        closed: list[Event] = []
        for state in self._states.values():
            if state.open_event is None:
                continue
            closed.append(self._close(state, EventStatus.OPEN_AT_END))
            state.open_event = None
            state.reset_streak()
        return closed

    def _extend_open(self, state: _State, video_time_s: float, observation: Observation) -> None:
        open_event = state.open_event
        if open_event is None:
            return
        open_event.last_active_video_time_s = max(open_event.last_active_video_time_s, video_time_s)
        open_event.active_frames += 1
        if observation.confidence is not None:
            open_event.confidence_sum += observation.confidence
            open_event.confidence_count += 1
        if observation.bbox is not None:
            open_event.bbox = observation.bbox

    def _close(self, state: _State, status: EventStatus) -> Event:
        open_event = state.open_event
        if open_event is None:  # pragma: no cover - guarded by callers
            raise RuntimeError("cannot close an event that is not open")
        end = max(open_event.start_video_time_s, open_event.last_active_video_time_s)
        duration = end - open_event.start_video_time_s
        confidence = (
            round(open_event.confidence_sum / open_event.confidence_count, 6)
            if open_event.confidence_count
            else None
        )
        explanation = (
            f"{state.context_label} The observation lasted {duration:.2f}s over "
            f"{open_event.active_frames} processed frames."
        )
        if status is EventStatus.OPEN_AT_END:
            explanation += " The video ended while the observation was still active."
        params = {
            **state.params,
            "debounce_frames": state.policy.debounce_frames,
            "hysteresis_frames": state.policy.hysteresis_frames,
            "cooldown_s": state.policy.cooldown_s,
        }
        return Event(
            event_id=open_event.event_id,
            run_id=self._run_id,
            camera_id=self._camera_id,
            event_type=state.event_type,
            event_status=status,
            track_id=state.key.track_id,
            zone_id=state.key.zone_id,
            workstation_id=state.key.workstation_id,
            start_video_time_s=open_event.start_video_time_s,
            end_video_time_s=end,
            start_timestamp=self._mapper.at(open_event.start_video_time_s),
            end_timestamp=self._mapper.at(end),
            timestamp_source=self._mapper.source,
            confidence=confidence,
            confidence_basis=state.confidence_basis if confidence is not None else "not_applicable",
            rule_id=state.key.rule_id,
            rule_version=state.rule_version,
            params=params,
            explanation=explanation,
            evidence=EventEvidence(),
            review_status=ReviewStatus.PENDING,
            model_info=list(self._models),
            created_at=utcnow(),
        )

    def _next_event_id(self) -> str:
        self._event_sequence += 1
        safe_run = re.sub(r"[^A-Za-z0-9_-]+", "_", self._run_id).strip("_")[:48] or "run"
        return f"evt_{safe_run}_{self._event_sequence:04d}"
