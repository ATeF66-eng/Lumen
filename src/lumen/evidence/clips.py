"""Evidence clips: a pre-roll ring buffer, post-roll encoding, keyframes, and metadata.

The manager records rendered frames only. Rendering (head blur, boxes, labels) is supplied by the
pipeline as a callback so evidence capture does not depend on the annotation module.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumen.events.lifecycle import OpenedEvent
from lumen.evidence.keyframes import write_keyframe
from lumen.evidence.writer import AnnotationWriter, LiveRecordingTimeline
from lumen.schemas import Detection, Event, EventEvidence, FrameResult

logger = logging.getLogger(__name__)

RenderFrame = Callable[[np.ndarray, FrameResult], np.ndarray]


class EvidenceError(RuntimeError):
    """Raised when evidence cannot be encoded or written."""


@dataclass
class _BufferedFrame:
    image: np.ndarray
    result: FrameResult
    rendered: np.ndarray | None = None


@dataclass
class _Recorder:
    event_id: str
    track_id: int | None
    event_start_s: float
    bbox: tuple[float, float, float, float] | None
    clip_rel_path: str
    writer: AnnotationWriter
    timeline: LiveRecordingTimeline | None = None
    active: bool = True
    post_roll_until_s: float | None = None
    first_frame_index: int | None = None
    last_frame_index: int | None = None
    first_video_time_s: float | None = None
    last_video_time_s: float | None = None
    frame_count: int = 0
    start_keyframe: tuple[float, np.ndarray] | None = None
    peak_keyframe: tuple[float, np.ndarray] | None = None
    peak_confidence: float = -1.0
    end_keyframe: tuple[float, np.ndarray] | None = None


class EvidenceManager:
    """Capture H.264 evidence clips and keyframes for candidate events."""

    def __init__(
        self,
        *,
        output_dir: Path,
        size: tuple[int, int],
        fps: float,
        pre_roll_s: float,
        post_roll_s: float,
        keyframes: bool,
        render: RenderFrame,
        codec: str = "libx264",
        crf: int = 23,
        preset: str = "veryfast",
        max_recorders: int | None = None,
        preserve_capture_timing: bool = False,
    ) -> None:
        """Create a manager bound to one run directory and encoded frame size."""
        if size[0] <= 0 or size[1] <= 0:
            raise ValueError("evidence frame size must be positive")
        if fps <= 0:
            raise ValueError("evidence fps must be positive")
        if pre_roll_s < 0 or post_roll_s < 0:
            raise ValueError("evidence pre/post-roll must be non-negative")
        self._output_dir = Path(output_dir)
        self._size = (int(size[0]), int(size[1]))
        self._fps = float(fps)
        self._pre_roll_s = float(pre_roll_s)
        self._post_roll_s = float(post_roll_s)
        self._keyframes = bool(keyframes)
        self._render = render
        self._codec = codec
        self._crf = crf
        self._preset = preset
        self._max_recorders = max_recorders
        self._preserve_capture_timing = preserve_capture_timing
        max_frames = max(2, int(math.ceil(self._pre_roll_s * self._fps)) + 4)
        self._buffer: deque[_BufferedFrame] = deque(maxlen=max_frames)
        self._recorders: dict[str, _Recorder] = {}
        self._evidence: dict[str, EventEvidence] = {}

    @property
    def evidence(self) -> dict[str, EventEvidence]:
        """Evidence produced so far, keyed by event id."""
        return dict(self._evidence)

    def take_ready(self) -> dict[str, EventEvidence]:
        """Transfer completed evidence to an incremental consumer."""
        ready, self._evidence = self._evidence, {}
        return ready

    def observe(
        self,
        image: np.ndarray,
        frame_result: FrameResult,
        *,
        opened: Iterable[OpenedEvent] = (),
        active_event_ids: Iterable[str] = (),
    ) -> None:
        """Add one processed frame, start clips for new events, and extend open clips."""
        entry = _BufferedFrame(image=image.copy(), result=frame_result)
        self._buffer.append(entry)
        opened_events = tuple(opened)
        opened_ids = {event.event_id for event in opened_events}
        active_ids = set(active_event_ids)

        for event in opened_events:
            if self._max_recorders is None or len(self._recorders) < self._max_recorders:
                self._start_recorder(event)

        for event_id, recorder in list(self._recorders.items()):
            if event_id in opened_ids:
                continue
            if recorder.active:
                self._write_entry(recorder, entry, active=event_id in active_ids)
            elif recorder.post_roll_until_s is not None:
                if frame_result.video_time_s <= recorder.post_roll_until_s + 1e-9:
                    self._write_entry(recorder, entry, active=False)
                else:
                    self._finalize_recorder(recorder)

    def mark_closed(self, event: Event) -> None:
        """Stop extending keyframes and schedule the post-roll for a closed event."""
        recorder = self._recorders.get(event.event_id)
        if recorder is None:
            if self._max_recorders is not None:
                self._evidence[event.event_id] = EventEvidence(
                    notes=["Evidence capture was at capacity when this candidate opened."],
                )
                return
            logger.warning(
                "event closed without an evidence recorder",
                extra={"context": {"event_id": event.event_id}},
            )
            return
        recorder.active = False
        recorder.post_roll_until_s = event.end_video_time_s + self._post_roll_s
        if (
            recorder.last_video_time_s is not None
            and recorder.last_video_time_s >= recorder.post_roll_until_s - 1e-9
        ):
            self._finalize_recorder(recorder)

    def finalize(self) -> dict[str, EventEvidence]:
        """Finalize every remaining clip, including events still open at end of video."""
        for recorder in list(self._recorders.values()):
            self._finalize_recorder(recorder)
        return dict(self._evidence)

    def close(self) -> None:
        """Close any open encoders. Safe to call after :meth:`finalize`."""
        for recorder in list(self._recorders.values()):
            self._finalize_recorder(recorder)

    def _start_recorder(self, event: OpenedEvent) -> None:
        clip_rel = Path("clips") / f"{event.event_id}.mp4"
        writer = AnnotationWriter(
            self._output_dir / clip_rel,
            self._size,
            self._fps,
            codec=self._codec,
            crf=self._crf,
            preset=self._preset,
        )
        recorder = _Recorder(
            event_id=event.event_id,
            track_id=event.key.track_id,
            event_start_s=event.start_video_time_s,
            bbox=event.bbox,
            clip_rel_path=clip_rel.as_posix(),
            writer=writer,
            timeline=(
                LiveRecordingTimeline(self._fps, writer.write)
                if self._preserve_capture_timing else None
            ),
        )
        self._recorders[event.event_id] = recorder

        earliest = event.start_video_time_s - self._pre_roll_s - 1e-9
        for entry in self._buffer:
            if entry.result.video_time_s < earliest:
                continue
            # Frames from the debounce streak are active even though the event opened later.
            is_active = entry.result.video_time_s >= event.start_video_time_s - 1e-9
            self._write_entry(recorder, entry, active=is_active)

    def _write_entry(
        self,
        recorder: _Recorder,
        entry: _BufferedFrame,
        *,
        active: bool,
    ) -> None:
        if entry.rendered is None:
            entry.rendered = self._render(entry.image, entry.result)
        rendered = entry.rendered
        frame_result = entry.result
        if recorder.timeline is not None:
            recorder.timeline.write(rendered, frame_result.video_time_s)
            recorder.frame_count = recorder.timeline.frame_count
        else:
            recorder.writer.write(rendered)
            recorder.frame_count += 1

        if recorder.first_frame_index is None:
            recorder.first_frame_index = frame_result.frame_index
            recorder.first_video_time_s = frame_result.video_time_s
        recorder.last_frame_index = frame_result.frame_index
        recorder.last_video_time_s = frame_result.video_time_s

        if not active:
            return
        if recorder.start_keyframe is None:
            recorder.start_keyframe = (frame_result.video_time_s, rendered)
        detection = _track_detection(frame_result, recorder.track_id)
        if detection is not None:
            recorder.bbox = detection.bbox
            if detection.confidence > recorder.peak_confidence:
                recorder.peak_confidence = detection.confidence
                recorder.peak_keyframe = (frame_result.video_time_s, rendered)
        recorder.end_keyframe = (frame_result.video_time_s, rendered)

    def _finalize_recorder(self, recorder: _Recorder) -> None:
        self._recorders.pop(recorder.event_id)
        recorder.writer.close()
        keyframe_paths = self._write_keyframes(recorder)
        notes = []
        if recorder.first_video_time_s is not None and recorder.last_video_time_s is not None:
            notes.append(
                f"Clip covers video time {recorder.first_video_time_s:.2f}s to "
                f"{recorder.last_video_time_s:.2f}s at {self._fps:.2f} FPS."
            )
        notes.append(
            f"Pre-roll {self._pre_roll_s:.2f}s and post-roll {self._post_roll_s:.2f}s "
            "were requested."
        )
        if keyframe_paths:
            notes.append(
                "Keyframes show up to three active frames: first, peak-confidence, and last."
            )
        self._evidence[recorder.event_id] = EventEvidence(
            clip_path=recorder.clip_rel_path,
            keyframe_paths=keyframe_paths,
            start_frame=recorder.first_frame_index,
            end_frame=recorder.last_frame_index,
            frame_count=recorder.frame_count,
            bbox=recorder.bbox,
            notes=notes,
        )

    def _write_keyframes(self, recorder: _Recorder) -> list[str]:
        if not self._keyframes:
            return []
        candidates: list[tuple[str, tuple[float, np.ndarray]]] = []
        for label, candidate in (
            ("start", recorder.start_keyframe),
            ("peak", recorder.peak_keyframe),
            ("end", recorder.end_keyframe),
        ):
            if candidate is not None:
                candidates.append((label, candidate))

        paths: list[str] = []
        seen_times: set[float] = set()
        for label, (time_s, image) in candidates:
            rounded = round(time_s, 6)
            if rounded in seen_times:
                continue
            seen_times.add(rounded)
            rel = Path("keyframes") / f"{recorder.event_id}_{label}.jpg"
            write_keyframe(self._output_dir / rel, image)
            paths.append(rel.as_posix())
        return paths


def _track_detection(frame_result: FrameResult, track_id: int | None) -> Detection | None:
    if track_id is None:
        return None
    for detection in frame_result.detections:
        if detection.class_name == "person" and detection.track_id == track_id:
            return detection
    return None
