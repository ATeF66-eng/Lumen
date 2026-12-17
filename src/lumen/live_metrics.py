"""Bounded, opt-in telemetry for the live worker."""

import json
import logging
from collections import deque
from contextlib import contextmanager
from math import ceil
from statistics import mean, median
from threading import Event, Lock, Thread
from time import monotonic

logger = logging.getLogger(__name__)

COUNTERS = (
    "camera_reads_ok",
    "camera_reads_failed",
    "camera_open_failures",
    "sampled_frames",
    "detector_calls",
    "detector_inference_calls",
    "usable_detections",
    "pose_estimator_calls",
    "pose_inference_calls",
    "jpeg_publications",
)
STAGES = (
    "yolo_detector",
    "tracking",
    "pose_estimator",
    "pose_estimator_skipped",
    "phone",
    "ppe",
    "rule_evidence",
    "rule_evidence_finalize",
    "annotation",
    "jpeg_resize",
    "jpeg_encode",
    "capture_to_jpeg",
)
MAX_SAMPLES = 2048
REPORT_SECONDS = 10


def _summarize(values: deque[float], count: int) -> dict[str, float | int | None]:
    ordered = sorted(values)
    size = len(ordered)
    return {
        "samples": size,
        "dropped": count - size,
        "mean": mean(ordered) if size else None,
        "max": ordered[-1] if size else None,
        "p50": median(ordered) if size else None,
        "p95": ordered[ceil(0.95 * size) - 1] if size >= 20 else None,
    }


class LiveMetrics:
    """Record counts and the newest duration samples in each reporting window."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._reset(monotonic())

    def _reset(self, now: float) -> None:
        self._started = now
        self._counts = dict.fromkeys(COUNTERS, 0)
        self._samples = {stage: deque(maxlen=MAX_SAMPLES) for stage in STAGES}
        self._observations = dict.fromkeys(STAGES, 0)

    def count(self, counter: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[counter] += amount

    def observe(self, stage: str, duration_ms: float) -> None:
        with self._lock:
            self._samples[stage].append(duration_ms)
            self._observations[stage] += 1

    def snapshot(self) -> dict:
        """Swap windows under lock and summarize off the capture/inference path."""
        with self._lock:
            now = monotonic()
            elapsed = now - self._started
            counts, samples, observations = self._counts, self._samples, self._observations
            self._reset(now)
        return {
            "window_s": elapsed,
            "counts": counts,
            "timings_ms": {
                stage: _summarize(values, observations[stage]) for stage, values in samples.items()
            },
        }

    @contextmanager
    def reporting(self):
        """Report through outages and segment transitions as well as steady capture."""
        done = Event()

        def report() -> None:
            while not done.wait(REPORT_SECONDS):
                logger.info("live_metrics %s", json.dumps(self.snapshot(), separators=(",", ":")))

        reporter = Thread(target=report, name="lumen-live-metrics")
        reporter.start()
        try:
            yield
        finally:
            done.set()
            reporter.join()
            snapshot = self.snapshot()
            if any(snapshot["counts"].values()) or any(
                stage["samples"] for stage in snapshot["timings_ms"].values()
            ):
                logger.info("live_metrics %s", json.dumps(snapshot, separators=(",", ":")))
