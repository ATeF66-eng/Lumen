"""Live metrics contracts using a stub capture and deterministic inference."""

import json
import logging
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from lumen.config import get_settings, load_config, with_config
from lumen.ingestion import live
from lumen.live_metrics import MAX_SAMPLES, LiveMetrics
from lumen.live_worker import _publish_jpeg
from lumen.perception.base import InferencePass
from lumen.perception.fake import FakeDetector, FakePose
from lumen.pipeline.run import run_ingestion
from lumen.schemas import ZonesFile


def test_metrics_report_window_and_bounded_percentiles(caplog, monkeypatch):
    ticks = iter((10.0, 10.125, 10.25))
    monkeypatch.setattr("lumen.live_metrics.monotonic", lambda: next(ticks))
    metrics = LiveMetrics()
    for value in range(MAX_SAMPLES + 2):
        metrics.observe("tracking", float(value))
    metrics.count("sampled_frames", MAX_SAMPLES + 2)
    metrics.observe("annotation", 1.5)
    with caplog.at_level(logging.INFO, logger="lumen.live_metrics"), metrics.reporting():
        pass

    prefix, payload = caplog.records[-1].getMessage().split(" ", 1)
    assert prefix == "live_metrics"
    report = json.loads(payload)
    assert report["window_s"] == 0.125
    assert report["counts"]["sampled_frames"] == MAX_SAMPLES + 2
    assert report["timings_ms"]["tracking"] == {
        "samples": MAX_SAMPLES,
        "dropped": 2,
        "mean": 1025.5,
        "max": 2049.0,
        "p50": 1025.5,
        "p95": 1947.0,
    }
    assert report["timings_ms"]["annotation"] == {
        "samples": 1,
        "dropped": 0,
        "mean": 1.5,
        "max": 1.5,
        "p50": 1.5,
        "p95": None,
    }
    reset = metrics.snapshot()
    assert reset["counts"]["sampled_frames"] == 0
    assert reset["timings_ms"]["tracking"] == {
        "samples": 0,
        "dropped": 0,
        "mean": None,
        "max": None,
        "p50": None,
        "p95": None,
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_capture_counts_only_actual_reads(monkeypatch, tmp_path, enabled):
    stop = Event()
    metrics = LiveMetrics() if enabled else None
    opened = []
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    no_frame = iter([(True, image), (True, None)])

    class Capture:
        def __init__(self, device, backend):
            opened.append((device, backend))

        def isOpened(self):
            return True

        def get(self, prop):
            return 30

        def read(self):
            ok, frame = next(no_frame)
            if frame is None:
                stop.set()
            return ok, frame

        def release(self):
            pass

    monkeypatch.setattr(live.cv2, "VideoCapture", Capture)
    device = Path("/dev/video-test")
    camera = live.CameraCapture(device, stop, tmp_path, metrics=metrics)
    camera._capture()
    assert opened == [(str(device), live.cv2.CAP_V4L2)]
    assert camera.frames.closed
    if metrics is not None:
        counts = metrics.snapshot()["counts"]
        assert counts["camera_reads_ok"] == 1
        assert counts["camera_reads_failed"] == 1
        assert counts["camera_open_failures"] == 0


def test_jpeg_stage_and_capture_age_measurements_preserve_output(monkeypatch, tmp_path):
    image = np.zeros((720, 1440, 3), dtype=np.uint8)
    image[13:55, 52:180] = (10, 65, 220)
    plain, instrumented = live.LatestFrameBuffer(), live.LatestFrameBuffer()
    camera = live.CameraCapture(Path("/dev/video-test"), Event(), tmp_path)
    reader = live.LiveReader(camera, (1, live.CapturedFrame(image, 8.0, 30, 1)), "live://cam01")
    metrics = LiveMetrics()
    times = iter([9.0, 10.0, 10.002, 10.008, 10.010])
    monkeypatch.setattr("lumen.live_worker.monotonic", lambda: next(times))
    assert _publish_jpeg(plain, image, reader, 0.5, None) == (9.0, 0.5)
    assert _publish_jpeg(instrumented, image, reader, 1.48, metrics) == pytest.approx(
        (10.010, 0.530)
    )
    assert plain.wait(0, 0) == instrumented.wait(0, 0)
    report = metrics.snapshot()
    assert report["counts"]["jpeg_publications"] == 1
    timings = report["timings_ms"]
    assert timings["jpeg_resize"]["mean"] == pytest.approx(2.0)
    assert timings["jpeg_encode"]["mean"] == pytest.approx(6.0)
    assert timings["capture_to_jpeg"]["mean"] == pytest.approx(530.0)


def test_pipeline_metrics_preserve_results_and_distinguish_skipped_pose(
    monkeypatch,
    tmp_path,
    config_path,
    synthetic_video,
):
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    get_settings.cache_clear()
    loaded = load_config(config_path)
    perception = loaded.config.perception
    pose = perception.pose.model_copy(update={"enabled": True, "backend": "fake"})
    config = loaded.config.model_copy(
        update={
            "perception": perception.model_copy(update={"pose": pose}),
        }
    )
    zones = ZonesFile.model_validate(
        {
            "camera_id": "cam01",
            "resolution": [320, 240],
            "zones": [
                {
                    "id": "assembly",
                    "name": "Assembly area",
                    "kind": "station",
                    "camera_id": "cam01",
                    "resolution": [320, 240],
                    "polygon": [[0, 190], [120, 190], [120, 239], [0, 239]],
                }
            ],
        }
    )
    loaded = with_config(loaded, config, zones=zones)
    metrics = LiveMetrics()

    class Detector(FakeDetector):
        def detect(self, frame, *, frame_index, camera_id):
            if frame_index == 0:
                self.last_inference_pass = InferencePass(False, False)
                return []
            self.last_inference_pass = InferencePass(True, True)
            detections = super().detect(frame, frame_index=frame_index, camera_id=camera_id)
            return [*detections, detections[0].model_copy(update={"confidence": 0.01})]

    class Pose(FakePose):
        def estimate(self, frame, *, detections, frame_index, camera_id):
            executed = any(item.track_id is not None for item in detections)
            self.last_inference_pass = InferencePass(executed, executed)
            return super().estimate(
                frame,
                detections=detections,
                frame_index=frame_index,
                camera_id=camera_id,
            )

    def run(name, collector):
        frames = []

        def on_frame(frame, result):
            data = result.model_dump(exclude={"processing_ms", "stage_timings_ms"})
            frames.append((frame.tobytes(), data))

        run_ingestion(
            video_path=synthetic_video,
            camera_id="cam01",
            loaded_config=loaded,
            output_dir=tmp_path / name,
            probe_container=False,
            max_frames=2,
            run_id="metrics-test",
            start_time="2026-01-01T00:00:00Z",
            on_frame=on_frame,
            detector=Detector(),
            pose_estimator=Pose(),
            live_metrics=collector,
        )
        return frames

    try:
        assert run("off", None) == run("on", metrics)
    finally:
        get_settings.cache_clear()

    report = metrics.snapshot()
    counts = report["counts"]
    assert (
        counts["sampled_frames"] == counts["detector_calls"] == counts["pose_estimator_calls"] == 2
    )
    assert counts["usable_detections"] == 1
    assert counts["detector_inference_calls"] == counts["pose_inference_calls"] == 1
    timings = report["timings_ms"]
    for stage, samples in {
        "yolo_detector": 1,
        "tracking": 2,
        "pose_estimator": 1,
        "pose_estimator_skipped": 1,
        "rule_evidence": 2,
        "rule_evidence_finalize": 1,
        "annotation": 2,
    }.items():
        assert timings[stage]["samples"] == samples
        assert timings[stage]["mean"] >= 0
