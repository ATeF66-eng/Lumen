"""Run the camera pipeline outside Streamlit's long-lived process."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from threading import Event, Thread
from time import monotonic

from lumen.dashboard.inference_resources import hold_live_slot
from lumen.dashboard.usb_camera import CameraRun
from lumen.ingestion.usb_camera import CameraDevice

UPDATE_INTERVAL = 1 / 30
STALE_DETECTION_SECONDS = 0.3


def main() -> None:
    # Keep the transport separate from model and library diagnostics.
    # TensorRT logs from native code, so the file descriptor must move too.
    transport = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    changed = Event()
    started_run = Event()
    closed = Event()
    run = CameraRun(changed.set)
    held = []

    def read_commands() -> None:
        # Use the raw pipe so interpreter shutdown can interrupt the idle reader.
        command = sys.stdin.buffer.raw.readline().strip()
        if not command:
            closed.set()
            changed.set()
            return
        held.append(hold_live_slot())
        run.start(CameraDevice(**json.loads(command)))
        started_run.set()
        changed.set()
        os.read(sys.stdin.fileno(), 1)
        run.stop()
        changed.set()

    Thread(target=read_commands, daemon=True, name="lumen-usb-control").start()
    previous = None
    while True:
        changed.clear()
        now = monotonic()
        if closed.is_set():
            return
        launched = started_run.is_set()
        running = run.running
        detection = run.live_detection
        if detection is not None and now - detection.completed_at >= STALE_DETECTION_SECONDS:
            detection = None
        message = (running, run.status, run.model_status, detection)
        if message != previous:
            try:
                transport.write(json.dumps({
                    "status": run.status,
                    "model_status": run.model_status,
                    "detection": asdict(detection) if detection is not None else None,
                }) + "\n")
                transport.flush()
            except BrokenPipeError:
                run.stop()
                run.wait()
                return
            previous = message
        if launched and not running:
            return
        changed.wait(UPDATE_INTERVAL if running else 0.15)


if __name__ == "__main__":
    main()
