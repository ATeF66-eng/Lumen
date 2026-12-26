"""The real visitor process with small stand-ins for the four models. Used by test_guest_worker.py.

The stand-in detector reports as many people as the picture's blue value says, so a result shows which
picture it was made from. ``GUEST_TEST`` makes loading or detection fail on purpose.
"""

from __future__ import annotations

import os
from pathlib import Path
from time import sleep

import numpy as np

from lumen.config import load_config
from lumen.dashboard import guest_worker
from lumen.dashboard.usb_camera import _LiveModels
from lumen.perception.fake import FAKE_DETECTOR_MODEL, FakeDetector, FakePose
from lumen.schemas import Detection

FAIL = os.environ.get("GUEST_TEST", "")
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fake.yaml"


class PixelDetector(FakeDetector):
    """People = blue value of the first pixel, divided by 20."""

    def detect(self, frame: np.ndarray, *, frame_index: int, camera_id: str) -> list[Detection]:
        value = round(int(frame[2, 2, 0]) / 20)
        if FAIL == "crash" and value == 9:
            os._exit(7)
        if FAIL == "error" and value == 9:
            raise RuntimeError("CUDA error: device lost" if camera_id == "" else "secret detail")
        height, width = frame.shape[:2]
        step = width / 12
        return [
            Detection(
                class_id=0, class_name="person", confidence=0.9, model=FAKE_DETECTOR_MODEL,
                bbox=(step * n + 1, height * 0.1, step * (n + 0.8), height * 0.9),
            )
            for n in range(value)
        ]


def load_ready_models(config, report=lambda _: None):
    if FAIL == "memory":
        raise RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")
    if FAIL == "slow":
        sleep(60)
    empty = FakeDetector(script={})
    return _LiveModels(PixelDetector(), FakePose(), empty, empty), None, "4 models ready · TEST"


guest_worker._live_config = lambda: load_config(CONFIG)
guest_worker.load_ready_models = load_ready_models

if FAIL == "hang":

    def run(self, stream) -> None:
        self.held = guest_worker.hold_guest_slots(self._places)
        self.send({"kind": "ready", "seconds": 0, "models": "TEST"})
        sleep(300)

    guest_worker.Worker.run = run

if __name__ == "__main__":
    guest_worker.main()
