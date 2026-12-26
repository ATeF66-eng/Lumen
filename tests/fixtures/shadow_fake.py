"""Small stand-ins for two models. The evaluation process imports them by name.

``SHADOW_FAKE`` chooses how the second one behaves.
"""

from __future__ import annotations

import os
from time import sleep

from lumen.perception.fake import FakeDetector, FakeTracker
from lumen.schemas import Detection, ModelInfo

MODEL = ModelInfo(name="stand-in", backend="ultralytics", device="cpu")


def person(left: float, confidence: float = 0.9) -> Detection:
    return Detection(
        class_id=0, class_name="person", bbox=(left, 40, left + 30, 110), confidence=confidence, model=MODEL)


class Candidate(FakeDetector):
    """Sees one more person in every picture from the 20th on."""

    def __init__(self) -> None:
        super().__init__({
            index: [person(20 + index, 0.8), *([person(100, 0.5)] if index >= 20 else [])] for index in range(30)})

    def detect(self, frame, *, frame_index, camera_id):
        mode = os.environ.get("SHADOW_FAKE", "")
        if mode == "slow":
            sleep(0.05)
        elif mode == "stuck":
            sleep(60)
        elif mode == "memory" and frame_index > 3:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB.")
        elif mode == "crash" and frame_index > 3:
            os._exit(7)
        return super().detect(frame, frame_index=frame_index, camera_id=camera_id)


def backends(side: str) -> dict:
    current = FakeDetector({index: [person(20 + index)] for index in range(30)})
    return {"detector": current if side == "current" else Candidate(), "tracker": FakeTracker()}
