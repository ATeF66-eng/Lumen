"""Measure visitor detection without a browser or a camera.

    python scripts/bench_guest_camera.py --clip data/raw/wh1.mp4 --mode isolated --quality medium

Pictures come from a video file (or plain synthetic pictures without ``--clip``) at the speed of the
chosen quality. Every picture carries its visitor and number as black and white blocks in both lower
corners. The script reads them back from the results, so it also proves that nobody gets another
visitor's picture. Two copies are needed, because a detection box can be drawn over one of them.

Nothing is stored. Close Lumen first: models that are already loaded change the numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from threading import Thread
from time import monotonic, sleep

import cv2
import numpy as np
import psutil

from lumen.dashboard.guest_protocol import JPEG_QUALITY
from lumen.dashboard.guest_runtime import GuestCamera, GuestRuntime
from lumen.dashboard.inference_resources import gpu_status

# The same profiles as assets/guest-quality.js.
PROFILES = {"low": ((640, 360), 8), "medium": ((960, 540), 12), "high": ((1280, 720), 15)}
_BLOCK, _BITS = 16, 16


def _mark(image: np.ndarray, value: int) -> None:
    height, width = image.shape[:2]
    for start in (0, width - _BITS * _BLOCK):
        for bit in range(_BITS):
            left = start + bit * _BLOCK
            image[height - _BLOCK:, left:left + _BLOCK] = 255 if value >> bit & 1 else 0


def _read_marks(jpeg: bytes) -> tuple[int, int]:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    height, width = image.shape[:2]
    row = image[height - _BLOCK // 2]
    left, right = (
        sum(int(row[start + bit * _BLOCK + _BLOCK // 2] > 127) << bit for bit in range(_BITS))
        for start in (0, width - _BITS * _BLOCK)
    )
    return left, right


def _pictures(clip: Path | None, size: tuple[int, int], start: int) -> list[np.ndarray]:
    if clip is None:
        noise = np.random.default_rng(start)
        return [noise.integers(60, 190, (size[1], size[0], 3), np.uint8) for _ in range(20)]
    video = cv2.VideoCapture(str(clip))
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames: list[np.ndarray] = []
    while len(frames) < 250:
        ok, image = video.read()
        if not ok:
            break
        frames.append(cv2.resize(image, size))
    video.release()
    if not frames:
        raise SystemExit(f"No pictures could be read from {clip}.")
    return frames


class Visitor:
    """Send pictures like a browser and check what comes back."""

    def __init__(self, number: int, camera: GuestCamera, frames: list[np.ndarray], quality: str) -> None:
        self.number, self.camera, self.frames, self.quality = number, camera, frames, quality
        self.taken: dict[int, float] = {}
        self.first: float | None = None
        self.stamps: list[float] = []
        self.delays: list[float] = []
        self.wrong = 0
        self.open = True
        self.threads = [Thread(target=self._send, daemon=True), Thread(target=self._receive, daemon=True)]
        for thread in self.threads:
            thread.start()

    def _send(self) -> None:
        fps, number, due = PROFILES[self.quality][1], 0, monotonic()
        while self.open and self.camera.running:
            image = self.frames[number % len(self.frames)].copy()
            number += 1
            _mark(image, self.number << 13 | number % 8192)
            self.taken[number] = monotonic()
            ok, jpeg = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY[self.quality]]
            )
            assert ok
            self.camera.submit(jpeg.tobytes(), number, self.quality)
            due = max(due + 1 / fps, monotonic())
            sleep(max(0, due - monotonic()))

    def _receive(self) -> None:
        while self.open and self.camera.running:
            result = self.camera.take(0.3)
            if result is None:
                continue
            now = monotonic()
            self.first = self.first or now
            self.stamps.append(now)
            self.delays.append(now - self.taken[result.frame])
            self.wrong += self.number << 13 | result.frame % 8192 not in _read_marks(result.jpeg)

    def report(self) -> dict[str, float | int | None]:
        began = self.first
        steady = [stamp for stamp in self.stamps if began and stamp > began + 2]
        delays = sorted(self.delays[len(self.stamps) - len(steady):])
        if len(steady) < 10:
            return {"results": len(self.stamps), "wrong_pictures": self.wrong}
        metrics = self.camera.metrics
        return {
            "results": len(self.stamps),
            "wrong_pictures": self.wrong,
            "results_per_second": round((len(steady) - 1) / (steady[-1] - steady[0]), 1),
            "delay_median_ms": round(1000 * median(delays)),
            "delay_p95_ms": round(1000 * delays[int(0.95 * len(delays))]),
            "pipeline_median_ms": round(metrics.median_milliseconds or 0, 1),
            "dropped": metrics.dropped,
            "kilobytes_in": round(metrics.bytes_in / max(1, metrics.received) / 1024, 1),
            "kilobytes_out": round(metrics.bytes_out / max(1, metrics.sent) / 1024, 1),
        }


def _family() -> list[psutil.Process]:
    return psutil.Process().children(recursive=True)


def _memory_mb(processes: list[psutil.Process]) -> float:
    total = 0
    for process in processes:
        try:
            info = process.memory_info()
            total += getattr(info, "private", info.rss)
        except psutil.Error:
            continue
    return total / 2**20


def measure(mode: str, quality: str, visitors: int, seconds: float, clip: Path | None) -> dict:
    """Run one case and return its numbers. A missing number could not be measured."""
    card = gpu_status()
    runtime = GuestRuntime(places=visitors, shared_idle_seconds=0)
    size = PROFILES[quality][0]
    frames = [_pictures(clip, size, 120 * number) for number in range(visitors)]
    began = monotonic()
    people = [
        Visitor(number, runtime.start(mode), frames[number], quality) for number in range(visitors)
    ]
    memory = graphics = 0.0
    loads: list[float] = []
    try:
        while monotonic() - began < 90 and any(item.first is None for item in people):
            if not any(item.camera.running for item in people):
                break
            sleep(0.1)
        end = monotonic() + seconds
        while monotonic() < end and any(item.camera.running for item in people):
            memory = max(memory, _memory_mb(_family()))
            now = gpu_status()
            if now is not None and card is not None:
                graphics = max(graphics, float(card["free_mb"]) - float(now["free_mb"]))
                loads.append(float(now["load"]))
            sleep(0.5)
        reports = [item.report() for item in people]
        firsts = [round(item.first - began, 1) if item.first else None for item in people]
    finally:
        for item in people:
            item.open = False
            item.camera.close()
        stopping = monotonic()
        while runtime.processes and monotonic() - stopping < 15:
            runtime.tick(keep_shared=False)
            sleep(0.05)
    return {
        "mode": mode, "quality": quality, "visitors": visitors,
        "first_result_seconds": firsts,
        "model_load_seconds": runtime.load_seconds,
        "stop_seconds": None if runtime.stop_seconds is None else round(runtime.stop_seconds, 2),
        "memory_mb": round(memory),
        "graphics_memory_mb": round(graphics) if card else None,
        "graphics_load_percent": round(median(loads)) if loads else None,
        "problem": runtime.last_problem or None,
        "each": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--clip", type=Path, help="Video without private content")
    parser.add_argument("--mode", choices=("isolated", "shared"), default="isolated")
    parser.add_argument("--quality", choices=tuple(PROFILES), default="medium")
    parser.add_argument("--visitors", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--seconds", type=float, default=15)
    values = parser.parse_args()
    print(json.dumps(measure(
        values.mode, values.quality, values.visitors, values.seconds, values.clip
    )))


if __name__ == "__main__":
    main()
