"""Track a manually prompted component in a short, local assembly recording."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from lumen.ingestion.video import VideoError, VideoReader


def track_component(
    video: Path,
    weights: Path,
    bbox: tuple[int, int, int, int],
    *,
    start_s: float,
    end_s: float,
    fps: float,
    device: str,
    pose_weights: Path | None = None,
    include_outline: bool = False,
    foreground: tuple[int, int] | None = None,
    background: tuple[int, int] | None = None,
) -> list[dict]:
    """Return SAM-generated boxes at the original video times for one prompted object."""
    from ultralytics.models.sam import SAM2VideoPredictor
    from ultralytics.utils import LOGGER

    points = [point for point in (foreground, background) if point is not None]
    labels = [label for label, point in ((1, foreground), (0, background)) if point is not None]
    with sampled_component_clip(video, start_s, end_s, fps) as (clip, times, width, height):
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("the initial XYXY box must be inside the native video frame")
        if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
            raise ValueError("prompt points must be inside the native video frame")

        log_level = LOGGER.level
        LOGGER.setLevel(logging.WARNING)
        try:
            wrists = read_wrists(clip, pose_weights, device) if pose_weights else [()] * len(times)
            predictor = SAM2VideoPredictor(
                overrides={
                    "model": str(weights),
                    "conf": 0.20,
                    "task": "segment",
                    "mode": "predict",
                    "imgsz": 640,
                    "device": device or None,
                    "save": False,
                    "verbose": False,
                }
            )
            predictions = predictor(
                source=str(clip),
                bboxes=[list(bbox)],
                points=[points] if points else None,
                labels=[labels] if points else None,
                stream=True,
            )
            try:
                return [
                    component_track_row(
                        time_s, result, points, pose_weights is not None, include_outline
                    )
                    for time_s, result, points in zip(times, predictions, wrists, strict=True)
                ]
            finally:
                predictions.close()
        finally:
            LOGGER.setLevel(log_level)


@contextmanager
def sampled_component_clip(
    video: Path,
    start_s: float,
    end_s: float,
    fps: float,
) -> Iterator[tuple[Path, list[float], int, int]]:
    if not all(math.isfinite(value) for value in (start_s, end_s, fps)):
        raise ValueError("start time, end time, and FPS must be finite")
    if not (0 <= start_s < end_s and fps > 0):
        raise ValueError("use 0 <= start time < end time and a positive FPS")

    with TemporaryDirectory(prefix="lumen-component-") as temp_dir:
        clip = Path(temp_dir) / "component.mp4"
        with VideoReader(video) as reader:
            width, height = reader.metadata.width, reader.metadata.height
            target_fps = min(fps, reader.metadata.fps)
            writer = cv2.VideoWriter(
                str(clip), cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (width, height)
            )
            times = []
            try:
                if not writer.isOpened():
                    raise VideoError("cannot encode the temporary component tracking clip")
                for sample in reader.iter_sampled(target_fps, max_inference_width=0, start_s=start_s):
                    if sample.video_time_s > end_s:
                        break
                    if sample.video_time_s >= start_s:
                        writer.write(sample.original)
                        times.append(sample.video_time_s)
            finally:
                writer.release()
        if not times:
            raise VideoError("no frames were decoded in the requested interval")
        yield clip, times, width, height


def read_wrists(clip: Path, weights: Path, device: str) -> list[tuple[tuple[float, float], ...]]:
    from ultralytics import YOLO

    predictor = YOLO(str(weights), task="pose")
    frames = predictor.predict(source=str(clip), device=device or None, stream=True, verbose=False)
    wrists = []
    for frame in frames:
        if frame.keypoints is None or frame.keypoints.conf is None:
            wrists.append(())
            continue
        points = frame.keypoints.xy[:, 9:11].cpu().numpy()
        scores = frame.keypoints.conf[:, 9:11].cpu().numpy()
        wrists.append(tuple((float(x), float(y)) for x, y in points[scores >= 0.5] if x or y))
    return wrists


def component_track_row(time_s, result, wrists, include_wrist_distance, include_outline) -> dict:
    row = {
        "video_time_s": time_s,
        "boxes_xyxy": result.boxes.xyxy.int().tolist() if result.boxes is not None else [],
    }
    if include_wrist_distance or include_outline:
        outline = result.masks.xy[0] if result.masks is not None and len(result.masks) else None
        if outline is not None and len(outline) < 3:
            outline = None
        if include_outline:
            row["mask_outline_xy"] = (
                outline.round().astype(int).tolist() if outline is not None else []
            )
        if include_wrist_distance:
            row["wrist_distance_px"] = None
            if outline is not None and wrists:
                contour = np.asarray(outline, dtype=np.float32)
                row["wrist_distance_px"] = max(
                    0.0, -max(cv2.pointPolygonTest(contour, wrist, True) for wrist in wrists)
                )
    return row
