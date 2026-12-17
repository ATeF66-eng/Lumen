"""Build the local YOLO segmentation development set for the Phase 2 panel experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

# Each positive outline was reviewed on its decoded frame before inclusion.
DEVELOPMENT = (
    ("03", "03_noglove", sorted(set(range(460, 507, 2)) | {473, 485, 501})),
    ("04", "04_glove", [672, 673, 674, *range(682, 697, 2), 685, 695]),
)
VALIDATION = {("03", 470), ("03", 480), ("03", 496), ("04", 686), ("04", 692)}
NEGATIVES = (
    ("03", "glove", (410, 473, 605, 632), (472, 484, 486, 502, 504, 506)),
    ("04", "glove", (430, 425, 634, 611), (694, 696, 698, 700, 702, 704)),
    ("03", "tabletop", (699, 518, 831, 614), (460, 462, 464, 466, 468)),
    ("04", "tabletop", (655, 517, 822, 585), (672, 674, 676, 678, 680, 682, 684, 686)),
)


def _read_frame(capture: cv2.VideoCapture, fps: float, video: str, time: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, round(time / 10 * fps))
    ok, frame = capture.read()
    if not ok:
        raise OSError(f"cannot decode {video} at {time / 10:.1f} s")
    return frame


def prepare(source: Path, reviewed: Path, output: Path) -> None:
    """Keep prior holdouts outside both splits and preserve every label's source frame."""
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"use an empty output directory: {output}")
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)

    seed = json.loads(reviewed.read_text(encoding="utf-8-sig"))
    images = {row["id"]: row for row in seed["images"] if row["split"] == "development"}
    anchors = {
        (
            images[row["image_id"]]["source_video"],
            round(images[row["image_id"]]["video_time_s"] * 10),
        ): np.asarray(row["segmentation"][0], dtype=np.int32).reshape(-1, 2)
        for row in seed["annotations"]
        if row["image_id"] in images
    }
    manifest = []

    def save(frame, polygon, session, video, time, split, kind, crop):
        x1, y1, x2, y2 = crop
        patch = frame[y1:y2, x1:x2]
        stem = f"{session}-{time}-{kind}-{x1}-{y1}"
        image = output / "images" / split / f"{stem}.jpg"
        if not cv2.imwrite(str(image), patch):
            raise OSError(f"cannot write {image}")
        label = ""
        if polygon is not None:
            scale = np.array([patch.shape[1], patch.shape[0]])
            normalized = (polygon - (x1, y1)) / scale
            if np.any(normalized < 0) or np.any(normalized > 1):
                raise ValueError(f"crop cuts through the annotated panel: {stem}")
            label = "0 " + " ".join(f"{v:.6f}" for v in normalized.ravel()) + "\n"
        (output / "labels" / split / f"{stem}.txt").write_text(label, encoding="ascii")
        manifest.append(
            {
                "image": image.relative_to(output).as_posix(),
                "source": video,
                "source_time_s": time / 10,
                "split": split,
                "kind": kind,
                "crop_xyxy": crop,
            }
        )

    for session, recording, times in DEVELOPMENT:
        video = f"{recording}_cam2_720.mp4"
        capture = cv2.VideoCapture(str(source / video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise OSError(f"cannot read {video}")

        tracks = json.loads(
            (source / f"{session}-panel-track.json").read_text(encoding="utf-8-sig")
        )
        outlines = {round(row["video_time_s"] * 10): row["mask_outline_xy"] for row in tracks}
        try:
            for time in sorted(set(times)):
                polygon = anchors.get((video, time))
                if polygon is None:
                    polygon = np.asarray(outlines[time], dtype=np.int32)
                if len(polygon) < 3:
                    raise ValueError(f"missing reviewed outline for {video} at {time / 10:.1f} s")
                frame = _read_frame(capture, fps, video, time)
                height, width = frame.shape[:2]
                split = "val" if (session, time) in VALIDATION else "train"
                save(frame, polygon, session, video, time, split, "panel", (0, 0, width, height))
                if split == "train":
                    save(
                        frame,
                        polygon,
                        session,
                        video,
                        time,
                        split,
                        "panel",
                        (280, 255, 1080, height),
                    )

            for session_id, kind, crop, negative_times in NEGATIVES:
                if session_id != session:
                    continue
                for time in negative_times:
                    frame = _read_frame(capture, fps, video, time)
                    polygon = np.asarray(outlines[time], dtype=np.int32)
                    if len(polygon) >= 3:
                        occupied = np.zeros(frame.shape[:2], np.uint8)
                        cv2.fillPoly(occupied, [polygon], 1)
                        x1, y1, x2, y2 = crop
                        if occupied[y1:y2, x1:x2].any():
                            continue
                    save(frame, None, session, video, time, "train", kind, crop)
        finally:
            capture.release()

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    config = {
        "path": output.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": ["panel"],
    }
    (output / "dataset.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/external/phase2/wooden-box"))
    parser.add_argument(
        "--reviewed", type=Path, default=Path("data/labels/phase2/assembly-panel-coco.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.reviewed, args.output)
