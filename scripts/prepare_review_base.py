"""Prepare the images each model keeps practising on while it learns from reviews.

Training only on reviewed mistakes makes a model forget everything else, so every training job mixes
them with these images and checks the result on the ``test`` part. Run once, or again with a new
source. Files are linked where possible, so they use little extra disk space.

Datasets keep their own licences: CrowdHuman (person) is for non-commercial use only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from lumen.config import PpeConfig
from lumen.eval.review_training import MODEL_CLASSES
from lumen.perception.ppe import person_ppe_region

ROOT = Path(__file__).resolve().parents[1]


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _yolo_folder(source: Path, splits: dict[str, str], out: Path) -> None:
    """Link an existing YOLO dataset. ``splits`` maps its split names to ``train`` or ``test``."""
    for name, part in splits.items():
        for image in sorted((source / "images" / name).glob("*.jpg")):
            _link(image, out / part / "images" / f"{name}_{image.name}")
            _link(
                source / "labels" / name / f"{image.stem}.txt",
                out / part / "labels" / f"{name}_{image.stem}.txt",
            )


def _phone_test(listing: Path, factory: Path, out: Path) -> None:
    """Use camera images, lookalikes and factory workers that phone training never saw."""
    rows = [
        row for row in json.loads(listing.read_text(encoding="utf-8"))
        if row["group"].startswith(("fpi_test", "sohas"))
    ]
    rows += [
        {**row, "path": factory.parent / row["file"]}
        for row in json.loads(factory.read_text(encoding="utf-8"))
        if row["group"] == "factory_test"
    ]
    for index, row in enumerate(rows):
        source = Path(row["path"])
        image = cv2.imread(str(source))
        height, width = image.shape[:2]
        name = f"{row['group']}_{index}"
        _link(source, out / "test/images" / f"{name}{source.suffix}")
        label = out / "test/labels" / f"{name}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(
            "".join(
                f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n"
                for x1, y1, x2, y2 in row["boxes"]
            ),
            encoding="utf-8",
        )


def _ppe_crops(archive: Path, out: Path) -> None:
    """Cut Construction-PPE into the person crops the PPE model sees."""
    names = {0: "helmet", 2: "vest", 6: "no_helmet", 11: "no_vest"}
    config = PpeConfig()
    with zipfile.ZipFile(archive) as source:
        for entry in sorted(source.namelist()):
            path = Path(entry)
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            split = path.parent.name
            part = {"train": "train", "val": "test"}.get(split)
            label_name = f"construction-ppe/labels/{split}/{path.stem}.txt"
            if part is None or label_name not in source.namelist():
                continue
            image = cv2.imdecode(np.frombuffer(source.read(entry), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            boxes = []
            for line in source.read(label_name).decode().splitlines():
                kind, x, y, w, h = (float(value) for value in line.split()[:5])
                boxes.append((
                    int(kind),
                    ((x - w / 2) * width, (y - h / 2) * height,
                     (x + w / 2) * width, (y + h / 2) * height),
                ))
            people = [box for kind, box in boxes if kind == 5]
            for number, person in enumerate(people):
                region = person_ppe_region(
                    person, pad_x=config.pad_x, pad_top=config.pad_top,
                    pad_bottom=config.pad_bottom, frame_size=(width, height),
                )
                if region is None or person[3] - person[1] < config.min_person_height_px:
                    continue
                left, top, right, bottom = region
                lines = []
                for kind, (x1, y1, x2, y2) in boxes:
                    if kind not in names:
                        continue
                    a, b = max(x1, left), max(y1, top)
                    c, d = min(x2, right), min(y2, bottom)
                    visible = max(0, c - a) * max(0, d - b)
                    if visible < 0.5 * (x2 - x1) * (y2 - y1) or visible <= 0:
                        continue
                    index = MODEL_CLASSES["ppe"].index(names[kind])
                    lines.append(
                        f"{index} {((a + c) / 2 - left) / (right - left):.6f} "
                        f"{((b + d) / 2 - top) / (bottom - top):.6f} "
                        f"{(c - a) / (right - left):.6f} {(d - b) / (bottom - top):.6f}\n"
                    )
                if not lines:
                    continue
                target = out / part / "images" / f"{path.stem}_{number}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target), image[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 94])
                label = out / part / "labels" / f"{target.stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data/external/review_base")
    parser.add_argument("--phone", type=Path, default=ROOT / "outputs/phone-v7")
    parser.add_argument(
        "--phone-factory", type=Path, default=ROOT / "outputs/phone-v4/eval/index.json"
    )
    parser.add_argument("--person", type=Path, default=ROOT / "outputs/person-v2/dataset")
    parser.add_argument("--ppe", type=Path, default=ROOT / "data/external/construction_ppe/c.zip")
    args = parser.parse_args()
    for model in MODEL_CLASSES:
        out = args.out / model
        if out.exists():
            print(f"{model}: kept (delete {out} to rebuild it)")
            continue
        if model == "phone":
            _yolo_folder(args.phone / "dataset", {"train": "train"}, out)
            _phone_test(args.phone / "eval_new.json", args.phone_factory, out)
        elif model == "person":
            _yolo_folder(
                args.person, {"train": "train", "prewid_test": "test", "ch_test": "test"}, out,
            )
        else:
            _ppe_crops(args.ppe, out)
        counts = {part: len(list((out / part / "images").iterdir())) for part in ("train", "test")}
        print(f"{model}: {counts['train']} to practise on, {counts['test']} to test on")


if __name__ == "__main__":
    main()
