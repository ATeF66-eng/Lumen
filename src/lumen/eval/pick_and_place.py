"""Evaluate Phase 2 sequence replay on labeled, video-derived observations."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import Field, TypeAdapter

from lumen.eval.events import temporal_iou
from lumen.features.automatic_assembly import Box, ComponentSample, detect_panel_transfer
from lumen.features.pick_and_place import ActivityInterval, AssemblySample, replay_pick_and_place
from lumen.schemas import LumenModel


class AssemblyClip(LumenModel):
    clip_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    workstation_id: str = Field(min_length=1)


class AssemblyObservations(AssemblyClip):
    samples: list[AssemblySample] = Field(min_length=1)


class UnscoredInterval(LumenModel):
    start_video_time_s: float
    end_video_time_s: float
    reason: str = Field(min_length=1)


class AssemblyLabels(AssemblyClip):
    schema_version: Literal["1.0"]
    activities: list[ActivityInterval]
    unscored: list[UnscoredInterval]


class ComponentTrackRow(LumenModel):
    video_time_s: float
    boxes_xyxy: list[Box] = Field(max_length=1)
    wrist_distance_px: float | None
    mask_outline_xy: list[tuple[int, int]] | None = None
    detector_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


def evaluate_pick_and_place(observations_path: Path, labels_path: Path, min_iou: float) -> dict:
    """Match each replay interval to at most one reference interval of the same action."""
    observations = AssemblyObservations.model_validate_json(observations_path.read_bytes())
    labels = AssemblyLabels.model_validate_json(labels_path.read_bytes())
    scope = observations.model_dump(exclude={"samples"})
    if scope != labels.model_dump(include=set(scope)):
        raise ValueError(
            "observations and labels must describe the same clip, camera, and workstation"
        )

    predicted = replay_pick_and_place(observations.samples)
    first = observations.samples[0].video_time_s
    last = observations.samples[-1].video_time_s
    return {
        **scope,
        "min_temporal_iou": min_iou,
        "sample_count": len(observations.samples),
        "predicted": [asdict(row) for row in predicted],
        "metrics": _score_intervals(predicted, labels, first, last, min_iou),
    }


def evaluate_component_track(
    track_path: Path,
    destination: Box,
    labels_path: Path | None,
    min_iou: float,
    *,
    absolute_release: bool = False,
) -> dict:
    """Detect from video cues and optionally score against a separate label file."""
    rows = TypeAdapter(list[ComponentTrackRow]).validate_json(
        track_path.read_text(encoding="utf-8-sig")
    )
    if not rows:
        raise ValueError("track must contain at least one sampled frame")
    samples = [
        ComponentSample(row.video_time_s, next(iter(row.boxes_xyxy), None), row.wrist_distance_px)
        for row in rows
    ]
    learned_track = "detector_confidence" in rows[0].model_fields_set
    relative_release = learned_track and not absolute_release
    predicted = detect_panel_transfer(
        samples,
        destination,
        relative_release=relative_release,
        allow_source_acquisition=learned_track,
    )
    report = {
        "method": "panel_detector_and_wrist_proximity"
        if learned_track
        else "prompted_component_track_and_wrist_proximity",
        "track_file": track_path.name,
        "destination_xyxy": destination,
        "release_rule": "absolute_or_relative" if relative_release else "absolute",
        "sample_count": len(samples),
        "predicted": [asdict(row) for row in predicted],
    }
    if labels_path is not None:
        labels = AssemblyLabels.model_validate_json(labels_path.read_bytes())
        report.update(labels.model_dump(exclude={"schema_version", "activities", "unscored"}))
        report["min_temporal_iou"] = min_iou
        report["metrics"] = _score_intervals(
            predicted, labels, samples[0].video_time_s, samples[-1].video_time_s, min_iou
        )
    return report


def _score_intervals(
    predicted: list[ActivityInterval],
    labels: AssemblyLabels,
    first: float,
    last: float,
    min_iou: float,
) -> dict:
    if not 0 < min_iou <= 1:
        raise ValueError("minimum temporal IoU must be in (0, 1]")
    for interval in [*labels.activities, *labels.unscored]:
        start, end = interval.start_video_time_s, interval.end_video_time_s
        if not (math.isfinite(start) and math.isfinite(end) and first <= start <= end <= last):
            raise ValueError("label intervals must be ordered and within the observed clip span")

    metrics = {}
    for action in ("pick", "place"):
        reference = [row for row in labels.activities if row.action == action]
        candidates = [row for row in predicted if row.action == action]
        scored = [
            row
            for row in candidates
            if not any(
                span.start_video_time_s <= row.start_video_time_s
                and row.end_video_time_s <= span.end_video_time_s
                for span in labels.unscored
            )
        ]
        pairs = []
        for ref_index, truth in enumerate(reference):
            for pred_index, prediction in enumerate(scored):
                iou = temporal_iou(
                    truth.start_video_time_s,
                    truth.end_video_time_s,
                    prediction.start_video_time_s,
                    prediction.end_video_time_s,
                )
                if iou >= min_iou:
                    pairs.append((-iou, ref_index, pred_index))

        matches = {}
        used = set()
        for _, ref_index, pred_index in sorted(pairs):
            if ref_index not in matches and pred_index not in used:
                matches[ref_index] = pred_index
                used.add(pred_index)

        tp = len(matches)
        metrics[action] = {
            "true_positives": tp,
            "false_positives": len(scored) - tp,
            "false_negatives": len(reference) - tp,
            "unscored_predictions": len(candidates) - len(scored),
            "precision": tp / len(scored) if scored else None,
            "recall": tp / len(reference) if reference else None,
            "mean_absolute_start_error_s": mean(
                abs(scored[p].start_video_time_s - reference[r].start_video_time_s)
                for r, p in matches.items()
            )
            if matches
            else None,
            "mean_absolute_end_error_s": mean(
                abs(scored[p].end_video_time_s - reference[r].end_video_time_s)
                for r, p in matches.items()
            )
            if matches
            else None,
        }

    return metrics
