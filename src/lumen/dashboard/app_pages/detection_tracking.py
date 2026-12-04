"""Detection & Tracking page — real detections, temporary tracks, and movement features."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.dashboard.components import (
    KpiCard,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
)
from lumen.dashboard.components.tables import data_table
from lumen.dashboard.data import (
    artifact_path,
    detection_class_summary,
    format_wall_clock,
    is_synthetic_run,
    load_detections,
    load_movement_features,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import active_run, load_repository, render_run_selector

PAGE = next(page for page in PAGES if page.slug == "detection-tracking")


def render() -> None:
    """Render the Detection & Tracking page from run JSONL artifacts."""
    repository = load_repository()
    runs = repository.list_runs(limit=200)

    if not runs:
        render_page_header(
            PAGE.title,
            PAGE.purpose,
            eyebrow=PAGE.group,
            status_label="No runs recorded",
            status_tone="warning",
            show_logo=True,
        )
        render_standard_section(
            "Person and object detections",
            "Persisted detections from `detections.jsonl`.",
            empty_title="No detection records yet",
            empty_message=(
                "Run `lumen demo` or `lumen run` to generate detections and temporary track "
                "records."
            ),
            empty_tone="info",
            eyebrow="Perception artifacts",
            key="detection_tracking_no_runs",
        )
        render_standard_section(
            "Movement feature windows",
            "Sliding-window movement features from `features.jsonl`.",
            empty_title="No movement feature windows",
            empty_message=(
                "Track IDs are temporary and per-run; movement windows appear once a run writes "
                "`features.jsonl`."
            ),
            eyebrow="Features",
            key="detection_tracking_no_features",
        )
        return

    selected_run = render_run_selector(
        runs,
        key="detection_tracking_run_selector",
        label="Active run",
    ) or active_run(runs)
    assert selected_run is not None
    manifest = selected_run.manifest
    synthetic = is_synthetic_run(selected_run)

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label="Synthetic demo artifacts" if synthetic else "Recorded run artifacts",
        status_tone="warning" if synthetic else "success",
        notice=(
            "Track IDs are temporary and scoped to a single run and camera; "
            "they are never person identities or cross-camera tracks."
        ),
        show_logo=True,
    )

    detections_path = artifact_path(selected_run, manifest.outputs.get("detections"))
    features_path = artifact_path(selected_run, manifest.outputs.get("features"))
    detections, total_detections = load_detections(detections_path, limit=1000)
    features, total_features = load_movement_features(features_path, limit=1000)

    counts = manifest.counts
    kpi_row(
        (
            KpiCard(
                "Detections",
                value=counts.get("detections", total_detections),
                context=f"{manifest.processed_frames} processed frames",
            ),
            KpiCard(
                "Temporary tracks",
                value=counts.get("tracked_persons"),
                context="Per-run temporary track references.",
                unavailable_reason="Track count unavailable in manifest.",
            ),
            KpiCard(
                "Poses / phones / PPE",
                value=f"{counts.get('poses', 0)} / {counts.get('phones', 0)} / {counts.get('ppe', 0)}",
                context="Manifest perception counts for this run.",
            ),
            KpiCard(
                "Feature windows",
                value=counts.get("feature_windows", total_features),
                context="Sliding-window movement observations.",
            ),
        ),
        key_prefix="detection_tracking_kpi",
    )

    classes = sorted({item.class_name for item in detections})
    tracks = sorted({item.track_id for item in detections if item.track_id is not None})
    filter_col1, filter_col2 = st.columns(2, gap="medium")
    with filter_col1:
        selected_class = st.selectbox(
            "Detection class",
            options=["all", *classes],
            key="detection_class_filter",
        )
    with filter_col2:
        track_options = ["all", *(str(track_id) for track_id in tracks)]
        selected_track = st.selectbox(
            "Temporary track id",
            options=track_options,
            key="detection_track_filter",
        )

    filtered_detections = [
        item
        for item in detections
        if (selected_class == "all" or item.class_name == selected_class)
        and (
            selected_track == "all"
            or (item.track_id is not None and str(item.track_id) == selected_track)
        )
    ]

    with panel(
        "Detection summary by class",
        eyebrow="Per-class breakdown",
        description="Aggregate confidence and temporary track coverage across loaded detections.",
        key="detection_summary_panel",
    ):
        summary_rows = detection_class_summary(filtered_detections)
        data_table(
            pd.DataFrame(summary_rows) if summary_rows else None,
            key="detection_summary_table",
            empty_title="No detections match filters",
            empty_description=(
                "Adjust the detection class or temporary track filter, or verify `detections.jsonl` exists."
            ),
            alt="Detection counts and confidence summary by class",
        )

    with panel(
        "Persisted detections",
        eyebrow="detections.jsonl",
        description="Frame-level object detections and temporary track associations.",
        key="detection_records_panel",
    ):
        det_rows = [
            {
                "Frame": item.frame_index,
                "Video time (s)": round(item.video_time_s, 2),
                "Timestamp": format_wall_clock(item.timestamp),
                "Class": item.class_name,
                "Confidence": round(item.confidence, 3),
                "Track": "n/a" if item.track_id is None else str(item.track_id),
                "Stitched from": "n/a" if item.stitched_from is None else str(item.stitched_from),
                "Phone confirmed": (
                    f"{item.phone_confirmation.hits}/{item.phone_confirmation.window} ({item.phone_confirmation.mode})"
                    if item.phone_confirmation is not None
                    else "no"
                ),
                "Model": item.model.name,
            }
            for item in filtered_detections[:500]
        ]
        data_table(
            pd.DataFrame(det_rows) if det_rows else None,
            columns={
                "Video time (s)": st.column_config.NumberColumn("Video time (s)", format="%.2f s"),
                "Confidence": st.column_config.NumberColumn("Confidence", format="%.3f"),
            },
            key="detection_records_table",
            empty_title="No detection records",
            empty_description="No matching detection rows were found in `detections.jsonl`.",
            alt="Persisted detection records for the selected run",
        )
        if total_detections > len(detections):
            st.caption(
                f"Loaded first {len(detections)} of {total_detections} detection records."
            )

    filtered_features = [
        item
        for item in features
        if selected_track == "all" or str(item.track_id) == selected_track
    ]
    with panel(
        "Temporary track movement features",
        eyebrow="features.jsonl",
        description=(
            "Windowed kinematic and posture observations derived from tracked boxes and COCO-17 "
            "keypoints. These are physical motion descriptors, never worker productivity scores."
        ),
        key="movement_features_panel",
    ):
        feature_rows = [
            {
                "Track": str(item.track_id),
                "Start (s)": round(item.window_start_video_time_s, 2),
                "End (s)": round(item.window_end_video_time_s, 2),
                "Frames": item.frame_count,
                "Pose frames": item.pose_frame_count,
                "Keypoint visibility": (
                    None
                    if item.visibility_coverage is None
                    else round(item.visibility_coverage, 2)
                ),
                "Centroid speed (px/s)": (
                    None
                    if item.centroid_speed_px_s is None
                    else round(item.centroid_speed_px_s, 2)
                ),
                "Norm. displacement": (
                    None
                    if item.normalized_keypoint_displacement is None
                    else round(item.normalized_keypoint_displacement, 3)
                ),
                "Posture": item.posture.value,
            }
            for item in filtered_features[:500]
        ]
        data_table(
            pd.DataFrame(feature_rows) if feature_rows else None,
            key="movement_features_table",
            empty_title="No movement feature windows",
            empty_description=(
                "No movement features match the selected track or `features.jsonl` was not emitted for this run."
            ),
            alt="Sliding-window movement features for temporary tracks",
        )
        if total_features > len(features):
            st.caption(
                f"Loaded first {len(features)} of {total_features} movement feature windows."
            )


if __name__ == "__main__":
    render()
