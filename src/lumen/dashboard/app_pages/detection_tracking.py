"""Detection & Tracking page — real detections, temporary tracks, and movement features."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.auth.rbac import Permission
from lumen.dashboard.auth import require_dashboard_access
from lumen.dashboard.components import (
    KpiCard,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
)
from lumen.dashboard.components.tables import data_table
from lumen.dashboard.data import (
    RunSource,
    artifact_path,
    detection_class_summary,
    format_wall_clock,
    load_detections,
    load_movement_features,
    model_display_name,
    run_source,
    run_source_notice,
)
from lumen.dashboard.i18n import t
from lumen.dashboard.playback import render_playback
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository, render_run_selector

PAGE = next(page for page in PAGES if page.slug == "detection-tracking")


def render() -> None:
    """Render the Detection & Tracking page from run JSONL artifacts."""
    require_dashboard_access(Permission.RUNS_READ)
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
            scene="skeleton",
        )
        render_standard_section(
            "Person and object detections",
            "Objects detected in video frames.",
            empty_title="No detection records yet",
            empty_message=(
                "Process a recording to generate detections and temporary track "
                "records."
            ),
            empty_tone="info",
            eyebrow="Video detections",
            key="detection_tracking_no_runs",
        )
        render_standard_section(
            "Movement feature windows",
            "Movement and posture across short time windows.",
            empty_title="No movement feature windows",
            empty_message=(
                "Movement windows appear when sufficient tracking data is available."
            ),
            eyebrow="Features",
            key="detection_tracking_no_features",
        )
        return

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        notice="Temporary track IDs follow a detection within one run. A person may receive more than one ID.",
        show_logo=True,
        scene="skeleton",
    )
    selected_run = render_run_selector(
        runs, key="detection_tracking_run_selector", label="Analysis",
    )
    if selected_run is None:
        st.info("Select an analysis to inspect detections and movement.")
        return
    manifest = selected_run.manifest
    if run_source(selected_run) is not RunSource.RECORDED_ML:
        st.warning(run_source_notice(selected_run))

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
                unavailable_reason="This analysis did not record a track count.",
            ),
            KpiCard(
                "Poses / phones / PPE",
                value=" / ".join(str(counts.get(name, "—")) for name in ("poses", "phones", "ppe")),
                context="Recorded detections and pose outputs. Coverage varies by model and frame.",
            ),
            KpiCard(
                "Feature windows",
                value=counts.get("feature_windows", total_features),
                context="Sliding-window movement observations.",
            ),
        ),
        key_prefix="detection_tracking_kpi",
    )

    if artifact_path(selected_run, manifest.outputs.get("annotated_video")) is not None:
        with panel(
            "Playback", eyebrow="Annotated video", key="detection_playback_panel",
            description="The analyzed video with its observations on a time line.",
        ):
            render_playback(repository, selected_run, key="detections")

    classes = sorted({item.class_name for item in detections})
    tracks = sorted({item.track_id for item in detections if item.track_id is not None})
    filter_col1, filter_col2 = st.columns(2, gap="medium")
    with filter_col1:
        selected_class = st.selectbox(
            "Detection class",
            options=["all", *classes],
            format_func=t,
            key="detection_class_filter",
        )
    with filter_col2:
        track_options = ["all", *(str(track_id) for track_id in tracks)]
        selected_track = st.selectbox(
            "Temporary track id",
            options=track_options,
            format_func=t,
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
                "Adjust the detection class or temporary track filter."
            ),
            alt="Detection counts and confidence summary by class",
        )

    with panel(
        "Persisted detections",
        eyebrow="Frame observations",
        description="Frame-level object detections and temporary track associations.",
        key="detection_records_panel",
    ):
        det_rows = [
            {
                "Frame": item.frame_index,
                "Video time (s)": round(item.video_time_s, 2),
                "Timestamp": format_wall_clock(item.timestamp) if item.timestamp else "—",
                "Class": item.class_name,
                "Confidence": round(item.confidence, 3),
                "Track": "—" if item.track_id is None else str(item.track_id),
                "Stitched from": "—" if item.stitched_from is None else str(item.stitched_from),
                "Phone confirmed": (
                    f"{item.phone_confirmation.hits}/{item.phone_confirmation.window} ({item.phone_confirmation.mode})"
                    if item.phone_confirmation is not None
                    else "—"
                ),
                "Model": model_display_name(item.model.name),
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
            empty_description="No matching frame observations were found.",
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
        eyebrow="Movement over time",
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
                    "—"
                    if item.visibility_coverage is None
                    else f"{item.visibility_coverage:.2f}"
                ),
                "Centroid speed (px/s)": (
                    "—"
                    if item.centroid_speed_px_s is None
                    else f"{item.centroid_speed_px_s:.2f}"
                ),
                "Norm. displacement": (
                    "—"
                    if item.normalized_keypoint_displacement is None
                    else f"{item.normalized_keypoint_displacement:.3f}"
                ),
                "Posture": "Undetermined" if item.posture.value == "unknown" else item.posture.value.title(),
            }
            for item in filtered_features[:500]
        ]
        data_table(
            pd.DataFrame(feature_rows) if feature_rows else None,
            key="movement_features_table",
            empty_title="No movement feature windows",
            empty_description=(
                "This analysis has no recorded movement windows for the current selection."
            ),
            alt="Sliding-window movement features for temporary tracks",
        )
        if total_features > len(features):
            st.caption(
                f"Loaded first {len(features)} of {total_features} movement feature windows."
            )

    with st.expander("Model and processing details"):
        st.json([model.model_dump(mode="json") for model in manifest.models])


if __name__ == "__main__":
    render()
