"""Demo Mode Camera Wall page (D1) — 2-6 synchronized replay tiles."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from lumen.config import get_settings
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
)
from lumen.dashboard.demo_data import (
    DEFAULT_DEMO_SESSION_PATH,
    format_demo_clock,
    load_demo_wall_tiles,
    timeline_anchor,
)
from lumen.dashboard.demo_wall_component import build_camera_wall_html
from lumen.dashboard.media import LocalMediaServer, StreamlitMediaAdapter
from lumen.dashboard.registry import DEMO_PAGES
from lumen.dashboard.runtime import load_repository
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL

PAGE = next(page for page in DEMO_PAGES if page.slug == "demo-camera-wall")


@st.cache_resource
def _get_media_server() -> LocalMediaServer:
    """Create a single loopback HTTP Range server for HTML video playback."""
    return LocalMediaServer()


def render() -> None:
    """Render the Demo Mode multi-camera synchronized replay wall."""
    repository = load_repository()
    settings = get_settings()
    public_demo = settings.is_public_demo
    session_path = (
        settings.public_demo_session_path
        if public_demo
        else DEFAULT_DEMO_SESSION_PATH
    )

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "SIMULATED / DEMO REPLAY · READ-ONLY"
            if public_demo
            else "SIMULATED / DEMO REPLAY"
        ),
        status_tone="warning",
        notice=(
            (
                f"{PUBLIC_DEMO_LABEL}. {PUBLIC_DEMO_FOOTNOTE} Synchronized playback uses four "
                "predetermined synthetic camera runs."
            )
            if public_demo
            else (
                "DEMO REPLAY: synchronized playback of real pre-processed pipeline runs on a shared "
                "synthetic timeline. Candidate events require human review. Live RTSP ingestion stays "
                "marked unavailable on Live Monitoring."
            )
        ),
        show_logo=True,
    )

    session, all_tiles = load_demo_wall_tiles(
        repository,
        session_path=session_path,
        max_tiles=6,
        allow_repository_fallback=not public_demo,
    )
    if not all_tiles:
        render_standard_section(
            "Camera wall tiles",
            "Seeded multi-camera replay runs.",
            empty_title="No Demo Mode runs seeded yet",
            empty_message=(
                "Run `lumen demo seed --manifest demo/demo.yaml` (or pass `--fallback-synthetic` "
                "when local videos are absent) to populate 2-6 synchronized camera runs."
            ),
            empty_tone="info",
            eyebrow="Demo replay",
            key="demo_camera_wall_empty",
        )
        return

    total_events = sum(len(tile.events) for tile in all_tiles)
    loop_duration_s = (
        session.loop_duration_s
        if session is not None
        else max(tile.offset_s + tile.loop_length_s for tile in all_tiles)
    )
    kpi_row(
        (
            KpiCard(
                "Wall tiles loaded",
                value=len(all_tiles),
                context="Synced replay feeds (2-6 recommended).",
                tone="warning",
                tone_label="SIMULATED / DEMO REPLAY",
            ),
            KpiCard(
                "Shared synthetic clock",
                value=f"{loop_duration_s:.1f}s loop",
                context=format_demo_clock(session, 0.0),
            ),
            KpiCard(
                "Candidate events queued",
                value=total_events,
                context="Head-blurred evidence clips ready for human review.",
            ),
            KpiCard(
                "Pipeline provenance",
                value="Synthetic fallback"
                if all(t.used_synthetic_fallback for t in all_tiles)
                else "Real pipeline",
                context="Annotated MP4 overlays rendered offline by Lumen.",
            ),
        ),
        key_prefix="demo_wall_kpi",
    )

    control_cols = st.columns([2, 1, 1])
    with control_cols[0]:
        default_count = min(len(all_tiles), 4)
        max_tiles = min(6, len(all_tiles))
        if max_tiles > 2:
            tile_count = st.slider(
                "Tiles to display",
                min_value=2,
                max_value=max_tiles,
                value=default_count,
                key="demo_wall_tile_count",
            )
        else:
            tile_count = len(all_tiles)
            st.caption(
                f"Displaying {tile_count} camera tile(s); seed up to 6 cameras for tile filtering."
            )
    with control_cols[1]:
        columns = st.selectbox(
            "Grid columns",
            options=[2, 3],
            index=0 if tile_count <= 4 else 1,
            key="demo_wall_columns",
        )
    with control_cols[2]:
        speed = st.selectbox(
            "Default speed",
            options=[0.5, 1.0, 2.0, 4.0],
            index=1,
            format_func=lambda v: f"{v:g}x",
            key="demo_wall_default_speed",
        )

    visible_tiles = all_tiles[:tile_count]
    media_urls: dict[str, str] = {}
    has_videos = any(tile.annotated_video_path is not None for tile in visible_tiles)
    if has_videos and public_demo:
        adapter = StreamlitMediaAdapter(
            allowed_root=settings.public_demo_paths.output_dir,
            allowed_files=[
                tile.annotated_video_path
                for tile in visible_tiles
                if tile.annotated_video_path is not None
            ],
        )
        for tile in visible_tiles:
            if tile.annotated_video_path is None:
                continue
            url = adapter.register(
                tile.annotated_video_path,
                coordinates=f"lumen-public-wall-{tile.camera_id}-{tile.run_id}",
            )
            if url is not None:
                media_urls[tile.run_id] = url
    elif has_videos:
        media_server = _get_media_server()
        for tile in visible_tiles:
            if tile.annotated_video_path is not None:
                media_urls[tile.run_id] = media_server.register(tile.annotated_video_path)

    rows = (len(visible_tiles) + columns - 1) // columns
    component_height = max(420, 110 + rows * 340)
    wall_html = build_camera_wall_html(
        visible_tiles,
        media_urls,
        timeline_start=timeline_anchor(session),
        loop_duration_s=loop_duration_s,
        columns=columns,
        initial_speed=speed,
    )
    components.html(wall_html, height=component_height, scrolling=True)

    with panel(
        "Synchronized camera runs",
        eyebrow="Demo session schedule",
        description="Underlying persisted pipeline runs mapped onto the shared replay clock.",
        key="demo_wall_schedule_panel",
    ):
        schedule_rows = [
            {
                "Camera": tile.camera_id,
                "Display name": tile.display_name,
                "Area": tile.area,
                "Run ID": tile.run_id,
                "Offset (s)": round(tile.offset_s, 1),
                "Loop (s)": round(tile.loop_length_s, 1),
                "Frames": tile.stored_run.manifest.processed_frames,
                "Candidates": len(tile.events),
                "Source": "Synthetic fallback" if tile.used_synthetic_fallback else "Real clip",
            }
            for tile in visible_tiles
        ]
        data_table(pd.DataFrame(schedule_rows), height=220)
        if session is not None:
            st.caption(f"Manifest: {Path(session.manifest_path).name} · Demo ID: {session.demo_id}")


if __name__ == "__main__":
    render()
