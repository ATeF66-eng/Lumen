"""Demo Mode Camera Wall page (D1) — 2-6 synchronized replay tiles."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import current_dashboard_session_token, require_dashboard_access
from lumen.dashboard.camera_wall_media import issue_wall_media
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
    load_demo_wall_tiles,
    timeline_anchor,
    wall_source,
    wall_summary,
)
from lumen.dashboard.demo_wall_component import build_camera_wall_html
from lumen.dashboard.media import StreamlitMediaAdapter
from lumen.dashboard.registry import DEMO_PAGES
from lumen.dashboard.runtime import load_repository
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL

PAGE = next(page for page in DEMO_PAGES if page.slug == "demo-camera-wall")


def render() -> None:
    """Render the Demo Mode multi-camera synchronized replay wall."""
    context = require_dashboard_access(Permission.RUNS_READ)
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
            else "Recorded playback"
        ),
        status_tone="warning" if public_demo else "info",
        notice=(
            (
                f"{PUBLIC_DEMO_LABEL}. {PUBLIC_DEMO_FOOTNOTE} Synchronized playback uses four "
                "predetermined synthetic camera runs."
            )
            if public_demo
            else None
        ),
        show_logo=True,
        scene="screens",
    )

    session, all_tiles = load_demo_wall_tiles(
        repository,
        session_path=session_path,
        max_tiles=6,
        allow_repository_fallback=not public_demo,
        recorded_presentation=not public_demo,
    )
    if not all_tiles:
        render_standard_section(
            "Camera wall tiles",
            "Annotated playback from stored camera runs.",
            empty_title="No annotated recordings available",
            empty_message=(
                "The public replay has no available clips." if public_demo
                else "Process a recording with the real model pipeline to add it to the wall."
            ),
            empty_tone="info",
            eyebrow="Playback",
            key="demo_camera_wall_empty",
        )
        return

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
    loop_duration_s = (
        session.loop_duration_s
        if session is not None
        else max(tile.offset_s + tile.loop_length_s for tile in visible_tiles)
    )
    camera_count, run_count, provenance = wall_summary(visible_tiles)
    kpi_row(
        (
            KpiCard("Camera sources", camera_count),
            KpiCard("Playback tiles", len(visible_tiles), context=f"{run_count} analysis runs"),
            KpiCard("Playback loop", f"{loop_duration_s:.1f} s"),
            KpiCard("Source", provenance),
        ),
        key_prefix="demo_wall_kpi",
    )
    media_urls: dict[str, str] = {}
    media_proofs: dict[str, str] = {}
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
    elif has_videos and context.is_authenticated:
        session_token = current_dashboard_session_token()
        if session_token is not None:
            for tile in visible_tiles:
                if tile.annotated_video_path is None:
                    continue
                grant = issue_wall_media(tile.stored_run, session_token)
                if grant is not None:
                    media_urls[tile.run_id], media_proofs[tile.run_id] = grant

    rows = (len(visible_tiles) + columns - 1) // columns
    component_height = max(420, 110 + rows * 340)
    wall_html = build_camera_wall_html(
        visible_tiles,
        media_urls,
        timeline_start=timeline_anchor(session) if public_demo else None,
        loop_duration_s=loop_duration_s,
        columns=columns,
        initial_speed=speed,
        media_proofs=media_proofs,
    )
    components.html(wall_html, height=component_height, scrolling=True)

    with panel(
        "Synchronized camera runs",
        eyebrow="Playback details",
        description="Each tile shows one analysis on the shared playback clock.",
        key="demo_wall_schedule_panel",
    ):
        schedule_rows = [
            {
                "Camera": tile.camera_id,
                "Display name": tile.display_name,
                "Area": tile.area,
                "Offset (s)": round(tile.offset_s, 1),
                "Loop (s)": round(tile.loop_length_s, 1),
                "Frames": tile.stored_run.manifest.processed_frames,
                "Candidates": len(tile.events),
                "Source": wall_source(tile).value,
            }
            for tile in visible_tiles
        ]
        data_table(pd.DataFrame(schedule_rows), height=220)


if __name__ == "__main__":
    render()
