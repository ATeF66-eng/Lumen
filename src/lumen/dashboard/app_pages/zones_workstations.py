"""Zones & Workstations page — real YAML zone polygons and workstation profiles."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
)
from lumen.dashboard.data import (
    discover_workstation_configs,
    discover_zone_configs,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository
from lumen.schemas import OccupancyWindow

PAGE = next(page for page in PAGES if page.slug == "zones-workstations")


def _format_occupancy(windows: list[OccupancyWindow]) -> str:
    if not windows:
        return "none configured"
    parts = [
        f"{','.join(win.days)} {win.start_time}-{win.end_time} ({win.timezone})"
        for win in windows
    ]
    return "; ".join(parts)


def render() -> None:
    """Render the Zones & Workstations page from validated YAML configs."""
    repository = load_repository()
    runs = repository.list_runs(limit=50)

    zone_configs, zone_errors = discover_zone_configs(runs)
    workstation_configs, ws_errors = discover_workstation_configs(runs)

    total_zones = sum(len(zfile.zones) for _, zfile in zone_configs)
    enabled_zones = sum(
        1 for _, zfile in zone_configs for zone in zfile.zones if zone.enabled
    )
    cameras = sorted(
        {zfile.camera_id for _, zfile in zone_configs}
        | {profile.camera_id for _, profile in workstation_configs}
    )

    has_configs = bool(zone_configs or workstation_configs)
    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Validated YAML configs loaded (read-only)"
            if has_configs
            else "No zone or workstation configs found"
        ),
        status_tone="success" if has_configs else "warning",
        notice=(
            "Zone polygons and workstation profiles are read-only here. Use `lumen zones draw` "
            "and YAML configuration files under `configs/` to author or update geometry."
        ),
        show_logo=True,
    )

    kpi_row(
        (
            KpiCard(
                "Zone files",
                value=len(zone_configs),
                context="Validated YAML zone documents.",
            ),
            KpiCard(
                "Configured zones",
                value=total_zones,
                context=f"{enabled_zones} enabled · {total_zones - enabled_zones} disabled",
            ),
            KpiCard(
                "Workstation profiles",
                value=len(workstation_configs),
                context="Validated task-context profiles.",
            ),
            KpiCard(
                "Cameras configured",
                value=len(cameras) if cameras else None,
                context=", ".join(cameras) if cameras else None,
                unavailable_reason="No cameras referenced by zone or workstation YAML files.",
            ),
        ),
        key_prefix="zones_ws_kpi",
    )

    for error in (*zone_errors, *ws_errors):
        st.warning(f"Skipped invalid configuration file: {error}", icon=":material/warning:")

    with panel(
        "Zone profiles",
        eyebrow="Polygon geometry",
        description="Static native-pixel polygons checked against person bounding-box foot points.",
        key="zones_panel",
    ):
        zone_rows = [
            {
                "Zone id": zone.id,
                "Name": zone.name,
                "Camera": zone.camera_id,
                "Kind": zone.kind.value,
                "Resolution": f"{zone.resolution[0]}x{zone.resolution[1]}",
                "Vertices": len(zone.polygon),
                "Emit entry": "yes" if zone.emit_entry else "no",
                "Enabled": "yes" if zone.enabled else "no",
                "Source": source,
                "Notes": zone.notes or "",
            }
            for source, zfile in zone_configs
            for zone in zfile.zones
        ]
        data_table(
            pd.DataFrame(zone_rows) if zone_rows else None,
            key="zones_table",
            empty_title="No zone profiles configured",
            empty_description=(
                "Create a zone YAML file with `lumen zones draw --video <path> --camera-id <id>` "
                "or place validated files in `configs/zones/`."
            ),
            alt="Configured polygon zones",
        )
        if zone_configs:
            with st.expander("Zone polygon coordinates", expanded=False):
                st.json(
                    {
                        f"{zfile.camera_id}:{zone.id}": {
                            "source": source,
                            "resolution": list(zone.resolution),
                            "polygon": [list(pt) for pt in zone.polygon],
                        }
                        for source, zfile in zone_configs
                        for zone in zfile.zones
                    }
                )

    with panel(
        "Workstation profiles",
        eyebrow="Task context",
        description=(
            "Workstation occupancy windows and rule context. Stationary-task flags prevent "
            "expected stillness from triggering inactivity candidates."
        ),
        key="workstations_panel",
    ):
        ws_rows = [
            {
                "Workstation id": profile.id,
                "Name": profile.name,
                "Camera": profile.camera_id,
                "Zones": ", ".join(profile.zone_ids),
                "Expected occupancy": _format_occupancy(profile.expected_occupancy),
                "Stationary task": "yes" if profile.stationary_task else "no",
                "Allowed wait": "yes" if profile.allowed_wait else "no",
                "Rule overrides": len(profile.rule_overrides),
                "Source": source,
                "Notes": profile.notes or "",
            }
            for source, profile in workstation_configs
        ]
        data_table(
            pd.DataFrame(ws_rows) if ws_rows else None,
            key="workstations_table",
            empty_title="No workstation profiles configured",
            empty_description=(
                "Add validated workstation YAML profiles under `configs/workstations/` and "
                "reference them via `context.workstation_files` in your run config."
            ),
            alt="Configured workstation profiles",
        )

    with panel(
        "Interactive zone editor",
        eyebrow="Authoring",
        description="Polygon drawing and configuration editing inside the browser.",
        key="zones_editor_unavailable",
    ):
        empty_state(
            "Browser zone editing unavailable",
            "Dashboard configuration views are read-only. Use `lumen zones draw` to draw "
            "polygons on the first video frame and `lumen validate-config` to verify YAML files.",
            tone="info",
        )


if __name__ == "__main__":
    render()
