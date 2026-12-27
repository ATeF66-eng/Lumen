"""Zones & Workstations page — real YAML zone polygons and workstation profiles."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import require_dashboard_access
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    kpi_row,
    panel,
    render_page_header,
)
from lumen.dashboard.data import (
    discover_workstation_configs,
    discover_zone_configs,
    recorded_ml_runs,
)
from lumen.dashboard.i18n import own, t
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.zone_editor import render_zone_geometry_rgb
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


def _configuration_source(source: str, kind: str) -> str:
    if source == f"configs/{kind}/example_cam01.yaml":
        return "Sample configuration"
    if source == f"configs/{kind}/demo.yaml":
        return "Illustrative scenario"
    return "Camera configuration"


def render() -> None:
    """Render the Zones & Workstations page from validated YAML configs."""
    access = require_dashboard_access(Permission.ZONES_READ)
    public_demo = get_settings().is_public_demo
    repository = load_repository()
    runs = repository.list_runs(limit=50)

    runs = runs if public_demo else recorded_ml_runs(runs)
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
            "Configuration library"
            if has_configs
            else "No zone or workstation configs found"
        ),
        status_tone="success" if has_configs else "warning",
        notice="Browse camera geometry and workstation profiles. Sample files illustrate configuration.",
        show_logo=True,
        scene="zones",
    )

    if not public_demo and access.can(Permission.ZONES_WRITE):
        st.page_link("app_pages/draw_zones.py", label="Open Draw Zones", icon=":material/draw:")

    kpi_row(
        (
            KpiCard(
                "Zone files",
                value=len(zone_configs),
                context="Validated YAML zone documents.",
            ),
            KpiCard(
                "Zone definitions",
                value=total_zones,
                context=f"{enabled_zones} enabled · {total_zones - enabled_zones} disabled",
            ),
            KpiCard(
                "Workstation profiles",
                value=len(workstation_configs),
                context="Validated task-context profiles.",
            ),
            KpiCard(
                "Referenced source IDs",
                value=len(cameras) if cameras else None,
                context=own(", ".join(cameras)) if cameras else None,
                unavailable_reason="No cameras referenced by zone or workstation YAML files.",
            ),
        ),
        key_prefix="zones_ws_kpi",
    )

    if zone_errors or ws_errors:
        with st.expander("Configuration validation details"):
            for error in (*zone_errors, *ws_errors):
                st.text(error)

    with panel(
        "Zone profiles",
        eyebrow="Polygon geometry",
        description="Areas defined on the video frame for location-based observations.",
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
                "Source": _configuration_source(source, "zones"),
            }
            for source, zfile in zone_configs
            for zone in zfile.zones
        ]
        data_table(
            pd.DataFrame(zone_rows) if zone_rows else None,
            key="zones_table",
            empty_title="No zone profiles configured",
            empty_description=(
                "Use Draw Zones to define areas on a recording."
            ),
            alt="Configured polygon zones",
        )
        if zone_configs:
            with st.expander("Preview zone geometry"):
                options = range(len(zone_configs))
                index = st.selectbox(
                    "Zone configuration", options,
                    format_func=lambda index: t(
                        f"{own(zone_configs[index][1].camera_id)} · "
                        f"{_configuration_source(zone_configs[index][0], 'zones')}"
                    ),
                )
                source, geometry = zone_configs[index]
                st.image(
                    render_zone_geometry_rgb(geometry),
                    caption=f"{own(geometry.camera_id)} · {_configuration_source(source, 'zones')}",
                    width=600,
                )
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
                "Source": _configuration_source(source, "workstations"),
            }
            for source, profile in workstation_configs
        ]
        data_table(
            pd.DataFrame(ws_rows) if ws_rows else None,
            key="workstations_table",
            empty_title="No workstation profiles configured",
            empty_description=(
                "Workstation occupancy and task context appear here when a profile is available."
            ),
            alt="Configured workstation profiles",
        )



if __name__ == "__main__":
    render()
