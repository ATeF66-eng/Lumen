"""System Health page shell.

Camera inventory, connection state, and service health come from a camera
ingestion service and backend services that do not exist yet. No camera is
registered, named, or reported as online, and no service is reported healthy.
"""

from __future__ import annotations

from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.config.pages import PAGES

__all__ = ["PAGE", "render"]

SLUG = "system-health"
PAGE = next(page for page in PAGES if page.slug == SLUG)


def render() -> None:
    """Render the System Health page shell."""

    render_page_header(PAGE)

    render_standard_section(
        "Camera inventory",
        "Authorized cameras registered with the platform and the zone each covers.",
        empty_title="No cameras registered",
        empty_message=(
            "Camera records appear once an authorized camera ingestion service is "
            "connected. No camera is invented for this preview, and none is "
            "presented as connected."
        ),
    )
    render_standard_section(
        "Connection state",
        "Per-camera health reported by the ingestion service.",
        empty_title="Connection state unavailable",
        empty_message=(
            "Connection state depends on the camera ingestion service, which is not "
            "connected yet. Stale or missing signals are reported honestly rather "
            "than inferred."
        ),
    )
    render_standard_section(
        "Service health",
        "Backend service availability and latency reported by the platform.",
        empty_title="Service health unavailable",
        empty_message=(
            "Service health appears once the backend services are deployed and "
            "expose status. No service is reported as running, and no uptime or "
            "latency value is estimated for this preview."
        ),
    )
