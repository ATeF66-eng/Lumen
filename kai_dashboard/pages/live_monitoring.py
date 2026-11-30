"""Live Monitoring page shell.

The live view and detection overlay need camera ingestion plus detection and
tracking, none of which exist yet. Nothing is streamed, synthesized, or drawn.
"""

from __future__ import annotations

from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.config.pages import PAGES

__all__ = ["PAGE", "render"]

SLUG = "live-monitoring"
PAGE = next(page for page in PAGES if page.slug == SLUG)


def render() -> None:
    """Render the Live Monitoring page shell."""

    render_page_header(PAGE)

    render_standard_section(
        "Annotated live view",
        "Selected camera feed with operator annotations and the active time window.",
        empty_title="No live camera feed",
        empty_message=(
            "Live frames appear only after an authorized camera ingestion service is "
            "connected and permissioned. No placeholder video or simulated feed is "
            "shown."
        ),
    )
    render_standard_section(
        "Detection overlay",
        "Temporary track boxes supplied by the detection and tracking workstream.",
        empty_title="Detection overlay unavailable",
        empty_message=(
            "Overlay geometry depends on the detection and tracking modules, which "
            "are not integrated yet. Track IDs are temporary and camera-scoped; they "
            "are not employee identities."
        ),
    )
