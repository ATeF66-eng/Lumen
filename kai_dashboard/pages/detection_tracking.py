"""Detection & Tracking page shell.

Person and object detection with temporary track references supplied by the
detection and tracking workstream. That workstream is not connected in this
milestone, so both regions are labeled empty states naming the missing source.
Track IDs are temporary and camera-scoped; they are never employee identities.
"""

from __future__ import annotations

from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.config.pages import PAGES

__all__ = ["PAGE", "render"]

SLUG = "detection-tracking"
PAGE = next(page for page in PAGES if page.slug == SLUG)


def render() -> None:
    """Render the Detection & Tracking page shell."""

    render_page_header(PAGE)

    render_standard_section(
        "Person and object detection",
        "Detection results supplied by the detection and tracking workstream.",
        empty_title="Detection not connected",
        empty_message=(
            "Detection results appear once the detection and tracking workstream "
            "is connected. No detection is inferred or fabricated for this preview."
        ),
    )
    render_standard_section(
        "Temporary tracks",
        "Track references associated with detected people and objects over time.",
        empty_title="Tracking not connected",
        empty_message=(
            "Track references appear once the detection and tracking workstream is "
            "connected. Track IDs are temporary and camera-scoped; they are never "
            "employee identities."
        ),
    )
