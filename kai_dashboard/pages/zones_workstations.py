"""Zones & Workstations page shell.

Zone and workstation profiles tell the event engine where a rule applies. Both
need configuration storage, which does not exist yet, so the page shows labeled
empty regions instead of invented profiles.
"""

from __future__ import annotations

from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.config.pages import PAGES

__all__ = ["PAGE", "render"]

SLUG = "zones-workstations"
PAGE = next(page for page in PAGES if page.slug == SLUG)


def render() -> None:
    """Render the Zones & Workstations page shell."""

    render_page_header(PAGE)

    render_standard_section(
        "Zone profiles",
        "Named zones, their camera coverage, and the rules attached to each one.",
        empty_title="No zone profiles configured",
        empty_message=(
            "Zone profiles appear once configuration storage is connected. Until "
            "then no zone geometry, boundary, or rule assignment is defined or "
            "assumed."
        ),
    )
    render_standard_section(
        "Workstation profiles",
        "Workstation definitions that scope rules to a specific position.",
        empty_title="No workstation profiles configured",
        empty_message=(
            "Workstation profiles appear once configuration storage is connected. "
            "No workstation is created, named, or mapped to a camera for this "
            "preview."
        ),
    )
