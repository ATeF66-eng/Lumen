"""Analytics & Reports page shell.

A chronological activity timeline and operational reports over a defined time
range. No activity data is recorded and no report exists, so the page shows
labeled empty regions naming the missing sources rather than fabricated
sequences, counts, or scores.
"""

from __future__ import annotations

from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.config.pages import PAGES

__all__ = ["PAGE", "render"]

SLUG = "analytics-reports"
PAGE = next(page for page in PAGES if page.slug == SLUG)


def render() -> None:
    """Render the Analytics & Reports page shell."""

    render_page_header(PAGE)

    render_standard_section(
        "Activity timeline",
        "Recorded activity in chronological order across a selected time range.",
        empty_title="No activity recorded",
        empty_message=(
            "The timeline appears once an event engine records candidates and a "
            "reviewer acts on them, so the range can be populated with real "
            "entries. The event engine is not connected in this milestone, and no "
            "timeline entries are fabricated for this preview."
        ),
    )
    render_standard_section(
        "Reports",
        "Prepared operational reports over a selected range, exported for review.",
        empty_title="No reports available",
        empty_message=(
            "Reports appear once the activity data source and report storage are "
            "connected. No report, count, rate, or score is generated for this "
            "preview."
        ),
    )
