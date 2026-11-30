"""Page modules for the KAI dashboard.

Each module renders one registered page from ``kai_dashboard.config.pages``. Six
pages are shells: every region that will later hold live operational data is an
explicit unavailable placeholder or empty state that names the missing source.

Two pages render the deterministic Mock Data layer through the repository
interface: Overview (summary KPIs and recent candidates) and Events & Review
(candidate queue, detail, and human review). Both label the records as Mock Data
on the page and keep the unavailable/empty fallback for an empty repository.
"""

from __future__ import annotations

from typing import Callable

from kai_dashboard.config.pages import PAGES
from kai_dashboard.pages import (
    analytics_reports,
    detection_tracking,
    events_review,
    live_monitoring,
    overview,
    settings_access,
    system_health,
    zones_workstations,
)

__all__ = ["RENDERERS"]

PageRenderer = Callable[[], None]

#: Slug -> render function. Extend here when a shell module is added.
RENDERERS: dict[str, PageRenderer] = {
    "overview": overview.render,
    "live-monitoring": live_monitoring.render,
    "detection-tracking": detection_tracking.render,
    "events-review": events_review.render,
    "zones-workstations": zones_workstations.render,
    "analytics-reports": analytics_reports.render,
    "system-health": system_health.render,
    "settings-access": settings_access.render,
}

# Fail fast if a registry entry and a renderer drift apart, instead of raising
# a KeyError only when an operator opens the affected page.
_expected_slugs = {page.slug for page in PAGES}
if set(RENDERERS) != _expected_slugs:
    raise RuntimeError(
        "RENDERERS must cover exactly the registered pages: "
        f"missing={sorted(_expected_slugs - set(RENDERERS))}, "
        f"unregistered={sorted(set(RENDERERS) - _expected_slugs)}"
    )
