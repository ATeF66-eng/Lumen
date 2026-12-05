"""Dashboard page registry.

Single source of truth for Lumen's eight core dashboard pages, workspace tool
pages, and Demo Mode pages. Navigation, shell chrome, and tests read from this
module so a page cannot silently drift out of the registered page set.

Configuration only: no Streamlit imports, no markup, and no data access.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DEFAULT_PAGE_SLUG",
    "DEMO_PAGES",
    "EXPECTED_PAGE_COUNT",
    "PAGES",
    "TOOL_PAGES",
    "PageDefinition",
    "validate_demo_pages",
    "validate_pages",
]


@dataclass(frozen=True, slots=True)
class PageDefinition:
    """Immutable definition of one dashboard page."""

    slug: str
    module_name: str
    title: str
    icon: str
    purpose: str
    group: str


#: Exactly eight pages, in registered order.
PAGES: Final[tuple[PageDefinition, ...]] = (
    PageDefinition(
        slug="overview",
        module_name="overview",
        title="Overview",
        icon=":material/dashboard:",
        purpose="Operational summary of recorded runs, camera coverage, and pending event candidates.",
        group="Operations",
    ),
    PageDefinition(
        slug="live-monitoring",
        module_name="live_monitoring",
        title="Live Monitoring",
        icon=":material/live_tv:",
        purpose="Recorded annotated run playback and live RTSP ingestion availability status.",
        group="Operations",
    ),
    PageDefinition(
        slug="detection-tracking",
        module_name="detection_tracking",
        title="Detection & Tracking",
        icon=":material/person_search:",
        purpose="Persisted person/object detections, temporary per-run tracks, and movement feature windows.",
        group="Operations",
    ),
    PageDefinition(
        slug="events-review",
        module_name="events_review",
        title="Events & Review",
        icon=":material/fact_check:",
        purpose="Rule-generated event candidates, supporting evidence, human review decisions, and audit history.",
        group="Review",
    ),
    PageDefinition(
        slug="zones-workstations",
        module_name="zones_workstations",
        title="Zones & Workstations",
        icon=":material/layers:",
        purpose="Configured static polygon zones and workstation task profiles loaded from YAML.",
        group="Configuration",
    ),
    PageDefinition(
        slug="analytics-reports",
        module_name="analytics_reports",
        title="Analytics & Reports",
        icon=":material/insights:",
        purpose="Review-based rule precision, candidate activity timelines, runtime latency, and evaluation status.",
        group="Analytics",
    ),
    PageDefinition(
        slug="system-health",
        module_name="system_health",
        title="System Health",
        icon=":material/monitor_heart:",
        purpose="Repository health, run runtime metrics, model provenance, and camera motion diagnostics.",
        group="Operations",
    ),
    PageDefinition(
        slug="settings-access",
        module_name="settings_access",
        title="Settings & Access",
        icon=":material/settings:",
        purpose="Append-only repository audit trail, read-only runtime settings, privacy defaults, and access status.",
        group="Configuration",
    ),
)

#: Interactive upload & processing workspace page alongside the 8 core pages.
TOOL_PAGES: Final[tuple[PageDefinition, ...]] = (
    PageDefinition(
        slug="upload-run",
        module_name="upload_run",
        title="Upload & Run",
        icon=":material/upload_file:",
        purpose="Upload a video clip, choose pipeline configuration/zones, run inference, and inspect results.",
        group="Workspace",
    ),
    PageDefinition(
        slug="draw-zones",
        module_name="draw_zones",
        title="Draw Zones",
        icon=":material/polyline:",
        purpose="Draw native-pixel polygon zones on a video frame and save validated YAML files.",
        group="Workspace",
    ),
)

#: Demo Mode pages mounted alongside the eight core pages under a dedicated section.
DEMO_PAGES: Final[tuple[PageDefinition, ...]] = (
    PageDefinition(
        slug="demo-camera-wall",
        module_name="demo_camera_wall",
        title="Camera Wall",
        icon=":material/grid_view:",
        purpose="Synchronized 2-6 tile demo replay wall driven by one shared synthetic timeline.",
        group="Demo Mode",
    ),
    PageDefinition(
        slug="demo-alert-center",
        module_name="demo_alert_center",
        title="Alert Center",
        icon=":material/notifications_active:",
        purpose="Clock-driven candidate alert popups, bilingual templates, and inline clip review.",
        group="Demo Mode",
    ),
    PageDefinition(
        slug="demo-feature-map",
        module_name="demo_feature_map",
        title="Feature Map",
        icon=":material/checklist:",
        purpose="Truthful capability matrix loaded from docs/features.yaml for operator/stakeholder review.",
        group="Demo Mode",
    ),
)

#: Number of registered pages. Kept explicit so a page-set change is deliberate.
EXPECTED_PAGE_COUNT: Final[int] = 8

#: Default entry route. Derived from the registry so the slug is never duplicated.
DEFAULT_PAGE_SLUG: Final[str] = PAGES[0].slug


def _validate_page_entries(pages: Sequence[PageDefinition]) -> list[str]:
    problems: list[str] = []
    seen_slugs: set[str] = set()
    seen_modules: set[str] = set()
    for page in pages:
        if not page.slug.strip():
            problems.append("every page needs a non-empty slug")
        elif page.slug in seen_slugs:
            problems.append(f"duplicate page slug {page.slug!r}")
        else:
            seen_slugs.add(page.slug)

        if not page.module_name.strip():
            problems.append(f"page {page.slug!r} has an empty module_name")
        elif page.module_name in seen_modules:
            problems.append(f"duplicate module_name {page.module_name!r}")
        else:
            seen_modules.add(page.module_name)

        for field_name in ("title", "icon", "purpose", "group"):
            value = getattr(page, field_name)
            if not value or not value.strip():
                problems.append(f"page {page.slug!r} has an empty {field_name}")
    return problems


def validate_pages(pages: Sequence[PageDefinition] = PAGES) -> tuple[str, ...]:
    """Return configuration problems for core ``pages``; empty means valid."""
    problems: list[str] = []

    if len(pages) != EXPECTED_PAGE_COUNT:
        problems.append(
            f"the registry must contain exactly {EXPECTED_PAGE_COUNT} pages, "
            f"got {len(pages)}"
        )

    problems.extend(_validate_page_entries(pages))
    return tuple(problems)


def validate_demo_pages(
    pages: Sequence[PageDefinition] = DEMO_PAGES,
    *,
    core_pages: Sequence[PageDefinition] = PAGES,
) -> tuple[str, ...]:
    """Return configuration problems for Demo Mode pages; empty means valid."""
    problems = _validate_page_entries(pages)
    core_slugs = {page.slug for page in core_pages}
    core_modules = {page.module_name for page in core_pages}
    for page in pages:
        if page.slug in core_slugs:
            problems.append(f"demo page slug collides with core page: {page.slug!r}")
        if page.module_name in core_modules:
            problems.append(f"demo module collides with core page: {page.module_name!r}")
    return tuple(problems)
