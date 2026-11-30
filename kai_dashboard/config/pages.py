"""Dashboard page registry.

Single source of truth for the eight registered dashboard pages. Navigation,
page chrome, and tests read from this module so a page cannot silently drift
out of the registered page set.

The page titles are a **proposal pending product-owner confirmation**. They are
defined here and nowhere else, so a rename is a one-line change.

Configuration only: no Streamlit imports, no markup, and no data access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence

__all__ = ["DEFAULT_PAGE_SLUG", "PAGES", "PageDefinition", "validate_pages"]


@dataclass(frozen=True, slots=True)
class PageDefinition:
    """Immutable definition of one dashboard page.

    Attributes:
        slug: Stable identifier used for routing and tests.
        title: Operator-facing page name.
        icon: Material icon string, for example ``":material/dashboard:"``.
        purpose: One sentence describing what the page is for.
        group: Navigation group, used to cluster related pages.
    """

    slug: str
    title: str
    icon: str
    purpose: str
    group: str


#: Exactly eight pages, in registered order.
PAGES: Final[tuple[PageDefinition, ...]] = (
    PageDefinition(
        slug="overview",
        title="Overview",
        icon=":material/dashboard:",
        purpose=(
            "Operational summary of the site once upstream data sources are "
            "connected."
        ),
        group="Operations",
    ),
    PageDefinition(
        slug="live-monitoring",
        title="Live Monitoring",
        icon=":material/live_tv:",
        purpose=(
            "Annotated live camera view once camera ingestion and detection "
            "exist."
        ),
        group="Operations",
    ),
    PageDefinition(
        slug="detection-tracking",
        title="Detection & Tracking",
        icon=":material/person_search:",
        purpose=(
            "Person and object detection with temporary track references once "
            "the detection and tracking workstream is connected."
        ),
        group="Operations",
    ),
    PageDefinition(
        slug="events-review",
        title="Events & Review",
        icon=":material/fact_check:",
        purpose=(
            "Rule-generated event candidates and the human review decision that "
            "follows. A candidate is never a confirmed violation."
        ),
        group="Review",
    ),
    PageDefinition(
        slug="zones-workstations",
        title="Zones & Workstations",
        icon=":material/layers:",
        purpose="Zone and workstation profile configuration.",
        group="Configuration",
    ),
    PageDefinition(
        slug="analytics-reports",
        title="Analytics & Reports",
        icon=":material/insights:",
        purpose=(
            "Activity timeline and operational reports over a defined time range "
            "once data sources are connected."
        ),
        group="Analytics",
    ),
    PageDefinition(
        slug="system-health",
        title="System Health",
        icon=":material/monitor_heart:",
        purpose=(
            "Camera inventory, connection state, and service health once "
            "upstream services are connected."
        ),
        group="Operations",
    ),
    PageDefinition(
        slug="settings-access",
        title="Settings & Access",
        icon=":material/settings:",
        purpose=(
            "Audit trail, access roles, and retention settings. An informational "
            "shell only in this milestone."
        ),
        group="Configuration",
    ),
)

#: Number of registered pages. Kept explicit so a page-set change is deliberate.
EXPECTED_PAGE_COUNT: Final[int] = 8

#: The only default entry route. Derived from the registry so the slug is never
#: duplicated in the entrypoint or in tests.
DEFAULT_PAGE_SLUG: Final[str] = PAGES[0].slug


def validate_pages(pages: Sequence[PageDefinition] = PAGES) -> tuple[str, ...]:
    """Return configuration problems for ``pages``; empty means valid.

    Args:
        pages: Page definitions to validate. Defaults to the registered set.

    Returns:
        A tuple of human-readable problems. Empty when the registry is valid.
    """

    problems: list[str] = []

    if len(pages) != EXPECTED_PAGE_COUNT:
        problems.append(
            f"the registry must contain exactly {EXPECTED_PAGE_COUNT} pages, "
            f"got {len(pages)}"
        )

    seen_slugs: set[str] = set()
    for page in pages:
        if not page.slug.strip():
            problems.append("every page needs a non-empty slug")
        elif page.slug in seen_slugs:
            problems.append(f"duplicate page slug {page.slug!r}")
        else:
            seen_slugs.add(page.slug)

        for field_name in ("title", "icon", "purpose", "group"):
            value = getattr(page, field_name)
            if not value or not value.strip():
                problems.append(f"page {page.slug!r} has an empty {field_name}")

    return tuple(problems)
