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

from lumen.auth.rbac import Permission

__all__ = [
    "DEFAULT_PAGE_SLUG",
    "DEMO_PAGES",
    "EXPECTED_PAGE_COUNT",
    "GUEST_PAGE",
    "PAGES",
    "PAGE_PERMISSIONS",
    "TOOL_PAGES",
    "PageDefinition",
    "permission_for_page",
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
        purpose="View live camera detections and tracking.",
        group="Operations",
    ),
    PageDefinition(
        slug="detection-tracking",
        module_name="detection_tracking",
        title="Detection & Tracking",
        icon=":material/person_search:",
        purpose="Inspect person and object detections, temporary tracks, and movement over time.",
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
        purpose="Browse saved zones and workstation profiles for recorded analyses.",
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
        purpose="Inspect repository access, historical processing metrics, and camera stability.",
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
    PageDefinition(
        slug="rule-builder",
        module_name="rule_builder",
        title="Rule Builder",
        icon=":material/rule_settings:",
        purpose="Write and check drafts of the safety rules. A draft changes nothing that runs.",
        group="Workspace",
    ),
    PageDefinition(
        slug="scheduled-reports",
        module_name="scheduled_reports",
        title="Scheduled Reports",
        icon=":material/schedule_send:",
        purpose="Read the reports made for you, and plan when new ones are made.",
        group="Workspace",
    ),
    PageDefinition(
        slug="assistant",
        module_name="assistant",
        title="Assistant",
        icon=":material/forum:",
        purpose="Ask about your events, training, and how to use Lumen.",
        group="Workspace",
    ),
    PageDefinition(
        slug="train-models",
        module_name="train_models",
        title="Train Models",
        icon=":material/model_training:",
        purpose="Improve the detection models with the events you reviewed.",
        group="Workspace",
    ),
    PageDefinition(
        slug="alerts",
        module_name="alerts",
        title="Alerts",
        icon=":material/campaign:",
        purpose="Get a Telegram message when Lumen sees a possible event, live or in a video.",
        group="Workspace",
    ),
    PageDefinition(
        slug="workers",
        module_name="workers",
        title="Workers",
        icon=":material/badge:",
        purpose="Register workers, print their tags, and remove stored identities.",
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
        purpose="Replay annotated videos side by side on a shared playback clock.",
        group="Demo Mode",
    ),
    PageDefinition(
        slug="demo-alert-center",
        module_name="demo_alert_center",
        title="Alert Center",
        icon=":material/notifications_active:",
        purpose="Replay candidate alerts, inspect evidence, and preview bilingual notifications.",
        group="Demo Mode",
    ),
    PageDefinition(
        slug="demo-scenarios",
        module_name="demo_scenarios",
        title="Scenarios",
        icon=":material/play_lesson:",
        purpose="Try small simulated situations and see how Lumen decides.",
        group="Demo Mode",
    ),
    PageDefinition(
        slug="demo-feature-map",
        module_name="demo_feature_map",
        title="Feature Map",
        icon=":material/checklist:",
        purpose="See which analysis, review, and operating workflows Lumen supports.",
        group="Demo Mode",
    ),
)

#: The product trial. The only page a Guest account has, and it loads none of the site's data.
GUEST_PAGE: Final[PageDefinition] = PageDefinition(
    slug="try-lumen",
    module_name="try_lumen",
    title="Try Lumen",
    icon=":material/photo_camera:",
    purpose="Try real-time detection using your own camera.",
    group="Product trial",
)

#: Number of registered pages. Kept explicit so a page-set change is deliberate.
EXPECTED_PAGE_COUNT: Final[int] = 8

#: Default entry route. Derived from the registry so the slug is never duplicated.
DEFAULT_PAGE_SLUG: Final[str] = PAGES[0].slug

#: Required RBAC permission per dashboard page slug.
PAGE_PERMISSIONS: Final[dict[str, Permission]] = {
    "overview": Permission.RUNS_READ,
    "live-monitoring": Permission.RUNS_READ,
    "detection-tracking": Permission.RUNS_READ,
    "events-review": Permission.EVENTS_READ,
    "zones-workstations": Permission.ZONES_READ,
    "analytics-reports": Permission.RUNS_READ,
    "system-health": Permission.RUNS_READ,
    "settings-access": Permission.SETTINGS_READ,
    "upload-run": Permission.PIPELINE_RUN,
    "draw-zones": Permission.ZONES_WRITE,
    "rule-builder": Permission.RULES_DRAFT,
    "scheduled-reports": Permission.EVENTS_READ,
    "assistant": Permission.ASSISTANT_USE,
    "train-models": Permission.MODELS_MANAGE,
    "alerts": Permission.ALERTS_MANAGE,
    "workers": Permission.WORKERS_WRITE,
    "try-lumen": Permission.LIVE_OWN_CAMERA,
    "demo-camera-wall": Permission.RUNS_READ,
    "demo-alert-center": Permission.EVENTS_READ,
    "demo-scenarios": Permission.RUNS_READ,
    "demo-feature-map": Permission.RUNS_READ,
}


def permission_for_page(slug: str) -> Permission:
    """Return the required RBAC permission for ``slug``, defaulting to ``RUNS_READ``."""
    return PAGE_PERMISSIONS.get(slug, Permission.RUNS_READ)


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
