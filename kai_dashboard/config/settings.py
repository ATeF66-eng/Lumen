"""Application settings for the KAI dashboard.

Configuration only: no Streamlit imports, no presentation markup, and no
data access. Page and styling modules read values from here so product copy
and milestone scope stay in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Sequence

__all__ = [
    "DEFAULT_SETTINGS",
    "DEFERRED_CAPABILITY_TERMS",
    "Settings",
    "get_settings",
    "validate_settings",
]

#: Exact notice required for the foundation preview.
FOUNDATION_PREVIEW_NOTICE: Final[str] = (
    "Foundation Preview — No live camera feeds or upstream services connected."
)

#: Capability terms owned by later milestones. ``implemented_scope`` must not
#: claim them, so the scope copy stays honest as the dashboard grows.
DEFERRED_CAPABILITY_TERMS: Final[tuple[str, ...]] = (
    "camera ingestion",
    "detection",
    "tracking",
    "pose",
    "activity analysis",
    "event engine",
    "fastapi",
    "postgres",
    "object storage",
)


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable application settings."""

    app_name: str
    product_name: str
    short_description: str
    version: str
    milestone: str
    environment: str
    foundation_label: str
    preview_notice: str
    page_icon: str
    implemented_scope: tuple[str, ...]
    deferred_scope: tuple[str, ...]

    @property
    def footer_identity(self) -> str:
        """Compact identity line for the app footer."""

        return f"{self.product_name} · v{self.version} · {self.milestone}"


DEFAULT_SETTINGS: Final[Settings] = Settings(
    app_name="Lumen",
    product_name="Lumen Human Intelligence Engine",
    short_description=(
        "A modular computer-vision operations platform for industrial "
        "environments. Operators review observable signals and decide what "
        "the system should record."
    ),
    version="0.1.0",
    milestone="M1.4 — Mock data and review workflow",
    environment="development",
    foundation_label="Foundation preview",
    preview_notice=FOUNDATION_PREVIEW_NOTICE,
    page_icon=":material/visibility:",
    implemented_scope=(
        # Only capabilities that exist in this repository right now. Do not add
        # an entry until the corresponding file exists and is verified.
        "Application shell with Lumen brand identity",
        "Centralized Lumen Brand Kit design tokens",
        "Eight-page callable navigation over the registered page set",
        "Operational page shells that name the missing data source instead of "
        "showing a value",
        "Reusable component library: KPI cards, status indicators, panels, "
        "data tables, charts, and empty states",
        "Deterministic, labeled Mock Data layer with an in-memory repository "
        "for the summary and review pages",
        "Illustrative component showcase for design review",
    ),
    deferred_scope=(
        "Camera data ingestion and live monitoring",
        "Detection, tracking, pose, and activity analysis",
        "Event engine and persisted review workflow with audit storage",
        "FastAPI services, PostgreSQL, and object storage",
    ),
)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the active settings singleton."""

    return DEFAULT_SETTINGS


def validate_settings(settings: Settings = DEFAULT_SETTINGS) -> tuple[str, ...]:
    """Return a tuple of configuration problems; empty means valid.

    Used by tests and by the app shell to fail loudly on an incomplete
    configuration instead of rendering a half-configured page.
    """

    problems: list[str] = []

    required_text: Sequence[tuple[str, str]] = (
        ("app_name", settings.app_name),
        ("product_name", settings.product_name),
        ("short_description", settings.short_description),
        ("version", settings.version),
        ("milestone", settings.milestone),
        ("environment", settings.environment),
        ("foundation_label", settings.foundation_label),
        ("preview_notice", settings.preview_notice),
    )
    for field_name, value in required_text:
        if not value or not value.strip():
            problems.append(f"{field_name} must not be empty")

    version_parts = settings.version.split(".")
    if len(version_parts) != 3 or not all(part.isdigit() for part in version_parts):
        problems.append(f"version must look like MAJOR.MINOR.PATCH, got {settings.version!r}")

    if "No live camera feeds or upstream services connected" not in settings.preview_notice:
        problems.append("preview_notice must state that no live services are connected")

    if not settings.implemented_scope:
        problems.append(
            "implemented_scope must list the page shells and capabilities "
            "delivered in this milestone"
        )
    elif not any("navigation" in item.lower() for item in settings.implemented_scope):
        problems.append(
            "implemented_scope must list the delivered page navigation"
        )

    implemented_text = " ".join(settings.implemented_scope).lower()
    for term in DEFERRED_CAPABILITY_TERMS:
        if term in implemented_text:
            problems.append(
                f"implemented_scope must not claim deferred capability {term!r}"
            )

    if not settings.deferred_scope:
        problems.append(
            "deferred_scope must list what this milestone does not include"
        )
    elif any("navigation" in item.lower() for item in settings.deferred_scope):
        problems.append(
            "deferred_scope must not list page navigation, which is delivered "
            "in this milestone"
        )

    return tuple(problems)
