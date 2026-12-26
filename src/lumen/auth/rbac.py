"""Centralized Role-Based Access Control (RBAC) definitions and permission matrix."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    """Canonical Lumen user roles."""

    #: Outside visitors. They get only what a permission below grants to them by name.
    GUEST = "guest"
    VIEWER = "viewer"
    REVIEWER = "reviewer"
    OPERATOR = "operator"
    ENGINEER = "engineer"
    ADMIN = "admin"


class Permission(StrEnum):
    """Granular capability identifiers checked at backend boundaries and UI guards."""

    RUNS_READ = "runs:read"
    RUNS_WRITE = "runs:write"
    RUNS_ORIGINAL = "runs:original"
    LIVE_WATCH = "live:watch"
    LIVE_OWN_CAMERA = "live:own_camera"
    GUESTS_MANAGE = "guests:manage"
    EVENTS_READ = "events:read"
    EVENTS_REVIEW = "events:review"
    NOTIFICATIONS_DISPATCH = "notifications:dispatch"
    ALERTS_MANAGE = "alerts:manage"
    PIPELINE_RUN = "pipeline:run"
    ZONES_READ = "zones:read"
    ZONES_WRITE = "zones:write"
    RULES_DRAFT = "rules:draft"
    RULES_PUBLISH = "rules:publish"
    REPORTS_SCHEDULE = "reports:schedule"
    TELEMETRY_READ = "telemetry:read"
    TELEMETRY_WRITE = "telemetry:write"
    SETTINGS_READ = "settings:read"
    RETENTION_PURGE = "retention:purge"
    USERS_READ = "users:read"
    USERS_WRITE = "users:write"
    SESSIONS_MANAGE = "sessions:manage"
    API_KEYS_READ_SELF = "api_keys:read_self"
    API_KEYS_MANAGE = "api_keys:manage"
    AUDIT_SECURITY_READ = "audit_security:read"
    MODELS_MANAGE = "models:manage"
    ASSISTANT_USE = "assistant:use"
    WORKERS_READ = "workers:read"
    WORKERS_WRITE = "workers:write"


@dataclass(frozen=True, slots=True)
class PermissionSpec:
    """Self-documenting metadata for one permission in the Lumen RBAC matrix."""

    permission: Permission
    description: str
    allowed_roles: frozenset[Role]
    api_operations: tuple[str, ...]
    dashboard_actions: tuple[str, ...]


# Staff only. Guests are never part of a group, so a new permission cannot reach them by accident.
_STAFF = frozenset({Role.VIEWER, Role.OPERATOR, Role.ENGINEER, Role.ADMIN})
_OPERATOR_UP = frozenset({Role.OPERATOR, Role.ENGINEER, Role.ADMIN})
_ENGINEER_UP = frozenset({Role.ENGINEER, Role.ADMIN})
_ADMIN_ONLY = frozenset({Role.ADMIN})

PERMISSION_REGISTRY: tuple[PermissionSpec, ...] = (
    PermissionSpec(
        permission=Permission.RUNS_READ,
        description="Read persisted pipeline runs, detections, features, analytics, and health.",
        allowed_roles=_STAFF | {Role.REVIEWER},
        api_operations=(
            "GET /runs",
            "GET /runs/{run_id}",
            "GET /_lumen/camera-wall/{grant_id}",
            "GET /_lumen/evidence/{grant_id}/{asset_id} (recordings)",
        ),
        dashboard_actions=(
            "View Overview",
            "View Live Monitoring",
            "View Detection & Tracking",
            "View Analytics & Reports",
            "View System Health",
            "View Demo Camera Wall",
            "View Demo Feature Map",
        ),
    ),
    PermissionSpec(
        permission=Permission.RUNS_WRITE,
        description="Register pipeline runs and submit finalized live events and evidence.",
        allowed_roles=_ENGINEER_UP,
        api_operations=(
            "POST /runs",
            "PUT /live/runs/{run_id}/start",
            "PUT /live/runs/{run_id}/events",
            "PUT /live/runs/{run_id}/finish",
        ),
        dashboard_actions=(),
    ),
    PermissionSpec(
        permission=Permission.RUNS_ORIGINAL,
        description="Watch the original video of a recording. It has no blur, so fewer people may than see the annotated one.",
        allowed_roles=_ENGINEER_UP,
        api_operations=("GET /_lumen/evidence/{grant_id}/{asset_id} (originals)",),
        dashboard_actions=("Compare the annotated video with the original",),
    ),
    PermissionSpec(
        permission=Permission.LIVE_WATCH,
        description="Watch the site's live cameras. Reviewers see only their assigned cameras.",
        allowed_roles=_OPERATOR_UP | {Role.REVIEWER},
        api_operations=("GET /_lumen/usb-camera/{grant_id}", "GET /_lumen/live/{grant_id}"),
        dashboard_actions=("Watch the shared cameras on Live Monitoring",),
    ),
    PermissionSpec(
        permission=Permission.LIVE_OWN_CAMERA,
        description="Run detection on the camera of one's own device, without storing anything.",
        allowed_roles=_STAFF | {Role.GUEST},
        api_operations=("POST /_lumen/guest-camera/{grant_id}",),
        dashboard_actions=("Access Try Lumen page",),
    ),
    PermissionSpec(
        permission=Permission.GUESTS_MANAGE,
        description="Pause visitor detection, end turns, and change its limits. Never shows pictures.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(),
        dashboard_actions=("Manage visitor detection on Settings & Access",),
    ),
    PermissionSpec(
        permission=Permission.EVENTS_READ,
        description="Read candidate events, evidence clips, keyframes, and review audit logs.",
        allowed_roles=_STAFF | {Role.REVIEWER},
        api_operations=(
            "GET /events",
            "GET /events/{event_id}",
            "GET /events/{event_id}/audit",
            "GET /clips/{clip_id}",
            "GET /_lumen/evidence/{grant_id}/{asset_id} (evidence)",
        ),
        dashboard_actions=("View Events & Review", "View Demo Alert Center"),
    ),
    PermissionSpec(
        permission=Permission.EVENTS_REVIEW,
        description="Record human review decisions (confirm, dismiss, uncertain) on candidate events.",
        allowed_roles=_OPERATOR_UP | {Role.REVIEWER},
        api_operations=("PATCH /events/{event_id}/review",),
        dashboard_actions=(
            "Submit review on Events & Review",
            "Submit review on Demo Alert Center",
        ),
    ),
    PermissionSpec(
        permission=Permission.NOTIFICATIONS_DISPATCH,
        description="Dispatch configured notification previews in normal mode.",
        allowed_roles=_OPERATOR_UP,
        api_operations=(),
        dashboard_actions=("Dispatch notification preview on Demo Alert Center",),
    ),
    PermissionSpec(
        permission=Permission.ALERTS_MANAGE,
        description="Connect the alert chat and choose which live events send a message.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(),
        dashboard_actions=("Access Alerts page",),
    ),
    PermissionSpec(
        permission=Permission.PIPELINE_RUN,
        description="Upload video clips and execute the Lumen perception pipeline from the dashboard.",
        allowed_roles=_ENGINEER_UP,
        api_operations=(),
        dashboard_actions=(
            "Access Upload & Run page",
            "Upload video and run pipeline",
            "Prepare training images on Analytics & Reports",
        ),
    ),
    PermissionSpec(
        permission=Permission.ZONES_READ,
        description="Read configured zone polygons and workstation profiles.",
        allowed_roles=_STAFF,
        api_operations=(),
        dashboard_actions=("View Zones & Workstations",),
    ),
    PermissionSpec(
        permission=Permission.ZONES_WRITE,
        description="Author and save native-pixel zone YAML files.",
        allowed_roles=_ENGINEER_UP,
        api_operations=(),
        dashboard_actions=("Access Draw Zones page", "Save zone YAML files"),
    ),
    PermissionSpec(
        permission=Permission.RULES_DRAFT,
        description="Write drafts of safety-rule settings. A draft changes nothing that runs.",
        allowed_roles=_ENGINEER_UP,
        api_operations=(),
        dashboard_actions=("Access Rule Builder page", "Create, change, copy, and discard own rule drafts"),
    ),
    PermissionSpec(
        permission=Permission.RULES_PUBLISH,
        description="Approve, release, refuse, and go back to rules that a camera uses from its next start.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(),
        dashboard_actions=("Decide about rule releases on Rule Builder",),
    ),
    PermissionSpec(
        permission=Permission.REPORTS_SCHEDULE,
        description="Plan reports that are made by themselves. Choosing other readers also needs users:read.",
        allowed_roles=_ENGINEER_UP,
        api_operations=(),
        dashboard_actions=("Create, change, pause, and end schedules on Scheduled Reports",),
    ),
    PermissionSpec(
        permission=Permission.TELEMETRY_READ,
        description="Read ingested machine-state telemetry records.",
        allowed_roles=_STAFF,
        api_operations=("GET /telemetry/machine-states",),
        dashboard_actions=(),
    ),
    PermissionSpec(
        permission=Permission.TELEMETRY_WRITE,
        description="Ingest machine-state telemetry records.",
        allowed_roles=_ENGINEER_UP,
        api_operations=("POST /telemetry/machine-state",),
        dashboard_actions=(),
    ),
    PermissionSpec(
        permission=Permission.SETTINGS_READ,
        description="View redacted runtime settings, privacy defaults, and event audit logs.",
        allowed_roles=_STAFF,
        api_operations=(),
        dashboard_actions=("View Settings & Access (read-only runtime and event audit)",),
    ),
    PermissionSpec(
        permission=Permission.RETENTION_PURGE,
        description="Purge expired events/artifacts or clear persisted repository data.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=("POST /retention/purge",),
        dashboard_actions=("Clear Database on Upload & Run",),
    ),
    PermissionSpec(
        permission=Permission.USERS_READ,
        description="List user accounts and role assignments.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=("GET /admin/users", "GET /admin/users/{user_id}"),
        dashboard_actions=("View User Directory on Settings & Access",),
    ),
    PermissionSpec(
        permission=Permission.USERS_WRITE,
        description="Create users, enable/disable accounts, change roles, and reset passwords.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(
            "POST /admin/users",
            "PATCH /admin/users/{user_id}/role",
            "POST /admin/users/{user_id}/disable",
            "POST /admin/users/{user_id}/enable",
            "POST /admin/users/{user_id}/password",
        ),
        dashboard_actions=("Create/disable/enable users and assign roles on Settings & Access",),
    ),
    PermissionSpec(
        permission=Permission.SESSIONS_MANAGE,
        description="Inspect and revoke active user sessions.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=("GET /admin/sessions", "POST /admin/sessions/{session_id}/revoke"),
        dashboard_actions=("Inspect and revoke active sessions on Settings & Access",),
    ),
    PermissionSpec(
        permission=Permission.API_KEYS_READ_SELF,
        description="View metadata for the authenticated user's own API keys.",
        allowed_roles=_STAFF,
        api_operations=("GET /auth/api-keys",),
        dashboard_actions=(),
    ),
    PermissionSpec(
        permission=Permission.API_KEYS_MANAGE,
        description="Create, inspect, and revoke API keys for any user.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(
            "GET /admin/api-keys",
            "POST /admin/users/{user_id}/api-keys",
            "POST /admin/api-keys/{key_id}/revoke",
        ),
        dashboard_actions=("Manage API keys on Settings & Access",),
    ),
    PermissionSpec(
        permission=Permission.AUDIT_SECURITY_READ,
        description="Read structured security audit events.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=("GET /admin/audit-security",),
        dashboard_actions=("View Security Audit Log on Settings & Access",),
    ),
    PermissionSpec(
        permission=Permission.MODELS_MANAGE,
        description="Train models from reviews, use a better one, and go back.",
        allowed_roles=_ENGINEER_UP,
        api_operations=(),
        dashboard_actions=("Access Train Models page",),
    ),
    PermissionSpec(
        permission=Permission.ASSISTANT_USE,
        description="Ask the assistant. Questions and event details go to the configured AI service.",
        allowed_roles=_STAFF | {Role.REVIEWER},
        api_operations=(),
        dashboard_actions=("Access Assistant page",),
    ),
    PermissionSpec(
        permission=Permission.WORKERS_READ,
        description="See the names behind worker IDs. Other roles see only the ID.",
        allowed_roles=_OPERATOR_UP | {Role.REVIEWER},
        api_operations=(),
        dashboard_actions=("View worker names on Events & Review", "Correct the worker on an event"),
    ),
    PermissionSpec(
        permission=Permission.WORKERS_WRITE,
        description="Register workers, print or replace tags, deactivate, and erase workers.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(),
        dashboard_actions=("Access Workers page",),
    ),
)

PERMISSION_BY_ID: dict[Permission, PermissionSpec] = {
    spec.permission: spec for spec in PERMISSION_REGISTRY
}

ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    role: frozenset(
        spec.permission for spec in PERMISSION_REGISTRY if role in spec.allowed_roles
    )
    for role in Role
}


def permissions_for_role(role: Role) -> frozenset[Permission]:
    """Return the immutable permission set granted to ``role``."""
    return ROLE_PERMISSIONS[role]


def has_permission(role: Role, permission: Permission) -> bool:
    """Return true when ``role`` holds ``permission``."""
    return permission in ROLE_PERMISSIONS[role]


def parse_role(value: str) -> Role:
    """Parse and validate a role string without silent fallback."""
    if not isinstance(value, str):
        raise ValueError("role must be a string")
    normalized = value.strip().lower()
    try:
        return Role(normalized)
    except ValueError as exc:
        valid = ", ".join(r.value for r in Role)
        raise ValueError(f"invalid role {value!r}; expected one of: {valid}") from exc
