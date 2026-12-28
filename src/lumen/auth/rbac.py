"""Centralized Role-Based Access Control (RBAC) definitions and permission matrix."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    """Canonical Lumen user roles."""

    VIEWER = "viewer"
    REVIEWER = "reviewer"
    RAW_CUSTODIAN = "raw_custodian"
    OPERATOR = "operator"
    ENGINEER = "engineer"
    ADMIN = "admin"


class Permission(StrEnum):
    """Granular capability identifiers checked at backend boundaries and UI guards."""

    RUNS_READ = "runs:read"
    RUNS_WRITE = "runs:write"
    EVENTS_READ = "events:read"
    EVENTS_REVIEW = "events:review"
    RAW_MEDIA_READ = "raw_media:read"
    REVIEW_EXPORT = "reviews:export"
    NOTIFICATIONS_DISPATCH = "notifications:dispatch"
    ALERTS_MANAGE = "alerts:manage"
    PIPELINE_RUN = "pipeline:run"
    ZONES_READ = "zones:read"
    ZONES_WRITE = "zones:write"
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


_ALL_ROLES = frozenset({Role.VIEWER, Role.OPERATOR, Role.ENGINEER, Role.ADMIN})
_OPERATOR_UP = frozenset({Role.OPERATOR, Role.ENGINEER, Role.ADMIN})
_ENGINEER_UP = frozenset({Role.ENGINEER, Role.ADMIN})
_ADMIN_ONLY = frozenset({Role.ADMIN})

PERMISSION_REGISTRY: tuple[PermissionSpec, ...] = (
    PermissionSpec(
        permission=Permission.RAW_MEDIA_READ,
        description="Reserved for scoped raw custody. Raw delivery remains disabled.",
        allowed_roles=frozenset({Role.RAW_CUSTODIAN}),
        api_operations=(),
        dashboard_actions=(),
    ),
    PermissionSpec(
        permission=Permission.REVIEW_EXPORT,
        description="Authorize and audit review exports in an isolated development environment.",
        allowed_roles=_ADMIN_ONLY,
        api_operations=(),
        dashboard_actions=("Prepare training images on Analytics & Reports",),
    ),
    PermissionSpec(
        permission=Permission.RUNS_READ,
        description="Read persisted pipeline runs, detections, features, analytics, and health.",
        allowed_roles=_ALL_ROLES | {Role.REVIEWER},
        api_operations=("GET /runs", "GET /runs/{run_id}", "GET /_lumen/live/{grant_id}"),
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
        permission=Permission.EVENTS_READ,
        description="Read candidate events, evidence clips, keyframes, and review audit logs.",
        allowed_roles=_ALL_ROLES | {Role.REVIEWER},
        api_operations=(
            "GET /events",
            "GET /events/{event_id}",
            "GET /events/{event_id}/audit",
            "GET /clips/{clip_id}",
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
        ),
    ),
    PermissionSpec(
        permission=Permission.ZONES_READ,
        description="Read configured zone polygons and workstation profiles.",
        allowed_roles=_ALL_ROLES,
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
        permission=Permission.TELEMETRY_READ,
        description="Read ingested machine-state telemetry records.",
        allowed_roles=_ALL_ROLES,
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
        allowed_roles=_ALL_ROLES,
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
        allowed_roles=_ALL_ROLES,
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
        allowed_roles=_ALL_ROLES | {Role.REVIEWER},
        api_operations=(),
        dashboard_actions=("Access Assistant page",),
    ),
    PermissionSpec(
        permission=Permission.WORKERS_READ,
        description="See worker IDs, names, tag details, aliases, and worker identity audit history.",
        allowed_roles=_OPERATOR_UP | {Role.REVIEWER},
        api_operations=(),
        dashboard_actions=(
            "View worker identity details on Events & Review",
            "View worker identity audit history",
            "Correct the worker on an event",
        ),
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
