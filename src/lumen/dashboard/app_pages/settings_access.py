"""Settings & Access page — real audit trail, read-only runtime settings, and unavailable controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lumen.config import get_settings
from lumen.dashboard.components import (
    data_table,
    empty_state,
    panel,
    render_page_header,
)
from lumen.dashboard.data import (
    load_run_config,
    redact_database_url,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import load_repository
from lumen.demo.public import PUBLIC_DEMO_FOOTNOTE, PUBLIC_DEMO_LABEL

PAGE = next(page for page in PAGES if page.slug == "settings-access")


def render() -> None:
    """Render the Settings & Access page."""
    repository = load_repository()
    settings = get_settings()
    public_demo = settings.is_public_demo
    runs = repository.list_runs(limit=50)

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Read-only public demonstration · isolated audit history"
            if public_demo
            else "Read-only settings · live audit trail connected"
        ),
        status_tone="warning" if public_demo else "info",
        notice=(
            (
                f"{PUBLIC_DEMO_LABEL}. Database locations, filesystem paths, credentials, "
                "and secrets are hidden. This is not an industrial pilot."
            )
            if public_demo
            else (
                "Runtime settings and privacy defaults are displayed read-only. Secrets are never "
                "shown; edits happen via YAML configs, environment variables, and the `lumen` CLI."
            )
        ),
        show_logo=True,
    )

    st.info(
        (
            "Audit records are read live from the isolated synthetic demo repository. "
            "Review, retention, and role-management controls are disabled."
            if public_demo
            else (
                "Audit records are read live from the repository's append-only `audit_log` table. "
                "Access role management and interactive retention editing are not enabled in Phase 1."
            )
        ),
        icon=":material/lock:" if public_demo else ":material/settings:",
    )
    if public_demo:
        st.caption(PUBLIC_DEMO_FOOTNOTE)

    with panel(
        "Repository audit trail",
        eyebrow="Append-only audit log",
        description="Chronological human review decisions and purge summaries across the repository.",
        key="settings_audit_panel",
    ):
        action_filter = st.segmented_control(
            "Filter audit action",
            options=["all", "review", "purge"],
            default="all",
            key="settings_audit_action_filter",
        )
        selected_action = None if action_filter in (None, "all") else str(action_filter)
        entries = repository.list_recent_audit(limit=200, action=selected_action)
        audit_rows = [
            {
                "Audit id": entry.audit_id,
                "When": entry.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "Action": entry.action,
                "Event id": entry.event_id or "n/a",
                "Run id": entry.run_id or "n/a",
                "Actor": entry.actor,
                "Previous": (entry.previous_value or {}).get("review_status", "n/a"),
                "New": (
                    (entry.new_value or {}).get("review_status")
                    or (
                        f"purged {entry.new_value.get('events')} event(s)"
                        if entry.action == "purge" and entry.new_value
                        else "n/a"
                    )
                ),
                "Note": entry.note or "",
            }
            for entry in entries
        ]
        data_table(
            pd.DataFrame(audit_rows) if audit_rows else None,
            key="settings_audit_table",
            empty_title="No audit entries recorded",
            empty_description=(
                "Submit a review decision on Events & Review or run `lumen purge` to create "
                "the first audit entry."
            ),
            empty_tone="info",
            alt="Repository audit log entries",
        )

    settings_col, privacy_col = st.columns(2, gap="large")
    with settings_col, panel(
        "Runtime environment settings",
        eyebrow="Read-only configuration",
        description="Active `LUMEN_*` settings with sensitive values redacted.",
        key="settings_env_panel",
    ):
        if public_demo:
            env_rows = [
                {
                    "Setting": "Demo mode",
                    "Value": "Public demonstration (read-only, synthetic data)",
                },
                {
                    "Setting": "Database URL / path",
                    "Value": "Hidden (isolated read-only demo repository)",
                },
                {
                    "Setting": "Output / filesystem paths",
                    "Value": "Hidden (isolated demo storage)",
                },
                {"Setting": "API service", "Value": "Disabled in public demonstration mode"},
                {"Setting": "Credentials / secrets", "Value": "Not displayed"},
                {"Setting": "Automatic demo seeding", "Value": "on" if settings.demo_auto_seed else "off"},
            ]
        else:
            env_rows = [
                {"Setting": "Database URL", "Value": redact_database_url(settings.database_url)},
                {"Setting": "Output directory", "Value": str(settings.output_dir)},
                {"Setting": "API host", "Value": settings.host},
                {"Setting": "API port", "Value": str(settings.port)},
                {"Setting": "Dashboard port", "Value": str(settings.dashboard_port)},
                {
                    "Setting": "API key",
                    "Value": (
                        "Configured (hidden)"
                        if settings.api_key is not None
                        else "Not set (loopback-only local mode)"
                    ),
                },
                {
                    "Setting": "Log level / format",
                    "Value": f"{settings.log_level} / {settings.log_format}",
                },
            ]
        data_table(
            pd.DataFrame(env_rows),
            key="settings_env_table",
            alt="Read-only Lumen runtime environment settings",
        )

    with privacy_col, panel(
        "Privacy & head-blur settings",
        eyebrow="Latest run config",
        description="Head-blur and artifact policy recorded in the newest run's `config.yaml`.",
        key="settings_privacy_panel",
    ):
        latest_cfg = load_run_config(runs[0]) if runs else None
        if latest_cfg is None:
            empty_state(
                "No run configuration available",
                "Run `lumen demo` or `lumen run` to inspect the effective privacy settings "
                "captured beside a run.",
                tone="info",
            )
        else:
            blur = latest_cfg.evidence.head_blur
            privacy_rows = [
                {"Policy": "Head blur enabled", "Value": "yes" if blur.enabled else "no"},
                {
                    "Policy": "Apply to annotated video",
                    "Value": "yes" if blur.apply_to_annotated_video else "no",
                },
                {
                    "Policy": "Apply to evidence clips",
                    "Value": "yes" if blur.apply_to_evidence else "no",
                },
                {"Policy": "Blur kernel size", "Value": str(blur.kernel)},
                {
                    "Policy": "Evidence pre-roll / post-roll",
                    "Value": f"{latest_cfg.evidence.pre_roll_s:.1f}s / {latest_cfg.evidence.post_roll_s:.1f}s",
                },
                {
                    "Policy": "Keyframes enabled",
                    "Value": "yes" if latest_cfg.evidence.keyframes else "no",
                },
            ]
            data_table(
                pd.DataFrame(privacy_rows),
                key="settings_privacy_table",
                alt="Privacy and head-blur policy from the latest run",
            )

    access_col, retention_col = st.columns(2, gap="large")
    with access_col, panel(
        "Access roles & authentication",
        eyebrow="Identity & RBAC",
        description="Operator authentication and role-based access control.",
        key="settings_access_unavailable",
    ):
        empty_state(
            "Access roles not configured",
            "User accounts, RBAC roles, and OIDC/SSO login are not enabled in local Phase 1 "
            "mode. Review actions record `actor=\"local\"` or the API actor.",
            tone="info",
        )

    with retention_col, panel(
        "Retention policy controls",
        eyebrow="Evidence lifecycle",
        description="Automated retention schedules for events, clips, and keyframes.",
        key="settings_retention_unavailable",
    ):
        empty_state(
            "Interactive retention controls unavailable",
            "Retention cleanup is executed explicitly via `lumen purge --older-than-days <N>` "
            "(with `--dry-run` preview). Scheduled retention policies are not configurable in the UI.",
            tone="info",
        )


if __name__ == "__main__":
    render()
