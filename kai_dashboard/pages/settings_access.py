"""Settings & Access page shell.

An informational shell only: the audit trail, access rules, and retention policy
need backend services and storage that do not exist yet. No setting is editable
and no audit entry is shown.
"""

from __future__ import annotations

import streamlit as st

from kai_dashboard.components.page import render_page_header, render_standard_section
from kai_dashboard.config.pages import PAGES

__all__ = ["INFORMATIONAL_SHELL_NOTE", "PAGE", "render"]

SLUG = "settings-access"
PAGE = next(page for page in PAGES if page.slug == SLUG)

#: Makes the read-only nature of this milestone explicit.
INFORMATIONAL_SHELL_NOTE: str = (
    "This page is an informational shell. No setting is editable and no audit "
    "entry is recorded in this milestone."
)


def render() -> None:
    """Render the Settings & Access page shell."""

    render_page_header(PAGE)

    st.info(INFORMATIONAL_SHELL_NOTE, icon=":material/settings:")

    render_standard_section(
        "Audit trail",
        "An append-only record of reviewer decisions, configuration changes, and "
        "access events.",
        empty_title="No audit entries",
        empty_message=(
            "Audit entries appear once audit storage is connected. No reviewer "
            "action is recorded for this preview, and no entry is synthesized."
        ),
    )
    render_standard_section(
        "Access and retention settings",
        "Who may view evidence, and how long records and media are retained.",
        empty_title="Access and retention not configured",
        empty_message=(
            "Access roles and retention periods appear once the backend services "
            "and database exist. Defaults are not assumed: retention must be "
            "chosen deliberately before any evidence is stored."
        ),
    )
