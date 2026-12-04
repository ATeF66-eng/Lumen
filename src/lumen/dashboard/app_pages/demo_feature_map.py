"""Demo Mode Feature Map page (D4) — truthful readiness matrix from docs/features.yaml."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import lumen.demo.features as demo_features
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
    status_indicator,
)
from lumen.dashboard.registry import DEMO_PAGES
from lumen.demo.features import FeatureStatus, feature_status_counts, load_feature_catalog

PAGE = next(page for page in DEMO_PAGES if page.slug == "demo-feature-map")

_STATUS_TONES: dict[FeatureStatus, str] = {
    FeatureStatus.IMPLEMENTED: "success",
    FeatureStatus.PROTOTYPE: "info",
    FeatureStatus.SIMULATED: "warning",
    FeatureStatus.PLANNED: "neutral",
}

_STATUS_LABELS: dict[FeatureStatus, str] = {
    FeatureStatus.IMPLEMENTED: "Implemented",
    FeatureStatus.PROTOTYPE: "Prototype",
    FeatureStatus.SIMULATED: "Simulated (Demo)",
    FeatureStatus.PLANNED: "Planned",
}


def render() -> None:
    """Render the Feature Map page from ``docs/features.yaml``."""
    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label="HONEST SCOPE INVENTORY",
        status_tone="info",
        notice=(
            "Loaded directly from docs/features.yaml. Review each status explicitly: simulated "
            "and planned items are not active production capabilities."
        ),
        show_logo=True,
    )

    try:
        catalog = load_feature_catalog(demo_features.DEFAULT_FEATURES_PATH)
    except ValueError as exc:
        render_standard_section(
            "Feature catalog unavailable",
            "Could not parse docs/features.yaml.",
            empty_title="Invalid or missing docs/features.yaml",
            empty_message=str(exc),
            empty_tone="warning",
            eyebrow="Catalog",
            key="demo_feature_map_error",
        )
        return

    counts = feature_status_counts(catalog)
    kpi_row(
        (
            KpiCard(
                "Implemented",
                value=counts[FeatureStatus.IMPLEMENTED],
                context="Backed by code and offline tests.",
                tone="success",
                tone_label="Implemented",
            ),
            KpiCard(
                "Prototype",
                value=counts[FeatureStatus.PROTOTYPE],
                context="Code exists; needs site validation/tuning.",
                tone="info",
                tone_label="Prototype",
            ),
            KpiCard(
                "Simulated (Demo)",
                value=counts[FeatureStatus.SIMULATED],
                context="Demo Mode replay or simulation only.",
                tone="warning",
                tone_label="Simulated",
            ),
            KpiCard(
                "Planned",
                value=counts[FeatureStatus.PLANNED],
                context="Post-pilot or upcoming milestones.",
                tone="neutral",
            ),
        ),
        key_prefix="demo_feature_kpi",
    )

    st.caption(f"{catalog.disclaimer} (Reviewed: {catalog.reviewed_at})")

    filter_cols = st.columns(2)
    with filter_cols[0]:
        selected_status = st.selectbox(
            "Filter by status",
            options=["all", *(status.value for status in FeatureStatus)],
            format_func=lambda val: "All statuses"
            if val == "all"
            else _STATUS_LABELS[FeatureStatus(val)],
            key="demo_feature_status_filter",
        )
    categories = sorted({item.category for item in catalog.features})
    with filter_cols[1]:
        selected_category = st.selectbox(
            "Filter by category",
            options=["all", *categories],
            format_func=lambda val: "All categories" if val == "all" else val,
            key="demo_feature_category_filter",
        )

    filtered = [
        item
        for item in catalog.features
        if (selected_status == "all" or item.status.value == selected_status)
        and (selected_category == "all" or item.category == selected_category)
    ]

    if not filtered:
        empty_state(
            "No features match current filters",
            "Reset the status or category filter to inspect the full capability matrix.",
            tone="info",
        )
        return

    with panel(
        f"Capability matrix ({len(filtered)})",
        eyebrow=catalog.title,
        description="Structured summary exported from docs/features.yaml.",
        key="demo_feature_table_panel",
    ):
        rows = [
            {
                "Feature": item.name,
                "Category": item.category,
                "Status": _STATUS_LABELS[item.status],
                "Phase": item.phase,
                "Evidence paths": ", ".join(item.evidence_paths),
                "Limitations": item.limitations,
            }
            for item in filtered
        ]
        data_table(pd.DataFrame(rows), height=320)

    with panel(
        "Detailed capability breakdown",
        eyebrow="Evidence & honesty notes",
        description="Inspect exact implementation evidence and explicit limitations per item.",
        key="demo_feature_cards_panel",
    ):
        for item in filtered:
            status_indicator(
                f"{_STATUS_LABELS[item.status]} · {item.name} ({item.category} · {item.phase})",
                tone=_STATUS_TONES[item.status],
            )
            st.write(item.summary)
            st.caption(
                f"Evidence: {', '.join(f'`{p}`' for p in item.evidence_paths)} · "
                f"Limitation: {item.limitations}"
            )
            st.divider()


if __name__ == "__main__":
    render()
