"""Reusable KPI cards.

The component renders display-ready values supplied by the caller. It never
computes metrics, aggregates records, or substitutes plausible numbers: a
missing value is rendered as an explicit unavailable placeholder.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from lumen.dashboard.components.status import status_indicator
from lumen.dashboard.theme import STATUS_TONES

__all__ = ["KpiCard", "UNAVAILABLE_VALUE", "kpi_card", "kpi_row"]

#: Honest placeholder for a metric with no available source value.
UNAVAILABLE_VALUE: str = "—"

MetricValue = str | int | float | None


@dataclass(frozen=True, slots=True)
class KpiCard:
    """A single KPI card definition.

    Attributes:
        label: Short metric name, for example ``"Pending candidates"``.
        value: Display-ready value supplied by an upstream data source.
            ``None`` means unavailable and renders :data:`UNAVAILABLE_VALUE`.
        context: Optional explanatory text shown under the value.
        delta: Optional delta text supplied by real upstream data. Ignored
            when the value is unavailable.
        tone: Semantic tone from the Lumen palette. Non-neutral tones require
            ``tone_label`` so the card is never color-only.
        tone_label: Text shown next to the tone, for example ``"Unavailable"``.
        unavailable_reason: Explanation shown when ``value`` is ``None``.
    """

    label: str
    value: MetricValue = None
    context: str | None = None
    delta: str | None = None
    tone: str = "neutral"
    tone_label: str | None = None
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.label or not self.label.strip():
            raise ValueError("KpiCard.label must not be empty")
        if self.tone not in STATUS_TONES:
            raise ValueError(
                f"Unknown KPI tone {self.tone!r}. "
                f"Expected one of: {', '.join(sorted(STATUS_TONES))}."
            )
        if self.tone != "neutral" and (not self.tone_label or not self.tone_label.strip()):
            raise ValueError(
                "Non-neutral KPI tones require tone_label so status is not conveyed by color alone."
            )
        if self.delta is not None and self.value is None:
            raise ValueError("A delta cannot be shown for an unavailable KPI value")

    @property
    def is_available(self) -> bool:
        """Whether a display value exists for this card."""

        return self.value is not None

    @property
    def display_value(self) -> str:
        """Value exactly as supplied, or the unavailable placeholder."""

        return UNAVAILABLE_VALUE if self.value is None else str(self.value)


def kpi_card(card: KpiCard, *, key: str | None = None) -> None:
    """Render one KPI card from a prepared :class:`KpiCard`.

    Args:
        card: Display-ready card definition.
        key: Optional stable Streamlit key for the card container.
    """

    with st.container(border=True, height="stretch", key=key):
        st.metric(
            label=card.label,
            value=card.display_value,
            delta=card.delta if card.is_available else None,
            help=card.context,
        )

        if card.is_available:
            if card.context:
                st.caption(card.context)
        else:
            st.caption(card.unavailable_reason or "No data source connected.")

        if card.tone != "neutral":
            status_indicator(card.tone_label or "Status", tone=card.tone)


def kpi_row(cards: Sequence[KpiCard], *, key_prefix: str | None = None) -> None:
    """Render evenly sized KPI cards that reflow at narrower container widths."""

    if not cards:
        return

    # Mark the next layout wrapper, which Streamlit creates for these columns.
    st.html('<span class="lumen-kpi-row-marker" hidden></span>')
    columns = st.columns(len(cards), gap="medium", vertical_alignment="top")
    for index, (column, card) in enumerate(zip(columns, cards, strict=True)):
        card_key = f"{key_prefix}_{index}" if key_prefix else None
        with column:
            kpi_card(card, key=card_key)
