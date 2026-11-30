"""Reusable empty states.

Empty states explain why there is no data and what would populate the area,
so an operator never mistakes an empty region for a loading failure.
"""

from __future__ import annotations

from html import escape

import streamlit as st

from kai_dashboard.config.theme import STATUS_TONES

__all__ = ["empty_state"]


def empty_state(
    title: str,
    description: str,
    *,
    tone: str = "neutral",
) -> None:
    """Render a compact, labeled empty state.

    Args:
        title: Short reason, for example ``"No event candidates yet"``.
        description: Explanation of what data would appear here and why it is
            currently missing.
        tone: Semantic tone from the KAI palette, used for the marker color.
            The title text always carries the meaning.

    Raises:
        ValueError: if ``title`` is blank or ``tone`` is not an approved tone.
    """

    if not title or not title.strip():
        raise ValueError("empty_state() requires a non-empty title")
    if tone not in STATUS_TONES:
        raise ValueError(
            f"Unknown empty-state tone {tone!r}. "
            f"Expected one of: {', '.join(sorted(STATUS_TONES))}."
        )

    st.html(
        f'<div class="kai-empty kai-empty--{escape(tone)}">'
        f'<span class="kai-empty__marker" aria-hidden="true"></span>'
        f'<span class="kai-empty__title">{escape(title)}</span>'
        f'<span class="kai-empty__description">{escape(description)}</span>'
        f"</div>"
    )
