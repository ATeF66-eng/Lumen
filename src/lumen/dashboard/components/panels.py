"""Reusable dashboard panels.

A panel is a bordered, labeled content region built from native Streamlit
primitives. Panels own presentation only; body content is composed by the
calling page.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

__all__ = ["panel"]


@contextmanager
def panel(
    title: str,
    *,
    eyebrow: str | None = None,
    description: str | None = None,
    key: str | None = None,
) -> Iterator[DeltaGenerator]:
    """Open a labeled panel and yield its content container.

    Args:
        title: Panel heading. Required, because an unlabeled panel gives the
            operator no context.
        eyebrow: Optional short category label above the heading.
        description: Optional explanatory sentence below the heading.
        key: Optional stable Streamlit key for the panel container.

    Raises:
        ValueError: if ``title`` is blank.

    Example:
        >>> with panel("Event candidates", description="Pending review") as body:
        ...     body.caption("Panel body goes here")
    """

    if not title or not title.strip():
        raise ValueError("panel() requires a non-empty title")

    container = st.container(border=True, key=key)
    with container:
        if eyebrow:
            st.caption(eyebrow)
        st.subheader(title)
        if description:
            st.caption(description)
        # ``st.container`` yields ``None`` from its context manager, so the
        # container object is created first and yielded explicitly.
        yield container
