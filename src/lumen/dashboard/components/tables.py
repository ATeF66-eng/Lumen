"""Reusable data tables.

Tables render prepared DataFrames. Empty or missing data produces an explicit
empty state instead of an empty grid that looks like a loading failure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pandas as pd
import streamlit as st

from lumen.dashboard.components.emptystate import empty_state
from lumen.dashboard.i18n import translate_frame

__all__ = ["data_table", "selectable_table"]

ColumnConfig = Mapping[str, Any]
Height = int | Literal["auto", "content", "stretch"] | None
_MARKDOWN_ESCAPES = str.maketrans({character: f"\\{character}" for character in "\\`*_[]<>|~"})


def data_table(
    data: pd.DataFrame | None,
    *,
    columns: ColumnConfig | None = None,
    hide_index: bool = True,
    height: Height = None,
    key: str | None = None,
    empty_title: str = "No records available",
    empty_description: str = (
        "This table has no rows yet. Rows appear when an upstream data source is "
        "connected and provides records."
    ),
    empty_tone: str = "neutral",
    alt: str = "Data table",
    wrap: bool = False,
) -> bool:
    """Render a DataFrame, or an empty state when there is nothing to show.

    Args:
        data: Prepared table data, or ``None`` when no source is available.
        columns: Optional Streamlit ``column_config`` mapping.
        hide_index: Hide the DataFrame index (default) for a cleaner table.
        height: Optional pixel height, or ``"auto"`` for the Streamlit default.
        key: Optional stable widget key.
        empty_title: Heading used when there is no data.
        empty_description: Explanation of why the table is empty.
        empty_tone: Semantic tone for the empty state.
        alt: Accessible name for the dataframe.
        wrap: Use a read-only table with wrapping cells for concise operational data.

    Returns:
        ``True`` when a data table was rendered, ``False`` when an empty state
        was rendered instead.
    """

    if data is None or data.empty:
        empty_state(empty_title, empty_description, tone=empty_tone)
        return False

    data = translate_frame(data)
    if wrap:
        # The static table treats string cells as Markdown. Keep stored labels literal.
        literal_cells = data.map(
            lambda value: value.translate(_MARKDOWN_ESCAPES) if isinstance(value, str) else value
        )
        with st.container(key=key):
            st.table(
                literal_cells,
                hide_index=hide_index,
                height=height if isinstance(height, int) else "content",
                alt=alt,
            )
        return True

    st.dataframe(
        data,
        width="stretch",
        height=height if height is not None else "auto",
        hide_index=hide_index,
        column_config=columns,
        key=key,
        alt=alt,
    )
    return True


def selectable_table(
    data: pd.DataFrame | None,
    *,
    row_ids: Sequence[str],
    key: str,
    columns: ColumnConfig | None = None,
    hide_index: bool = True,
    height: Height = None,
    empty_title: str = "No records available",
    empty_description: str = (
        "This table has no rows yet. Rows appear when an upstream data source is "
        "connected and provides records."
    ),
    empty_tone: str = "neutral",
    alt: str = "Selectable data table",
) -> str | None:
    """Render a single-row-selectable table and return the selected row id.

    Args:
        data: Prepared table data, or ``None`` when no source is available.
        row_ids: Stable identifier per row, in display order. Must match the
            number of rows, so a selection always maps to exactly one record.
        key: Stable widget key. Required, because selection state is keyed.
        columns: Optional Streamlit ``column_config`` mapping.
        hide_index: Hide the DataFrame index (default).
        height: Optional pixel height, or ``"auto"``.
        empty_title: Heading used when there is no data.
        empty_description: Explanation of why the table is empty.
        empty_tone: Semantic tone for the empty state.
        alt: Accessible name for the dataframe.

    Returns:
        The identifier of the selected row, or ``None`` when no row is selected
        or the table is empty.

    Raises:
        ValueError: if ``key`` is blank or ``row_ids`` does not match the rows.
    """

    if not key or not key.strip():
        raise ValueError("selectable_table() requires a non-empty key")

    if data is None or data.empty:
        empty_state(empty_title, empty_description, tone=empty_tone)
        return None

    if len(row_ids) != len(data):
        raise ValueError(
            "selectable_table() requires exactly one row id per row: "
            f"{len(row_ids)} ids for {len(data)} rows"
        )

    state = st.dataframe(
        data,
        width="stretch",
        height=height if height is not None else "auto",
        hide_index=hide_index,
        column_config=columns,
        key=key,
        on_select="rerun",
        selection_mode="single-row",
        alt=alt,
    )

    selected = tuple(state.selection.rows)
    if not selected:
        return None

    index = selected[0]
    if not 0 <= index < len(row_ids):  # pragma: no cover - defensive
        return None
    return row_ids[index]
