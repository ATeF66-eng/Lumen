"""Unit, AppTest, and boundary tests for Milestone 1.2 production UI components."""

from __future__ import annotations

import ast
import base64
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import MagicMock
from xml.etree import ElementTree

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from lumen.dashboard import components
from lumen.dashboard.components import (
    PAGE_UNAVAILABLE_LABEL,
    UNAVAILABLE_VALUE,
    KpiCard,
    badge_color_for_tone,
    data_table,
    empty_state,
    panel,
    render_page_header,
    selectable_table,
    status_indicator,
)
from lumen.dashboard.components import tables as tables_module
from lumen.dashboard.illustrations import Name, illustration_html
from lumen.dashboard.theme import STATUS_TONES

COMPONENTS_DIR = Path(components.__file__).resolve().parent

FORBIDDEN_IMPORTS = {
    "kai_dashboard",
    "plotly",
    "mock_dataset",
    "mock_repository",
    "fastapi",
    "uvicorn",
    "psycopg",
    "psycopg2",
    "sqlalchemy",
    "sqlmodel",
    "asyncpg",
    "boto3",
    "cv2",
    "numpy",
    "torch",
    "ultralytics",
    "mediapipe",
    "minio",
}

ALLOWED_TOP_LEVEL_IMPORTS = {
    "__future__",
    "collections",
    "contextlib",
    "dataclasses",
    "html",
    "typing",
    "pandas",
    "streamlit",
    "lumen",
}

_COMPONENT_PRELUDE = (
    "import streamlit as st\n"
    "from lumen.dashboard.components import (\n"
    "    PAGE_UNAVAILABLE_LABEL,\n"
    "    KpiCard,\n"
    "    data_table,\n"
    "    empty_state,\n"
    "    kpi_card,\n"
    "    kpi_row,\n"
    "    panel,\n"
    "    render_page_header,\n"
    "    render_standard_section,\n"
    "    selectable_table,\n"
    "    status_indicator,\n"
    "    status_row,\n"
    ")\n"
)


def _run(body: str) -> AppTest:
    """Run a component script snippet in Streamlit's AppTest runtime."""

    source = f"{_COMPONENT_PRELUDE}{textwrap.dedent(body).strip()}\n"
    compile(source, "<apptest-component>", "exec")
    return AppTest.from_string(source).run(timeout=60)


def _imported_top_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


# --------------------------------------------------------------------------- #
# Empty states
# --------------------------------------------------------------------------- #
def test_empty_state_renders_title_description_and_tone() -> None:
    at = _run(
        """
        empty_state("No runs yet", "Run `lumen demo` to create a run.", tone="info")
        """
    )

    assert not at.exception
    markup = " ".join(element.value for element in at.html)
    assert "No runs yet" in markup
    assert "Run `lumen demo` to create a run." in markup
    assert "kai-empty--info" in markup


def test_empty_state_escapes_html_text() -> None:
    at = _run(
        """
        empty_state("<script>alert(1)</script>", "<b>bold</b>")
        """
    )

    assert not at.exception
    markup = " ".join(element.value for element in at.html)
    assert "<script>alert(1)</script>" not in markup
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in markup
    assert "<b>bold</b>" not in markup
    assert "&lt;b&gt;bold&lt;/b&gt;" in markup


def test_empty_state_rejects_blank_title_and_invalid_tone() -> None:
    with pytest.raises(ValueError, match="non-empty title"):
        empty_state("   ", "description")

    with pytest.raises(ValueError, match="Unknown empty-state tone"):
        empty_state("Title", "description", tone="productivity")


# --------------------------------------------------------------------------- #
# Status indicators
# --------------------------------------------------------------------------- #
def test_status_indicator_renders_label_and_tone() -> None:
    at = _run(
        """
        status_indicator("Database check pending", tone="warning")
        """
    )

    assert not at.exception
    rendered = [element.value for element in at.markdown]
    assert any("Database check pending" in value for value in rendered)
    assert any("yellow-badge" in value for value in rendered)


def test_status_indicator_renders_optional_detail() -> None:
    at = _run(
        """
        status_indicator("Database: ok", tone="success", detail="Connected to local SQLite.")
        """
    )

    assert not at.exception
    assert "Connected to local SQLite." in [caption.value for caption in at.caption]


@pytest.mark.parametrize("tone", sorted(STATUS_TONES))
def test_status_indicator_accepts_every_approved_tone(tone: str) -> None:
    at = _run(
        f"""
        status_indicator("Label for {tone}", tone="{tone}")
        """
    )

    assert not at.exception
    assert any(f"Label for {tone}" in element.value for element in at.markdown)


@pytest.mark.parametrize("tone", ["unknown", "productivity", ""])
def test_status_indicator_rejects_invalid_tone(tone: str) -> None:
    with pytest.raises(ValueError, match="Unknown status tone"):
        status_indicator("Label", tone=tone)


def test_status_indicator_rejects_blank_label() -> None:
    with pytest.raises(ValueError, match="non-empty label"):
        status_indicator("   ", tone="info")


def test_badge_color_mapping_matches_streamlit_palette_slots() -> None:
    approved_slots = {"red", "orange", "yellow", "blue", "green", "violet", "gray"}

    for tone in STATUS_TONES:
        assert badge_color_for_tone(tone) in approved_slots

    assert badge_color_for_tone("critical") == "red"
    assert badge_color_for_tone("warning") == "yellow"
    assert badge_color_for_tone("success") == "green"


def test_status_row_renders_every_label_and_handles_empty() -> None:
    at = _run(
        """
        status_row((("Database: ok", "success"), ("No runs", "warning")))
        """
    )

    assert not at.exception
    rendered = " ".join(element.value for element in at.markdown)
    assert "Database: ok" in rendered
    assert "No runs" in rendered

    empty_at = _run("status_row(())")
    assert not empty_at.exception
    assert len(empty_at.markdown) == 0


# --------------------------------------------------------------------------- #
# KPI cards
# --------------------------------------------------------------------------- #
def test_kpi_card_renders_unavailable_value_honestly() -> None:
    at = _run(
        """
        kpi_card(
            KpiCard(
                "Latest run throughput",
                value=None,
                unavailable_reason="No completed runs.",
            )
        )
        """
    )

    assert not at.exception
    assert at.metric[0].label == "Latest run throughput"
    assert at.metric[0].value == UNAVAILABLE_VALUE == "—"
    assert at.metric[0].delta == ""
    assert "No completed runs." in [caption.value for caption in at.caption]


def test_kpi_card_renders_supplied_value_and_delta() -> None:
    at = _run(
        """
        kpi_card(KpiCard("Pending events", value="12", context="Current run.", delta="+2"))
        """
    )

    assert not at.exception
    assert at.metric[0].value == "12"
    assert at.metric[0].delta == "+2"
    assert "Current run." in [caption.value for caption in at.caption]


@pytest.mark.parametrize("supplied", ["12", 7, 4.5, "99.9%"])
def test_kpi_card_does_not_reformat_values(supplied: str | int | float) -> None:
    card = KpiCard("Metric", value=supplied)
    assert card.display_value == str(supplied)


def test_kpi_card_validation_rules() -> None:
    with pytest.raises(ValueError, match="delta cannot be shown"):
        KpiCard("Tracks", value=None, delta="+2")

    with pytest.raises(ValueError, match="tone_label"):
        KpiCard("Cameras", value="3", tone="success")

    with pytest.raises(ValueError, match="tone_label"):
        KpiCard("Cameras", value="3", tone="success", tone_label="   ")

    with pytest.raises(ValueError, match="Unknown KPI tone"):
        KpiCard("Cameras", value="3", tone="productivity", tone_label="x")

    with pytest.raises(ValueError, match="label must not be empty"):
        KpiCard("  ")


def test_kpi_non_neutral_tone_renders_text_label() -> None:
    at = _run(
        """
        kpi_card(KpiCard("Database", value="ok", tone="success", tone_label="Healthy"))
        """
    )

    assert not at.exception
    rendered = [element.value for element in at.markdown]
    assert any("Healthy" in value for value in rendered)
    assert any("green-badge" in value for value in rendered)


def test_kpi_row_renders_cards_and_handles_empty() -> None:
    at = _run(
        """
        kpi_row(
            [
                KpiCard("A", value=None, unavailable_reason="No source."),
                KpiCard("B", value="42"),
                KpiCard("C", value=None),
            ],
            key_prefix="summary_kpi",
        )
        """
    )

    assert not at.exception
    assert [metric.label for metric in at.metric] == ["A", "B", "C"]
    assert [metric.value for metric in at.metric] == [UNAVAILABLE_VALUE, "42", UNAVAILABLE_VALUE]
    assert len(at.get("html")) == 1
    assert "lumen-kpi-row-marker" in at.get("html")[0].proto.body

    empty_at = _run("kpi_row([])")
    assert not empty_at.exception
    assert len(empty_at.metric) == 0
    assert not empty_at.get("html")


def test_kpi_rows_without_keys_get_independent_layout_markers() -> None:
    at = _run(
        """
        kpi_row([KpiCard("Source clip", "long_recorded_camera_source_filename.mp4")])
        kpi_row([KpiCard("Pipeline provenance", "Synthetic fallback")])
        """
    )

    assert not at.exception
    assert all("lumen-kpi-row-marker" in marker.proto.body for marker in at.get("html"))
    assert len(at.get("html")) == 2
    assert [metric.value for metric in at.metric] == [
        "long_recorded_camera_source_filename.mp4",
        "Synthetic fallback",
    ]


def test_kpi_module_performs_no_calculation() -> None:
    kpi_source = COMPONENTS_DIR / "kpi.py"
    tree = ast.parse(kpi_source.read_text(encoding="utf-8"))
    arithmetic_ops = (
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.MatMult,
    )
    arithmetic_nodes = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.BinOp) and isinstance(node.op, arithmetic_ops))
        or (isinstance(node, ast.AugAssign) and isinstance(node.op, arithmetic_ops))
    ]
    assert arithmetic_nodes == []
    assert "pandas" not in _imported_top_modules(kpi_source)


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def test_panel_renders_title_eyebrow_description_and_body() -> None:
    at = _run(
        """
        with panel("Event candidates", eyebrow="Review queue", description="Awaiting decision.", key="candidates_panel") as body:
            body.caption("Panel body content.")
        """
    )

    assert not at.exception
    assert [subheader.value for subheader in at.subheader] == ["Event candidates"]
    captions = [caption.value for caption in at.caption]
    assert "Review queue" in captions
    assert "Awaiting decision." in captions
    assert "Panel body content." in captions


def test_panel_requires_non_empty_title() -> None:
    with pytest.raises(ValueError, match="non-empty title"), panel("   "):
        pass


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def test_data_table_renders_dataframe_and_empty_state() -> None:
    at = _run(
        """
        import pandas as pd
        frame = pd.DataFrame({"Event ID": ["EV-1", "EV-2"], "Review": ["pending", "confirmed"]})
        st.session_state["rendered"] = data_table(frame, height=220, hide_index=False)
        """
    )

    assert not at.exception
    assert len(at.dataframe) == 1
    assert at.session_state["rendered"] is True
    rendered = at.dataframe[0].value
    assert list(rendered["Event ID"]) == ["EV-1", "EV-2"]

    for empty_expr in ("None", 'pd.DataFrame(columns=["Event ID"])'):
        empty_at = _run(
            f"""
            import pandas as pd
            st.session_state["rendered"] = data_table(
                {empty_expr},
                empty_title="No event candidates",
                empty_description="No rows match.",
            )
            """
        )
        assert not empty_at.exception
        assert len(empty_at.dataframe) == 0
        assert empty_at.session_state["rendered"] is False
        html = " ".join(element.value for element in empty_at.html)
        assert "No event candidates" in html
        assert "No rows match." in html


def test_data_table_forwards_display_options(monkeypatch: pytest.MonkeyPatch) -> None:
    capture: dict[str, object] = {}

    def fake_dataframe(data: pd.DataFrame, **kwargs: object) -> None:
        capture["data"] = data
        capture["kwargs"] = kwargs

    monkeypatch.setattr(tables_module.st, "dataframe", fake_dataframe)
    frame = pd.DataFrame({"Review": ["pending"]})

    assert (
        data_table(
            frame,
            columns={"Review": None},
            hide_index=False,
            height=220,
            key="event_table",
            alt="Candidate events",
        )
        is True
    )
    assert capture["data"] is frame
    assert capture["kwargs"] == {
        "width": "stretch",
        "height": 220,
        "hide_index": False,
        "column_config": {"Review": None},
        "key": "event_table",
        "alt": "Candidate events",
    }


def test_data_table_skips_dataframe_when_missing_or_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_df = MagicMock()
    monkeypatch.setattr(tables_module.st, "dataframe", mock_df)

    assert data_table(None) is False
    assert data_table(pd.DataFrame(columns=["Event ID"])) is False
    mock_df.assert_not_called()


def test_selectable_table_renders_and_handles_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = _run(
        """
        import pandas as pd
        frame = pd.DataFrame({"Event ID": ["EV-1", "EV-2"]})
        st.session_state["selected"] = selectable_table(frame, row_ids=["EV-1", "EV-2"], key="sel_tbl")
        """
    )
    assert not at.exception
    assert len(at.dataframe) == 1
    assert at.session_state["selected"] is None

    fake_state = SimpleNamespace(selection=SimpleNamespace(rows=[1]))
    mock_df = MagicMock(return_value=fake_state)
    monkeypatch.setattr(tables_module.st, "dataframe", mock_df)
    frame = pd.DataFrame({"Event ID": ["EV-1", "EV-2"]})

    selected = selectable_table(frame, row_ids=["ev-1", "ev-2"], key="sel_tbl")
    assert selected == "ev-2"
    assert mock_df.call_args.kwargs["on_select"] == "rerun"
    assert mock_df.call_args.kwargs["selection_mode"] == "single-row"
    assert mock_df.call_args.kwargs["width"] == "stretch"


def test_selectable_table_validation_and_empty_state() -> None:
    with pytest.raises(ValueError, match="non-empty key"):
        selectable_table(pd.DataFrame({"a": [1]}), row_ids=["1"], key="   ")

    with pytest.raises(ValueError, match="exactly one row id per row"):
        selectable_table(pd.DataFrame({"a": [1, 2]}), row_ids=["1"], key="tbl")

    empty_at = _run(
        """
        import pandas as pd
        st.session_state["selected"] = selectable_table(
            None,
            row_ids=[],
            key="empty_sel",
            empty_title="Nothing selected",
            empty_description="Waiting for records.",
        )
        """
    )
    assert not empty_at.exception
    assert empty_at.session_state["selected"] is None
    assert "Nothing selected" in " ".join(element.value for element in empty_at.html)


# --------------------------------------------------------------------------- #
# Page chrome
# --------------------------------------------------------------------------- #
def test_render_page_header_renders_production_chrome_and_escapes() -> None:
    at = _run(
        """
        render_page_header(
            "Lumen <review>",
            "Inspect candidate observations & evidence.",
            eyebrow="Operations",
            status_label="Local review",
            status_tone="info",
            notice="Candidate observations only.",
            show_logo=True,
        )
        """
    )

    assert not at.exception
    html = " ".join(element.value for element in at.html)
    assert "kai-page-header" in html
    assert "Operations" in html
    assert "Lumen &lt;review&gt;" in html
    assert "<review>" not in html
    assert "Inspect candidate observations &amp; evidence." in html
    assert "data:image/png;base64," in html
    assert any("Local review" in el.value for el in at.markdown)
    assert "Candidate observations only." in [caption.value for caption in at.caption]


def test_render_page_header_optional_fields_and_validation() -> None:
    at = _run(
        """
        render_page_header(
            "Lumen review",
            "Candidate observations for human review.",
            status_label=PAGE_UNAVAILABLE_LABEL,
            status_tone="warning",
        )
        """
    )
    assert not at.exception
    assert any(PAGE_UNAVAILABLE_LABEL in el.value for el in at.markdown)
    assert len(at.caption) == 0

    with pytest.raises(ValueError, match="non-empty title"):
        render_page_header("  ", "Valid purpose")

    with pytest.raises(ValueError, match="non-empty purpose"):
        render_page_header("Valid title", "   ")

    with pytest.raises(ValueError, match="Unknown status tone"):
        render_page_header("Valid title", "Valid purpose", status_tone="invalid")


def test_render_standard_section_combines_panel_and_empty_state() -> None:
    at = _run(
        """
        render_standard_section(
            "Audit history",
            "Human review actions recorded for this candidate.",
            empty_title="No review actions yet",
            empty_message="Submit a review decision to create the first audit record.",
            empty_tone="info",
            eyebrow="Audit",
            key="audit_section",
        )
        """
    )

    assert not at.exception
    assert [subheader.value for subheader in at.subheader] == ["Audit history"]
    captions = [caption.value for caption in at.caption]
    assert "Audit" in captions
    assert "Human review actions recorded for this candidate." in captions
    html = " ".join(element.value for element in at.html)
    assert "No review actions yet" in html
    assert "kai-empty--info" in html


# --------------------------------------------------------------------------- #
# Architectural boundaries
# --------------------------------------------------------------------------- #
def test_expected_component_modules_exist_without_charts_or_mockdata() -> None:
    expected = {
        "__init__.py",
        "emptystate.py",
        "kpi.py",
        "page.py",
        "panels.py",
        "status.py",
        "tables.py",
    }
    actual = {path.name for path in COMPONENTS_DIR.glob("*.py")}
    assert actual == expected
    assert not (COMPONENTS_DIR / "charts.py").exists()
    assert not (COMPONENTS_DIR / "mockdata.py").exists()


def test_components_import_only_approved_dependencies_and_no_io() -> None:
    forbidden_calls = {"open", "requests", "read_csv", "read_sql", "connect"}

    for source in sorted(COMPONENTS_DIR.glob("*.py")):
        imported = _imported_top_modules(source)
        assert not (imported & FORBIDDEN_IMPORTS), (
            f"{source.name} imports forbidden modules: {imported & FORBIDDEN_IMPORTS}"
        )
        assert imported <= ALLOWED_TOP_LEVEL_IMPORTS, (
            f"{source.name} imports unexpected modules: {imported - ALLOWED_TOP_LEVEL_IMPORTS}"
        )

        tree = ast.parse(source.read_text(encoding="utf-8"))
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert not (called & forbidden_calls), f"{source.name} performs I/O"


def test_components_package_exports_all_public_symbols() -> None:
    for name in components.__all__:
        assert hasattr(components, name), f"Missing exported symbol: {name}"


# --------------------------------------------------------------------------- #
# Drawings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", get_args(Name))
def test_drawings_are_self_contained_and_can_stand_still(name: str) -> None:
    markup = illustration_html(name)
    assert 'alt=""' in markup
    drawing = base64.b64decode(markup.split("base64,", 1)[1].split('"', 1)[0]).decode("utf-8")
    ElementTree.fromstring(drawing)
    assert not re.search(r"<script|href=|url\((?!#)|@import", drawing)
    # All motion sits behind the reduced-motion check, so the resting pose is the whole picture.
    before, _, _ = drawing.partition("@media (prefers-reduced-motion: no-preference)")
    assert "animation" not in before
    used = set(re.findall(r"animation: (art-[\w-]+)", drawing))
    assert used == set(re.findall(r"@keyframes (art-[\w-]+)", drawing))


def test_assistant_drawing_has_states_and_can_replay() -> None:
    images = {illustration_html("assistant", state=state) for state in ("waiting", "thinking", "answered")}
    images |= {illustration_html("assistant", state="answered", play=play) for play in ("2", "4")}
    assert len(images) == 5
    with pytest.raises(ValueError, match="Unknown illustration"):
        illustration_html("cat")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="state"):
        illustration_html("assistant", state="asleep")  # type: ignore[arg-type]
