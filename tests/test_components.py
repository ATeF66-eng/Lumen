"""M1.2 tests for the reusable KAI component library.

Covers the six component families (KPI cards, status indicators, panels, data
tables, charts, empty states), the component showcase, integration with the
existing application shell, and the M1.2–M1.3 architectural boundaries.

Component tests run the real Streamlit runtime through ``AppTest`` and assert on
observable output only. Pure helpers (layout theming, tone mapping, KPI
validation) are unit tested directly.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from kai_dashboard.components import (
    CANDIDATE_TABLE_COLUMNS,
    CHART_COLORWAY,
    KpiCard,
    MOCK_DATA_LABEL,
    MOCK_DATA_STATUS_LABEL,
    SHOWCASE_KPI_CARDS,
    SHOWCASE_LABEL,
    UNAVAILABLE_VALUE,
    apply_kai_layout,
    badge_color_for_tone,
    build_candidate_frame,
    data_table,
    empty_event_table_frame,
    empty_state,
    panel,
    status_indicator,
)
from kai_dashboard.config.theme import COLOR_TOKENS, STATUS_TONES
from kai_dashboard.data.mock_dataset import build_mock_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ENTRYPOINT = PROJECT_ROOT / "app.py"
COMPONENTS_DIR = PROJECT_ROOT / "kai_dashboard" / "components"

APPROVED_PALETTE = {
    "background": "#070B12",
    "surface": "#0E1520",
    "surface_elevated": "#121B28",
    "border": "#1E2A3A",
    "text_primary": "#E6EDF7",
    "text_muted": "#7C8CA3",
    "accent_cyan": "#22D3EE",
    "accent_blue": "#3B82F6",
    "success": "#34D399",
    "warning": "#FBBF24",
    "critical": "#F87171",
}

FORBIDDEN_IMPORTS = {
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


#: Independent copy of the exact review label. Hardcoded on purpose: if the
#: production constant drifts, this test must fail rather than agree with it.
EXPECTED_SHOWCASE_LABEL = "Reusable Component Preview — Illustrative UI Only"

#: Import prelude for every generated component script.
_COMPONENT_PRELUDE: str = (
    "import streamlit as st\n"
    "from kai_dashboard.components import (\n"
    "    KpiCard, data_table, empty_state, kpi_card, kpi_row, panel,\n"
    "    plotly_chart, status_indicator, status_row,\n"
    ")\n"
)


def _build_script(body: str) -> str:
    """Return a standalone, valid script: prelude plus dedented body."""

    dedented_body = textwrap.dedent(body).strip()
    return f"{_COMPONENT_PRELUDE}{dedented_body}\n"


def _run(body: str) -> AppTest:
    """Run a component script body in the Streamlit AppTest runtime.

    The body is dedented separately from the import prelude, then compiled
    before execution so indentation defects surface as test failures with a
    readable message instead of an opaque Streamlit exception.
    """

    source = _build_script(body)
    compile(source, "<apptest-script>", "exec")
    return AppTest.from_string(source).run(timeout=60)


@pytest.fixture(scope="module")
def app() -> AppTest:
    """Run the full application once for integration assertions."""

    return AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=90).run()


# --------------------------------------------------------------------------- #
# KPI cards
# --------------------------------------------------------------------------- #
def test_kpi_card_renders_unavailable_value_honestly() -> None:
    at = _run(
        """
        kpi_card(KpiCard("Connected cameras", value=None, unavailable_reason="No camera source connected."))
        """
    )

    assert not at.exception
    assert at.metric[0].label == "Connected cameras"
    assert at.metric[0].value == UNAVAILABLE_VALUE == "—"
    assert at.metric[0].delta == ""
    assert "No camera source connected." in [caption.value for caption in at.caption]


def test_kpi_card_renders_supplied_value_verbatim() -> None:
    at = _run(
        """
        kpi_card(KpiCard("Prepared value", value="12", context="Supplied by upstream."))
        """
    )

    assert not at.exception
    assert at.metric[0].value == "12"
    assert "Supplied by upstream." in [caption.value for caption in at.caption]


@pytest.mark.parametrize("supplied", ["12", 7, 4.5, "99.9%"])
def test_kpi_card_does_not_reformat_or_calculate_values(supplied: object) -> None:
    card = KpiCard("Metric", value=supplied)  # type: ignore[arg-type]

    assert card.display_value == str(supplied)


def test_kpi_card_shows_supplied_delta_only_when_available() -> None:
    at = _run(
        """
        kpi_card(KpiCard("Tracks", value="12", delta="+2 vs previous window"))
        """
    )

    assert at.metric[0].delta == "+2 vs previous window"


def test_kpi_card_rejects_delta_without_value() -> None:
    with pytest.raises(ValueError, match="delta cannot be shown"):
        KpiCard("Tracks", value=None, delta="+2")


def test_kpi_card_requires_label_for_non_neutral_tone() -> None:
    with pytest.raises(ValueError, match="tone_label"):
        KpiCard("Cameras", value="3", tone="success")

    card = KpiCard("Cameras", value="3", tone="success", tone_label="Online")
    assert card.tone_label == "Online"


def test_kpi_card_rejects_invalid_tone_and_empty_label() -> None:
    with pytest.raises(ValueError, match="Unknown KPI tone"):
        KpiCard("Cameras", value="3", tone="productivity", tone_label="x")

    with pytest.raises(ValueError, match="label must not be empty"):
        KpiCard("  ")


def test_kpi_non_neutral_tone_renders_text_label() -> None:
    at = _run(
        """
        kpi_card(KpiCard("Cameras", value="3", tone="success", tone_label="Source connected"))
        """
    )

    rendered = [element.value for element in at.markdown]
    assert any("Source connected" in value for value in rendered)
    assert any("green-badge" in value for value in rendered)


def test_kpi_row_renders_one_card_per_definition() -> None:
    at = _run(
        """
        kpi_row([
            KpiCard("A", value=None, unavailable_reason="No source."),
            KpiCard("B", value=None, unavailable_reason="No source."),
            KpiCard("C", value=None, unavailable_reason="No source."),
        ])
        """
    )

    assert not at.exception
    assert [metric.label for metric in at.metric] == ["A", "B", "C"]
    assert [metric.value for metric in at.metric] == [UNAVAILABLE_VALUE] * 3


def test_kpi_row_with_no_cards_renders_nothing() -> None:
    at = _run("\nkpi_row([])")

    assert not at.exception
    assert len(at.metric) == 0


#: Genuine arithmetic operators. ``BitOr`` is excluded because it is also used
#: in Python union type annotations such as ``str | None``.
_ARITHMETIC_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
)


def _arithmetic_nodes(source: str) -> list[ast.AST]:
    """Return arithmetic binary/augmented assignments in ``source``."""

    tree = ast.parse(source)
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC_OPERATORS):
            found.append(node)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, _ARITHMETIC_OPERATORS):
            found.append(node)
    return found


def test_kpi_module_performs_no_calculation() -> None:
    """The KPI component must not derive, aggregate, or scale values."""

    kpi_source = COMPONENTS_DIR / "kpi.py"

    assert _arithmetic_nodes(kpi_source.read_text(encoding="utf-8")) == [], (
        "kpi.py must not perform arithmetic on metric values"
    )
    assert "pandas" not in _imported_modules(kpi_source)


# --------------------------------------------------------------------------- #
# Status indicators
# --------------------------------------------------------------------------- #
def test_status_indicator_renders_label_and_tone() -> None:
    at = _run(
        """
        status_indicator("Camera ingestion not connected", tone="warning")
        """
    )

    assert not at.exception
    rendered = [element.value for element in at.markdown]
    assert any("Camera ingestion not connected" in value for value in rendered)
    assert any("yellow-badge" in value for value in rendered)


def test_status_indicator_renders_optional_detail() -> None:
    at = _run(
        """
        status_indicator("Foundation preview", tone="foundation", detail="Design review only.")
        """
    )

    assert "Design review only." in [caption.value for caption in at.caption]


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
    with pytest.raises(ValueError, match="Unknown status tone|Unknown"):
        status_indicator("Label", tone=tone)


def test_badge_color_mapping_matches_streamlit_palette_slots() -> None:
    approved_slots = {"red", "orange", "yellow", "blue", "green", "violet", "gray"}

    for tone in STATUS_TONES:
        assert badge_color_for_tone(tone) in approved_slots

    assert badge_color_for_tone("critical") == "red"
    assert badge_color_for_tone("warning") == "yellow"
    assert badge_color_for_tone("success") == "green"


def test_status_row_renders_every_label() -> None:
    at = _run(
        """
        status_row((("Library available", "success"), ("Cameras not connected", "warning")))
        """
    )

    rendered = " ".join(element.value for element in at.markdown)
    assert "Library available" in rendered
    assert "Cameras not connected" in rendered


def test_status_row_with_no_items_renders_nothing() -> None:
    at = _run("\nstatus_row(())")

    assert not at.exception
    assert len(at.markdown) == 0


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def test_panel_renders_title_eyebrow_and_description() -> None:
    at = _run(
        """
        with panel("Event candidates", eyebrow="Panel component", description="Awaiting review.") as body:
            body.caption("Panel body content.")
        """
    )

    assert not at.exception
    assert [subheader.value for subheader in at.subheader] == ["Event candidates"]
    captions = [caption.value for caption in at.caption]
    assert "Panel component" in captions
    assert "Awaiting review." in captions
    assert "Panel body content." in captions


def test_panel_requires_non_empty_title() -> None:
    with pytest.raises(ValueError, match="non-empty title"):
        with panel("   "):
            pass


# --------------------------------------------------------------------------- #
# Data tables
# --------------------------------------------------------------------------- #
def test_data_table_renders_populated_dataframe() -> None:
    at = _run(
        """
        import pandas as pd
        frame = pd.DataFrame({"Event ID": ["EV-1", "EV-2"], "Review status": ["Pending", "Confirmed"]})
        st.session_state["rendered"] = data_table(frame)
        """
    )

    assert not at.exception
    assert len(at.dataframe) == 1
    assert at.session_state["rendered"] is True


@pytest.mark.parametrize("case", ["none", "empty"])
def test_data_table_shows_empty_state_when_no_rows(case: str) -> None:
    frame_literal = "None" if case == "none" else 'pd.DataFrame(columns=["Event ID"])'
    at = _run(
        f"""
        import pandas as pd
        st.session_state["rendered"] = data_table({frame_literal},
            empty_title="No event candidates",
            empty_description="Candidates appear after the event engine exists.")
        """
    )

    assert not at.exception
    assert len(at.dataframe) == 0
    assert at.session_state["rendered"] is False
    empty_markup = " ".join(element.value for element in at.html)
    assert "No event candidates" in empty_markup
    assert "Candidates appear after the event engine exists." in empty_markup


def test_data_table_apptest_renders_expected_rows() -> None:
    at = _run(
        """
        import pandas as pd
        frame = pd.DataFrame({"Event ID": ["EV-1", "EV-2"], "Review status": ["Pending", "Confirmed"]})
        data_table(frame, height=220, hide_index=False)
        """
    )

    assert not at.exception
    assert len(at.dataframe) == 1

    rendered = at.dataframe[0].value
    assert list(rendered["Event ID"]) == ["EV-1", "EV-2"]
    assert list(rendered["Review status"]) == ["Pending", "Confirmed"]


def test_data_table_forwards_supported_display_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the wrapper contract without relying on Streamlit proto internals."""

    capture: dict[str, object] = {}

    def fake_dataframe(data: pd.DataFrame, **kwargs: object) -> None:
        capture["data"] = data
        capture["kwargs"] = kwargs

    monkeypatch.setattr("kai_dashboard.components.tables.st.dataframe", fake_dataframe)
    frame = pd.DataFrame({"Review status": ["Pending"]})

    rendered = data_table(
        frame,
        columns={"Review status": None},
        hide_index=False,
        height=220,
        key="event_table",
    )

    assert rendered is True
    assert capture["data"] is frame
    kwargs = capture["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["width"] == "stretch"
    assert kwargs["height"] == 220
    assert kwargs["hide_index"] is False
    assert kwargs["column_config"] == {"Review status": None}
    assert kwargs["key"] == "event_table"
    assert kwargs["alt"] == "Data table"


def test_data_table_uses_documented_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    capture: dict[str, object] = {}

    def fake_dataframe(data: pd.DataFrame, **kwargs: object) -> None:
        capture["kwargs"] = kwargs

    monkeypatch.setattr("kai_dashboard.components.tables.st.dataframe", fake_dataframe)

    assert data_table(pd.DataFrame({"Event ID": ["EV-1"]})) is True

    kwargs = capture["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["height"] == "auto"
    assert kwargs["hide_index"] is True
    assert kwargs["column_config"] is None
    assert kwargs["key"] is None


def test_data_table_never_calls_dataframe_for_missing_or_empty_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "kai_dashboard.components.tables.st.dataframe",
        lambda *args, **kwargs: calls.append("called"),
    )

    assert data_table(None) is False
    assert data_table(pd.DataFrame(columns=["Event ID"])) is False
    assert calls == []


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _sample_figure() -> go.Figure:
    return go.Figure(go.Bar(x=["a", "b"], y=[1, 2]))


def test_apply_kai_layout_uses_approved_tokens() -> None:
    original = _sample_figure()
    themed = apply_kai_layout(original, height=320)

    assert themed is not original, "layout application must not mutate the caller's figure"
    assert themed.layout.height == 320
    assert themed.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert themed.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert themed.layout.font.color == COLOR_TOKENS.text_primary
    assert tuple(themed.layout.colorway) == CHART_COLORWAY
    assert themed.layout.xaxis.gridcolor == COLOR_TOKENS.border
    assert themed.layout.yaxis.gridcolor == COLOR_TOKENS.border


def test_chart_colorway_uses_only_approved_colors() -> None:
    assert set(CHART_COLORWAY) <= set(APPROVED_PALETTE.values())


def test_plotly_chart_renders_valid_figure() -> None:
    at = _run(
        """
        import plotly.graph_objects as go
        st.session_state["rendered"] = plotly_chart(go.Figure(go.Scatter(x=[0, 1], y=[0, 1])))
        """
    )

    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert at.session_state["rendered"] is True


@pytest.mark.parametrize("case", ["none", "empty_figure"])
def test_plotly_chart_shows_empty_state_without_data(case: str) -> None:
    figure_literal = "None" if case == "none" else "go.Figure()"
    at = _run(
        f"""
        import plotly.graph_objects as go
        st.session_state["rendered"] = plotly_chart({figure_literal},
            empty_title="No activity series",
            empty_description="No series exists for this range.")
        """
    )

    assert not at.exception
    assert len(at.get("plotly_chart")) == 0
    assert at.session_state["rendered"] is False
    assert "No activity series" in " ".join(element.value for element in at.html)


# --------------------------------------------------------------------------- #
# Empty states
# --------------------------------------------------------------------------- #
def test_empty_state_renders_title_description_and_tone() -> None:
    at = _run(
        """
        empty_state("Camera metadata unavailable", "Camera inventory appears here later.", tone="info")
        """
    )

    assert not at.exception
    markup = " ".join(element.value for element in at.html)
    assert "Camera metadata unavailable" in markup
    assert "Camera inventory appears here later." in markup
    assert "kai-empty--info" in markup


def test_empty_state_escapes_text() -> None:
    at = _run(
        """
        empty_state("<script>alert(1)</script>", "<b>bold</b>")
        """
    )

    markup = " ".join(element.value for element in at.html)
    assert "<script>alert(1)</script>" not in markup
    assert "&lt;script&gt;" in markup
    assert "<b>bold</b>" not in markup


def test_empty_state_rejects_empty_title_and_invalid_tone() -> None:
    with pytest.raises(ValueError, match="non-empty title"):
        empty_state(" ", "description")

    with pytest.raises(ValueError, match="Unknown empty-state tone"):
        empty_state("Title", "description", tone="productivity")


# --------------------------------------------------------------------------- #
# Showcase
# --------------------------------------------------------------------------- #
def test_showcase_runs_without_exception_and_is_labeled() -> None:
    at = _run(
        "from kai_dashboard.components import render_component_showcase\n"
        "render_component_showcase()\n"
    )

    assert not at.exception
    assert SHOWCASE_LABEL == EXPECTED_SHOWCASE_LABEL
    assert EXPECTED_SHOWCASE_LABEL in [subheader.value for subheader in at.subheader]


def test_showcase_kpi_values_are_all_unavailable() -> None:
    assert SHOWCASE_KPI_CARDS, "showcase must define KPI cards"
    assert all(card.value is None for card in SHOWCASE_KPI_CARDS)
    assert all(card.unavailable_reason for card in SHOWCASE_KPI_CARDS)


def test_showcase_event_table_has_schema_but_no_rows() -> None:
    frame = empty_event_table_frame()

    assert isinstance(frame, pd.DataFrame)
    assert frame.empty
    assert list(frame.columns) == ["Event ID", "Camera", "Zone", "Rule", "Review status"]


# --------------------------------------------------------------------------- #
# Application integration and preserved M1.1 behaviour
# --------------------------------------------------------------------------- #
def test_application_runs_with_component_showcase(app: AppTest) -> None:
    assert not app.exception, [str(exception.value) for exception in app.exception]
    assert EXPECTED_SHOWCASE_LABEL in [
        subheader.value for subheader in app.subheader
    ]


def test_application_kpi_values_are_labeled_mock_or_placeholders(app: AppTest) -> None:
    """Overview values come from labeled Mock Data; the showcase stays empty."""

    metrics = list(app.metric)
    assert len(metrics) == 8, "four Overview cards plus four showcase cards"
    assert {metric.value for metric in metrics[4:]} == {UNAVAILABLE_VALUE}
    assert all(metric.value.isdigit() for metric in metrics[:4])
    # Exactly one Mock Data badge: the Overview header status label.
    mock_badges = [
        element.value for element in app.markdown if MOCK_DATA_LABEL in element.value
    ]
    assert len(mock_badges) == 1
    assert MOCK_DATA_STATUS_LABEL in mock_badges[0]


def test_application_renders_one_selectable_mock_table_and_no_charts(
    app: AppTest,
) -> None:
    """M1.2 had no data source; the Overview now shows labeled mock candidates."""

    assert len(app.dataframe) == 1
    frame = app.dataframe[0].value
    assert not frame.empty
    assert set(frame["Status"]) <= {
        "Pending review",
        "Confirmed by reviewer",
        "Dismissed by reviewer",
    }
    assert len(app.get("plotly_chart")) == 0


def test_application_renders_empty_states(app: AppTest) -> None:
    markup = " ".join(element.value for element in app.html)

    assert "kai-empty" in markup
    assert "No event candidates" in markup
    assert "No activity series" in markup


def test_candidate_frame_carries_source_and_decision_columns_for_csv_export() -> None:
    """The candidate table frame feeds the st.dataframe CSV download, so every
    row must name its data source and carry recorded decision fields (empty for
    pending candidates)."""

    dataset = build_mock_dataset()
    frame = build_candidate_frame(dataset.candidates, dataset.cameras, dataset.zones)

    assert tuple(frame.columns) == CANDIDATE_TABLE_COLUMNS
    assert set(frame["Data source"]) == {MOCK_DATA_LABEL}

    pending = frame[frame["Status"] == "Pending review"]
    assert not pending.empty
    for column in ("Reviewer", "Decision time", "Rationale"):
        assert set(pending[column]) == {""}

    reviewed = frame[frame["Status"] != "Pending review"]
    assert not reviewed.empty
    for _, row in reviewed.iterrows():
        candidate = next(
            c for c in dataset.candidates if c.event_id == row["Event"]
        )
        assert row["Reviewer"] == candidate.reviewer
        assert row["Decision time"] == candidate.decision_time.replace("T", " ")
        assert row["Rationale"] == candidate.rationale


def test_m1_1_shell_and_notice_remain(app: AppTest) -> None:
    subheaders = [subheader.value for subheader in app.subheader]

    assert "Design tokens" in subheaders
    assert "Milestone scope" in subheaders
    # The notice is now one compact caption line, not an st.info callout.
    notice = "Foundation Preview — No live camera feeds or upstream services connected."
    captions = [caption.value for caption in app.caption]
    assert captions.count(notice) == 1
    assert notice not in [info.value for info in app.info]


def test_design_tokens_are_unchanged() -> None:
    actual = {name: getattr(COLOR_TOKENS, name) for name in APPROVED_PALETTE}

    assert actual == APPROVED_PALETTE


# --------------------------------------------------------------------------- #
# Component and milestone boundaries (M1.2–M1.3)
# --------------------------------------------------------------------------- #
def _component_sources() -> list[Path]:
    return sorted(COMPONENTS_DIR.glob("*.py"))


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def test_expected_component_modules_exist() -> None:
    expected = {
        "__init__.py",
        "charts.py",
        "emptystate.py",
        "kpi.py",
        "mockdata.py",
        "page.py",
        "panels.py",
        "showcase.py",
        "status.py",
        "tables.py",
    }

    assert {path.name for path in _component_sources()} == expected


def test_components_import_only_approved_dependencies() -> None:
    allowed = {
        "__future__",
        "ast",
        "contextlib",
        "dataclasses",
        "html",
        "typing",
        "pandas",
        "plotly",
        "streamlit",
        "kai_dashboard",
    }

    for source in _component_sources():
        imported = _imported_modules(source)
        assert not (imported & FORBIDDEN_IMPORTS), f"{source.name} imports backend modules"
        assert imported <= allowed, f"{source.name} imports unexpected modules: {imported - allowed}"


def test_entrypoint_uses_navigation_without_auto_discovered_pages() -> None:
    """M1.3 boundary: callable navigation is allowed, auto-discovery is not."""

    source = APP_ENTRYPOINT.read_text(encoding="utf-8")

    assert "st.navigation(" in source or "st.Page(" in source
    assert not (PROJECT_ROOT / "pages").exists()
    assert not (PROJECT_ROOT / "app_pages").exists()


def test_no_backend_or_event_engine_modules() -> None:
    """Only the labeled Mock Data layer exists; the backend stack does not.

    M1.3 adds ``data/`` and ``services/`` for the deterministic mock dataset and
    its in-memory repository. FastAPI, PostgreSQL, object storage, and the event
    engine remain later milestones, so those package names must stay absent.
    """

    for unexpected in ("mock", "repositories", "events", "api", "db"):
        assert not (PROJECT_ROOT / "kai_dashboard" / unexpected).exists(), (
            f"kai_dashboard/{unexpected} belongs to a later milestone"
        )

    assert {path.name for path in (PROJECT_ROOT / "kai_dashboard" / "data").glob("*.py")} == {
        "__init__.py",
        "mock_dataset.py",
    }
    assert {
        path.name for path in (PROJECT_ROOT / "kai_dashboard" / "services").glob("*.py")
    } == {
        "__init__.py",
        "mock_repository.py",
        "repository.py",
        "session.py",
    }


def test_components_do_not_access_network_or_files() -> None:
    forbidden_calls = {"open", "requests", "read_csv", "read_sql", "connect"}

    for source in _component_sources():
        tree = ast.parse(source.read_text(encoding="utf-8"))
        called = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert not (called & forbidden_calls), f"{source.name} performs I/O"


def test_showcase_declares_no_operational_values_other_than_placeholders() -> None:
    source = (COMPONENTS_DIR / "showcase.py").read_text(encoding="utf-8")

    for fabricated_hint in ("fps", "worker", "confidence", "productivity", "track_id"):
        assert fabricated_hint not in source.lower(), (
            f"showcase.py must not reference {fabricated_hint!r}"
        )
