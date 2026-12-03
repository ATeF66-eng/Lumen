"""M1.3 navigation and operational page shell tests.

Covers the eight-page registry, callable navigation in the entrypoint, one
render pass per page through the production page composition, the no-data
boundary (with an empty repository, every operational value is the unavailable
placeholder or an empty state), safety wording, page-module I/O boundaries, and
the required human-confirmation wording.
"""

from __future__ import annotations

import ast
import re
import textwrap
from html import escape
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from kai_dashboard.components.kpi import UNAVAILABLE_VALUE
from kai_dashboard.components.page import PAGE_UNAVAILABLE_LABEL
from kai_dashboard.components.showcase import SHOWCASE_LABEL
from kai_dashboard.config.pages import (
    DEFAULT_PAGE_SLUG,
    EXPECTED_PAGE_COUNT,
    PAGES,
    validate_pages,
)
from kai_dashboard.config.settings import DEFAULT_SETTINGS
from kai_dashboard.pages import RENDERERS
from kai_dashboard.pages.events_review import (
    HUMAN_CONFIRMATION_NOTE as CANDIDATE_CONFIRMATION_NOTE,
)
from kai_dashboard.pages.events_review import (
    REVIEW_RECORD_NOTE as REVIEW_CONFIRMATION_NOTE,
)
from kai_dashboard.utils.styling import (
    build_stylesheet,
    render_brand_header_html,
    render_footer_html,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ENTRYPOINT = PROJECT_ROOT / "app.py"
PAGES_DIR = PROJECT_ROOT / "kai_dashboard" / "pages"

FORBIDDEN_PAGE_IMPORTS = {"requests", "urllib", "socket", "httpx", "aiohttp"}

#: Nouns that identify the upstream source an empty state is waiting for.
MISSING_SOURCE_TERMS = (
    "service",
    "engine",
    "storage",
    "ingestion",
    "configuration",
    "database",
    "modules",
    "source",
    "workstream",
)

#: Interpretation language that is forbidden by the project safety rules.
FORBIDDEN_INTERPRETATION = (
    re.compile(r"\bproductivity\b"),
    re.compile(r"\bemployee id\b"),
    re.compile(r"\bface recognition\b"),
    re.compile(r"\binferred intent\b"),
    re.compile(r"\bidle\b"),
    re.compile(r"\binactive\b"),
    re.compile(r"standing still"),
)

#: A digit attached to an operational unit is a fabricated measurement unless it
#: comes from a real upstream source. None exists in this milestone.
FABRICATED_METRIC = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:fps|cameras?|tracks?|events?|workers?|people|%)",
    re.IGNORECASE,
)

_PAGE_HARNESS = """
import streamlit as st

from app import render_page
from kai_dashboard.config.pages import PAGES
from kai_dashboard.config.settings import get_settings
from kai_dashboard.data.mock_dataset import MockDataset
from kai_dashboard.services.mock_repository import InMemoryMockRepository
from kai_dashboard.services.session import SESSION_KEY

if {empty_repository!r}:
    # Seed an explicitly empty store so the page takes its no-data path.
    st.session_state[SESSION_KEY] = InMemoryMockRepository(MockDataset((), (), ()))

page = next(candidate for candidate in PAGES if candidate.slug == {slug!r})
render_page(page, get_settings())
"""


def _run_page(slug: str, *, empty_repository: bool = False) -> AppTest:
    """Render one page through the production composition in AppTest.

    Args:
        slug: Registered page slug.
        empty_repository: Seed an empty repository so a Mock Data page takes
            its unavailable/empty-state fallback.
    """

    source = textwrap.dedent(_PAGE_HARNESS).strip().format(
        slug=slug, empty_repository=empty_repository
    ) + "\n"
    compile(source, "<page-harness>", "exec")
    return AppTest.from_string(source).run(timeout=60)


def _rendered_text(at: AppTest) -> str:
    """Collect every text-bearing element the operator can read."""

    parts = [element.value for element in at.markdown]
    parts += [element.value for element in at.html]
    parts += [element.value for element in at.caption]
    parts += [element.value for element in at.info]
    parts += [element.value for element in at.subheader]
    return " ".join(parts).lower()


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def _page_modules() -> list[Path]:
    return sorted(PAGES_DIR.glob("*.py"))


# --------------------------------------------------------------------------- #
# Registry and navigation contract
# --------------------------------------------------------------------------- #
def test_registry_has_exactly_eight_unique_pages() -> None:
    assert len(PAGES) == EXPECTED_PAGE_COUNT == 8
    assert len({page.slug for page in PAGES}) == len(PAGES)
    assert len({page.title for page in PAGES}) == len(PAGES)
    assert DEFAULT_PAGE_SLUG == PAGES[0].slug
    assert validate_pages() == ()


def test_every_registered_page_has_a_renderer() -> None:
    assert set(RENDERERS) == {page.slug for page in PAGES}
    assert all(callable(renderer) for renderer in RENDERERS.values())


def test_app_entrypoint_uses_callable_navigation() -> None:
    source = APP_ENTRYPOINT.read_text(encoding="utf-8")

    assert "st.navigation(" in source
    assert "st.Page(" in source
    assert "st.page_link(" not in source


def test_default_slug_comes_from_the_registry() -> None:
    source = APP_ENTRYPOINT.read_text(encoding="utf-8")

    assert "DEFAULT_PAGE_SLUG" in source
    assert '_DEFAULT_SLUG: str = "overview"' not in source


def test_every_registered_slug_is_reachable_via_url_path() -> None:
    source = (
        "import streamlit as st\n"
        "from app import build_navigation\n"
        "from kai_dashboard.config.settings import get_settings\n"
        "st.session_state['nav'] = [\n"
        "    (page.title, page.url_path)\n"
        "    for page in build_navigation(get_settings())\n"
        "]\n"
    )
    at = AppTest.from_string(source).run(timeout=60)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    nav = at.session_state["nav"]
    assert [title for title, _ in nav] == [page.title for page in PAGES]

    paths = [path for _, path in nav]
    assert paths.count("") == 1, "exactly one page must be the default route"
    default_title = nav[paths.index("")][0]
    default_page = next(page for page in PAGES if page.slug == DEFAULT_PAGE_SLUG)
    assert default_title == default_page.title

    for (_, path), page in zip(nav, PAGES, strict=True):
        if page.slug == DEFAULT_PAGE_SLUG:
            # Streamlit serves the default page at the app root.
            assert path == ""
        else:
            assert path == page.slug


def test_no_auto_discovered_pages_directory_exists() -> None:
    assert not (PROJECT_ROOT / "pages").exists()
    assert not (PROJECT_ROOT / "app_pages").exists()


def test_sources_do_not_call_st_space() -> None:
    """Streamlit 1.67 has no ``st.space`` helper."""

    sources = [APP_ENTRYPOINT, *sorted((PROJECT_ROOT / "kai_dashboard").rglob("*.py"))]
    for path in sources:
        assert "st.space" not in path.read_text(encoding="utf-8"), path.name


# --------------------------------------------------------------------------- #
# Per-page rendering and placeholders
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.slug)
def test_page_renders_without_exception(page) -> None:
    at = _run_page(page.slug)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    html = " ".join(element.value for element in at.html)
    # Registry copy is rendered exactly once by the shared page header.
    assert html.count(escape(page.title)) == 1
    assert html.count(escape(page.purpose)) == 1
    assert DEFAULT_SETTINGS.product_name in html
    assert DEFAULT_SETTINGS.milestone in html
    assert DEFAULT_SETTINGS.footer_identity in html


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.slug)
def test_page_shows_only_unavailable_values_or_empty_states(page) -> None:
    """With an empty store, no measured value may appear on any page."""

    at = _run_page(page.slug, empty_repository=True)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    # The foundation notice is one compact caption line on every page.
    assert DEFAULT_SETTINGS.preview_notice in [caption.value for caption in at.caption]

    # No measured value may appear: KPIs are unavailable, tables have no rows,
    # and charts have no series.
    assert {metric.value for metric in at.metric} <= {UNAVAILABLE_VALUE}
    assert len(at.get("plotly_chart")) == 0
    for frame in at.dataframe:
        assert frame.value.empty

    html = " ".join(element.value for element in at.html)
    assert "kai-empty" in html

    badges = " ".join(element.value for element in at.markdown)
    assert PAGE_UNAVAILABLE_LABEL in badges


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.slug)
def test_empty_states_name_the_missing_source(page) -> None:
    at = _run_page(page.slug, empty_repository=True)

    html = " ".join(element.value for element in at.html)
    descriptions = re.findall(
        r'class="kai-empty__description">(.*?)</span>', html, flags=re.DOTALL
    )
    assert descriptions, f"{page.slug} must render a labeled empty state"
    for description in descriptions:
        normalized = description.lower()
        assert any(term in normalized for term in MISSING_SOURCE_TERMS), description


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.slug)
def test_page_reports_no_connected_source(page) -> None:
    at = _run_page(page.slug, empty_repository=True)

    captions = " ".join(caption.value for caption in at.caption).lower()
    empty_markup = " ".join(element.value for element in at.html).lower()
    badges = " ".join(element.value for element in at.markdown).lower()

    assert "not connected" in captions + empty_markup or "connected" in empty_markup
    assert "no data source" in badges


def test_default_route_renders_overview() -> None:
    at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=90).run()

    assert not at.exception, [str(exception.value) for exception in at.exception]
    html = " ".join(element.value for element in at.html)
    overview = next(page for page in PAGES if page.slug == DEFAULT_PAGE_SLUG)
    assert f'class="kai-page-header__title">{escape(overview.title)}</h2>' in html
    assert SHOWCASE_LABEL in [subheader.value for subheader in at.subheader]


@pytest.mark.parametrize(
    "page",
    [page for page in PAGES if page.slug != DEFAULT_PAGE_SLUG],
    ids=lambda page: page.slug,
)
def test_showcase_renders_only_on_the_default_page(page) -> None:
    at = _run_page(page.slug)
    subheaders = [subheader.value for subheader in at.subheader]

    assert SHOWCASE_LABEL not in subheaders
    assert "Design tokens" not in subheaders
    assert "Milestone scope" not in subheaders


# --------------------------------------------------------------------------- #
# Human confirmation and interpretation safety
# --------------------------------------------------------------------------- #
def test_events_review_keeps_human_confirmation_wording() -> None:
    normalized = CANDIDATE_CONFIRMATION_NOTE.lower()

    assert "human" in normalized
    assert "confirm" in normalized
    assert "confirmed violation" in normalized


def test_events_review_records_decisions_without_making_them() -> None:
    normalized = REVIEW_CONFIRMATION_NOTE.lower()

    assert "human confirmation" in normalized
    assert "records a reviewer's decision" in normalized
    assert "does not make one" in normalized


def test_events_review_candidate_note_is_visible_on_the_page() -> None:
    at = _run_page("events-review")
    rendered = " ".join(info.value for info in at.info)
    notices = rendered.lower()

    assert CANDIDATE_CONFIRMATION_NOTE in rendered
    assert "human" in notices
    assert "confirm" in notices
    assert "confirmed violation" in notices


def test_events_review_review_note_is_visible_on_the_page() -> None:
    at = _run_page("events-review")
    rendered = " ".join(info.value for info in at.info)
    notices = rendered.lower()

    assert REVIEW_CONFIRMATION_NOTE in rendered
    assert "human confirmation" in notices
    assert "does not make one" in notices


def test_live_monitoring_disclaims_employee_identity() -> None:
    at = _run_page("live-monitoring")

    html = " ".join(element.value for element in at.html)
    assert "temporary and camera-scoped" in html
    assert "not employee identities" in html


def test_detection_tracking_disclaims_employee_identity() -> None:
    at = _run_page("detection-tracking")

    html = " ".join(element.value for element in at.html)
    assert "temporary and camera-scoped" in html
    assert "never employee identities" in html


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.slug)
def test_pages_do_not_use_forbidden_interpretation_language(page) -> None:
    text = _rendered_text(_run_page(page.slug))

    for pattern in FORBIDDEN_INTERPRETATION:
        assert not pattern.search(text), (
            f"{page.slug} renders forbidden interpretation language: {pattern.pattern}"
        )


def test_page_and_showcase_copy_has_no_fabricated_metric_counts() -> None:
    """No digit-plus-unit measurement may be hardcoded in delivered copy."""

    sources = _page_modules() + [
        PROJECT_ROOT / "kai_dashboard" / "components" / "showcase.py"
    ]
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            match = FABRICATED_METRIC.search(node.value)
            assert match is None, (
                f"{path.name} contains a fabricated metric: {match.group(0)!r}"
            )


# --------------------------------------------------------------------------- #
# Milestone labels
# --------------------------------------------------------------------------- #
def test_milestone_is_current_in_header_and_footer() -> None:
    header = render_brand_header_html(DEFAULT_SETTINGS)
    footer = render_footer_html(DEFAULT_SETTINGS)

    assert DEFAULT_SETTINGS.milestone.startswith("M1.4")
    assert DEFAULT_SETTINGS.milestone in header
    assert DEFAULT_SETTINGS.milestone in footer
    assert "M1.2" not in header + footer


# --------------------------------------------------------------------------- #
# M1.3 polish
# --------------------------------------------------------------------------- #
def test_showcase_foundation_badge_shares_the_status_row_flow() -> None:
    """The foundation badge is one of the showcase status_row badges."""

    source = (
        "from kai_dashboard.components import render_component_showcase\n"
        "render_component_showcase()\n"
    )
    at = AppTest.from_string(source).run(timeout=60)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    rendered = [element.value for element in at.markdown]
    for label in (
        "Component library available",
        "Design tokens loaded",
        "Foundation preview",
        "Camera ingestion not connected",
        "Event engine not connected",
        "Backend services not connected",
    ):
        assert any(label in value for value in rendered), label
    # The foundation tone maps to the gray badge slot, proving it is rendered by
    # status_indicator() rather than as standalone markup.
    assert any(
        "Foundation preview" in value and "gray-badge" in value for value in rendered
    )


def test_polish_typography_and_hero_wrapping_are_bounded() -> None:
    """Empty-state copy stays small and the hero description stays short."""

    stylesheet = build_stylesheet()

    assert ".kai-empty__description" in stylesheet
    assert "font-size: var(--kai-font-size-chip)" in stylesheet
    assert ".kai-subtitle" in stylesheet
    assert "max-width: 88ch" in stylesheet
    # At the 88ch measure a 152-character description occupies at most two
    # lines at a 1400px viewport width.
    assert len(DEFAULT_SETTINGS.short_description) <= 2 * 88


def test_page_header_eyebrow_is_muted_uppercase() -> None:
    """The group label above each page title is styled as an eyebrow."""

    stylesheet = build_stylesheet()

    assert ".kai-page-header__eyebrow" in stylesheet
    block = stylesheet.split(".kai-page-header__eyebrow {", 1)[1].split("}", 1)[0]
    assert "text-transform: uppercase" in block
    # Colors and type must come from the --kai-* theme tokens, not literals.
    assert "var(--kai-color-text-muted)" in block
    assert "var(--kai-font-size-eyebrow)" in block
    assert "var(--kai-letter-spacing-eyebrow)" in block


# --------------------------------------------------------------------------- #
# Page module boundaries
# --------------------------------------------------------------------------- #
def test_page_modules_exist_for_every_registered_slug() -> None:
    modules = {path.stem for path in _page_modules()}

    assert modules == {page.slug.replace("-", "_") for page in PAGES} | {"__init__"}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.slug)
def test_page_modules_do_not_duplicate_registry_copy(page) -> None:
    """Titles and purposes must come from ``config/pages.py`` only."""

    source = (PAGES_DIR / f"{page.slug.replace('-', '_')}.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    constants = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }

    assert page.title not in constants
    assert page.purpose not in constants


def test_page_header_escapes_registry_text() -> None:
    source = (
        "from kai_dashboard.components.page import render_page_header\n"
        "from kai_dashboard.config.pages import PageDefinition\n"
        "render_page_header(PageDefinition(\n"
        "    slug='unsafe', title='<script>alert(1)</script>',\n"
        "    icon=':material/info:', purpose='<b>purpose</b>', group='<i>group</i>',\n"
        "))\n"
    )
    at = AppTest.from_string(source).run(timeout=60)

    assert not at.exception, [str(exception.value) for exception in at.exception]
    html = " ".join(element.value for element in at.html)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<b>purpose</b>" not in html


def test_page_modules_do_not_import_network_clients_or_open_files() -> None:
    for source in _page_modules():
        imported = _imported_modules(source)
        assert not (imported & FORBIDDEN_PAGE_IMPORTS), (
            f"{source.name} imports a network client: {imported & FORBIDDEN_PAGE_IMPORTS}"
        )

        tree = ast.parse(source.read_text(encoding="utf-8"))
        opened = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "open"
            for node in ast.walk(tree)
        )
        assert not opened, f"{source.name} opens a file"


def test_page_modules_contain_no_placeholder_implementations() -> None:
    for source in _page_modules():
        assert "NotImplementedError" not in source.read_text(encoding="utf-8"), (
            f"{source.name} still contains a stub"
        )
