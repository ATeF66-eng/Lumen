"""M1.1–M1.3 smoke and boundary tests for the KAI design foundation.

Covers:
- The app executes in Streamlit's AppTest runtime without exceptions.
- The required Foundation Preview notice is rendered verbatim.
- Design tokens are available and match the approved Dark Industrial palette.
- `.streamlit/config.toml` is valid and consistent with the design tokens.
- Shared styling is generated from tokens and stays free of Streamlit internals.
- Settings validation catches incomplete configuration.
- Milestone boundaries: callable navigation instead of auto-discovered pages,
  no future backend stack, and no forbidden imports in the delivered modules.
"""

from __future__ import annotations

import ast
import re
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from kai_dashboard.config.settings import (
    DEFAULT_SETTINGS,
    Settings,
    get_settings,
    validate_settings,
)
from kai_dashboard.components.kpi import UNAVAILABLE_VALUE
from kai_dashboard.components.mockdata import MOCK_DATA_LABEL, MOCK_DATA_STATUS_LABEL
from kai_dashboard.data.mock_dataset import build_mock_dataset
from kai_dashboard.config.theme import (
    COLOR_TOKENS,
    DESIGN_TOKENS,
    STATUS_TONES,
    css_custom_properties,
    status_color,
)
from kai_dashboard.utils.styling import (
    build_stylesheet,
    render_brand_header_html,
    render_footer_html,
    render_scope_html,
    render_token_grid_html,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ENTRYPOINT = PROJECT_ROOT / "app.py"
THEME_CONFIG = PROJECT_ROOT / ".streamlit" / "config.toml"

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

HEX_COLOR = re.compile(r"^#[0-9A-F]{6}$")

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


def _python_sources() -> list[Path]:
    """Return delivered first-party Python modules (excluding the venv)."""

    return sorted(
        path
        for path in PROJECT_ROOT.rglob("*.py")
        if ".venv" not in path.parts and ".agents" not in path.parts
    )


def _imported_modules(path: Path) -> set[str]:
    """Collect top-level module names imported by ``path``."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


@pytest.fixture(scope="module")
def app() -> AppTest:
    """Run the Streamlit entrypoint once in the AppTest runtime."""

    assert APP_ENTRYPOINT.is_file(), "app.py must exist for M1.1"
    return AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=30).run()


# --------------------------------------------------------------------------- #
# Application shell
# --------------------------------------------------------------------------- #
def test_app_runs_without_streamlit_exception(app: AppTest) -> None:
    assert not app.exception, [str(exc.value) for exc in app.exception]


def test_foundation_preview_notice_is_visible(app: AppTest) -> None:
    """The notice is one compact line, not a callout box."""

    captions = [caption.value for caption in app.caption]

    assert DEFAULT_SETTINGS.preview_notice in captions
    assert captions.count(DEFAULT_SETTINGS.preview_notice) == 1
    assert DEFAULT_SETTINGS.preview_notice not in [info.value for info in app.info]


def test_notice_states_no_live_connections() -> None:
    notice = DEFAULT_SETTINGS.preview_notice

    assert notice.startswith("Foundation Preview")
    assert "No live camera feeds" in notice
    assert "upstream services connected" in notice


def test_shell_renders_milestone_sections(app: AppTest) -> None:
    subheaders = [element.value for element in app.subheader]

    assert "Design tokens" in subheaders
    assert "Milestone scope" in subheaders


def test_shell_has_no_invented_operational_metrics(app: AppTest) -> None:
    """Only labeled Mock Data may appear as a value; the showcase stays empty.

    The Overview computes its KPI row from the deterministic mock repository and
    labels the page as Mock Data. The illustrative showcase keeps the explicit
    unavailable placeholder, and no chart may present data.
    """

    assert not app.exception, [str(exception.value) for exception in app.exception]

    metrics = list(app.metric)
    assert len(metrics) == 8, "four Overview cards plus four showcase cards"
    overview, showcase = metrics[:4], metrics[4:]

    dataset = build_mock_dataset()
    expected = {
        "Connected cameras": str(
            sum(1 for camera in dataset.cameras if camera.connection_state == "online")
        ),
        "Active zones": str(len(dataset.zones)),
        "Event candidates awaiting review": str(
            sum(1 for candidate in dataset.candidates if candidate.status == "pending")
        ),
        "Reviewed events": str(
            sum(1 for candidate in dataset.candidates if candidate.status != "pending")
        ),
    }
    assert {metric.label: metric.value for metric in overview} == expected
    assert {metric.value for metric in showcase} == {UNAVAILABLE_VALUE}

    # The values above are only acceptable because the page labels them with
    # exactly one Mock Data badge: the header status label.
    mock_badges = [
        element.value for element in app.markdown if MOCK_DATA_LABEL in element.value
    ]
    assert len(mock_badges) == 1
    assert MOCK_DATA_STATUS_LABEL in mock_badges[0]

    # The one data table holds the mock candidates, and no chart presents data.
    assert len(app.dataframe) == 1
    frame = app.dataframe[0].value
    assert set(frame["Event"]) <= {candidate.event_id for candidate in dataset.candidates}
    assert len(app.get("plotly_chart")) == 0


def test_app_module_is_import_safe() -> None:
    """Importing the package must not render UI or read data."""

    import kai_dashboard

    assert kai_dashboard.__version__ == DEFAULT_SETTINGS.version


# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
def test_design_tokens_match_approved_palette() -> None:
    actual = {name: getattr(COLOR_TOKENS, name) for name in APPROVED_PALETTE}

    assert actual == APPROVED_PALETTE


def test_design_token_colors_are_valid_hex() -> None:
    for name, value in COLOR_TOKENS.as_mapping().items():
        assert HEX_COLOR.match(value), f"{name} is not an uppercase hex color: {value}"


def test_status_tones_resolve_to_approved_colors() -> None:
    approved = set(COLOR_TOKENS.as_mapping().values())

    assert set(STATUS_TONES) == {
        "neutral",
        "info",
        "accent",
        "success",
        "warning",
        "critical",
        "foundation",
    }
    for tone in STATUS_TONES:
        assert status_color(tone) in approved


def test_status_color_rejects_unknown_tone() -> None:
    with pytest.raises(KeyError):
        status_color("productivity")


# --------------------------------------------------------------------------- #
# Streamlit theme configuration
# --------------------------------------------------------------------------- #
def _theme_config() -> dict[str, object]:
    with THEME_CONFIG.open("rb") as config_file:
        return tomllib.load(config_file)


def test_theme_config_file_exists_and_parses() -> None:
    assert THEME_CONFIG.is_file()
    assert isinstance(_theme_config().get("theme"), dict)


def test_theme_config_uses_approved_dark_palette() -> None:
    theme = _theme_config()["theme"]
    assert isinstance(theme, dict)

    assert theme["base"] == "dark"
    assert theme["backgroundColor"] == COLOR_TOKENS.background
    assert theme["secondaryBackgroundColor"] == COLOR_TOKENS.surface
    assert theme["textColor"] == COLOR_TOKENS.text_primary
    assert theme["borderColor"] == COLOR_TOKENS.border
    assert theme["primaryColor"] == COLOR_TOKENS.accent_blue
    assert theme["linkColor"] == COLOR_TOKENS.accent_cyan
    assert theme["codeBackgroundColor"] == COLOR_TOKENS.surface_elevated
    assert theme["greenColor"] == COLOR_TOKENS.success
    assert theme["yellowColor"] == COLOR_TOKENS.warning
    assert theme["redColor"] == COLOR_TOKENS.critical
    assert theme["grayColor"] == COLOR_TOKENS.text_muted


def test_theme_config_chart_palettes_are_valid() -> None:
    theme = _theme_config()["theme"]
    assert isinstance(theme, dict)

    categorical = theme["chartCategoricalColors"]
    sequential = theme["chartSequentialColors"]
    diverging = theme["chartDivergingColors"]

    for palette in (categorical, sequential, diverging):
        assert isinstance(palette, list)
        for color in palette:
            assert HEX_COLOR.match(str(color))

    # Streamlit requires exactly ten colors for sequential and diverging ramps.
    assert len(sequential) == 10
    assert len(diverging) == 10
    assert set(categorical) <= set(COLOR_TOKENS.as_mapping().values())


def test_theme_config_does_not_enable_light_mode_toggle() -> None:
    """Dark Industrial is a locked appearance for KAI."""

    config = _theme_config()
    theme = config["theme"]
    assert isinstance(theme, dict)

    assert "light" not in theme
    assert "theme.light" not in config


def test_theme_config_mirrors_design_token_fonts() -> None:
    theme = _theme_config()["theme"]
    assert isinstance(theme, dict)

    assert "Inter" in str(theme["font"])
    assert "JetBrains Mono" in str(theme["codeFont"])


# --------------------------------------------------------------------------- #
# Shared styling
# --------------------------------------------------------------------------- #
def test_stylesheet_publishes_every_design_token() -> None:
    stylesheet = build_stylesheet()

    for name, value in css_custom_properties(DESIGN_TOKENS).items():
        assert f"--kai-{name}: {value};" in stylesheet


def test_stylesheet_styles_only_kai_owned_classes() -> None:
    stylesheet = build_stylesheet()

    selectors = {
        selector.strip()
        for selector in re.findall(r"(?m)^\s*\.([a-zA-Z0-9_-]+)", stylesheet)
    }
    assert "stApp" not in selectors
    assert selectors, "stylesheet must define KAI classes"
    assert all(
        selector.startswith("kai-") or selector.startswith("st-key-kai")
        for selector in selectors
    )


def test_stylesheet_avoids_brittle_streamlit_selectors() -> None:
    stylesheet = build_stylesheet()

    assert "data-testid" not in stylesheet
    assert ".block-container" not in stylesheet


def test_milestone_labels_describe_the_current_milestone() -> None:
    """Header, footer, and scope copy must not claim a past milestone."""

    expected_milestone = "M1.4 — Mock data and review workflow"
    header = render_brand_header_html(DEFAULT_SETTINGS)
    footer = render_footer_html(DEFAULT_SETTINGS)
    scope = render_scope_html(DEFAULT_SETTINGS)

    assert DEFAULT_SETTINGS.milestone == expected_milestone
    assert expected_milestone in header
    assert expected_milestone in footer
    assert "M1.2" not in header + footer
    assert "M1.1" not in header + footer

    joined_scope = " ".join(DEFAULT_SETTINGS.implemented_scope).lower()
    assert "navigation" in joined_scope
    assert "page shells" in joined_scope
    assert "component library" in joined_scope
    assert "kpi cards" in joined_scope
    assert "empty states" in joined_scope
    assert "component showcase" in joined_scope
    assert "component library" in scope.lower()


def test_shell_html_builders_include_brand_content() -> None:
    header = render_brand_header_html(DEFAULT_SETTINGS)
    tokens = render_token_grid_html()
    scope = render_scope_html(DEFAULT_SETTINGS)
    footer = render_footer_html(DEFAULT_SETTINGS)

    assert DEFAULT_SETTINGS.product_name in header
    assert DEFAULT_SETTINGS.foundation_label in header
    assert COLOR_TOKENS.background in tokens
    assert all(item in scope for item in DEFAULT_SETTINGS.deferred_scope)
    assert DEFAULT_SETTINGS.footer_identity in footer


def test_shell_html_escapes_settings_text() -> None:
    unsafe = Settings(
        app_name="<script>",
        product_name="<b>KAI</b>",
        short_description="<img src=x>",
        version="0.1.0",
        milestone="M1.1",
        environment="test",
        foundation_label="<i>",
        preview_notice=DEFAULT_SETTINGS.preview_notice,
        page_icon=":material/info:",
        implemented_scope=("<x>",),
        deferred_scope=("<y>",),
    )

    header = render_brand_header_html(unsafe)
    scope = render_scope_html(unsafe)

    assert "<script>" not in header
    assert "&lt;script&gt;" in header
    assert "<b>KAI</b>" not in header
    assert "<x>" not in scope


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def test_default_settings_are_valid() -> None:
    assert validate_settings(DEFAULT_SETTINGS) == ()


def test_settings_singleton_is_stable() -> None:
    assert get_settings() is get_settings() is DEFAULT_SETTINGS


def test_validate_settings_reports_empty_fields() -> None:
    broken = Settings(
        app_name=" ",
        product_name=DEFAULT_SETTINGS.product_name,
        short_description=DEFAULT_SETTINGS.short_description,
        version="0.1",
        milestone=DEFAULT_SETTINGS.milestone,
        environment=DEFAULT_SETTINGS.environment,
        foundation_label=DEFAULT_SETTINGS.foundation_label,
        preview_notice="All systems operational.",
        page_icon=DEFAULT_SETTINGS.page_icon,
        implemented_scope=(),
        deferred_scope=(),
    )

    problems = validate_settings(broken)

    assert "app_name must not be empty" in problems
    assert any(problem.startswith("version must look like") for problem in problems)
    assert "preview_notice must state that no live services are connected" in problems
    assert (
        "implemented_scope must list the page shells and capabilities delivered "
        "in this milestone" in problems
    )
    assert "deferred_scope must list what this milestone does not include" in problems


def test_validate_settings_rejects_deferred_capability_claims() -> None:
    broken = replace(
        DEFAULT_SETTINGS,
        implemented_scope=DEFAULT_SETTINGS.implemented_scope
        + ("Event engine and review workflow",),
    )

    problems = validate_settings(broken)

    assert (
        "implemented_scope must not claim deferred capability 'event engine'"
        in problems
    )


def test_implemented_scope_does_not_claim_deferred_capabilities() -> None:
    implemented = " ".join(DEFAULT_SETTINGS.implemented_scope).lower()
    deferred = " ".join(DEFAULT_SETTINGS.deferred_scope).lower()

    for delivered_term in ("page", "navigation"):
        assert delivered_term in implemented, f"{delivered_term} is delivered in M1.3"
        assert delivered_term not in deferred, (
            f"{delivered_term} must not be listed as deferred"
        )

    for future_term in ("fastapi", "postgres", "event engine", "object storage"):
        assert future_term not in implemented, f"{future_term} is not part of M1.3"
        assert future_term in deferred, f"{future_term} must be listed as deferred"


# --------------------------------------------------------------------------- #
# Milestone boundaries (M1.1–M1.3)
# --------------------------------------------------------------------------- #
def test_entrypoint_uses_callable_navigation_without_page_links() -> None:
    """M1.3 requires callable navigation and forbids page links in the shell."""

    source = APP_ENTRYPOINT.read_text(encoding="utf-8")

    assert "st.navigation(" in source
    assert "st.Page(" in source
    assert "st.page_link(" not in source


def test_no_auto_discovered_pages_directory_exists() -> None:
    """M1.3 page modules live in ``kai_dashboard/pages`` behind ``st.navigation``.

    A top-level ``pages/`` or ``app_pages/`` directory would make Streamlit
    auto-discover a second, competing navigation structure.
    """

    assert not (PROJECT_ROOT / "pages").exists()
    assert not (PROJECT_ROOT / "app_pages").exists()
    assert (PROJECT_ROOT / "kai_dashboard" / "pages").is_dir()


def test_no_future_backend_or_computer_vision_imports() -> None:
    for source in _python_sources():
        imported = _imported_modules(source)
        violations = imported & FORBIDDEN_IMPORTS
        assert not violations, f"{source.relative_to(PROJECT_ROOT)} imports {violations}"


def test_delivered_modules_stay_within_foundation_scope() -> None:
    expected = {
        "app.py",
        "kai_dashboard/__init__.py",
        "kai_dashboard/config/__init__.py",
        "kai_dashboard/config/settings.py",
        "kai_dashboard/config/theme.py",
        "kai_dashboard/config/pages.py",
        "kai_dashboard/pages/__init__.py",
        "kai_dashboard/pages/analytics_reports.py",
        "kai_dashboard/pages/detection_tracking.py",
        "kai_dashboard/pages/events_review.py",
        "kai_dashboard/pages/live_monitoring.py",
        "kai_dashboard/pages/overview.py",
        "kai_dashboard/pages/settings_access.py",
        "kai_dashboard/pages/system_health.py",
        "kai_dashboard/pages/zones_workstations.py",
        "kai_dashboard/components/__init__.py",
        "kai_dashboard/components/charts.py",
        "kai_dashboard/components/emptystate.py",
        "kai_dashboard/components/kpi.py",
        "kai_dashboard/components/mockdata.py",
        "kai_dashboard/components/page.py",
        "kai_dashboard/components/panels.py",
        "kai_dashboard/components/showcase.py",
        "kai_dashboard/components/status.py",
        "kai_dashboard/components/tables.py",
        "kai_dashboard/data/__init__.py",
        "kai_dashboard/data/mock_dataset.py",
        "kai_dashboard/services/__init__.py",
        "kai_dashboard/services/mock_repository.py",
        "kai_dashboard/services/repository.py",
        "kai_dashboard/services/session.py",
        "kai_dashboard/utils/__init__.py",
        "kai_dashboard/utils/styling.py",
        "tests/test_app_smoke.py",
        "tests/test_components.py",
        "tests/test_mock_data.py",
        "tests/test_navigation.py",
        "tests/test_review_workflow.py",
    }
    delivered = {
        str(path.relative_to(PROJECT_ROOT)) for path in _python_sources()
    }

    assert delivered == expected, f"unexpected delivered surface: {delivered ^ expected}"


def test_engineering_setup_files_are_preserved() -> None:
    for required in (
        "AGENTS.md",
        "README.md",
        "SETUP-NOTES.md",
        "requirements.txt",
        "setup_kai.sh",
        ".gitignore",
    ):
        assert (PROJECT_ROOT / required).is_file(), f"{required} is missing"