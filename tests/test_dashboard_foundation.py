"""Unit and boundary tests for the Milestone 1.1 production design foundation."""

from __future__ import annotations

import ast
import importlib.resources
import re
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from lumen.dashboard import styling, theme
from lumen.dashboard.styling import (
    build_stylesheet,
    inject_design_tokens,
    inject_global_styles,
    render_brand_header_html,
    render_brand_logo_html,
    render_footer_html,
)
from lumen.dashboard.theme import (
    COLOR_TOKENS,
    DESIGN_TOKENS,
    STATUS_TONES,
    css_custom_properties,
    status_color,
)

DASHBOARD_DIR = Path(str(importlib.resources.files("lumen.dashboard")))
HEX_COLOR = re.compile(r"^#[0-9A-F]{6}$")

APPROVED_PALETTE = {
    "background": "#FAFCFF",
    "surface": "#FFFFFF",
    "surface_elevated": "#F2F7FF",
    "border": "#E8EFFA",
    "text_primary": "#33415F",
    "text_muted": "#66728F",
    "accent_cyan": "#3F7FE6",
    "accent_blue": "#5E9CFF",
    "success": "#0F6B58",
    "warning": "#8A5A00",
    "critical": "#A63A26",
}

FORBIDDEN_MODULES = {
    "kai_dashboard",
    "plotly",
    "mock_dataset",
    "mock_repository",
}


def _imported_top_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module.split(".")[0])
    return modules


def test_brand_kit_assets_exist_package_relative() -> None:
    expected_assets = (
        DASHBOARD_DIR / "design" / "tokens.json",
        DASHBOARD_DIR / "design" / "tokens.css",
        DASHBOARD_DIR / "assets" / "logo" / "logo-01.png",
        DASHBOARD_DIR / "assets" / "logo" / "logo-07.png",
        DASHBOARD_DIR / ".streamlit" / "config.toml",
    )
    for asset in expected_assets:
        assert asset.is_file(), f"Missing Brand Kit asset: {asset}"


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
        status_color("productivity")  # type: ignore[arg-type]


def test_streamlit_config_mirrors_lumen_brand_kit() -> None:
    config_path = DASHBOARD_DIR / ".streamlit" / "config.toml"
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)

    assert "theme.dark" not in config
    theme_cfg = config["theme"]
    assert isinstance(theme_cfg, dict)
    assert theme_cfg["base"] == "light"
    assert theme_cfg["backgroundColor"] == COLOR_TOKENS.background
    assert theme_cfg["secondaryBackgroundColor"] == COLOR_TOKENS.sky
    assert theme_cfg["textColor"] == COLOR_TOKENS.text_primary
    assert theme_cfg["borderColor"] == COLOR_TOKENS.border
    assert theme_cfg["primaryColor"] == COLOR_TOKENS.accent_blue
    assert theme_cfg["linkColor"] == COLOR_TOKENS.accent_cyan
    assert theme_cfg["codeBackgroundColor"] == COLOR_TOKENS.surface_elevated
    assert theme_cfg["greenColor"] == COLOR_TOKENS.success
    assert theme_cfg["yellowColor"] == COLOR_TOKENS.warning
    assert theme_cfg["redColor"] == COLOR_TOKENS.critical
    assert theme_cfg["grayColor"] == COLOR_TOKENS.text_muted

    categorical = theme_cfg["chartCategoricalColors"]
    assert isinstance(categorical, list)
    assert categorical
    for color in categorical:
        assert HEX_COLOR.match(str(color))
        assert color in COLOR_TOKENS.as_mapping().values()

    assert "Nunito" in str(theme_cfg["font"])
    assert "Nunito" in str(theme_cfg["headingFont"])

    tokens_css = (DASHBOARD_DIR / "design" / "tokens.css").read_text(encoding="utf-8")
    assert "family=Cairo" in tokens_css
    assert "family=Nunito" in tokens_css


def test_build_stylesheet_publishes_all_tokens_without_brittle_selectors() -> None:
    stylesheet = build_stylesheet()

    for name, value in css_custom_properties(DESIGN_TOKENS).items():
        assert f"--kai-{name}: {value};" in stylesheet

    selectors = {
        selector.strip()
        for selector in re.findall(r"(?m)^\s*\.([a-zA-Z0-9_-]+)", stylesheet)
    }
    assert selectors
    assert "stApp" not in selectors
    assert all(selector.startswith(("kai-", "st-key-kai")) for selector in selectors)
    assert "data-testid" not in stylesheet
    assert ".block-container" not in stylesheet


def test_brand_html_builders_work_without_kai_settings_and_escape_text() -> None:
    logo_html = render_brand_logo_html()
    assert "data:image/png;base64," in logo_html
    assert 'alt="Lumen"' in logo_html

    header_html = render_brand_header_html(
        app_name='<script>"Lumen"</script>',
        product_name="<b>Prod</b>",
        title="<i>Title</i>",
        subtitle="<img src=x>",
        status_label="<status>",
        version_label="<v1>",
    )
    assert "<script>" not in header_html
    assert "&lt;script&gt;" in header_html
    assert "<b>Prod</b>" not in header_html
    assert "&lt;b&gt;Prod&lt;/b&gt;" in header_html
    assert "<i>Title</i>" not in header_html
    assert "<img src=x>" not in header_html

    footer_html = render_footer_html(
        identity="<id>",
        context_label="<lbl>",
        context_value="<val>",
    )
    assert "&lt;id&gt;" in footer_html
    assert "&lt;lbl&gt;" in footer_html
    assert "&lt;val&gt;" in footer_html


def test_inject_helpers_emit_style_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_markdown = MagicMock()
    monkeypatch.setattr(styling.st, "markdown", mock_markdown)

    inject_design_tokens()
    assert mock_markdown.call_count == 1
    assert "--lumen-blue" in mock_markdown.call_args.args[0]
    assert mock_markdown.call_args.kwargs == {"unsafe_allow_html": True}

    mock_markdown.reset_mock()
    inject_global_styles()
    assert mock_markdown.call_count == 2
    assert "--kai-color-background" in mock_markdown.call_args_list[1].args[0]


def test_kpi_responsiveness_is_scoped_to_the_marked_columns_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_markdown = MagicMock()
    monkeypatch.setattr(styling.st, "markdown", mock_markdown)
    inject_global_styles()
    stylesheet = "\n".join(call.args[0] for call in mock_markdown.call_args_list)
    marker = (
        '[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .lumen-kpi-row-marker)'
    )
    wrapper = '& + [data-testid="stLayoutWrapper"]:has(> [data-testid="stHorizontalBlock"])'
    assert re.search(
        rf"{re.escape(marker)}\s*\{{\s*display: none;\s*"
        rf"{re.escape(wrapper)}\s*\{{\s*container-name: lumen-kpi-row;\s*"
        r"container-type: inline-size;",
        stylesheet,
    )
    assert re.findall(r"(?:^|[;{])\s*container(?:-type)?\s*:\s*([^;]+);", stylesheet) == [
        "inline-size"
    ]
    assert "@container lumen-kpi-row (520px < width <= 820px)" in stylesheet
    assert "grid-template-columns: repeat(2, minmax(0, 1fr));" in stylesheet
    assert "@container lumen-kpi-row (width <= 520px)" in stylesheet
    assert "grid-template-columns: minmax(0, 1fr);" in stylesheet
    wrapped_text = stylesheet.split(wrapper, 1)[1].split("@container", 1)[0]
    assert '[data-testid="stMetricValue"]' in wrapped_text
    assert "white-space: normal;" in wrapped_text
    assert "overflow: visible;" in wrapped_text
    assert "text-overflow: clip;" in wrapped_text
    assert "overflow-wrap: anywhere;" in wrapped_text


def test_panel_motion_preserves_fullscreen_containing_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_markdown = MagicMock()
    monkeypatch.setattr(styling.st, "markdown", mock_markdown)
    inject_global_styles()
    stylesheet = mock_markdown.call_args.args[0]

    panel = r'\[data-testid="stLayoutWrapper"\]\s*>\s*\[data-testid="stVerticalBlock"\]'
    hover = re.search(rf"{panel}\s*:hover\s*\{{([^}}]+)\}}", stylesheet).group(1)
    assert re.search(r"\bbox-shadow\s*:", hover)
    assert not re.search(r"(?:^|;)\s*(?:transform|translate)\s*:", hover)

    entrance = re.search(rf"{panel}\s*\{{([^}}]*\banimation\s*:[^}}]+)\}}", stylesheet).group(1)
    transition = re.search(r"\btransition\s*:\s*([^;]+)", entrance).group(1)
    assert transition.split()[0] == "box-shadow"
    assert "," not in transition
    animation = re.search(r"\banimation\s*:\s*([\w-]+)", entrance).group(1)
    keyframes = re.search(
        rf"@keyframes\s+{animation}\s*\{{((?:[^{{}}]*\{{[^{{}}]*\}})+)\s*\}}", stylesheet
    ).group(1)
    assert set(re.findall(r"([\w-]+)\s*:", keyframes)) == {"opacity"}


def test_foundation_modules_have_no_kai_mock_or_plotly_imports() -> None:
    for module_path in (Path(theme.__file__), Path(styling.__file__)):
        imported = _imported_top_modules(module_path)
        assert not (imported & FORBIDDEN_MODULES), (
            f"{module_path.name} imports forbidden modules: {imported & FORBIDDEN_MODULES}"
        )
