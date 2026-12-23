"""Centralized Lumen design tokens.

Single source of truth for the approved **Lumen Brand Kit v1.0** design system.
Palette, type, shape, spacing, and shadow values are loaded from package data
(``design/tokens.json``); the shared stylesheet (``design/tokens.css``) is the
single CSS source injected by the dashboard.

Rules:
- Never hard-code palette values in page or component modules; import from here.
- Keep ``.streamlit/config.toml`` in sync with ``design/tokens.json``.
- Color is a secondary cue only. Status must always carry a text label too.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, get_args

__all__ = [
    "COLOR_TOKENS",
    "DARK_COLORS",
    "DARK_TOKENS",
    "LIGHT_COLORS",
    "DESIGN_TOKENS",
    "STATUS_TONES",
    "ColorTokens",
    "DesignTokens",
    "RadiusTokens",
    "SpacingTokens",
    "StatusTone",
    "TypographyTokens",
    "color_custom_properties",
    "css_custom_properties",
    "status_color",
]

_DESIGN_TOKENS_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "design" / "tokens.json"
)


def _read_brand_tokens() -> dict[str, Any]:
    """Load the Brand Kit token document once at import time."""

    return json.loads(_DESIGN_TOKENS_PATH.read_text(encoding="utf-8"))


_BRAND: Final[dict[str, Any]] = _read_brand_tokens()
_COLOR: Final[Mapping[str, str]] = MappingProxyType(dict(_BRAND["color"]))
LIGHT_COLORS: Final[Mapping[str, str]] = _COLOR
#: The dark theme, with the same names as the light palette.
DARK_COLORS: Final[Mapping[str, str]] = MappingProxyType(dict(_BRAND["color_dark"]))
_FONT: Final[dict[str, Any]] = dict(_BRAND["font"])
_RADIUS: Final[Mapping[str, str]] = MappingProxyType(dict(_BRAND["radius"]))
_SPACE: Final[Mapping[str, str]] = MappingProxyType(dict(_BRAND["space"]))


@dataclass(frozen=True, slots=True)
class ColorTokens:
    """Lumen Brand Kit palette.

    The legacy attribute names (``text_primary``, ``accent_blue``, ...) are
    retained as semantic roles so the shared component layer keeps one stable
    vocabulary; every value comes from the Brand Kit ``color`` block.
    """

    # Semantic roles used by components and the shared stylesheet.
    background: str = _COLOR["background"]
    surface: str = _COLOR["surface"]
    surface_elevated: str = _COLOR["sky_soft"]
    border: str = _COLOR["line"]
    text_primary: str = _COLOR["ink"]
    text_muted: str = _COLOR["muted"]
    accent_cyan: str = _COLOR["blue_dark"]
    accent_blue: str = _COLOR["blue"]
    success: str = _COLOR["mint_ink"]
    warning: str = _COLOR["amber_ink"]
    critical: str = _COLOR["coral_ink"]
    # Raw Brand Kit swatches, exposed for the token grid and chart palettes.
    blue: str = _COLOR["blue"]
    blue_dark: str = _COLOR["blue_dark"]
    blue_ink: str = _COLOR["blue_ink"]
    sky: str = _COLOR["sky"]
    sky_soft: str = _COLOR["sky_soft"]
    amber: str = _COLOR["amber"]
    amber_soft: str = _COLOR["amber_soft"]
    amber_ink: str = _COLOR["amber_ink"]
    mint: str = _COLOR["mint"]
    mint_soft: str = _COLOR["mint_soft"]
    mint_ink: str = _COLOR["mint_ink"]
    coral: str = _COLOR["coral"]
    coral_soft: str = _COLOR["coral_soft"]
    coral_ink: str = _COLOR["coral_ink"]
    ink: str = _COLOR["ink"]
    muted: str = _COLOR["muted"]
    line: str = _COLOR["line"]
    sky_gradient_start: str = _COLOR["sky_gradient_start"]
    glow_gradient_start: str = _COLOR["glow_gradient_start"]

    def as_mapping(self) -> Mapping[str, str]:
        """Return the palette as an immutable ``name -> hex`` mapping."""

        return MappingProxyType(asdict(self))


@dataclass(frozen=True, slots=True)
class TypographyTokens:
    """Typography scale from the Brand Kit.

    Nunito is the Latin face and Cairo the Arabic face. Both are loaded by
    ``design/tokens.css``; the Streamlit theme mirrors the Nunito stack.
    """

    font_family: str = f'"{_FONT["latin"]}", "{_FONT["arabic"]}", sans-serif'
    arabic_font_family: str = f'"{_FONT["arabic"]}", "{_FONT["latin"]}", sans-serif'
    mono_family: str = "ui-monospace, 'SFMono-Regular', Menlo, monospace"
    weight_regular: int = int(_FONT["weights"]["regular"])
    weight_semibold: int = int(_FONT["weights"]["semibold"])
    weight_bold: int = int(_FONT["weights"]["bold"])
    weight_extrabold: int = int(_FONT["weights"]["extrabold"])
    size_body: str = _FONT["body"]["size"]
    size_caption: str = _FONT["chip"]["size"]
    size_chip: str = _FONT["chip"]["size"]
    size_eyebrow: str = _FONT["eyebrow"]["size"]
    size_button: str = _FONT["button"]["size"]
    size_title: str = _FONT["heading"]["size"]
    size_heading: str = _FONT["heading"]["size"]
    size_subheading: str = _FONT["subheading"]["size"]
    size_display: str = _FONT["display"]["size"]
    letter_spacing_eyebrow: str = "0.06em"
    line_height_body: str = str(_FONT["body"]["line_height"])
    line_height_title: str = "1.25"


@dataclass(frozen=True, slots=True)
class SpacingTokens:
    """Spacing scale in pixels, used by the shared stylesheet."""

    tag_y: str = _SPACE["tag_y"]
    tag_x: str = _SPACE["tag_x"]
    tight: str = _SPACE["tight"]
    inline: str = _SPACE["inline"]
    grid: str = _SPACE["grid"]
    container: str = _SPACE["container"]
    card: str = _SPACE["card"]
    button_y: str = _SPACE["button_y"]
    button_x: str = _SPACE["button_x"]
    section: str = _SPACE["section"]


@dataclass(frozen=True, slots=True)
class RadiusTokens:
    """Corner radii for surfaces and controls."""

    card: str = _RADIUS["card"]
    button: str = _RADIUS["button"]
    chip: str = _RADIUS["chip"]
    swatch: str = _RADIUS["swatch"]
    app: str = _RADIUS["app"]
    color_box: str = _RADIUS["color_box"]
    business_card: str = _RADIUS["business_card"]


@dataclass(frozen=True, slots=True)
class DesignTokens:
    """Complete design token bundle."""

    colors: ColorTokens = ColorTokens()
    typography: TypographyTokens = TypographyTokens()
    spacing: SpacingTokens = SpacingTokens()
    radius: RadiusTokens = RadiusTokens()


DESIGN_TOKENS: Final[DesignTokens] = DesignTokens()
COLOR_TOKENS: Final[ColorTokens] = DESIGN_TOKENS.colors
DARK_TOKENS: Final[DesignTokens] = DesignTokens(
    colors=ColorTokens(
        **{name: value for name, value in DARK_COLORS.items() if name in ColorTokens.__slots__},
        surface_elevated=DARK_COLORS["sky_soft"],
        border=DARK_COLORS["line"],
        text_primary=DARK_COLORS["ink"],
        text_muted=DARK_COLORS["muted"],
        accent_cyan=DARK_COLORS["blue_dark"],
        accent_blue=DARK_COLORS["blue"],
        success=DARK_COLORS["mint_ink"],
        warning=DARK_COLORS["amber_ink"],
        critical=DARK_COLORS["coral_ink"],
    )
)

StatusTone = Literal[
    "neutral",
    "info",
    "accent",
    "success",
    "warning",
    "critical",
    "foundation",
]

#: Semantic tones mapped to approved Brand Kit values.
#: Text labels must accompany every tone; color alone never conveys status.
#: The ink variants are used for text-bearing widgets so contrast stays
#: readable on the Cloud and white surfaces.
STATUS_TONES: Final[Mapping[StatusTone, str]] = MappingProxyType(
    {
        "neutral": COLOR_TOKENS.muted,
        "info": COLOR_TOKENS.blue_dark,
        "accent": COLOR_TOKENS.blue,
        "success": COLOR_TOKENS.mint_ink,
        "warning": COLOR_TOKENS.amber_ink,
        "critical": COLOR_TOKENS.coral_ink,
        "foundation": COLOR_TOKENS.blue_dark,
    }
)

# Fail fast if a tone is added to the Literal type but not to the color map.
if set(STATUS_TONES) != set(get_args(StatusTone)):
    raise RuntimeError(
        "STATUS_TONES keys must match the StatusTone literal: "
        f"{sorted(STATUS_TONES)} != {sorted(get_args(StatusTone))}"
    )


def status_color(tone: StatusTone) -> str:
    """Return the approved color for ``tone``.

    Unknown tones raise ``KeyError`` so a typo cannot silently render an
    unapproved color.
    """

    return STATUS_TONES[tone]


def css_custom_properties(tokens: DesignTokens = DESIGN_TOKENS) -> Mapping[str, str]:
    """Build the ``--kai-*`` CSS custom property map for the stylesheet."""

    colors = tokens.colors
    typography = tokens.typography
    spacing = tokens.spacing
    radius = tokens.radius

    return MappingProxyType(
        {
            # Palette
            "color-background": colors.background,
            "color-surface": colors.surface,
            "color-surface-elevated": colors.surface_elevated,
            "color-border": colors.border,
            "color-text": colors.text_primary,
            "color-text-muted": colors.text_muted,
            "color-accent-cyan": colors.accent_cyan,
            "color-accent-blue": colors.accent_blue,
            "color-success": colors.success,
            "color-warning": colors.warning,
            "color-critical": colors.critical,
            "color-blue": colors.blue,
            "color-blue-dark": colors.blue_dark,
            "color-blue-ink": colors.blue_ink,
            "color-sky": colors.sky,
            "color-sky-soft": colors.sky_soft,
            "color-amber": colors.amber,
            "color-amber-soft": colors.amber_soft,
            "color-amber-ink": colors.amber_ink,
            "color-mint": colors.mint,
            "color-mint-soft": colors.mint_soft,
            "color-mint-ink": colors.mint_ink,
            "color-coral": colors.coral,
            "color-coral-soft": colors.coral_soft,
            "color-coral-ink": colors.coral_ink,
            "color-ink": colors.ink,
            "color-muted": colors.muted,
            "color-line": colors.line,
            "color-sky-gradient-start": colors.sky_gradient_start,
            "color-glow-gradient-start": colors.glow_gradient_start,
            # Typography
            "font-sans": typography.font_family,
            "font-arabic": typography.arabic_font_family,
            "font-mono": typography.mono_family,
            "font-weight-regular": str(typography.weight_regular),
            "font-weight-semibold": str(typography.weight_semibold),
            "font-weight-bold": str(typography.weight_bold),
            "font-weight-extrabold": str(typography.weight_extrabold),
            "font-size-body": typography.size_body,
            "font-size-caption": typography.size_caption,
            "font-size-chip": typography.size_chip,
            "font-size-eyebrow": typography.size_eyebrow,
            "font-size-button": typography.size_button,
            "font-size-title": typography.size_title,
            "font-size-heading": typography.size_heading,
            "font-size-subheading": typography.size_subheading,
            "font-size-display": typography.size_display,
            "letter-spacing-eyebrow": typography.letter_spacing_eyebrow,
            "line-height-body": typography.line_height_body,
            "line-height-title": typography.line_height_title,
            # Spacing
            "space-tag-y": spacing.tag_y,
            "space-tag-x": spacing.tag_x,
            "space-tight": spacing.tight,
            "space-inline": spacing.inline,
            "space-grid": spacing.grid,
            "space-container": spacing.container,
            "space-card": spacing.card,
            "space-button-y": spacing.button_y,
            "space-button-x": spacing.button_x,
            "space-section": spacing.section,
            # Radius
            "radius-card": radius.card,
            "radius-button": radius.button,
            "radius-chip": radius.chip,
            "radius-swatch": radius.swatch,
            "radius-app": radius.app,
            "radius-color-box": radius.color_box,
            "radius-business-card": radius.business_card,
        }
    )


def color_custom_properties(palette: Mapping[str, str]) -> str:
    """Return one palette as ``--lumen-*`` declarations, named as in ``design/tokens.css``."""
    return "".join(
        f"--lumen-{'bg' if name == 'background' else name.replace('_', '-')}:{value};"
        for name, value in palette.items()
    )
