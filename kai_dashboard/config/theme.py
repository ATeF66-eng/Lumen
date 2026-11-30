"""Centralized KAI design tokens.

Single source of truth for the approved Dark Industrial design system. These
values are mirrored by `.streamlit/config.toml` (Streamlit's native theme) and
exposed to the shared stylesheet as CSS custom properties.

Rules:
- Never hard-code palette values in page or component modules; import from here.
- Keep `.streamlit/config.toml` in sync; `tests/test_app_smoke.py` enforces it.
- Color is a secondary cue only. Status must always carry a text label too.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from types import MappingProxyType
from typing import Final, Literal, Mapping, get_args

__all__ = [
    "COLOR_TOKENS",
    "DESIGN_TOKENS",
    "ColorTokens",
    "DesignTokens",
    "RadiusTokens",
    "SpacingTokens",
    "STATUS_TONES",
    "StatusTone",
    "TypographyTokens",
    "css_custom_properties",
    "status_color",
]


@dataclass(frozen=True, slots=True)
class ColorTokens:
    """Approved Dark Industrial palette."""

    background: str = "#070B12"
    surface: str = "#0E1520"
    surface_elevated: str = "#121B28"
    border: str = "#1E2A3A"
    text_primary: str = "#E6EDF7"
    text_muted: str = "#7C8CA3"
    accent_cyan: str = "#22D3EE"
    accent_blue: str = "#3B82F6"
    success: str = "#34D399"
    warning: str = "#FBBF24"
    critical: str = "#F87171"

    def as_mapping(self) -> Mapping[str, str]:
        """Return the palette as an immutable ``name -> hex`` mapping."""

        return MappingProxyType(asdict(self))


@dataclass(frozen=True, slots=True)
class TypographyTokens:
    """Typography scale.

    ``font_family`` mirrors the Streamlit theme font so HTML fragments and
    native widgets share one typeface.
    """

    font_family: str = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
    mono_family: str = "'JetBrains Mono', 'Fira Code', ui-monospace, monospace"
    size_body: str = "0.95rem"
    size_caption: str = "0.78rem"
    size_eyebrow: str = "0.7rem"
    size_title: str = "clamp(1.55rem, 2.2vw, 2rem)"
    letter_spacing_eyebrow: str = "0.16em"
    line_height_body: str = "1.6"
    line_height_title: str = "1.2"


@dataclass(frozen=True, slots=True)
class SpacingTokens:
    """Spacing scale in rem, used by the shared stylesheet."""

    xxs: str = "0.25rem"
    xs: str = "0.5rem"
    sm: str = "0.75rem"
    md: str = "1rem"
    lg: str = "1.5rem"
    xl: str = "2rem"


@dataclass(frozen=True, slots=True)
class RadiusTokens:
    """Corner radii for surfaces and controls."""

    sm: str = "6px"
    md: str = "8px"
    lg: str = "12px"


@dataclass(frozen=True, slots=True)
class DesignTokens:
    """Complete design token bundle."""

    colors: ColorTokens = ColorTokens()
    typography: TypographyTokens = TypographyTokens()
    spacing: SpacingTokens = SpacingTokens()
    radius: RadiusTokens = RadiusTokens()

    def as_flat_mapping(self) -> Mapping[str, str]:
        """Flatten every token to a ``group.name -> value`` mapping."""

        flat: dict[str, str] = {}
        for group in fields(self):
            group_value = getattr(self, group.name)
            for token in fields(group_value):
                flat[f"{group.name}.{token.name}"] = getattr(group_value, token.name)
        return MappingProxyType(flat)


DESIGN_TOKENS: Final[DesignTokens] = DesignTokens()
COLOR_TOKENS: Final[ColorTokens] = DESIGN_TOKENS.colors

StatusTone = Literal[
    "neutral",
    "info",
    "accent",
    "success",
    "warning",
    "critical",
    "foundation",
]

#: Semantic tones mapped to approved palette values.
#: Text labels must accompany every tone; color alone never conveys status.
STATUS_TONES: Final[Mapping[StatusTone, str]] = MappingProxyType(
    {
        "neutral": COLOR_TOKENS.text_muted,
        "info": COLOR_TOKENS.accent_cyan,
        "accent": COLOR_TOKENS.accent_blue,
        "success": COLOR_TOKENS.success,
        "warning": COLOR_TOKENS.warning,
        "critical": COLOR_TOKENS.critical,
        "foundation": COLOR_TOKENS.accent_blue,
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
            # Typography
            "font-sans": typography.font_family,
            "font-mono": typography.mono_family,
            "font-size-body": typography.size_body,
            "font-size-caption": typography.size_caption,
            "font-size-eyebrow": typography.size_eyebrow,
            "font-size-title": typography.size_title,
            "letter-spacing-eyebrow": typography.letter_spacing_eyebrow,
            "line-height-body": typography.line_height_body,
            "line-height-title": typography.line_height_title,
            # Spacing
            "space-xxs": spacing.xxs,
            "space-xs": spacing.xs,
            "space-sm": spacing.sm,
            "space-md": spacing.md,
            "space-lg": spacing.lg,
            "space-xl": spacing.xl,
            # Radius
            "radius-sm": radius.sm,
            "radius-md": radius.md,
            "radius-lg": radius.lg,
        }
    )
