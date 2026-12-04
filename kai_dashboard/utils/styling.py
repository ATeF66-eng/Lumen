"""Global KAI styling and presentation helpers.

Three responsibilities, deliberately kept in one presentation module:

1. ``inject_design_tokens`` loads the single Brand Kit stylesheet
   (``design/tokens.css``) once per script run through ``st.markdown``. That
   file imports Nunito (Latin) and Cairo (Arabic) and styles the Streamlit
   shell and Lumen components.
2. ``build_stylesheet`` turns the centralized design tokens into the small CSS
   bridge for KAI-owned classes (pure, testable, no Streamlit side effects).
3. Small HTML builders for branded chrome that has no native Streamlit
   equivalent (hero header, token swatches, scope lists, footer).

Everything else is composed with native Streamlit elements in ``app.py``.
The KAI-owned rules in this module reference only ``--kai-*`` custom properties
generated from ``design/tokens.json``; no page adds its own hex values. Native
theme colors, fonts, radii, and padding live in ``.streamlit/config.toml`` and
are mirrored from the same token document.
"""

from __future__ import annotations

from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

from kai_dashboard.config.settings import Settings
from kai_dashboard.config.theme import (
    COLOR_TOKENS,
    DESIGN_TOKENS,
    DesignTokens,
    css_custom_properties,
)

__all__ = [
    "build_stylesheet",
    "inject_design_tokens",
    "inject_global_styles",
    "render_brand_header_html",
    "render_footer_html",
    "render_scope_html",
    "render_token_grid_html",
]

#: Single Brand Kit stylesheet. Loaded from the repository checkout.
_DESIGN_CSS_PATH: Path = (
    Path(__file__).resolve().parents[2] / "design" / "tokens.css"
)

#: Human-readable labels for palette tokens. Order controls display order.
_COLOR_LABELS: tuple[tuple[str, str], ...] = (
    ("background", "Cloud · page background"),
    ("surface", "Surface · cards"),
    ("surface_elevated", "Sky soft · inset panels"),
    ("border", "Line · borders"),
    ("text_primary", "Soft Ink · text"),
    ("text_muted", "Muted · secondary text"),
    ("accent_blue", "Lumen Blue · primary"),
    ("accent_cyan", "Blue dark · links"),
    ("success", "Mint ink · success"),
    ("warning", "Amber ink · pending"),
    ("critical", "Coral ink · alert"),
)

_BASE_STYLES: str = """
/* ---------- Branded surfaces (KAI-owned classes only) ---------- */
.kai-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: var(--kai-space-grid);
  margin: 0 0 var(--kai-space-card) 0;
  padding: var(--kai-space-card);
  background: var(--kai-color-surface);
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-card);
}

.kai-hero__identity {
  display: flex;
  align-items: flex-start;
  gap: var(--kai-space-grid);
  min-width: 0;
  flex: 1 1 28rem;
}

/* Text mark only: no image asset is stretched, rotated, or shadowed. */
.kai-mark {
  display: flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 2.75rem;
  width: 2.75rem;
  height: 2.75rem;
  border: 1px solid var(--kai-color-line);
  border-radius: var(--kai-radius-button);
  background: var(--kai-color-sky);
  color: var(--kai-color-blue-ink);
  font-family: var(--kai-font-sans);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: var(--kai-font-weight-extrabold);
  letter-spacing: 0.08em;
}

.kai-eyebrow {
  margin: 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: var(--kai-font-weight-semibold);
  letter-spacing: var(--kai-letter-spacing-eyebrow);
  text-transform: uppercase;
}

.kai-title {
  margin: var(--kai-space-tight) 0 var(--kai-space-tight) 0;
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-heading);
  font-weight: var(--kai-font-weight-extrabold);
  line-height: var(--kai-line-height-title);
}

.kai-subtitle {
  max-width: 88ch;
  margin: 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-body);
  line-height: var(--kai-line-height-body);
}

.kai-hero__meta {
  display: flex;
  flex: 0 1 20rem;
  flex-wrap: wrap;
  gap: var(--kai-space-tight);
  align-items: flex-start;
  justify-content: flex-end;
}

.kai-chip {
  display: inline-flex;
  align-items: center;
  gap: var(--kai-space-tight);
  padding: var(--kai-space-tag-y) var(--kai-space-tag-x);
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-chip);
  background: var(--kai-color-sky-soft);
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-chip);
  font-weight: var(--kai-font-weight-semibold);
  line-height: 1.6;
  white-space: nowrap;
}

.kai-chip--foundation {
  color: var(--kai-color-blue-ink);
}

.kai-chip__dot {
  width: var(--kai-space-tight);
  height: var(--kai-space-tight);
  border-radius: 50%;
  background: var(--kai-color-blue);
}

/* ---------- Page header ---------- */
.kai-page-header {
  margin: 0 0 var(--kai-space-grid) 0;
}

.kai-page-header__eyebrow {
  margin: 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: var(--kai-font-weight-semibold);
  letter-spacing: var(--kai-letter-spacing-eyebrow);
  text-transform: uppercase;
}

.kai-page-header__title {
  margin: var(--kai-space-tight) 0;
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-subheading);
  font-weight: var(--kai-font-weight-extrabold);
  line-height: var(--kai-line-height-title);
}

.kai-page-header__purpose {
  max-width: 88ch;
  margin: 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-body);
  line-height: var(--kai-line-height-body);
}

/* ---------- Design token grid ---------- */
.kai-token-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(10rem, 1fr));
  gap: var(--kai-space-inline);
  margin-top: var(--kai-space-grid);
}

.kai-token {
  display: flex;
  align-items: center;
  gap: var(--kai-space-inline);
  padding: var(--kai-space-inline) var(--kai-space-tag-x);
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-button);
  background: var(--kai-color-surface);
}

.kai-token__chip {
  flex: 0 0 1.25rem;
  width: 1.25rem;
  height: 1.25rem;
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-swatch);
}

.kai-token__text {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.kai-token__name {
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-chip);
  font-weight: var(--kai-font-weight-semibold);
  line-height: 1.3;
}

.kai-token__hex {
  color: var(--kai-color-text-muted);
  font-family: var(--kai-font-mono);
  font-size: var(--kai-font-size-eyebrow);
  line-height: 1.3;
}

/* ---------- Scope lists ---------- */
.kai-scope {
  display: flex;
  flex-direction: column;
  gap: var(--kai-space-tight);
  margin: var(--kai-space-inline) 0 0 0;
  padding: 0;
  list-style: none;
}

.kai-scope li {
  display: flex;
  gap: var(--kai-space-tight);
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-body);
  line-height: 1.6;
}

.kai-scope__marker {
  flex: 0 0 0.4rem;
  width: 0.4rem;
  height: 0.4rem;
  margin-top: 0.5rem;
  border-radius: 50%;
}

.kai-scope--included .kai-scope__marker {
  background: var(--kai-color-mint);
}

.kai-scope--deferred .kai-scope__marker {
  background: var(--kai-color-muted);
}

.kai-scope__heading {
  margin: var(--kai-space-grid) 0 0 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: var(--kai-font-weight-semibold);
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.kai-scope__heading:first-child {
  margin-top: 0;
}

/* ---------- Footer ---------- */
.kai-footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: var(--kai-space-tight) var(--kai-space-grid);
  margin-top: var(--kai-space-section);
  padding-top: var(--kai-space-grid);
  border-top: 1px solid var(--kai-color-border);
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-chip);
}

.kai-footer__item {
  display: inline-flex;
  align-items: center;
  gap: var(--kai-space-tight);
}

.kai-footer__value {
  color: var(--kai-color-text);
  font-family: var(--kai-font-mono);
  font-size: var(--kai-font-size-eyebrow);
}

/* ---------- Empty states ---------- */
.kai-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--kai-space-tight);
  padding: var(--kai-space-card) var(--kai-space-grid);
  border: 2px dashed var(--kai-color-accent-blue);
  border-radius: var(--kai-radius-color-box);
  background: var(--kai-color-sky-soft);
  text-align: center;
}

.kai-empty__marker {
  width: var(--kai-space-tight);
  height: var(--kai-space-tight);
  border-radius: 50%;
  background: var(--kai-color-text-muted);
}

/* Neutral is the default: color only appears when a tone is passed explicitly. */
.kai-empty--neutral .kai-empty__marker {
  background: var(--kai-color-text-muted);
}

.kai-empty__title {
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-body);
  font-weight: var(--kai-font-weight-extrabold);
  line-height: 1.4;
}

.kai-empty__description {
  max-width: 52ch;
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-chip);
  line-height: 1.7;
}

.kai-empty--info .kai-empty__marker,
.kai-empty--foundation .kai-empty__marker {
  background: var(--kai-color-blue);
}

.kai-empty--accent .kai-empty__marker {
  background: var(--kai-color-blue-dark);
}

.kai-empty--success .kai-empty__marker {
  background: var(--kai-color-mint);
}

.kai-empty--warning .kai-empty__marker {
  background: var(--kai-color-amber);
}

.kai-empty--critical .kai-empty__marker {
  background: var(--kai-color-coral);
}

@media (max-width: 40rem) {
  .kai-hero {
    padding: var(--kai-space-grid);
  }

  .kai-hero__meta {
    flex-basis: 100%;
    max-width: none;
    justify-content: flex-start;
  }
}
"""


#: Streamlit chrome that needs a KAI-side bridge but is deliberately kept out of
#: ``build_stylesheet`` (which is limited to KAI-owned class selectors).
_STREAMLIT_BRIDGE_STYLES: str = """
/* Bordered Streamlit containers that hold a metric or a data table are cards:
   the Cloud page shows through around a white, rounded surface. */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] [data-testid="stMetric"]),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] [data-testid="stDataFrame"]) {
  background: var(--lumen-surface);
  border-radius: var(--lumen-radius-card);
}

/* Every `st.container(border=True)` renders as a stVerticalBlock directly
   inside a stLayoutWrapper. Give those bordered panels the kit card shape:
   the white surface token and the 20px card radius. Buttons, inputs, and
   alerts are separate widgets, so their 12px radius is untouched. */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
  background: var(--lumen-surface);
  border-radius: var(--lumen-radius-card);
}

/* Streamlit dims captions to 60% opacity, which drops the muted token to
   ~2.29:1. Restore full opacity so the token's own ~4.68:1 contrast applies. */
[data-testid="stCaptionContainer"] {
  opacity: 1;
}

/* Page-header status badges carry long labels; they must wrap on narrow
   viewports rather than being ellipsed. Target span.stMarkdownBadge (the
   element Streamlit styles) and force the wrap past its emotion rule. The
   pill radius comes from the kit chip token. */
span.stMarkdownBadge {
  border-radius: var(--lumen-radius-chip) !important;
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: unset !important;
}

/* st.info text and icon default to #1958BE, which is outside the palette.
   Map every info-alert descendant to the kit's blue-ink text token. */
[data-testid="stAlertContentInfo"],
[data-testid="stAlertContentInfo"] * {
  color: var(--lumen-blue-ink);
}

/* Keep stDataFrame overflow visible so the floating toolbar is not clipped by
   design/tokens.css, and allow horizontal scrolling on stDataFrameResizable. */
[data-testid="stDataFrame"] {
  overflow: visible;
}

[data-testid="stDataFrameResizable"] {
  overflow-x: auto;
}

/* Sidebar nav links without aria-current are unselected; Streamlit sets
   them at lower opacity (~60% icon, ~80% text), which drops contrast below
   4.5:1 on the sky surface. Restore full-ink for WCAG AA compliance. */
[data-testid="stSidebarNavLink"]:not([aria-current="page"]) {
  color: var(--lumen-ink);
}

[data-testid="stSidebarNavLink"]:not([aria-current="page"]) span {
  color: var(--lumen-ink);
  fill: var(--lumen-ink);
}

[data-testid="stSidebarNavLink"]:not([aria-current="page"]) p {
  color: var(--lumen-ink);
}

/* Header "Lumen" mark: keep high-contrast ink on sky and size to fit wordmark. */
.kai-mark {
  flex: 0 0 auto;
  width: auto;
  min-width: 2.75rem;
  padding: 0 var(--lumen-space-inline);
  white-space: nowrap;
  border-color: var(--lumen-sky-gradient-start);
  background: var(--lumen-sky);
  color: var(--lumen-blue-ink);
  font-size: var(--lumen-text-body);
  letter-spacing: 0.05em;
}

/* Streamlit skip link: hidden until focused, then high-contrast Lumen chip. */
[data-testid="stSkipToContent"] {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  clip-path: inset(50%);
  white-space: nowrap;
  border: 0;
}

[data-testid="stSkipToContent"]:focus,
[data-testid="stSkipToContent"]:focus-visible {
  position: fixed;
  top: var(--lumen-space-inline);
  left: var(--lumen-space-inline);
  z-index: 1000060;
  width: auto;
  height: auto;
  margin: 0;
  padding: var(--lumen-space-tight) var(--lumen-space-tag-x);
  overflow: visible;
  clip: auto;
  clip-path: none;
  white-space: normal;
  background-color: var(--lumen-blue-ink);
  color: var(--lumen-surface);
  border-radius: var(--lumen-radius-button);
  font-family: var(--lumen-font-latin);
  font-size: var(--lumen-text-chip);
  font-weight: var(--lumen-weight-bold);
  line-height: 1.5;
  text-decoration: none;
  outline: 3px solid var(--lumen-amber);
  outline-offset: 2px;
  box-shadow: none;
}

/* Align page title to the Lumen heading scale (30px, above 28px subheadings). */
.kai-page-header__title {
  font-size: var(--lumen-text-heading);
}

/* Empty-state dot: 12px size and accessible Lumen ink/dark tone colors. */
.kai-empty__marker {
  width: var(--lumen-space-inline);
  height: var(--lumen-space-inline);
  background: var(--lumen-muted);
}

.kai-empty--neutral .kai-empty__marker {
  background: var(--lumen-muted);
}

.kai-empty--info .kai-empty__marker,
.kai-empty--foundation .kai-empty__marker,
.kai-empty--accent .kai-empty__marker {
  background: var(--lumen-blue-dark);
}

.kai-empty--success .kai-empty__marker {
  background: var(--lumen-mint-ink);
}

.kai-empty--warning .kai-empty__marker {
  background: var(--lumen-amber-ink);
}

.kai-empty--critical .kai-empty__marker {
  background: var(--lumen-coral-ink);
}
"""


@lru_cache(maxsize=1)
def _design_stylesheet(path: str, modified_ns: int) -> str:
    """Return the Brand Kit stylesheet, cached until the file changes."""

    _ = modified_ns
    return Path(path).read_text(encoding="utf-8")


def inject_design_tokens() -> None:
    """Inject ``design/tokens.css`` once for the current script run.

    The stylesheet is the single source for the Lumen palette, Nunito/Cairo
    typography, radii, spacing, and Streamlit widget chrome. Streamlit rebuilds
    the element tree on every rerun, so the stylesheet is re-emitted per run
    rather than stored in session state.
    """

    path = _DESIGN_CSS_PATH
    stylesheet = _design_stylesheet(str(path), path.stat().st_mtime_ns)
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


def _css_variable_block(tokens: DesignTokens) -> str:
    """Render the ``:root`` block from the design tokens."""

    declarations = "\n".join(
        f"  --kai-{name}: {value};" for name, value in css_custom_properties(tokens).items()
    )
    return f":root {{\n{declarations}\n}}"


def build_stylesheet(tokens: DesignTokens = DESIGN_TOKENS) -> str:
    """Return the complete global stylesheet for the design tokens.

    Pure function: no Streamlit calls, so it can be unit tested directly.
    """

    return f"{_css_variable_block(tokens)}\n{_BASE_STYLES.strip()}\n"


def inject_global_styles(tokens: DesignTokens = DESIGN_TOKENS) -> None:
    """Inject the Brand Kit stylesheet and the KAI class bridge.

    The Brand Kit stylesheet is loaded first so the smaller ``.kai-*`` bridge
    can reference the ``--lumen-*`` custom properties and Streamlit widget
    rules it defines.
    """

    inject_design_tokens()
    # Use markdown for the style block: Streamlit routes style-only ``st.html``
    # content to the event container, where it can be dropped on rerun. Markdown
    # with ``unsafe_allow_html`` keeps the stylesheet in the main document.
    st.markdown(
        f"<style>{build_stylesheet(tokens)}\n{_STREAMLIT_BRIDGE_STYLES}</style>",
        unsafe_allow_html=True,
    )


def render_brand_header_html(settings: Settings) -> str:
    """Return the KAI brand header markup.

    Text only: no camera counts, FPS, detections, or other measurements are
    implied because no data source exists in this milestone.
    """

    app_name = escape(settings.app_name)
    return f"""<header class="kai-hero">
  <div class="kai-hero__identity">
    <div class="kai-mark" aria-hidden="true">{app_name}</div>
    <div>
      <p class="kai-eyebrow">{escape(settings.product_name)}</p>
      <h1 class="kai-title">Industrial operations, reviewed by people</h1>
      <p class="kai-subtitle">{escape(settings.short_description)}</p>
    </div>
  </div>
  <div class="kai-hero__meta">
    <span class="kai-chip kai-chip--foundation"><span class="kai-chip__dot" aria-hidden="true"></span>{escape(settings.foundation_label)}</span>
    <span class="kai-chip">{escape(settings.milestone)}</span>
  </div>
</header>"""


def render_token_grid_html() -> str:
    """Return the palette swatch grid built from the approved tokens."""

    items = []
    for token_name, label in _COLOR_LABELS:
        value = getattr(COLOR_TOKENS, token_name)
        items.append(
            f"""    <div class="kai-token">
      <span class="kai-token__chip" style="background:{escape(value)}" aria-hidden="true"></span>
      <span class="kai-token__text">
        <span class="kai-token__name">{escape(label)}</span>
        <span class="kai-token__hex">{escape(value)}</span>
      </span>
    </div>"""
        )
    return '<div class="kai-token-grid">\n' + "\n".join(items) + "\n</div>"


def _scope_list_html(items: tuple[str, ...], modifier: str) -> str:
    entries = "\n".join(
        f'      <li><span class="kai-scope__marker" aria-hidden="true"></span>'
        f"<span>{escape(item)}</span></li>"
        for item in items
    )
    return (
        f'    <ul class="kai-scope kai-scope--{modifier}">\n{entries}\n    </ul>'
    )


def render_scope_html(settings: Settings) -> str:
    """Return the milestone scope lists.

    ``deferred_scope`` items are explicitly labelled as not implemented so the
    page never implies capabilities that do not exist yet.
    """

    return "\n".join(
        (
            '<p class="kai-scope__heading">Included in this milestone</p>',
            _scope_list_html(settings.implemented_scope, "included"),
            '<p class="kai-scope__heading">Not connected yet</p>',
            _scope_list_html(settings.deferred_scope, "deferred"),
        )
    )


def render_footer_html(settings: Settings) -> str:
    """Return the app footer with honest build identity."""

    return f"""<footer class="kai-footer">
  <span class="kai-footer__item">{escape(settings.footer_identity)}</span>
  <span class="kai-footer__item">Environment <span class="kai-footer__value">{escape(settings.environment)}</span></span>
</footer>"""
