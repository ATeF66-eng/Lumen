"""Global KAI styling and presentation helpers.

Two responsibilities, deliberately kept in one presentation module:

1. ``build_stylesheet`` turns the centralized design tokens into CSS (pure,
   testable, no Streamlit import side effects).
2. Small HTML builders for branded chrome that has no native Streamlit
   equivalent (hero header, token swatches, scope lists, footer).

Everything else is composed with native Streamlit elements in ``app.py``.
No rule in this module targets Streamlit's private class names or
``data-testid`` attributes; only ``kai-*`` classes defined here are styled.
Native theme colors, fonts, radii, and padding live in
``.streamlit/config.toml`` and are mirrored from ``config/theme.py``.
"""

from __future__ import annotations

from html import escape

import streamlit as st

from kai_dashboard.config.settings import Settings
from kai_dashboard.config.theme import COLOR_TOKENS, DESIGN_TOKENS, DesignTokens, css_custom_properties

__all__ = [
    "build_stylesheet",
    "inject_global_styles",
    "render_brand_header_html",
    "render_footer_html",
    "render_scope_html",
    "render_token_grid_html",
]

#: Human-readable labels for palette tokens. Order controls display order.
_COLOR_LABELS: tuple[tuple[str, str], ...] = (
    ("background", "Background"),
    ("surface", "Surface"),
    ("surface_elevated", "Elevated surface"),
    ("border", "Border"),
    ("text_primary", "Primary text"),
    ("text_muted", "Muted text"),
    ("accent_cyan", "Cyan accent"),
    ("accent_blue", "Blue accent"),
    ("success", "Success"),
    ("warning", "Warning"),
    ("critical", "Critical"),
)

_BASE_STYLES: str = """
/* ---------- Branded surfaces (KAI-owned classes only) ---------- */
.kai-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: var(--kai-space-lg);
  margin: 0 0 var(--kai-space-lg) 0;
  padding: var(--kai-space-lg) var(--kai-space-xl);
  background: var(--kai-color-surface);
  border: 1px solid var(--kai-color-border);
  border-top: 2px solid var(--kai-color-accent-cyan);
  border-radius: var(--kai-radius-lg);
}

.kai-hero__identity {
  display: flex;
  align-items: flex-start;
  gap: var(--kai-space-md);
  min-width: 0;
  flex: 1 1 28rem;
}

.kai-mark {
  display: flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 2.75rem;
  width: 2.75rem;
  height: 2.75rem;
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-md);
  background: var(--kai-color-surface-elevated);
  color: var(--kai-color-accent-cyan);
  font-family: var(--kai-font-mono);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
}

.kai-eyebrow {
  margin: 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: 600;
  letter-spacing: var(--kai-letter-spacing-eyebrow);
  text-transform: uppercase;
}

.kai-title {
  margin: var(--kai-space-xs) 0 var(--kai-space-xs) 0;
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-title);
  font-weight: 600;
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
  flex-wrap: wrap;
  gap: var(--kai-space-xs);
  align-items: flex-start;
}

.kai-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.375rem;
  padding: 0.25rem 0.625rem;
  border: 1px solid var(--kai-color-border);
  border-radius: 999px;
  background: var(--kai-color-surface-elevated);
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  white-space: nowrap;
}

.kai-chip--foundation {
  color: var(--kai-color-accent-cyan);
}

.kai-chip__dot {
  width: 0.4rem;
  height: 0.4rem;
  border-radius: 50%;
  background: var(--kai-color-accent-cyan);
}

/* ---------- Page header ---------- */
.kai-page-header {
  margin: 0 0 var(--kai-space-sm) 0;
}

.kai-page-header__eyebrow {
  margin: 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: 600;
  letter-spacing: var(--kai-letter-spacing-eyebrow);
  text-transform: uppercase;
}

.kai-page-header__title {
  margin: var(--kai-space-xs) 0;
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-title);
  font-weight: 600;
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
  gap: var(--kai-space-xs);
  margin-top: var(--kai-space-sm);
}

.kai-token {
  display: flex;
  align-items: center;
  gap: var(--kai-space-xs);
  padding: 0.5rem 0.625rem;
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-sm);
  background: var(--kai-color-surface);
}

.kai-token__chip {
  flex: 0 0 1.25rem;
  width: 1.25rem;
  height: 1.25rem;
  border: 1px solid var(--kai-color-border);
  border-radius: 4px;
}

.kai-token__text {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.kai-token__name {
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-caption);
  line-height: 1.3;
}

.kai-token__hex {
  color: var(--kai-color-text-muted);
  font-family: var(--kai-font-mono);
  font-size: 0.68rem;
  line-height: 1.3;
}

/* ---------- Scope lists ---------- */
.kai-scope {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  margin: var(--kai-space-sm) 0 0 0;
  padding: 0;
  list-style: none;
}

.kai-scope li {
  display: flex;
  gap: 0.6rem;
  color: var(--kai-color-text);
  font-size: var(--kai-font-size-body);
  line-height: 1.5;
}

.kai-scope__marker {
  flex: 0 0 0.4rem;
  width: 0.4rem;
  height: 0.4rem;
  margin-top: 0.5rem;
  border-radius: 1px;
}

.kai-scope--included .kai-scope__marker {
  background: var(--kai-color-success);
}

.kai-scope--deferred .kai-scope__marker {
  background: var(--kai-color-text-muted);
}

.kai-scope__heading {
  margin: var(--kai-space-md) 0 0 0;
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: 600;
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
  gap: var(--kai-space-xs) var(--kai-space-md);
  margin-top: var(--kai-space-xl);
  padding-top: var(--kai-space-sm);
  border-top: 1px solid var(--kai-color-border);
  color: var(--kai-color-text-muted);
  font-size: var(--kai-font-size-caption);
}

.kai-footer__item {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}

.kai-footer__value {
  color: var(--kai-color-text);
  font-family: var(--kai-font-mono);
  font-size: 0.72rem;
}

/* ---------- Empty states ---------- */
.kai-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--kai-space-xs);
  padding: var(--kai-space-lg) var(--kai-space-md);
  border: 1px dashed var(--kai-color-border);
  border-radius: var(--kai-radius-md);
  background: var(--kai-color-surface);
  text-align: center;
}

.kai-empty__marker {
  width: 0.625rem;
  height: 0.625rem;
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
  font-weight: 600;
  line-height: 1.4;
}

.kai-empty__description {
  max-width: 52ch;
  color: var(--kai-color-text-muted);
  font-size: 0.8125rem;
  line-height: 1.55;
}

.kai-empty--info .kai-empty__marker,
.kai-empty--foundation .kai-empty__marker {
  background: var(--kai-color-accent-cyan);
}

.kai-empty--accent .kai-empty__marker {
  background: var(--kai-color-accent-blue);
}

.kai-empty--success .kai-empty__marker {
  background: var(--kai-color-success);
}

.kai-empty--warning .kai-empty__marker {
  background: var(--kai-color-warning);
}

.kai-empty--critical .kai-empty__marker {
  background: var(--kai-color-critical);
}

@media (max-width: 40rem) {
  .kai-hero {
    padding: var(--kai-space-md);
  }

  .kai-hero__meta {
    flex-basis: 100%;
  }
}
"""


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
    """Inject the global stylesheet once per script run.

    Streamlit re-renders the script on every rerun, so the call is
    intentionally cheap and deterministic rather than cached in session state.
    """

    st.html(f"<style>{build_stylesheet(tokens)}</style>")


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
