"""Global Lumen dashboard styling and presentation helpers.

Three responsibilities, deliberately kept in one presentation module:

1. ``inject_design_tokens`` loads the single Brand Kit stylesheet
   (``design/tokens.css``) once per script run through ``st.markdown``. That
   file imports Nunito (Latin) and Cairo (Arabic) and styles the Streamlit
   shell and Lumen components.
2. ``build_stylesheet`` turns the centralized design tokens into the small CSS
   bridge for branded classes (pure, testable, no Streamlit side effects).
3. Small HTML builders for branded chrome that has no native Streamlit
   equivalent (hero header, page brand bar, footer).

The rules in ``build_stylesheet`` reference only ``--kai-*`` custom properties
generated from ``design/tokens.json``. Native theme colors, fonts, radii, and
padding live in ``.streamlit/config.toml`` next to ``app.py`` and are mirrored
from the same token document.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

from lumen import __version__
from lumen.dashboard.theme import (
    DARK_COLORS,
    DARK_TOKENS,
    DESIGN_TOKENS,
    DesignTokens,
    color_custom_properties,
    css_custom_properties,
)

__all__ = [
    "build_stylesheet",
    "inject_design_tokens",
    "inject_effects",
    "inject_global_styles",
    "render_brand_header_html",
    "render_brand_logo_html",
    "render_footer_html",
    "render_scene_html",
]

_DASHBOARD_DIR: Path = Path(__file__).resolve().parent

#: Single Brand Kit stylesheet, packaged alongside the dashboard module.
_DESIGN_CSS_PATH: Path = _DASHBOARD_DIR / "design" / "tokens.css"

_SCENES_PATH: Path = _DASHBOARD_DIR / "assets" / "scenes.js"
_EFFECTS_PATH: Path = _DASHBOARD_DIR / "assets" / "effects.js"

_PRIMARY_LOGO_PATH: Path = _DASHBOARD_DIR / "assets" / "logo" / "logo-01.png"
_ICON_LOGO_PATH: Path = _DASHBOARD_DIR / "assets" / "logo" / "logo-07.png"

#: Decorations only: none of them shows operational data.
SCENES: tuple[str, ...] = (
    "worker", "camera", "skeleton", "cards", "zones", "surface", "pulse", "gears", "film", "pencil",
    "bubbles", "network", "signal", "tag", "screens", "bell", "blocks",
)

_BASE_STYLES: str = """
/* ---------- Branded surfaces (component-owned classes only) ---------- */
.kai-hero {
  position: relative;
  overflow: hidden;
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: var(--kai-space-tight);
  margin: 0 0 var(--kai-space-card) 0;
  padding: var(--kai-space-container);
  background: var(--kai-color-surface);
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-card);
}

.kai-hero > * {
  position: relative;
  z-index: 1;
}

.kai-hero::after {
  content: "";
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  width: 2px;
  background: color-mix(in srgb, var(--kai-color-blue) 25%, transparent);
  pointer-events: none;
  z-index: 0;
}

.kai-hero__identity {
  display: flex;
  align-items: flex-start;
  gap: var(--kai-space-inline);
  min-width: 0;
  flex: 1 1 28rem;
}

.kai-brand-logo {
  display: flex;
  align-items: center;
  flex: 0 0 auto;
}

.kai-brand-logo__full {
  display: block;
  height: 40px;
  width: auto;
  max-width: none;
  box-shadow: none;
  border-radius: 0;
}

.kai-brand-logo__icon {
  display: none;
  height: 40px;
  width: auto;
  max-width: none;
  box-shadow: none;
  border-radius: 0;
}

.kai-page-brand {
  display: flex;
  align-items: center;
  flex: 0 0 auto;
}

.kai-page-brand .kai-brand-logo__full,
.kai-page-brand .kai-brand-logo__icon {
  height: 36px;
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
  flex: 0 1 18rem;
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
  padding: var(--kai-space-grid) var(--kai-space-container);
  position: relative;
  overflow: hidden;
  min-height: 168px;
  background: linear-gradient(100deg, var(--lumen-header-bg) 45%, color-mix(in srgb, var(--lumen-header-bg) 82%, var(--lumen-blue)));
  border-radius: var(--kai-radius-card);
  border-inline-start: 3px solid var(--lumen-amber);
  container-type: inline-size;
}

.kai-page-header__scene {
  position: absolute;
  inset-block: 0;
  inset-inline-end: 0;
  width: clamp(190px, 34cqw, 320px);
  height: 100%;
  pointer-events: none;
}

@container (width <= 540px) {
  .kai-page-header__scene {
    display: none;
  }
}

@container (width > 540px) {
  .kai-page-header > :is(.kai-page-header__title, .kai-page-header__title-row, .kai-page-header__purpose) {
    margin-inline-end: clamp(170px, 32cqw, 300px);
  }
}

.kai-page-header > :not(canvas) {
  position: relative;
}

.kai-page-header .kai-brand-logo img {
  filter: brightness(0) invert(1);
}

.kai-page-header__title-row {
  display: flex;
  align-items: center;
  gap: var(--kai-space-inline);
  margin: var(--kai-space-tight) 0;
}

.kai-page-header__title-row .kai-page-header__title {
  margin: 0;
  min-width: 0;
}

.kai-page-header__eyebrow {
  margin: 0;
  color: var(--lumen-header-eyebrow);
  font-size: var(--kai-font-size-eyebrow);
  font-weight: var(--kai-font-weight-semibold);
  letter-spacing: var(--kai-letter-spacing-eyebrow);
  text-transform: uppercase;
}

.kai-page-header__title {
  margin: var(--kai-space-tight) 0;
  color: var(--lumen-header-ink);
  font-size: var(--kai-font-size-subheading);
  font-weight: var(--kai-font-weight-extrabold);
  line-height: var(--kai-line-height-title);
}

.kai-page-header__purpose {
  max-width: 88ch;
  margin: 0;
  color: var(--lumen-header-soft);
  font-size: var(--kai-font-size-body);
  line-height: var(--kai-line-height-body);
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
  font-family: var(--kai-font-sans);
  font-size: var(--kai-font-size-eyebrow);
}

/* ---------- Empty states ---------- */
.kai-empty {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: var(--kai-space-tight);
  padding: var(--kai-space-card) var(--kai-space-grid);
  border: 1px solid var(--kai-color-border);
  border-radius: var(--kai-radius-color-box);
  background: color-mix(in srgb, var(--lumen-surface) 96%, var(--lumen-ink));
  text-align: start;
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

  .kai-brand-logo__full {
    display: none;
  }

  .kai-brand-logo__icon {
    display: block;
  }

  .kai-page-brand .kai-brand-logo__icon {
    height: 32px;
  }

  .kai-hero__meta {
    flex-basis: 100%;
    max-width: none;
    justify-content: flex-start;
  }
}

@keyframes kai-hero-scan {
  from {
    left: -2px;
  }
  to {
    left: 100%;
  }
}

@keyframes kai-pulse-dot {
  0%,
  100% {
    transform: scale(1);
    opacity: 1;
  }
  50% {
    transform: scale(1.25);
    opacity: 0.6;
  }
}

@media (prefers-reduced-motion: no-preference) {
  .kai-hero::after {
    animation: kai-hero-scan 8s linear infinite;
  }

  .kai-chip__dot {
    animation: kai-pulse-dot 1.6s ease-in-out infinite;
  }
}

@media (prefers-reduced-motion: reduce) {
  .kai-hero::after {
    display: none;
    animation: none;
  }

  .kai-chip__dot {
    animation: none;
  }
}
"""


#: Streamlit chrome bridge rules kept out of ``build_stylesheet`` (which is
#: limited to component-owned class selectors).
_STREAMLIT_BRIDGE_STYLES: str = """
[data-testid="stSidebar"] {
  background: color-mix(in srgb, var(--lumen-surface) 94%, var(--lumen-ink));
}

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

/* Observation labels and status must stay readable beside an open sidebar. */
:is(.st-key-overview_recent_events_table, .st-key-events_table) table {
  width: 100%;
  table-layout: fixed;
}

:is(.st-key-overview_recent_events_table, .st-key-events_table) :is(th, td, p) {
  white-space: normal;
  overflow-wrap: anywhere;
}

:is(.st-key-overview_recent_events_table, .st-key-events_table) th:first-child {
  width: 27%;
}

.st-key-overview_recent_events_table th:nth-child(2),
.st-key-events_table th:nth-child(3) {
  width: 20%;
}

/* Fit the Overview preview beside the expanded sidebar at compact desktop widths. */
@media (min-width: 901px) and (max-width: 1100px) {
  .st-key-overview_recent_events_panel h3 {
    padding-block: 0.375rem 0.25rem;
  }

  .st-key-overview_recent_events_panel .st-key-overview_recent_events_table table {
    table-layout: auto;
  }

  .st-key-overview_recent_events_panel .st-key-overview_recent_events_table :is(th:first-child, th:nth-child(2)) {
    width: auto;
  }

  .st-key-overview_recent_events_panel .st-key-overview_recent_events_table :is(th, td) {
    padding-inline: 0.25rem;
  }

  .st-key-overview_recent_events_panel .st-key-overview_recent_events_table :is(th, td) p {
    line-height: 1.45;
  }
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
  background-color: var(--lumen-header-bg);
  color: var(--lumen-header-ink);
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

/* Focus-visible ring for sidebar nav links, table toolbar buttons, and text input containers. */
[data-testid="stSidebarNavLink"]:focus-visible,
[data-testid="stElementToolbarButton"] button:focus-visible,
[data-testid="stBaseButton-elementToolbar"]:focus-visible,
[data-testid="stTextInput"] [data-testid="stTextInputRootElement"]:has(:focus-visible) {
  outline: 3px solid var(--lumen-amber);
  outline-offset: 2px;
}

/* The marker immediately precedes Streamlit's wrapper for the KPI columns.
   Contain only that wrapper so fullscreen panels keep their viewport geometry. */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .lumen-kpi-row-marker) {
  display: none;

  & + [data-testid="stLayoutWrapper"]:has(> [data-testid="stHorizontalBlock"]) {
    container-name: lumen-kpi-row;
    container-type: inline-size;

    & :is([data-testid="stMetricLabel"], [data-testid="stMetricValue"]),
    & :is([data-testid="stMetricLabel"], [data-testid="stMetricValue"])
      :is([data-testid="stMarkdownContainer"], p) {
      white-space: normal;
      overflow: visible;
      text-overflow: clip;
      overflow-wrap: anywhere;
    }
  }
}

/* Above 820px the native Streamlit columns retain their desktop sizing. */
@container lumen-kpi-row (520px < width <= 820px) {
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(2)) {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@container lumen-kpi-row (width <= 520px) {
  [data-testid="stHorizontalBlock"] {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
  }
}

@container lumen-kpi-row (width <= 820px) {
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    width: 100%;
    min-width: 0;
  }
}

/* Mobile (max-width 640px): 44px touch targets without changing toolbar button visual size. */
@media (max-width: 640px) {
  [data-testid="stSidebarNavLink"] {
    min-height: 44px;
  }

  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapseButton"] button {
    min-width: 44px;
    min-height: 44px;
  }

  [data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
  [data-testid="stTextInput"] [data-testid="stTextInputField"] {
    min-height: 44px;
  }

  [data-testid="stElementToolbarButton"] button,
  [data-testid="stBaseButton-elementToolbar"] {
    position: relative;
  }

  [data-testid="stElementToolbarButton"] button::after,
  [data-testid="stBaseButton-elementToolbar"]::after {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    width: 44px;
    height: 44px;
    transform: translate(-50%, -50%);
  }
}

/* ---------- Entrance and safety/monitoring animations ---------- */
@keyframes kai-fade-in {
  from {
    opacity: 0;
  }
  to {
    opacity: 1;
  }
}

@keyframes kai-mint-breathe {
  0%,
  100% {
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--lumen-mint) 0%, transparent);
  }
  50% {
    box-shadow: 0 0 12px 2px color-mix(in srgb, var(--lumen-mint) 35%, transparent);
  }
}

@keyframes kai-critical-glow {
  0%,
  100% {
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--lumen-coral) 0%, transparent);
  }
  50% {
    box-shadow: 0 0 12px 2px color-mix(in srgb, var(--lumen-coral) 40%, transparent);
  }
}

@keyframes kai-critical-pulse {
  0%,
  100% {
    opacity: 1;
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--lumen-coral) 0%, transparent);
  }
  50% {
    opacity: 0.72;
    box-shadow: 0 0 10px 2px color-mix(in srgb, var(--lumen-coral) 40%, transparent);
  }
}

@keyframes kai-critical-icon-pulse {
  0%,
  100% {
    opacity: 1;
  }
  50% {
    opacity: 0.72;
  }
}

@keyframes kai-warning-pulse {
  0%,
  100% {
    opacity: 1;
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--lumen-amber) 0%, transparent);
  }
  50% {
    opacity: 0.86;
    box-shadow: 0 0 8px 1px color-mix(in srgb, var(--lumen-amber) 24%, transparent);
  }
}

@keyframes kai-warning-glow {
  0%,
  100% {
    box-shadow: 0 0 0 0 color-mix(in srgb, var(--lumen-amber) 0%, transparent);
  }
  50% {
    box-shadow: 0 0 8px 1px color-mix(in srgb, var(--lumen-amber) 24%, transparent);
  }
}

@keyframes kai-warning-icon-pulse {
  0%,
  100% {
    opacity: 1;
  }
  50% {
    opacity: 0.84;
  }
}

@keyframes kai-brackets-draw {
  from {
    opacity: 0;
    background-size:
      0 2px, 2px 0,
      0 2px, 2px 0,
      0 2px, 2px 0,
      0 2px, 2px 0;
  }
  to {
    opacity: 1;
    background-size:
      14px 2px, 2px 14px,
      14px 2px, 2px 14px,
      14px 2px, 2px 14px,
      14px 2px, 2px 14px;
  }
}

/* Selected candidate detail panel corner brackets (non-layout-shifting overlay). */
[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:has(#triggering-rule-detail):not(:has(.kai-empty)) {
  position: relative;
}

[data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:has(#triggering-rule-detail):not(:has(.kai-empty))::before {
  content: "";
  position: absolute;
  inset: 6px;
  pointer-events: none;
  z-index: 2;
  background-image:
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue)),
    linear-gradient(var(--lumen-blue), var(--lumen-blue));
  background-position:
    top left, top left,
    top right, top right,
    bottom left, bottom left,
    bottom right, bottom right;
  background-size:
    14px 2px, 2px 14px,
    14px 2px, 2px 14px,
    14px 2px, 2px 14px,
    14px 2px, 2px 14px;
  background-repeat: no-repeat;
}

@media (prefers-reduced-motion: no-preference) {
  /* Keep Streamlit's fixed fullscreen frames anchored to the viewport. */
  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
    animation: kai-fade-in 400ms ease-out backwards;
    box-shadow: 0 0 0 0 transparent;
    transition: box-shadow 200ms ease;
  }

  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:hover {
    box-shadow: 0 14px 34px -10px color-mix(in srgb, var(--lumen-blue-dark) 32%, transparent);
  }

  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2)
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
  [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"]
    > [data-testid="stVerticalBlock"] {
    animation-delay: 60ms;
  }

  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3)
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
  [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"]
    > [data-testid="stVerticalBlock"] {
    animation-delay: 120ms;
  }

  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4)
    [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
  [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"] + [data-testid="stLayoutWrapper"]
    > [data-testid="stVerticalBlock"] {
    animation-delay: 180ms;
  }

  span.stMarkdownBadge:has([aria-label="check_circle icon"]),
  span.stMarkdownBadge[style*="15, 107, 88"],
  .lumen-tag--mint,
  .kai-empty--success .kai-empty__marker {
    animation: kai-mint-breathe 3.2s ease-in-out infinite;
  }

  span.stMarkdownBadge:has([aria-label="error icon"]),
  span.stMarkdownBadge[style*="166, 58, 38"],
  .lumen-tag--coral {
    animation: kai-critical-glow 2.4s ease-in-out infinite;
  }

  span.stMarkdownBadge:has([aria-label="error icon"]) [role="img"],
  span.stMarkdownBadge[style*="166, 58, 38"] [role="img"],
  .lumen-tag--coral .lumen-tag__dot {
    animation: kai-critical-icon-pulse 2.4s ease-in-out infinite;
  }

  .kai-empty--critical .kai-empty__marker {
    animation: kai-critical-pulse 2.4s ease-in-out infinite;
  }

  span.stMarkdownBadge:has([aria-label="warning icon"]),
  span.stMarkdownBadge[style*="138, 90, 0"],
  .kai-empty--warning .kai-empty__marker {
    animation: kai-warning-pulse 3.2s ease-in-out infinite;
  }

  .lumen-tag--amber {
    animation: kai-warning-glow 3.2s ease-in-out infinite;
  }

  .lumen-tag--amber .lumen-tag__dot {
    animation: kai-warning-icon-pulse 3.2s ease-in-out infinite;
  }

  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:has(#triggering-rule-detail):not(:has(.kai-empty))::before {
    animation: kai-brackets-draw 450ms ease-out both;
  }

  .stButton button {
    transition: background-color 120ms ease, border-color 120ms ease, transform 120ms ease;
  }

  .stButton button:active {
    transform: scale(0.98);
  }
}

@media (prefers-reduced-motion: reduce) {
  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
  span.stMarkdownBadge:has([aria-label="check_circle icon"]),
  span.stMarkdownBadge[style*="15, 107, 88"],
  .lumen-tag--mint,
  .kai-empty--success .kai-empty__marker,
  span.stMarkdownBadge:has([aria-label="error icon"]),
  span.stMarkdownBadge[style*="166, 58, 38"],
  span.stMarkdownBadge:has([aria-label="error icon"]) [role="img"],
  span.stMarkdownBadge[style*="166, 58, 38"] [role="img"],
  .lumen-tag--coral,
  .lumen-tag--coral .lumen-tag__dot,
  .kai-empty--critical .kai-empty__marker,
  span.stMarkdownBadge:has([aria-label="warning icon"]),
  span.stMarkdownBadge[style*="138, 90, 0"],
  .lumen-tag--amber,
  .lumen-tag--amber .lumen-tag__dot,
  .kai-empty--warning .kai-empty__marker,
  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:has(#triggering-rule-detail):not(:has(.kai-empty))::before {
    animation: none;
  }

  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"],
  .stButton button {
    transition: none;
  }

  [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"]:hover,
  .stButton button:active {
    transform: none;
  }
}

/* ---------- Theme switch ---------- */
/* Scrolls away with the page, so it never covers a button. */
.lumen-theme-switch {
  position: absolute;
  top: -46px;
  right: 36px;
  /* As high as the header of Streamlit, and below its menu, which covers it on a phone. */
  z-index: 999990;
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  padding: 0;
  background: var(--lumen-surface);
  border: 1px solid var(--lumen-line);
  border-radius: 50%;
  color: var(--lumen-ink);
  cursor: pointer;
}

.lumen-theme-switch:hover {
  border-color: var(--lumen-blue);
  color: var(--lumen-blue-dark);
}

.lumen-theme-switch:focus-visible {
  outline: 3px solid var(--lumen-amber);
  outline-offset: 2px;
}

/* A sun that loses its rays and becomes a moon. */
.lumen-theme-switch::before {
  content: "";
  position: absolute;
  inset: 8px;
  border-radius: 50%;
  background: repeating-conic-gradient(from -8deg, currentColor 0 16deg, transparent 16deg 45deg);
  mask: radial-gradient(circle, transparent 7.5px, #000 8px 10.5px, transparent 11px);
}

:root[data-lumen-theme="dark"] .lumen-theme-switch::before {
  transform: rotate(90deg) scale(0);
}

.lumen-theme-switch__disc {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  box-shadow: inset 0 0 0 16px currentColor;
}

:root[data-lumen-theme="dark"] .lumen-theme-switch__disc {
  box-shadow: inset 4px -3px 0 0 currentColor;
  transform: scale(1.5) rotate(-20deg);
}

/* Streamlit's menu does the switching; keep it out of sight while it does. */
:root[data-lumen-switching] [data-testid="stMainMenuPopover"] {
  opacity: 0 !important;
}

::view-transition-old(root) {
  animation: none;
}

::view-transition-new(root) {
  animation: none;
}

@keyframes lumen-reveal {
  from {
    clip-path: circle(0 at var(--lumen-reveal-x, 100%) var(--lumen-reveal-y, 0));
  }
  to {
    clip-path: circle(150vmax at var(--lumen-reveal-x, 100%) var(--lumen-reveal-y, 0));
  }
}

/* Form buttons sit outside .stButton, so they miss its readable text color. */
[data-testid="stBaseButton-primaryFormSubmit"] {
  color: var(--lumen-on-accent);
}

/* ---------- Drawings (illustrations.py) ---------- */
.lumen-art {
  display: block;
  width: min(100%, 260px);
  margin-inline: auto;
}

.lumen-art--small {
  width: 112px;
  margin-inline: 0;
}

/* ---------- Visitor camera (guest-camera.js) ---------- */
#lumen-guest-camera [hidden] {
  display: none !important;
}

.lumen-guest__stage {
  position: relative;
  display: grid;
  place-items: center;
  min-height: 300px;
  overflow: hidden;
  background: #111B2A;
  border-radius: var(--lumen-radius-card);
}

/* The canvas takes the shape of the picture, so an upright phone is neither cut nor stretched. */
.lumen-guest__screen {
  display: block;
  grid-area: 1 / 1;
  width: 100%;
  max-height: 74vh;
  aspect-ratio: var(--lumen-guest-shape, 16 / 9);
  object-fit: contain;
}

.lumen-guest__card {
  grid-area: 1 / 1;
  z-index: 1;
  box-sizing: border-box;
  max-width: min(30rem, 92%);
  margin: var(--lumen-space-inline);
  padding: var(--lumen-space-container);
  background: var(--lumen-surface);
  border: 1px solid var(--lumen-line);
  border-radius: var(--lumen-radius-card);
  text-align: center;
}

[data-state="active"] .lumen-guest__card {
  display: none;
}

p.lumen-guest__title {
  margin: 0;
  color: var(--lumen-ink);
  font-size: 1.25rem;
  font-weight: var(--lumen-weight-extrabold);
  line-height: 1.4;
}

p.lumen-guest__detail,
p.lumen-guest__facts {
  margin: var(--lumen-space-tight) 0 0;
  color: var(--lumen-muted);
  font-size: 0.95rem;
  line-height: 1.6;
}

p.lumen-guest__facts {
  min-height: 1.6em;
  font-variant-numeric: tabular-nums;
}

.lumen-guest__detail:empty,
.lumen-guest__actions:empty {
  display: none;
}

.lumen-guest__actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: var(--lumen-space-inline);
  margin-top: var(--lumen-space-grid);
}

.lumen-guest__live,
.lumen-guest__badge {
  position: absolute;
  z-index: 2;
  /* Lumen writes the time and the number of people into the top of the picture. */
  bottom: 12px;
  padding: 4px 12px;
  border-radius: var(--lumen-radius-chip);
  font-size: 0.85rem;
  font-weight: var(--lumen-weight-bold);
}

.lumen-guest__live {
  inset-inline-start: 12px;
  background: #A63A26;
  color: #FFFFFF;
}

.lumen-guest__live::before {
  content: "";
  display: inline-block;
  width: 8px;
  height: 8px;
  margin-inline-end: 7px;
  background: currentColor;
  border-radius: 50%;
}

.lumen-guest__badge {
  inset-inline-end: 12px;
  background: var(--lumen-amber);
  color: #33240A;
}

p.lumen-guest__announcer {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: 0;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

.lumen-guest__bar {
  display: flex;
  flex-wrap: wrap;
  gap: var(--lumen-space-inline);
  margin-top: var(--lumen-space-inline);
}

.lumen-guest__button {
  min-width: 44px;
  min-height: 44px;
  max-width: 100%;
  padding: var(--lumen-space-tight) var(--lumen-space-grid);
  background: var(--lumen-surface);
  border: 1px solid var(--lumen-line);
  border-radius: var(--lumen-radius-button);
  color: var(--lumen-ink);
  font-family: inherit;
  font-size: var(--lumen-text-button);
  font-weight: var(--lumen-weight-bold);
  cursor: pointer;
}

.lumen-guest__button:hover {
  border-color: var(--lumen-blue);
}

.lumen-guest__button--main {
  background: var(--lumen-blue);
  border-color: var(--lumen-blue);
  color: var(--lumen-on-accent);
}

.lumen-guest__button--stop {
  background: #A63A26;
  border-color: #A63A26;
  color: #FFFFFF;
}

.lumen-guest__button:disabled {
  opacity: 0.6;
  cursor: wait;
}

.lumen-guest__button:focus-visible {
  outline: 3px solid var(--lumen-amber);
  outline-offset: 2px;
}

.lumen-guest:fullscreen,
.lumen-guest--full {
  box-sizing: border-box;
  display: grid;
  grid-template-rows: minmax(0, 1fr) auto;
  padding: 12px max(12px, env(safe-area-inset-right)) max(12px, env(safe-area-inset-bottom)) max(12px, env(safe-area-inset-left));
  background: #0B1224;
}

.lumen-guest--full {
  position: fixed;
  z-index: 9999999;
  inset: 0;
}

:is(.lumen-guest:fullscreen, .lumen-guest--full) .lumen-guest__stage,
:is(.lumen-guest:fullscreen, .lumen-guest--full) .lumen-guest__screen {
  height: 100%;
  max-height: none;
  aspect-ratio: auto;
}

dl.lumen-guest__numbers {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr));
  gap: var(--lumen-space-inline);
  margin: var(--lumen-space-grid) 0 0 !important;
  padding: 0 !important;
}

.lumen-guest__number {
  padding: var(--lumen-space-inline) var(--lumen-space-grid);
  background: var(--lumen-surface);
  border: 1px solid var(--lumen-line);
  border-radius: var(--lumen-radius-button);
}

.lumen-guest__number dt {
  color: var(--lumen-muted);
  font-size: 0.85rem;
  font-weight: var(--lumen-weight-semibold);
}

.lumen-guest__number dd {
  margin: 0 !important;
  color: var(--lumen-ink);
  font-size: 1.35rem;
  font-variant-numeric: tabular-nums;
  font-weight: var(--lumen-weight-extrabold);
}

h3.lumen-guest__heading {
  margin: var(--lumen-space-grid) 0 0;
  padding: 0;
  color: var(--lumen-ink);
  font-size: 1.05rem;
}

#lumen-guest-camera ul {
  margin: var(--lumen-space-inline) 0 0 !important;
  padding: 0 !important;
  list-style: none;
}

ul.lumen-guest__chips {
  display: flex;
  flex-wrap: wrap;
  gap: var(--lumen-space-tight);
}

#lumen-guest-camera ul:empty {
  display: none;
}

#lumen-guest-camera li {
  margin: 0 !important;
  padding: 4px var(--lumen-space-tag-x);
  background: var(--lumen-sky);
  border-radius: var(--lumen-radius-chip);
  color: var(--lumen-ink);
}

#lumen-guest-camera .lumen-guest__events li {
  margin-top: var(--lumen-space-tight) !important;
  background: var(--lumen-amber-soft);
  border-radius: var(--lumen-radius-button);
  color: var(--lumen-amber-ink);
}

/* While a visitor's camera is on, only the picture moves. */
:root[data-lumen-camera="on"] .stApp *,
:root[data-lumen-camera="on"] .stApp *::before,
:root[data-lumen-camera="on"] .stApp *::after {
  animation: none !important;
  transition: none !important;
}

/* ---------- Depth and motion ---------- */
.stApp {
  background-image:
    radial-gradient(60rem 32rem at 100% 0, color-mix(in srgb, var(--lumen-blue) 9%, transparent), transparent),
    radial-gradient(44rem 30rem at 20% 100%, color-mix(in srgb, var(--lumen-mint) 7%, transparent), transparent);
}

[data-testid="stAppViewContainer"] {
  background-color: transparent;
}

/* Streamlit shows a sidebar link's selected state with a faint tint only. */
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: color-mix(in srgb, var(--lumen-blue) 20%, transparent);
  box-shadow: inset 3px 0 0 var(--lumen-blue);
}

@keyframes lumen-header-in {
  from {
    opacity: 0;
    transform: perspective(900px) rotateX(-10deg) translateY(-10px);
  }
}

@keyframes lumen-card-in {
  from {
    opacity: 0;
    transform: perspective(700px) rotateX(38deg) translateY(18px);
  }
}

@media (prefers-reduced-motion: no-preference) {
  ::view-transition-new(root) {
    animation: lumen-reveal 520ms cubic-bezier(0.3, 0, 0.2, 1);
  }

  .lumen-theme-switch,
  .lumen-theme-switch::before,
  .lumen-theme-switch__disc,
  [data-testid="stSidebarNavLink"] {
    transition: background-color 160ms ease, box-shadow 260ms ease, color 160ms ease, transform 260ms ease;
  }

  .lumen-theme-switch:hover {
    transform: rotate(18deg);
  }

  [data-testid="stSidebarNavLink"]:hover {
    transform: translateX(3px);
  }

  .kai-page-header {
    transform-origin: top;
    animation: lumen-header-in 480ms cubic-bezier(0.2, 0.7, 0.2, 1) backwards;
  }

  /* Metric cards only. They cannot go fullscreen, so a transform is safe here. */
  [data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > .lumen-kpi-row-marker)
    + [data-testid="stLayoutWrapper"] [data-testid="stColumn"] {
    transform: perspective(800px) rotateX(var(--lumen-tilt-x, 0deg)) rotateY(var(--lumen-tilt-y, 0deg));
    transform-origin: center;
    transition: transform 180ms ease-out;
    animation: lumen-card-in 520ms cubic-bezier(0.2, 0.7, 0.2, 1) backwards;

    &:nth-child(2) { animation-delay: 70ms; }
    &:nth-child(3) { animation-delay: 140ms; }
    &:nth-child(4) { animation-delay: 210ms; }
  }

  .stButton button[kind="primary"] {
    background-image: linear-gradient(110deg, transparent 40%, rgba(255, 255, 255, 0.45) 50%, transparent 60%);
    background-position: 260% 0;
    background-repeat: no-repeat;
    background-size: 60% 100%;
  }

  .stButton button[kind="primary"]:hover {
    background-position: -160% 0;
    transition: background-position 600ms ease, background-color 120ms ease, transform 120ms ease;
  }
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


def _css_variable_block(tokens: DesignTokens, selector: str = ":root") -> str:
    """Render the custom properties of one theme."""

    declarations = "\n".join(
        f"  --kai-{name}: {value};" for name, value in css_custom_properties(tokens).items()
    )
    return f"{selector} {{\n{declarations}\n}}"


def build_stylesheet(tokens: DesignTokens = DESIGN_TOKENS) -> str:
    """Return the complete global stylesheet for the design tokens.

    Pure function: no Streamlit calls, so it can be unit tested directly.
    """

    dark = _css_variable_block(DARK_TOKENS, ':root[data-lumen-theme="dark"]')
    return f"{_css_variable_block(tokens)}\n{dark}\n{_BASE_STYLES.strip()}\n"


def inject_global_styles(tokens: DesignTokens = DESIGN_TOKENS) -> None:
    """Inject the Brand Kit stylesheet and the component class bridge.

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


def inject_effects() -> None:
    """Add the theme switch and the script that runs it, the 3D scenes, and the card tilt."""
    first_paint = ""
    if st.context.theme.type == "dark":
        # Applies only until the script marks the page, so a dark page never flashes light.
        colors = color_custom_properties(DARK_COLORS)
        first_paint = f"<style>:root:not([data-lumen-theme]){{{colors}}}</style>"
    script = "\n".join(path.read_text(encoding="utf-8") for path in (_SCENES_PATH, _EFFECTS_PATH))
    st.html(
        f'{first_paint}<button type="button" class="lumen-theme-switch" '
        'aria-label="Switch between light and dark" title="Switch between light and dark">'
        f'<span class="lumen-theme-switch__disc"></span></button><script>{script}</script>',
        unsafe_allow_javascript=True,
    )


def render_scene_html(scene: str) -> str:
    """Return a decorative 3D scene. ``assets/scenes.js`` draws it."""
    if scene not in SCENES:
        raise ValueError(f"Unknown scene {scene!r}. Expected one of: {', '.join(SCENES)}.")
    return f'<canvas class="kai-page-header__scene" data-scene="{scene}" aria-hidden="true"></canvas>'


@lru_cache(maxsize=2)
def _logo_data_uri(path: str, modified_ns: int) -> str:
    """Return a base64 PNG data URI for a static logo asset."""

    _ = modified_ns
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _brand_logo_markup(alt_text: str) -> str:
    """Return responsive primary/icon Lumen logo markup."""

    safe_alt = escape(alt_text)
    primary_src = _logo_data_uri(
        str(_PRIMARY_LOGO_PATH), _PRIMARY_LOGO_PATH.stat().st_mtime_ns
    )
    icon_src = _logo_data_uri(
        str(_ICON_LOGO_PATH), _ICON_LOGO_PATH.stat().st_mtime_ns
    )
    return (
        '<div class="kai-brand-logo">'
        f'<img class="kai-brand-logo__full" src="{primary_src}" alt="{safe_alt}">'
        f'<img class="kai-brand-logo__icon" src="{icon_src}" alt="{safe_alt}">'
        "</div>"
    )


def render_brand_logo_html(alt_text: str = "Lumen") -> str:
    """Return the compact brand logo bar for secondary pages."""

    return f'<div class="kai-page-brand">{_brand_logo_markup(alt_text)}</div>'


def render_brand_header_html(
    *,
    app_name: str = "Lumen",
    product_name: str = "Lumen Human Intelligence Engine",
    title: str = "Industrial operations, reviewed by people",
    subtitle: str = (
        "Human-aware industrial perception with reviewable evidence. "
        "Operators inspect candidate observations and record explicit review decisions."
    ),
    status_label: str = "Local review",
    version_label: str = f"v{__version__}",
) -> str:
    """Return the Lumen brand header markup."""

    return f"""<header class="kai-hero">
  <div class="kai-hero__identity">
    {_brand_logo_markup(app_name)}
    <div>
      <p class="kai-eyebrow">{escape(product_name)}</p>
      <p class="kai-title">{escape(title)}</p>
      <p class="kai-subtitle">{escape(subtitle)}</p>
    </div>
  </div>
  <div class="kai-hero__meta">
    <span class="kai-chip kai-chip--foundation"><span class="kai-chip__dot" aria-hidden="true"></span>{escape(status_label)}</span>
    <span class="kai-chip">{escape(version_label)}</span>
  </div>
</header>"""


def render_footer_html(
    *,
    identity: str = f"Lumen · v{__version__}",
    context_label: str = "Mode",
    context_value: str = "Local review",
) -> str:
    """Return the dashboard footer markup."""

    return f"""<footer class="kai-footer">
  <span class="kai-footer__item">{escape(identity)}</span>
  <span class="kai-footer__item">{escape(context_label)} <span class="kai-footer__value">{escape(context_value)}</span></span>
</footer>"""
