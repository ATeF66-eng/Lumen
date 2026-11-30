"""Centralized application configuration and design tokens."""

from __future__ import annotations

from kai_dashboard.config.settings import DEFAULT_SETTINGS, Settings, get_settings
from kai_dashboard.config.theme import DESIGN_TOKENS, DesignTokens

__all__ = [
    "DEFAULT_SETTINGS",
    "DESIGN_TOKENS",
    "DesignTokens",
    "Settings",
    "get_settings",
]
