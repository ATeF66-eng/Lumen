"""Remember which language each account reads. Without a personal account it lasts as long as the page is open."""

from __future__ import annotations

import streamlit as st

from lumen.auth.context import AuthContext
from lumen.dashboard import preferences
from lumen.dashboard.i18n import Language

_KEY = "lumen_language"
_NAMES: dict[Language, str] = {"en": "English", "ar": "العربية"}
_VISIT = "_lumen_language_of_visit"


def chosen_language(context: AuthContext) -> Language:
    """Return the language of this account. A choice of somebody else in the same browser does not count."""
    if preferences.can_remember(context):
        return preferences.load(context).language or "en"
    return st.session_state.get(_VISIT, "en")


def render_language_choice(context: AuthContext) -> None:
    """Draw the choice. Both names are always in their own language, so everybody finds the way back."""
    now = chosen_language(context)

    def choose() -> None:
        language = st.session_state.get(widget) or now
        if preferences.can_remember(context):
            preferences.save(context, {"language": language})
        else:
            st.session_state[_VISIT] = language

    # The key holds the language, so the box never shows the choice of an account before this one.
    widget = f"{_KEY}_{now}"
    st.segmented_control(
        "Language", list(_NAMES), default=now, format_func=_NAMES.__getitem__, key=widget, on_change=choose, label_visibility="collapsed")


__all__ = ["chosen_language", "render_language_choice"]
