"""Choose a period, look at its report, and save it. The page, the PDF, and the Excel file show the same snapshot."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.service import AuthenticationError, AuthError
from lumen.config import Settings, get_settings
from lumen.dashboard.auth import (
    current_dashboard_session_token,
    enforce_dashboard_auth,
    get_dashboard_auth_service,
)
from lumen.dashboard.components import data_table, panel
from lumen.dashboard.i18n import current_language, t, words_of
from lumen.dashboard.reports import ReportRefused, ReportRequest, check_report, make_report
from lumen.dashboard.runtime import load_repository
from lumen.reporting.export import export
from lumen.reporting.layout import arrange, plain_rows
from lumen.reporting.period import Period, custom, daily, monthly, shift, weekly
from lumen.reporting.snapshot import ReportSnapshot
from lumen.reporting.words import Language, word
from lumen.storage import Repository

logger = logging.getLogger(__name__)
_KEY = "report_"
_KINDS = {"daily": "Day", "shift": "Shift", "weekly": "Week", "monthly": "Month", "custom": "Custom"}
_LANGUAGES: dict[Language, str] = {"en": "English", "ar": "العربية"}
_OWN_SHIFT = "Other hours"


def _choose_period(settings: Settings) -> Period | None:
    """Ask for a period on the clock of the site."""
    zone = settings.site_timezone
    today = datetime.now(ZoneInfo(zone)).date()
    kind = st.segmented_control(
        "Period", list(_KINDS), default="daily", format_func=words_of(_KINDS), key=f"{_KEY}kind") or "daily"
    left, right = st.columns(2, gap="medium")
    if kind == "custom":
        with left:
            first = st.date_input("From", today - timedelta(days=1), key=f"{_KEY}from")
            from_time = st.time_input("From time", time(0, 0), key=f"{_KEY}from_time")
        with right:
            last = st.date_input("To", today, key=f"{_KEY}to")
            to_time = st.time_input("To time", time(0, 0), key=f"{_KEY}to_time")
        try:
            return custom(datetime.combine(first, from_time), datetime.combine(last, to_time), zone)
        except ValueError:
            st.error("The end must be after the start.")
            return None
    with left:
        day = st.date_input("Day" if kind in {"daily", "shift"} else "Any day in it", today - timedelta(days=1), key=f"{_KEY}day")
    if kind == "weekly":
        return weekly(day, zone, settings.site_week_starts)
    if kind == "monthly":
        return monthly(day, zone)
    if kind == "daily":
        return daily(day, zone)
    with right:
        names = [*settings.site_shifts, _OWN_SHIFT]
        name = st.selectbox("Shift", names, key=f"{_KEY}shift", format_func=lambda item: (
            f"{item} · {settings.site_shifts[item]}" if item in settings.site_shifts else t(item)))
        if name in settings.site_shifts:
            return shift(day, settings.site_shifts[name], zone, name)
        start = st.time_input("Starts", time(6, 0), key=f"{_KEY}shift_start")
        end = st.time_input("Ends", time(14, 0), key=f"{_KEY}shift_end")
    return shift(day, f"{start:%H:%M}-{end:%H:%M}", zone)


def make_file(
    kind: str, snapshot: ReportSnapshot, language: Language, context: AuthContext, token: str | None, repository: Repository,
) -> bytes:
    """Make a file in memory after checking the account as it is now, not as it was when the page was drawn."""
    if token is not None:
        service = get_dashboard_auth_service()
        if service is None:
            raise ReportRefused("no_right", "This account cannot be checked.")
        try:
            context = service.validate_session_token(token)
        except (AuthenticationError, AuthError) as exc:
            raise ReportRefused("no_right", "This account is signed out.") from exc
    elif get_settings().auth_startup_required:
        # Accounts were switched on after the page was opened.
        raise ReportRefused("no_right", "Sign in first.")
    check_report(context, repository, snapshot)
    return export(snapshot, "pdf" if kind == "pdf" else "xlsx", language)


def file_name(snapshot: ReportSnapshot, kind: str) -> str:
    """Name a file by its period only. Names of cameras and people do not belong into a download list."""
    start = snapshot.period.start_local
    return f"lumen-report-{snapshot.period.kind}-{start:%Y-%m-%d}{f'-{start:%H%M}' if snapshot.period.kind in {'shift', 'custom'} else ''}.{kind}"


def render_snapshot(snapshot: ReportSnapshot, language: Language) -> None:
    """Show a report on the page."""
    layout = arrange(snapshot, language)
    side = "rtl" if layout.rtl else "ltr"
    if layout.rtl:
        # Only this report is written from right to left. The page around it stays as it is.
        st.html(f"<style>.st-key-{_KEY}body_rtl {{ direction: rtl; }}"
                f".st-key-{_KEY}body_rtl * {{ text-align: right !important; }}</style>")
    with st.container(key=f"{_KEY}body_{side}"):
        st.markdown(f"**{layout.title}**")
        st.text("\n".join(f"{name}: {text}" for name, text in layout.head))
        for text in layout.warnings:
            st.warning(text)
        for table in (*layout.tables, layout.details):
            st.markdown(f"**{table.title}**")
            if table.rows:
                data_table(pd.DataFrame(plain_rows(table)), key=f"{_KEY}{side}_{table.key}", wrap=True, alt=table.title)
            elif table.headers and not table.notes:
                st.caption(word("none", language))
            for text in table.notes:
                st.caption(text)


def render_report_panel() -> None:
    """Show the panel. This is the only entry point for a page."""
    if get_settings().is_public_demo:
        return
    with panel(
        "Reports",
        eyebrow="Print or save",
        description=(
            "All observations of a shift, a day, a week, or a month, from every recording you may see. Files are made when you "
            "save them, and Lumen keeps no copy."
        ),
        key="report_panel",
    ):
        _panel()


@st.fragment
def _panel() -> None:
    settings, context, repository = get_settings(), enforce_dashboard_auth(), load_repository()
    period = _choose_period(settings)
    zone = settings.site_timezone
    st.caption(f"Times are on the clock of {zone}." + (
        " Set LUMEN_SITE_TIMEZONE to the clock of your site." if zone == "UTC" else ""))
    seen: set[str] = set()
    for run in repository.list_runs(limit=200):
        seen.add(run.manifest.camera_id)
    left, right = st.columns(2, gap="medium")
    with left:
        cameras = st.multiselect(
            "Cameras", sorted(seen), key=f"{_KEY}cameras", placeholder="All cameras you may see")
    with right:
        language = st.segmented_control(
            "Language of the report", list(_LANGUAGES), default=current_language(), format_func=words_of(_LANGUAGES),
            key=f"{_KEY}language") or "en"
    who = context.user_id or context.actor_label
    if st.button("Make report", type="primary", key=f"{_KEY}make", disabled=period is None, icon=":material/summarize:"):
        assert period is not None
        with st.spinner("Reading all recordings of the period…"):
            try:
                snapshot = make_report(
                    context, repository, ReportRequest(period=period, cameras=tuple(cameras) or None))
                st.session_state[f"{_KEY}snapshot"] = who, snapshot
            except ReportRefused as problem:
                st.error(str(problem))
    kept = st.session_state.get(f"{_KEY}snapshot")
    if kept is None:
        return
    owner, snapshot = kept
    try:
        if owner != who:
            raise ReportRefused("no_right", "This report belongs to another account.")
        check_report(context, repository, snapshot)
    except ReportRefused as problem:
        # Nothing of a report stays in the session of somebody who may not have it.
        del st.session_state[f"{_KEY}snapshot"]
        st.warning(f"The report was removed. {problem}")
        return
    token = current_dashboard_session_token()

    def build(kind: str) -> Callable[[], bytes]:
        return lambda: make_file(kind, snapshot, language, context, token, repository)

    first, second = st.columns(2, gap="medium")
    downloads: tuple[tuple[Any, str, str, str], ...] = (
        (first, "Save as PDF", "pdf", "application/pdf"),
        (second, "Save as Excel", "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))
    for column, label, kind, mime in downloads:
        with column:
            st.download_button(
                label, build(kind), file_name(snapshot, kind), mime, key=f"{_KEY}{kind}", width="stretch",
                on_click="ignore", icon=":material/download:")
    render_snapshot(snapshot, language)


__all__ = ["file_name", "make_file", "render_report_panel", "render_snapshot"]
