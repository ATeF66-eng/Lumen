"""Scheduled Reports page — read the reports that wait for you, and plan when new ones are made."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import (
    current_dashboard_session_token,
    enforce_dashboard_auth,
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import data_table, empty_state, panel, render_page_header
from lumen.dashboard.i18n import t, words_of
from lumen.dashboard.registry import TOOL_PAGES
from lumen.dashboard.report_panel import file_name, make_file, render_snapshot
from lumen.dashboard.report_schedules import (
    ReportSchedules,
    authorized_report_inbox,
    authorized_report_schedules,
)
from lumen.dashboard.reports import ReportRefused
from lumen.dashboard.runtime import load_repository
from lumen.reporting.schedule import Occurrence, Plan, Schedule

PAGE = next(page for page in TOOL_PAGES if page.slug == "scheduled-reports")
_KEY = "report_plan_"
_FLASH = f"{_KEY}flash"
_KINDS = {"shift": "After a shift", "daily": "Every day", "weekly": "Every week", "monthly": "Every month"}
_STATUS = {"active": "Running", "paused": "Paused", "disabled": "Ended"}
_STATES = {
    "waiting": "Waiting", "running": "Being made", "done": "Done", "failed": "Failed", "missed": "Missed",
    "cancelled": "Cancelled", "unknown": "Not known"}
_REASONS = {
    "": "", "worker_was_off": "The worker was off, and newer reports came first",
    "worker_stopped": "The worker stopped in the middle", "schedule_paused": "The schedule was paused",
    "schedule_ended": "The schedule ended", "recipient_removed": "This person or chat was removed",
    "owner_lost_right": "The person who planned it may not do that any more",
    "recipient_lost_right": "This person may not read reports any more", "no_camera_left": "No camera is left that this person may see",
    "cameras_changed": "The cameras of this person changed meanwhile", "camera_not_allowed": "This person may not see a camera any more",
    "no_right": "This person may not read reports any more", "source_deleted": "The observations were deleted",
    "could_not_be_made": "The report could not be made", "chat_not_allowed": "This chat is not allowed for reports any more",
    "no_bot": "Lumen has no Telegram bot", "chat_refused": "Telegram refused this chat", "not_reached": "Telegram could not be reached",
    "no_answer": "Telegram did not answer. The message may have arrived, so it is not sent again",
    "stopped_while_sending": "The worker stopped while sending. The message may have arrived, so it is not sent again"}
_LANGUAGES = {"en": "English", "ar": "العربية"}
_OWN_SHIFT = "Other hours"
_NEW = "New schedule"


def _schedules() -> ReportSchedules:
    """Check the account again for every action, not only when the page was drawn."""
    context = enforce_dashboard_auth()
    require_backend_permission(context, Permission.REPORTS_SCHEDULE)
    return authorized_report_schedules(context, get_dashboard_auth_service(), get_settings())


def _apply(action: str, change: Callable[[ReportSchedules], Schedule | None], done: str, target: str | None = None) -> None:
    """Do one change, record it, and show the result after the page is drawn again."""
    context = enforce_dashboard_auth()
    try:
        result = change(_schedules())
    except (PermissionError, ValueError, OSError) as exc:
        st.error(f"Not done: {exc}")
        return
    service = get_dashboard_auth_service()
    if service is not None and not service.read_only:
        service.record_audit_event(
            actor=context, action=action, outcome="success", target_type="report_schedule",
            target_id=result.schedule_id if result else target, fail_closed=False)
    if result is not None:
        # The box was already drawn, so its value can only change on the next run.
        st.session_state[f"{_KEY}next"] = result.schedule_id
    st.session_state[_FLASH] = done
    st.rerun()


def _clock(moment: datetime, zone: str) -> str:
    return f"{moment.astimezone(ZoneInfo(zone)):%a %Y-%m-%d %H:%M}"


def occurrence_rows(items: tuple[Occurrence, ...]) -> list[dict[str, str]]:
    """Return when each report is made and exactly what it is about."""
    return [{
        "Made on": _clock(item.due, item.period.timezone),
        "From": _clock(item.period.start, item.period.timezone), "Until": _clock(item.period.end, item.period.timezone),
        "Hours": f"{item.period.hours:g}",
    } for item in items]


# ---------- Inbox ----------


def _render_inbox(context: AuthContext) -> None:
    settings, repository = get_settings(), load_repository()
    with panel("Your reports", eyebrow="Inbox", key="report_inbox", description=(
            "Only you see them. They disappear on the day shown, or earlier if their observations are deleted or your cameras change.")):
        if context.user_id is None:
            st.info("An inbox needs a personal account. Sign in with your own name.")
            return
        entries = {item.report_id: item for item in authorized_report_inbox(context, repository, settings).entries()}
        if not entries:
            empty_state("No reports", "Reports appear here when a schedule has made them for you.")
            return
        zone = settings.site_timezone
        chosen = st.selectbox(
            "Report", list(entries), key=f"{_KEY}open", index=None, placeholder=f"Choose one of {len(entries)}",
            format_func=lambda item: (
                f"{entries[item].name} · made {_clock(entries[item].created, zone)} · until {_clock(entries[item].expires, zone)[4:14]}"))
        if chosen is None:
            return
        entry = entries[chosen]
        try:
            snapshot = authorized_report_inbox(context, repository, settings).open(chosen)
        except PermissionError as problem:
            st.warning(f"The report was removed. {problem}")
            return
        token = current_dashboard_session_token()

        def build(kind: str) -> Callable[[], bytes]:
            def make() -> bytes:
                # It may have expired or changed since the page was drawn.
                service = get_dashboard_auth_service()
                if token is None or service is None:
                    raise ReportRefused("no_right", "Sign in first.")
                account = service.validate_session_token(token)
                fresh = authorized_report_inbox(account, repository, settings).open(chosen)
                return make_file(kind, fresh, entry.language, account, token, repository)

            return make

        for column, label, kind, mime in zip(
                st.columns(2, gap="medium"), ("Save as PDF", "Save as Excel"), ("pdf", "xlsx"),
                ("application/pdf", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"), strict=True):
            with column:
                st.download_button(
                    label, build(kind), file_name(snapshot, kind), mime, key=f"{_KEY}{kind}_{chosen}", width="stretch",
                    on_click="ignore", icon=":material/download:")
        render_snapshot(snapshot, entry.language)


# ---------- Schedules ----------


def _form(schedules: ReportSchedules, old: Schedule | None) -> Plan | None:
    """Ask for everything. The keys hold the revision, so nobody edits an older one by accident."""
    settings = get_settings()
    key = f"{_KEY}{old.schedule_id}_{old.revision}_" if old else f"{_KEY}new_"
    left, right = st.columns(2, gap="medium")
    with left:
        name = st.text_input("Name", old.name if old else "", max_chars=80, key=f"{key}name", placeholder="Night shift, welding")
        kind = st.selectbox(
            "When", list(_KINDS), index=list(_KINDS).index(old.kind) if old else 1, format_func=words_of(_KINDS), key=f"{key}kind")
        hours, shift_name = None, ""
        if kind == "shift":
            shifts = dict(settings.site_shifts)
            if old and old.shift_hours and shifts.get(old.shift_name) != old.shift_hours:
                shifts[old.shift_name or f"Now: {old.shift_hours}"] = old.shift_hours
            names = [*shifts, _OWN_SHIFT]
            current = next((item for item in shifts if old and shifts[item] == old.shift_hours), names[0])
            picked = st.selectbox("Shift", names, index=names.index(current), key=f"{key}shift", format_func=lambda item: (
                f"{item} · {shifts[item]}" if item in shifts else t(item)))
            if picked in shifts:
                hours, shift_name = shifts[picked], "" if picked.startswith("Now: ") else picked
            else:
                first = st.time_input("Starts", time(6, 0), key=f"{key}start")
                last = st.time_input("Ends", time(14, 0), key=f"{key}end")
                hours = f"{first:%H:%M}-{last:%H:%M}"
        grace = st.number_input(
            "Minutes to wait for reviews", 0, 4320, old.grace_minutes if old else 120, step=30, key=f"{key}grace",
            help="The report is made this long after the period ended, and knows the decisions until then.")
        catch_up = st.number_input(
            "After a break, make up for", 1, 7, old.catch_up if old else 1, key=f"{key}catch",
            help="If the worker was off, this many of the newest reports are still made. The older ones are noted as missed.")
    with right:
        readers = {item.user_id: item.name for item in schedules.readers()}
        known = [item for item in (old.recipients if old else tuple(readers)[:1] if len(readers) == 1 else ()) if item in readers]
        people = st.multiselect(
            "For", list(readers), default=known, format_func=readers.__getitem__, key=f"{key}people",
            help="Everybody gets a report in their own inbox, with only their own cameras.")
        seen = {run.manifest.camera_id for run in load_repository().list_runs(limit=200)} | set(old.cameras or () if old else ())
        cameras = st.multiselect(
            "Cameras", sorted(seen), default=list(old.cameras or ()) if old else [], key=f"{key}cameras",
            placeholder="All cameras the reader may see")
        language = st.segmented_control(
            "Language of the report", list(_LANGUAGES), default=old.language if old else "en",
            format_func=words_of(_LANGUAGES), key=f"{key}language") or "en"
        keep = st.number_input("Days until a report disappears", 1, 90, old.keep_days if old else 14, key=f"{key}keep")
        chats = schedules.chats()
        chat = st.selectbox(
            "Telegram notice", [None, *chats], index=1 + chats.index(old.notify) if old and old.notify in chats else 0,
            format_func=lambda item: item or t("No notice"), key=f"{key}chat", disabled=not chats,
            help="Only says that a report is ready. An administrator allows chats with LUMEN_REPORT_NOTICE_CHATS; "
                 "the chat for alerts is never used.")
    if not name.strip() or not people:
        st.caption("Give it a name and choose who gets it.")
        return None
    try:
        return Plan(
            name=name.strip(), kind=kind, timezone=settings.site_timezone, shift_hours=hours, shift_name=shift_name,
            week_starts=settings.site_week_starts, grace_minutes=int(grace), catch_up=int(catch_up), cameras=tuple(cameras) or None,
            recipients=tuple(people), language=language, notify=chat, keep_days=int(keep))
    except ValueError:
        st.error("These settings do not fit together.")
        return None


def _render_history(schedules: ReportSchedules, schedule: Schedule) -> None:
    jobs = schedules.jobs(schedule.schedule_id)
    if not jobs:
        st.caption("Nothing was made yet.")
        return
    names = {item.user_id: item.name for item in schedules.readers()}
    data_table(pd.DataFrame([{
        "Period from": _clock(job.period.start, job.period.timezone),
        "For": names.get(job.destination, t("A former reader")) if job.kind == "inbox" else f"Telegram: {job.destination}",
        "State": _STATES[job.state], "Attempts": job.attempts, "Why": _REASONS.get(job.reason, "Another reason"),
        "Finished": _clock(job.finished, job.period.timezone) if job.finished else "–",
    } for job in jobs]), key=f"{_KEY}history", wrap=True, alt="What the worker did")
    failed = {job.key: job for job in jobs if job.state == "failed"}
    if failed and schedule.status == "active":
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        with left:
            key = st.selectbox("Failed", list(failed), key=f"{_KEY}failed", format_func=lambda item: (
                f"{_clock(failed[item].period.start, failed[item].period.timezone)} · "
                f"{names.get(failed[item].destination, failed[item].destination if failed[item].kind == 'notice' else t('A former reader'))}"))
        with right:
            if st.button("Try again", key=f"{_KEY}retry", width="stretch"):
                _apply("report_schedule.retried", lambda mine: mine.retry(schedule.schedule_id, key),
                       "The worker tries again on its next round.", schedule.schedule_id)


def _render_schedules() -> None:
    with panel("Schedules", eyebrow="Plan", key="report_schedules", description=(
            "A schedule makes reports by itself, in a separate program. Everybody gets them in their own inbox.")):
        settings = get_settings()
        if not settings.report_schedules:
            st.info(
                "Schedules are saved but nothing is made, because they are switched off. Set LUMEN_REPORT_SCHEDULES=true, restart "
                "Lumen, and keep `lumen report-worker` running.")
        try:
            schedules = _schedules()
        except PermissionError as problem:
            st.info(str(problem))
            return
        known = {item.schedule_id: item for item in schedules.list()}
        chosen_next = st.session_state.pop(f"{_KEY}next", None)
        if chosen_next in known:
            st.session_state[f"{_KEY}which"] = chosen_next
        elif st.session_state.get(f"{_KEY}which", _NEW) not in {_NEW, *known}:
            st.session_state[f"{_KEY}which"] = _NEW
        chosen = st.selectbox("Schedule", [_NEW, *known], key=f"{_KEY}which", format_func=lambda item: (
            f"{known[item].name} · {t(_KINDS[known[item].kind])} · {t(_STATUS[known[item].status])}" if item in known else t(item)))
        old = known.get(chosen)
        if old is not None and old.status == "disabled":
            st.caption("This schedule has ended.")
            _render_history(schedules, old)
            return
        plan = _form(schedules, old)
        if plan is not None:
            st.markdown("**The next reports**")
            data_table(pd.DataFrame(occurrence_rows(schedules.preview(plan))), key=f"{_KEY}next_reports", alt="The next reports")
            st.caption(f"On the clock of {plan.timezone}." + (" It is paused, so nothing is made." if old and old.status == "paused" else ""))
        label = "Save changes" if old else "Create schedule"
        if st.button(label, type="primary", disabled=plan is None, key=f"{_KEY}save", icon=":material/save:"):
            assert plan is not None
            if old:
                _apply("report_schedule.changed", lambda mine: mine.change(old.schedule_id, old.revision, plan), "Saved.")
            else:
                _apply("report_schedule.created", lambda mine: mine.create(plan), "Schedule created.")
        if old is None:
            return
        left, right = st.columns(2, gap="medium")
        with left:
            if old.status == "active":
                if st.button("Pause", key=f"{_KEY}pause", width="stretch", icon=":material/pause:"):
                    _apply("report_schedule.paused", lambda mine: mine.set_status(old.schedule_id, old.revision, "paused"),
                           "Paused. Reports that fall into the pause are not made later.")
            elif st.button("Resume", key=f"{_KEY}resume", width="stretch", icon=":material/play_arrow:"):
                _apply("report_schedule.resumed", lambda mine: mine.set_status(old.schedule_id, old.revision, "active"),
                       "Running again, from now on.")
        with right, st.popover("End schedule", width="stretch"):
            st.write("No more reports are made. Reports in inboxes stay until their day.")
            if st.button("End it", key=f"{_KEY}end"):
                _apply("report_schedule.ended", lambda mine: mine.set_status(old.schedule_id, old.revision, "disabled"), "Ended.")
        st.markdown("**What was made**")
        _render_history(schedules, old)


def render() -> None:
    """Render the page, or explain why it is not available."""
    context = require_dashboard_access(Permission.EVENTS_READ, allow_public_demo=True)
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="surface")
    if get_settings().is_public_demo:
        empty_state("Not in the public demo", "Scheduled reports need the accounts and recordings of a site.")
        return
    if flash := st.session_state.pop(_FLASH, None):
        st.success(flash)
    _render_inbox(context)
    if context.can(Permission.REPORTS_SCHEDULE):
        _render_schedules()


if __name__ == "__main__":
    render()
