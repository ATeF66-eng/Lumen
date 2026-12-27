"""Demo Mode Alert Center page (D2) — clock-driven candidate feed and clip review."""

from __future__ import annotations

import html

import streamlit as st

import lumen.demo.notifications as demo_notifications
from lumen.auth.audit import add_security_audit_in_session
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import (
    current_auth_context,
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import (
    KpiCard,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
    status_indicator,
)
from lumen.dashboard.data import (
    REVIEW_STATUS_LABELS,
    REVIEW_STATUS_TONES,
    RunSource,
    artifact_path,
    event_display_title,
    format_confidence,
    run_source,
)
from lumen.dashboard.demo_data import (
    DEFAULT_DEMO_SESSION_PATH,
    DemoTimelineEvent,
    events_up_to_clock,
    format_demo_clock,
    load_demo_wall_tiles,
    newly_triggered_events,
    wall_source,
)
from lumen.dashboard.evidence_media import render_evidence_media
from lumen.dashboard.i18n import own, t, words_of
from lumen.dashboard.registry import DEMO_PAGES
from lumen.dashboard.runtime import load_repository
from lumen.demo.notifications import (
    ConsoleNotificationBackend,
    FileFeedNotificationBackend,
    NotificationDispatcher,
    TelegramNotificationBackend,
    build_phone_preview_html,
    read_notification_feed,
)
from lumen.demo.public import PUBLIC_DEMO_LABEL
from lumen.demo.templates import format_alert_message
from lumen.schemas import ReviewStatus
from lumen.storage import Repository, StoredRun

PAGE = next(page for page in DEMO_PAGES if page.slug == "demo-alert-center")

_CLOCK_KEY = "demo_alert_clock_s"
_SEEN_KEY = "demo_alert_seen_ids"
_SELECTED_KEY = "demo_alert_selected_id"
_FLASH_KEY = "demo_alert_flash"

_SEVERITY_TONES = {
    "high": "critical",
    "medium": "warning",
    "low": "info",
}

_SEVERITY_LABELS = {
    "high": "HIGH",
    "medium": "MEDIUM",
    "low": "LOW",
}


def _render_bilingual_preview(item: DemoTimelineEvent, language_choice: str) -> None:
    if language_choice in ("en", "both"):
        msg_en = format_alert_message(
            item.event,
            display_name=item.display_name,
            area=item.area,
            language="en",
        )
        st.html(
            f"""
            <div style="padding:10px 12px;border-radius:10px;border:1px solid var(--lumen-line);background:var(--lumen-bg);margin-bottom:6px;">
              <div style="font-weight:800;font-size:13.5px;color:var(--lumen-ink);">{html.escape(msg_en.title)}</div>
              <div style="font-size:12.5px;color:var(--lumen-ink);margin-top:3px;">{html.escape(msg_en.body)}</div>
              <div style="font-size:11.5px;color:var(--lumen-amber-ink);font-weight:700;margin-top:4px;">{html.escape(msg_en.disclaimer)} · {html.escape(msg_en.timestamp_label)}</div>
            </div>
            """
        )
    if language_choice in ("ar", "both"):
        msg_ar = format_alert_message(
            item.event,
            display_name=item.display_name,
            area=item.area,
            language="ar",
        )
        st.html(
            f"""
            <div dir="rtl" lang="ar" style="padding:10px 12px;border-radius:10px;border:1px solid var(--lumen-line);background:var(--lumen-sky-soft);margin-bottom:6px;text-align:right;">
              <div style="font-weight:800;font-size:14px;color:var(--lumen-ink);">{html.escape(msg_ar.title)}</div>
              <div style="font-size:13px;color:var(--lumen-ink);margin-top:3px;">{html.escape(msg_ar.body)}</div>
              <div style="font-size:11.5px;color:var(--lumen-amber-ink);font-weight:700;margin-top:4px;">{html.escape(msg_ar.disclaimer)} · {html.escape(msg_ar.timestamp_label)}</div>
            </div>
            """
        )


def _render_evidence_and_review(
    repository: Repository,
    item: DemoTimelineEvent,
    run_by_id: dict[str, StoredRun],
    language_choice: str,
) -> None:
    event = item.event
    run = run_by_id.get(event.run_id)
    public_demo = get_settings().is_public_demo
    with panel(
        f"{item.display_name} · {event_display_title(event.event_type)}",
        eyebrow="Candidate inspection & review",
        description=(
            f"At +{item.clock_start_s:.1f} s on the replay clock. Evidence awaits human assessment."
        ),
        key="demo_alert_detail_panel",
    ):
        status_indicator(
            f"{_SEVERITY_LABELS[item.severity]} · {REVIEW_STATUS_LABELS[event.review_status]}",
            tone=REVIEW_STATUS_TONES[event.review_status],
        )
        if run is not None:
            st.caption(run_source(run).value)
        st.caption(
            f"Area: {item.area} · Track: {event.track_id if event.track_id is not None else 'n/a'} · "
            f"Zone: {event.zone_id or 'n/a'} · Confidence: {format_confidence(event.confidence)}"
        )

        _render_bilingual_preview(item, language_choice)

        clip_record = repository.get_clip(event.event_id)
        clip_path = repository.resolve_clip_path(clip_record) if clip_record is not None else None
        if clip_path is None and run is not None:
            clip_path = artifact_path(run, event.evidence.clip_path)

        if clip_path is not None:
            render_evidence_media(clip_path, alt=f"Head-blurred evidence clip for {event.event_id}")
            st.caption("Head blur applied by default.")
        else:
            empty_state(
                "No evidence clip on disk",
                "This event candidate does not have an MP4 clip in the local run directory.",
                tone="warning",
            )

        if run is not None and event.evidence.keyframe_paths:
            keyframes = [
                path
                for path in (artifact_path(run, rel) for rel in event.evidence.keyframe_paths)
                if path is not None
            ]
            if keyframes:
                cols = st.columns(min(3, len(keyframes)))
                for idx, kf in enumerate(keyframes):
                    with cols[idx % len(cols)]:
                        render_evidence_media(kf, alt=f"Keyframe for {event.event_id}")

        st.markdown("**Rule explanation**")
        st.write(event.explanation)

        if public_demo:
            st.info(
                f"{PUBLIC_DEMO_LABEL}. Candidate review controls are disabled in this "
                "demonstration instance.",
                icon=":material/lock:",
            )
            st.markdown("**Recorded review note**")
            st.write(own(event.review_note) if event.review_note else "No human review note is recorded for this candidate.")
            if event.reviewed_at is not None:
                st.caption(
                    "Reviewed at "
                    f"{event.reviewed_at.strftime('%Y-%m-%d %H:%M:%S UTC')}"
                )
            return

        auth_ctx = current_auth_context() or require_dashboard_access(Permission.EVENTS_READ)
        if not auth_ctx.can(Permission.EVENTS_REVIEW):
            st.info(
                f"Read-only access (role `{auth_ctx.role.value}`). "
                "Recording review decisions requires Operator, Engineer, or Admin.",
                icon=":material/lock:",
            )
            st.markdown("**Recorded review note**")
            st.write(own(event.review_note) if event.review_note else "No human review note is recorded for this candidate.")
            return

        note = st.text_area(
            "Reviewer rationale (required)",
            key=f"demo_alert_note_{event.event_id}_{event.review_status.value}",
            placeholder="Record brief human observation before submitting.",
        )
        btn_cols = st.columns(3)
        actions = (
            (btn_cols[0], "Confirm", ReviewStatus.CONFIRMED, "demo_review_confirmed", "primary"),
            (btn_cols[1], "Dismiss", ReviewStatus.DISMISSED, "demo_review_dismissed", "secondary"),
            (btn_cols[2], "Uncertain", ReviewStatus.UNCERTAIN, "demo_review_uncertain", "secondary"),
        )
        for col, label, target_status, button_key, button_type in actions:
            with col:
                if st.button(
                    label,
                    key=button_key,
                    type=button_type,
                    width="stretch",
                ):
                    if not note.strip():
                        st.error("Enter a brief human review rationale before submitting.")
                        continue
                    try:
                        require_backend_permission(auth_ctx, Permission.EVENTS_REVIEW)
                        auth_service = (
                            get_dashboard_auth_service() if auth_ctx.is_authenticated else None
                        )
                        shared_db = (
                            auth_service is not None
                            and auth_service._database.engine is repository.database.engine
                        )

                        def _demo_review_audit_hook(
                            session: object, *, review_val: str = target_status.value
                        ) -> None:
                            add_security_audit_in_session(
                                session,  # type: ignore[arg-type]
                                actor_user_id=auth_ctx.user_id,
                                actor_label=auth_ctx.actor_label,
                                action="event.reviewed",
                                outcome="success",
                                target_type="event",
                                target_id=event.event_id,
                                request_id=auth_ctx.request_id,
                                source_ip=auth_ctx.source_ip,
                                metadata={"review_status": review_val},
                            )

                        repository.review_event(
                            event.event_id,
                            target_status,
                            note=note.strip(),
                            actor=auth_ctx.actor_label,
                            session_hook=_demo_review_audit_hook if shared_db else None,
                        )
                        if (
                            auth_ctx.is_authenticated
                            and not shared_db
                            and auth_service is not None
                            and not auth_service.read_only
                        ):
                            auth_service.record_audit_event(
                                actor=auth_ctx,
                                action="event.reviewed",
                                outcome="success",
                                target_type="event",
                                target_id=event.event_id,
                                metadata={"review_status": target_status.value},
                                fail_closed=False,
                            )
                    except Exception as exc:
                        st.error(f"Review failed: {exc}")
                    else:
                        st.session_state[_FLASH_KEY] = (
                            f"Candidate {event.event_id} marked {target_status.value}."
                        )
                        st.rerun()


def _render_notification_preview(
    item: DemoTimelineEvent,
    language_choice: str,
) -> None:
    preview_lang = "ar" if language_choice == "ar" else "en"
    if get_settings().is_public_demo:
        preview_msg = format_alert_message(
            item.event,
            display_name=item.display_name,
            area=item.area,
            language=preview_lang,
        )
        with panel(
            "Notification preview",
            eyebrow="SIMULATED / DEMO REPLAY · Dispatch disabled",
            description=(
                "Phone-style rendering only. File-feed writes, Telegram/network dispatch, "
                "and backend selection are disabled in the public demonstration."
            ),
            key="demo_notification_preview_panel",
        ):
            st.info(
                f"{PUBLIC_DEMO_LABEL}. No notification is sent or written to disk.",
                icon=":material/notifications_off:",
            )
            st.html(build_phone_preview_html(preview_msg, simulated=True, feed_entries=[]))
        return

    auth_ctx = current_auth_context() or require_dashboard_access(Permission.EVENTS_READ)
    if not auth_ctx.can(Permission.NOTIFICATIONS_DISPATCH):
        preview_msg = format_alert_message(
            item.event,
            display_name=item.display_name,
            area=item.area,
            language=preview_lang,
        )
        with panel(
            "Notification preview",
            eyebrow="SIMULATED / DEMO REPLAY · Read-only",
            description="Notification dispatch requires Operator, Engineer, or Admin.",
            key="demo_notification_preview_panel",
        ):
            st.info(
                f"Read-only access (role `{auth_ctx.role.value}`). Notification dispatch is disabled.",
                icon=":material/lock:",
            )
            st.html(build_phone_preview_html(preview_msg, simulated=True, feed_entries=[]))
        return

    with panel(
        "Notification preview & dispatch channels",
        eyebrow="SIMULATED / DEMO REPLAY · Channel preview",
        description=(
            "Phone-style rendering of bilingual candidate notifications. "
            "Telegram dispatch stays OFF by default unless explicitly enabled with env credentials."
        ),
        key="demo_notification_preview_panel",
    ):
        left, right = st.columns([1.0, 1.05], gap="large")
        with left:
            lang_override = st.radio(
                "Preview language",
                options=["en", "ar"],
                index=0 if preview_lang == "en" else 1,
                format_func=lambda code: t("English" if code == "en" else "Arabic (RTL)"),
                horizontal=True,
                key="demo_notify_preview_lang",
            )
            preview_msg = format_alert_message(
                item.event,
                display_name=item.display_name,
                area=item.area,
                language="ar" if lang_override == "ar" else "en",
            )
            use_console = st.checkbox(
                "Console backend",
                value=True,
                key="demo_notify_console",
            )
            use_file_feed = st.checkbox(
                "In-dashboard file feed (`notifications_feed.jsonl`)",
                value=True,
                key="demo_notify_file_feed",
            )
            use_telegram = st.checkbox(
                "Telegram Bot API (OFF by default — env token)",
                value=False,
                key="demo_notify_telegram",
            )
            tg_backend = TelegramNotificationBackend(enabled=use_telegram)
            if use_telegram and not tg_backend.configured:
                st.caption(
                    "Telegram env vars unset (`LUMEN_TELEGRAM_BOT_TOKEN`, `LUMEN_TELEGRAM_CHAT_ID`); "
                    "dispatch will safely skip."
                )

            if st.button(
                "Dispatch notification preview",
                key="demo_notify_dispatch_btn",
                width="stretch",
            ):
                require_backend_permission(auth_ctx, Permission.NOTIFICATIONS_DISPATCH)
                dispatcher = NotificationDispatcher(
                    [
                        ConsoleNotificationBackend(enabled=use_console),
                        FileFeedNotificationBackend(
                            demo_notifications.DEFAULT_NOTIFICATION_FEED_PATH,
                            enabled=use_file_feed,
                        ),
                        tg_backend,
                    ]
                )
                results = dispatcher.dispatch(preview_msg, simulated=True)
                st.session_state["demo_notify_last_results"] = [
                    f"{res.backend}: {res.status} ({res.detail})" for res in results
                ]

            last_results = st.session_state.get("demo_notify_last_results")
            if last_results:
                for line in last_results:
                    st.caption(line)

        with right:
            feed_entries = read_notification_feed(
                demo_notifications.DEFAULT_NOTIFICATION_FEED_PATH,
                limit=5,
            )
            st.html(
                build_phone_preview_html(
                    preview_msg,
                    simulated=True,
                    feed_entries=feed_entries,
                )
            )


def render() -> None:
    """Render the Demo Mode Alert Center page."""
    require_dashboard_access(Permission.EVENTS_READ)
    repository = load_repository()
    settings = get_settings()
    public_demo = settings.is_public_demo
    session_path = (
        settings.public_demo_session_path
        if public_demo
        else DEFAULT_DEMO_SESSION_PATH
    )

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "SIMULATED / DEMO REPLAY · READ-ONLY"
            if public_demo
            else "SIMULATED / DEMO REPLAY"
        ),
        status_tone="warning",
        notice=(
            (
                "PUBLIC DEMONSTRATION: candidate events are synthetic and read-only. "
                "No review, notification, or network dispatch is accepted."
            )
            if public_demo
            else (
                "DEMO REPLAY: candidate events pop up as the demo clock reaches their timestamp. "
                "Alerts stay candidates for human review (Confirm / Dismiss / Uncertain)."
            )
        ),
        show_logo=True,
        scene="bell",
    )

    flash = st.session_state.pop(_FLASH_KEY, None)
    if flash and not public_demo:
        st.success(flash, icon=":material/check_circle:")

    session, tiles = load_demo_wall_tiles(
        repository,
        session_path=session_path,
        max_tiles=6,
        allow_repository_fallback=not public_demo,
    )
    if not tiles:
        render_standard_section(
            "Candidate alert stream",
            "No runs loaded for Alert Center replay.",
            empty_title="No replay scenarios available",
            empty_message=(
                "Candidate alerts appear here when a replay scenario is available."
            ),
            empty_tone="info",
            eyebrow="Alert stream",
            key="demo_alert_center_empty",
        )
        return

    if {wall_source(tile) for tile in tiles if tile.events} == {RunSource.ILLUSTRATIVE}:
        st.caption("The candidates in this replay come from an illustrative workflow scenario.")

    max_clock = (
        session.loop_duration_s
        if session is not None
        else max(tile.offset_s + tile.loop_length_s for tile in tiles)
    )
    max_clock = max(1.0, float(max_clock))
    if _CLOCK_KEY not in st.session_state:
        st.session_state[_CLOCK_KEY] = 0.0
    if _SEEN_KEY not in st.session_state:
        st.session_state[_SEEN_KEY] = set()

    clock_cols = st.columns([2.2, 0.8, 0.8, 0.9])
    with clock_cols[1]:
        if st.button("Step +2s", key="demo_alert_step_btn", width="stretch"):
            st.session_state[_CLOCK_KEY] = min(
                max_clock, float(st.session_state[_CLOCK_KEY]) + 2.0
            )
    with clock_cols[2]:
        if st.button("Reset 0s", key="demo_alert_reset_btn", width="stretch"):
            st.session_state[_CLOCK_KEY] = 0.0
            st.session_state[_SEEN_KEY] = set()
    with clock_cols[3]:
        if st.button("End of loop", key="demo_alert_end_btn", width="stretch"):
            st.session_state[_CLOCK_KEY] = max_clock
    with clock_cols[0]:
        clock_s = float(
            st.slider(
                "Shared demo clock (seconds)",
                min_value=0.0,
                max_value=max_clock,
                step=0.5,
                key=_CLOCK_KEY,
            )
        )

    seen_ids: set[str] = st.session_state[_SEEN_KEY]
    newly_triggered = newly_triggered_events(tiles, seen_event_ids=seen_ids, clock_s=clock_s)
    for item in newly_triggered:
        seen_ids.add(item.event.event_id)
        if clock_s > 0.0:
            st.toast(
                f"[{_SEVERITY_LABELS[item.severity]}] {item.display_name}: "
                f"{event_display_title(item.event.event_type)} (candidate for review)",
                icon=":material/notifications_active:",
            )

    active_events = events_up_to_clock(tiles, clock_s)
    total_events = sum(len(tile.events) for tile in tiles)
    high_count = sum(1 for item in active_events if item.severity == "high")
    pending_count = sum(
        1 for item in active_events if item.event.review_status is ReviewStatus.PENDING
    )

    kpi_row(
        (
            KpiCard(
                "Shared demo clock",
                value=f"+{clock_s:.1f}s / {max_clock:.1f}s",
                context=format_demo_clock(session, clock_s),
                tone="warning",
                tone_label="SIMULATED / DEMO REPLAY",
            ),
            KpiCard(
                "Triggered candidates",
                value=len(active_events),
                context=f"From {total_events} candidates across {len({tile.camera_id for tile in tiles})} sources.",
            ),
            KpiCard(
                "High severity",
                value=high_count,
                context="Restricted zone entry candidates.",
                tone="critical" if high_count > 0 else "success",
                tone_label="Restricted" if high_count > 0 else "None",
            ),
            KpiCard(
                "Pending review",
                value=pending_count,
                context="Awaiting operator decision.",
                tone="warning" if pending_count > 0 else "success",
                tone_label="Needs review" if pending_count > 0 else "Queue clear",
            ),
        ),
        key_prefix="demo_alert_kpi",
    )

    filter_cols = st.columns(3)
    with filter_cols[0]:
        severity_filter = st.selectbox(
            "Severity",
            options=["all", "high", "medium", "low"],
            format_func=t,
            key="demo_alert_severity_filter",
        )
    with filter_cols[1]:
        review_filter = st.selectbox(
            "Review status",
            options=["all", "pending", "confirmed", "dismissed", "uncertain"],
            format_func=t,
            key="demo_alert_status_filter",
        )
    with filter_cols[2]:
        language_choice = st.selectbox(
            "Message template language",
            options=["both", "en", "ar"],
            format_func=words_of({
                "both": "English + Arabic (RTL)",
                "en": "English only",
                "ar": "Arabic only (RTL)",
            }),
            key="demo_alert_language",
        )

    filtered = [
        item
        for item in active_events
        if (severity_filter == "all" or item.severity == severity_filter)
        and (review_filter == "all" or item.event.review_status.value == review_filter)
    ]

    if not filtered:
        empty_state(
            "No alerts at this clock time / filter",
            "Scrub the demo clock forward (`Step +2s` or `End of loop`) or adjust filters.",
            tone="info",
        )
        return

    filtered_ids = [item.event.event_id for item in filtered]
    if st.session_state.get(_SELECTED_KEY) not in filtered_ids:
        st.session_state[_SELECTED_KEY] = filtered_ids[0]

    feed_col, detail_col = st.columns([1.0, 1.2], gap="large")
    with (
        feed_col,
        panel(
            f"Candidate feed ({len(filtered)})",
            eyebrow="Clock-triggered observations",
            description="Select any candidate card to open its head-blurred clip and review.",
            key="demo_alert_feed_panel",
        ),
    ):
        for item in filtered:
            ev = item.event
            is_selected = ev.event_id == st.session_state.get(_SELECTED_KEY)
            status_indicator(
                (
                    f"{_SEVERITY_LABELS[item.severity]} · {item.display_name} · "
                    f"+{item.clock_start_s:.1f} s · {REVIEW_STATUS_LABELS[ev.review_status]}"
                ),
                tone=_SEVERITY_TONES[item.severity],
            )
            msg = format_alert_message(
                ev,
                display_name=item.display_name,
                area=item.area,
                language="ar" if language_choice == "ar" else "en",
            )
            st.caption(f"{msg.title} — {msg.disclaimer}")
            btn_label = "Selected for review" if is_selected else "Inspect clip & review"
            if st.button(
                btn_label,
                key=f"demo_alert_pick_{ev.event_id}",
                disabled=is_selected,
                width="stretch",
            ):
                st.session_state[_SELECTED_KEY] = ev.event_id
                st.rerun()
            st.divider()

    selected_item = next(
        item for item in filtered if item.event.event_id == st.session_state[_SELECTED_KEY]
    )
    run_by_id = {tile.run_id: tile.stored_run for tile in tiles}
    with detail_col:
        _render_evidence_and_review(repository, selected_item, run_by_id, language_choice)

    _render_notification_preview(selected_item, language_choice)


if __name__ == "__main__":
    render()
