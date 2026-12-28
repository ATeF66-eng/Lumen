"""Events & Review page — real candidate queue, evidence, review workflow, and audit log."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from lumen.auth.audit import add_security_audit_in_session
from lumen.auth.rbac import Permission, Role
from lumen.auth.redaction import (
    RESTRICTED_WORKER_IDENTITY_MESSAGE,
    WORKER_AUDIT_ACTIONS,
    is_worker_audit_entry,
    redact_audit_for_context,
)
from lumen.config import get_settings
from lumen.dashboard.auth import (
    current_auth_context,
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    status_indicator,
)
from lumen.dashboard.data import (
    OVERVIEW_REVIEW_TARGET_KEY,
    REVIEW_STATUS_LABELS,
    REVIEW_STATUS_TONES,
    RunLocationNames,
    RunSource,
    artifact_path,
    event_display_title,
    event_location_label,
    event_observation_summary,
    format_confidence,
    format_wall_clock,
    observation_row,
    review_counts,
    run_location_names,
    run_source,
    run_source_notice,
)
from lumen.dashboard.evidence_media import render_evidence_media
from lumen.dashboard.illustrations import illustration
from lumen.dashboard.registry import PAGES
from lumen.dashboard.review_reasons import (
    REASON_LABELS,
    REASON_REQUIRED,
    dismissal_reason_select,
    note_with_reason,
)
from lumen.dashboard.runtime import (
    load_repository,
    render_run_selector,
    set_run_selection,
)
from lumen.schemas import Event, EventType, ReviewStatus
from lumen.storage import EventFilter, Repository, StorageError, StoredRun
from lumen.storage.repository import REVIEW_NOTE_MAX_LENGTH, EventCursor

PAGE = next(page for page in PAGES if page.slug == "events-review")

_FLASH_KEY = "events_review_flash"
_FILTERS_KEY = "events_review_filters"
_OFFSET_KEY = "events_review_offset"
_CURSORS_KEY = "events_review_cursors"
_NEXT_INDEX_KEY = "events_review_next_index"
_PAGE_SIZE = 50
_RUN_SELECTOR = "run_selector"
_RETAINED_RUN_KEY = "events_review_linked_run_id"


def _render_run_summary(counts: dict[ReviewStatus, int]) -> None:
    total_events = sum(counts.values())
    pending = counts[ReviewStatus.PENDING]
    confirmed = counts[ReviewStatus.CONFIRMED]
    dismissed = counts[ReviewStatus.DISMISSED]
    uncertain = counts[ReviewStatus.UNCERTAIN]
    cards = (
        KpiCard("Pending review", value=pending),
        KpiCard(
            "Reviewed outcomes",
            value=confirmed + dismissed + uncertain,
            context=f"Confirmed: {confirmed} · Dismissed: {dismissed} · Uncertain: {uncertain}",
        ),
        KpiCard("Run candidates", value=total_events),
    )
    kpi_row(cards, key_prefix="run_summary_kpi")


def _render_event_queue(
    events: list[Event],
    total: int,
    offset: int,
    next_index: int | None,
    names: RunLocationNames,
    next_cursor: EventCursor | None = None,
) -> Event:
    with panel(
        "Candidate events",
        key="events-card",
    ):
        events_by_id = {event.event_id: event for event in events}
        row_ids = list(events_by_id)
        if next_index is not None:
            index = min(max(0, next_index - offset), len(row_ids) - 1)
            st.session_state["event_selector"] = row_ids[index]
        elif st.session_state.get("event_selector") not in events_by_id:
            st.session_state["event_selector"] = row_ids[0]

        rows = {}
        for event in events:
            row = observation_row(event, names)
            row["Confidence"] = format_confidence(event.confidence)
            rows[event.event_id] = row

        labels = {
            event_id: f"{number}. {row['Observation']} · {row['Location']} · {row['Time']}"
            for number, (event_id, row) in enumerate(rows.items(), start=offset + 1)
        }
        selected = st.selectbox(
            "Select observation",
            options=row_ids,
            format_func=labels.__getitem__,
            key="event_selector",
        )
        display = [
            {
                **row,
                "Observation": f"▸ {row['Observation']}"
                if event_id == selected
                else row["Observation"],
            }
            for event_id, row in rows.items()
        ]
        data_table(
            pd.DataFrame(
                display,
                columns=["Observation", "Status", "Location", "Camera", "Time", "Confidence"],
            ),
            key="events_table",
            alt="Candidates in the selected run. A triangle marks the selected observation.",
            wrap=True,
            height=268 if len(events) > 5 else None,
        )
        if offset or next_cursor is not None:
            previous, page_range, following = st.columns([1, 2, 1], vertical_alignment="center")
            previous.button(
                "Previous page",
                disabled=offset == 0,
                on_click=st.session_state.__setitem__,
                args=(_OFFSET_KEY, offset - _PAGE_SIZE),
            )
            page_range.caption(f"Showing {offset + 1}–{offset + len(events)} of {total} events")
            following.button(
                "Next page",
                disabled=next_cursor is None,
                on_click=st.session_state.__setitem__,
                args=(_OFFSET_KEY, offset + _PAGE_SIZE),
            )
        return events_by_id[selected]


def _render_evidence(
    event: Event,
    run: StoredRun,
    clip_path: Path | None,
) -> None:
    with panel(
        "Evidence",
        eyebrow="Recorded media",
        key="evidence-card",
    ):
        if clip_path is not None:
            render_evidence_media(
                clip_path,
                alt=f"Evidence clip for event {event.event_id}", camera_id=event.camera_id,
            )
        else:
            empty_state(
                "No evidence clip registered",
                " ".join(event.evidence.notes) or "No video clip is linked to this candidate.",
                tone="warning",
            )

        keyframes = [
            path
            for path in (artifact_path(run, relative) for relative in event.evidence.keyframe_paths)
            if path is not None
        ]
        if keyframes:
            st.markdown("**Keyframes**")
            columns = st.columns(min(3, len(keyframes)))
        for index, path in enumerate(keyframes):
            with columns[index % len(columns)]:
                render_evidence_media(
                    path, alt=f"Keyframe for event {event.event_id}", camera_id=event.camera_id,
                )

        _render_annotated_run_video(run)


def _render_annotated_run_video(run: StoredRun) -> None:
    annotated = artifact_path(run, run.manifest.outputs.get("annotated_video"))
    if annotated is not None:
        with st.expander("Annotated run video", expanded=False):
            render_evidence_media(
                annotated,
                alt=f"Annotated run video for run {run.manifest.run_id}",
                permission=Permission.RUNS_READ, camera_id=run.manifest.camera_id,
            )


def _render_review(repository: Repository, event: Event) -> bool:
    public_demo = get_settings().is_public_demo
    with panel(
        "Human review",
        key="review-card",
    ):
        if public_demo:
            st.markdown("**Recorded review note**")
            st.write(event.review_note or "No human review note is recorded for this candidate.")
            if event.reviewed_at is not None:
                st.caption(f"Reviewed at {event.reviewed_at.strftime('%Y-%m-%d %H:%M:%S UTC')}")
            return False

        auth_ctx = current_auth_context() or require_dashboard_access(Permission.EVENTS_READ)
        if not auth_ctx.can(Permission.EVENTS_REVIEW):
            st.info(
                f"Read-only access (role `{auth_ctx.role.value}`). "
                "Recording review decisions requires Reviewer, Operator, Engineer, or Admin.",
                icon=":material/lock:",
            )
            st.markdown("**Recorded review note**")
            st.write(event.review_note or "No human review note is recorded for this candidate.")
            if event.dismissal_reason is not None:
                st.caption(f"What was wrong: {REASON_LABELS[event.dismissal_reason]}")
            return False

        st.caption(
            "Confirm if the evidence supports the observation. Dismiss a false positive. "
            "Choose Uncertain if the evidence is inconclusive."
        )
        reviewed_at_key = event.reviewed_at.isoformat() if event.reviewed_at is not None else "none"
        note_key = f"review_note_{event.event_id}_{event.review_status.value}_{reviewed_at_key}"
        note = st.text_area(
            "Review note (required)",
            value=event.review_note or "",
            key=note_key,
            help=f"Required. Up to {REVIEW_NOTE_MAX_LENGTH} characters after trimming.",
        )
        reason = dismissal_reason_select(event, key=f"review_reason_{event.event_id}_{reviewed_at_key}")
        actions = (
            (ReviewStatus.CONFIRMED, "Confirm", "review_confirmed", "primary"),
            (ReviewStatus.DISMISSED, "Dismiss", "review_dismissed", "secondary"),
            (ReviewStatus.UNCERTAIN, "Uncertain", "review_uncertain", "secondary"),
        )
        confirm = st.container()
        columns = (confirm, *st.columns(2, gap="small"))
        for column, (status, label, key, button_type) in zip(columns, actions, strict=True):
            if column.button(label, key=key, type=button_type, width="stretch"):
                note = note_with_reason(note, status, reason)
                if not note.strip():
                    if event.review_status is ReviewStatus.PENDING:
                        st.error(
                            "Submission rejected. Enter a non-empty rationale; no review was saved."
                        )
                    else:
                        st.error(
                            "Submission rejected. Enter a non-empty rationale; "
                            "the existing review remains unchanged."
                        )
                    continue
                if len(note.strip()) > REVIEW_NOTE_MAX_LENGTH:
                    st.error(f"Shorten the rationale to {REVIEW_NOTE_MAX_LENGTH} characters.")
                    continue
                if status is ReviewStatus.DISMISSED and reason is None:
                    st.error(REASON_REQUIRED)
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

                    def _review_audit_hook(
                        session: object, *, review_val: str = status.value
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
                        status,
                        note=note.strip(),
                        dismissal_reason=reason if status is ReviewStatus.DISMISSED else None,
                        actor=auth_ctx.actor_label,
                        session_hook=_review_audit_hook if shared_db else None,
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
                            metadata={"review_status": status.value},
                            fail_closed=False,
                        )
                except Exception as exc:
                    st.error(f"Review failed: {exc}")
                else:
                    st.session_state[_FLASH_KEY] = f"Event {event.event_id} marked {status.value}."
                    return True
    return False


def _audit_value(value: dict | None, *, restricted: bool = False) -> str:
    """Show the review status, worker ID, or a restricted notice when unauthorized."""
    if restricted:
        return RESTRICTED_WORKER_IDENTITY_MESSAGE
    if value is not None and "worker_id" in value:
        return value["worker_id"] or "Unknown"
    return (value or {}).get("review_status", "n/a")


def _render_worker(repository: Repository, event: Event) -> bool:
    """Show who the event concerns and let a reviewer correct it. Returns true after a change."""
    auth_ctx = current_auth_context()
    if not auth_ctx.can(Permission.WORKERS_READ):
        with panel("Worker", eyebrow="Identity", key="worker-card"):
            st.caption(RESTRICTED_WORKER_IDENTITY_MESSAGE)
        return False
    workers = repository.workers.list()
    linked = repository.get_event_worker(event.event_id)
    if event.track_id is None or not (workers or linked or event.worker):
        return False
    with panel("Worker", eyebrow="Identity", key="worker-card"):
        if linked is None:
            st.write(
                f"**Person {event.track_id}** — a temporary number for this video. "
                "No tag was read with certainty for the whole event."
            )
        else:
            st.write(f"**{linked.worker_id}** · {linked.name}")
            reads = event.worker.tag_reads if event.worker is not None else 0
            st.caption(
                f"Confirmed by {reads} readings of the printed tag"
                if linked.source == "tag"
                else f"Set by reviewer {linked.updated_by}"
            )
        if (
            not auth_ctx.can(Permission.EVENTS_REVIEW)
            or repository.read_only
            or get_settings().privacy_locked
        ):
            return False
        with st.expander("Correct the worker"):
            names = {worker.worker_id: worker.name for worker in workers}
            options = [None, *names]
            current = linked.worker_id if linked is not None else None
            choice = st.selectbox(
                "Worker in this event",
                options,
                index=options.index(current) if current in options else 0,
                format_func=lambda item: "Unknown" if item is None else f"{item} · {names[item]}",
                key=f"event_worker_{event.event_id}",
            )
            reason = st.text_input("Reason (required)", key=f"event_worker_note_{event.event_id}")
            if st.button("Save worker", key="event_worker_save"):
                try:
                    require_backend_permission(auth_ctx, Permission.WORKERS_READ)
                    require_backend_permission(auth_ctx, Permission.EVENTS_REVIEW)
                    repository.correct_event_worker(
                        event.event_id, choice, note=reason, actor=auth_ctx.actor_label
                    )
                except (StorageError, PermissionError) as exc:
                    st.error(f"Not saved: {exc}")
                else:
                    st.session_state[_FLASH_KEY] = f"Worker updated for event {event.event_id}."
                    return True
    return False


def _render_audit(repository: Repository, event: Event, *, can_review: bool) -> None:
    with panel(
        "Audit history",
        eyebrow="Audit log",
        description="Chronological record of human review actions for this candidate.",
        key="audit-card",
    ):
        auth_ctx = current_auth_context()
        can_view_worker = auth_ctx.can(Permission.WORKERS_READ)
        entries = repository.list_audit(event.event_id)
        rows = []
        for raw_entry in entries:
            is_restricted = not can_view_worker and is_worker_audit_entry(raw_entry)
            entry = redact_audit_for_context(raw_entry, auth_ctx)
            rows.append(
                {
                    "When": entry.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "Action": entry.action,
                    "Actor": entry.actor,
                    "Previous": _audit_value(entry.previous_value, restricted=is_restricted),
                    "New": _audit_value(entry.new_value, restricted=is_restricted),
                    "Note": (
                        RESTRICTED_WORKER_IDENTITY_MESSAGE
                        if is_restricted and raw_entry.action in WORKER_AUDIT_ACTIONS
                        else (entry.note or "")
                    ),
                }
            )
        frame = pd.DataFrame(rows) if rows else None
        data_table(
            frame,
            hide_index=True,
            key="audit_table",
            empty_title="No review actions yet",
            empty_description=(
                "Submit Confirm, Dismiss, or Uncertain with a rationale to create the first audit entry."
                if can_review
                else "This history is visible to read-only users."
            ),
            empty_tone="info",
            alt="Audit history for the selected event",
        )


def _render_event_detail(
    repository: Repository,
    event: Event,
    run: StoredRun,
    names: RunLocationNames,
    *,
    can_review: bool,
    role: Role,
) -> bool:
    with panel(
        event_display_title(event.event_type),
        eyebrow="Selected observation",
        key="detail-card",
    ):
        st.html('<span id="triggering-rule-detail" aria-hidden="true"></span>')
        status_indicator(
            REVIEW_STATUS_LABELS[event.review_status],
            tone=REVIEW_STATUS_TONES[event.review_status],
        )
        severity = event.params.get("severity")
        if isinstance(severity, str) and severity in ("high", "medium", "low"):
            tone = {"high": "critical", "medium": "warning", "low": "info"}[severity]
            status_indicator(f"{severity.title()} severity", tone=tone)
        st.write(f"Camera: {event.camera_id} · Location: {event_location_label(event, names)}")
        if event.start_timestamp is not None:
            timestamp = format_wall_clock(event.start_timestamp)
            st.write(f"Observed at {timestamp}")
        else:
            st.caption("Wall-clock timestamp unavailable.")
        if current_auth_context().can(Permission.WORKERS_READ) and (
            binding := repository.get_worker_alias(event.event_id)
        ):
            st.write("Manual alias", binding.alias)
        duration = event.end_video_time_s - event.start_video_time_s
        st.caption(
            f"Video {event.start_video_time_s:.1f}–{event.end_video_time_s:.1f} s "
            f"· Duration {duration:.1f} s"
        )
        if event.confidence is not None:
            st.caption(f"Detection confidence {format_confidence(event.confidence)}")
        st.markdown(
            "**Automated observation — pending human review**"
            if event.review_status is ReviewStatus.PENDING
            else "**Automated observation**"
        )
        st.write(event_observation_summary(event.event_type))

    clip = repository.get_clip(event.event_id)
    clip_path = repository.resolve_clip_path(clip) if clip is not None else None
    evidence_col, review_col = st.columns([1.1, 1], gap="medium")
    with evidence_col:
        _render_evidence(event, run, clip_path)
    with review_col:
        if _render_review(repository, event) or _render_worker(repository, event):
            return True
        _render_audit(repository, event, can_review=can_review)

    if role is Role.ENGINEER:
        with st.expander("Technical & pipeline details", expanded=False):
            st.json(
                {
                    "Event ID": event.event_id,
                    "Event type": event.event_type.value,
                    "Run ID": event.run_id,
                    "Track ID (temporary per run)": event.track_id,
                    "Zone ID": event.zone_id,
                    "Workstation ID": event.workstation_id,
                    "Rule ID": event.rule_id,
                    "Rule version": event.rule_version,
                    "Confidence basis": event.confidence_basis,
                    "Timestamp source": event.timestamp_source.value,
                    "Evidence start frame": event.evidence.start_frame,
                    "Evidence end frame": event.evidence.end_frame,
                    "Evidence frame count": event.evidence.frame_count,
                    "Rule explanation": event.explanation,
                    "Rule parameters": event.params,
                    "Models": [
                        model.model_dump(mode="json")
                        for model in event.model_info or run.manifest.models
                    ],
                },
                expanded=True,
            )
    return False


def render() -> None:
    """Render the Events & Review page from the Lumen repository."""
    auth = require_dashboard_access(Permission.EVENTS_READ)
    public_demo = get_settings().is_public_demo
    render_page_header(
        PAGE.title,
        "Inspect evidence and record an auditable human decision.",
        eyebrow=PAGE.group,
        show_logo=True,
        scene="cards",
    )
    if public_demo:
        st.info("Review decisions are not accepted by this instance.", icon=":material/lock:")

    repository = load_repository()
    runs = repository.list_runs(limit=200)
    if not runs:
        illustration("video")
        empty_state(
            "No runs yet", "Candidate observations and evidence appear after a video is processed."
        )
        return

    linked_event = None
    target = st.session_state.pop(OVERVIEW_REVIEW_TARGET_KEY, None)
    if target is not None:
        run_id, event_id = target
        if run_id is not None:
            set_run_selection(_RUN_SELECTOR, run_id)
            st.session_state[_RETAINED_RUN_KEY] = run_id
        linked_event = repository.get_event(event_id) if event_id is not None else None
        st.session_state["status_filter"] = (
            linked_event.review_status.value if linked_event is not None else "all"
        )
        st.session_state["type_filter"] = "all"
        st.session_state["zone_filter"] = "all"
        st.session_state["event_selector"] = event_id
        st.session_state[_OFFSET_KEY] = 0
        st.session_state[_CURSORS_KEY] = {0: None}
        st.session_state.pop(_NEXT_INDEX_KEY, None)

    linked_run_id = st.session_state.get(_RETAINED_RUN_KEY)
    if linked_run_id is not None and all(run.manifest.run_id != linked_run_id for run in runs):
        linked_run = repository.get_run(linked_run_id)
        if linked_run is not None:
            runs.append(linked_run)

    flash = st.session_state.pop(_FLASH_KEY, None)
    if not public_demo and flash:
        st.success(flash, icon=":material/check_circle:")

    selected_run = render_run_selector(runs, key=_RUN_SELECTOR, label="Analysis to review")
    if selected_run is None:
        st.info("Choose an analysis or an illustrative workflow scenario to open its review queue.")
        return
    selected_run_id = selected_run.manifest.run_id
    source = run_source(selected_run)
    if source in {RunSource.LIVE, RunSource.RECORDED_ML}:
        st.caption(source.value)
    else:
        st.warning(run_source_notice(selected_run))
    counts = review_counts(repository, run_id=selected_run_id)
    st.subheader("Selected run summary")
    _render_run_summary(counts)
    if not any(counts.values()):
        with panel("Review queue", key="events-empty-queue"):
            st.markdown("**No candidate observations**")
            st.write("No candidate observations were generated for this selected analysis.")
            coverage = selected_run.manifest.rule_coverage
            if coverage is not None and coverage.outcome != "complete":
                st.caption("Some rules were skipped or had limited evaluation coverage.")
        _render_annotated_run_video(selected_run)
        return

    names = run_location_names(selected_run)
    zones = repository.list_event_zones(selected_run_id)
    if st.session_state.get("zone_filter") not in ("all", *zones):
        st.session_state["zone_filter"] = "all"
    filter_status, filter_type, filter_zone = st.columns(3, gap="medium")
    selected_status = filter_status.selectbox(
        "Review status",
        options=[
            "pending",
            "all",
            *(status.value for status in ReviewStatus if status is not ReviewStatus.PENDING),
        ],
        format_func=lambda value: (
            "All statuses" if value == "all" else REVIEW_STATUS_LABELS[ReviewStatus(value)]
        ),
        key="status_filter",
    )
    selected_type = filter_type.selectbox(
        "Event type",
        options=["all", *(event_type.value for event_type in EventType)],
        format_func=lambda value: (
            "All types" if value == "all" else event_display_title(EventType(value))
        ),
        key="type_filter",
    )
    selected_zone = filter_zone.selectbox(
        "Zone",
        options=["all", *zones],
        format_func=lambda value: "All zones" if value == "all" else names.zones.get(value, f"Zone {value}"),
        key="zone_filter",
    )

    event_type = None if selected_type == "all" else EventType(selected_type)
    review_status = None if selected_status == "all" else ReviewStatus(selected_status)
    zone_id = None if selected_zone == "all" else selected_zone
    filters = EventFilter(
        run_id=selected_run_id,
        event_type=event_type,
        review_status=review_status,
        zone_id=zone_id,
        limit=_PAGE_SIZE,
    )
    if st.session_state.get(_FILTERS_KEY) != filters:
        st.session_state[_FILTERS_KEY] = filters
        st.session_state[_OFFSET_KEY] = 0
        st.session_state[_CURSORS_KEY] = {0: None}
        st.session_state.pop(_NEXT_INDEX_KEY, None)
    offset = st.session_state[_OFFSET_KEY]
    next_index = st.session_state.pop(_NEXT_INDEX_KEY, None)
    cursors = st.session_state.setdefault(_CURSORS_KEY, {0: None})
    while offset and offset not in cursors:
        offset -= _PAGE_SIZE
    page = repository.event_page(filters, cursors[offset])
    while offset and not page.events:
        offset -= _PAGE_SIZE
        page = repository.event_page(filters, cursors[offset])
    st.session_state[_OFFSET_KEY] = offset
    events, total = page.events, page.total
    if linked_event is not None and linked_event.run_id == selected_run_id and not any(
        item.event_id == linked_event.event_id for item in events
    ):
        # A direct link may point past the first page. Keep it selectable without
        # relaxing camera scope or walking the whole queue.
        events = [linked_event, *events]

    if page.next_cursor is not None:
        cursors[offset + _PAGE_SIZE] = page.next_cursor

    if not events:
        with panel("Candidate events", key="events-card"):
            illustration("search")
            empty_state(
                "No events match the current filters",
                "Broaden the review status, event type, or zone filters to see more observations.",
                tone="info",
            )
        _render_annotated_run_video(selected_run)
        return

    selected = _render_event_queue(events, total, offset, next_index, names, page.next_cursor)
    event = repository.get_event(selected.event_id)
    if event is None:
        empty_state(
            "Selected event unavailable", "The observation may have been purged.", tone="warning"
        )
    elif _render_event_detail(
        repository,
        event,
        selected_run,
        names,
        can_review=not public_demo and auth.can(Permission.EVENTS_REVIEW),
        role=auth.role,
    ):
        if review_status is ReviewStatus.PENDING:
            # Once reviewed, the next pending candidate takes this position in the queue.
            index = next(
                i for i, candidate in enumerate(events) if candidate.event_id == event.event_id
            )
            st.session_state[_NEXT_INDEX_KEY] = offset + index
        st.rerun()


if __name__ == "__main__":
    render()
