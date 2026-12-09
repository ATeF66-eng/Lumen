"""Events & Review page — real candidate queue, evidence, review workflow, and audit log."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from lumen.config import get_settings
from lumen.dashboard.components import (
    KpiCard,
    data_table,
    empty_state,
    kpi_row,
    panel,
    render_page_header,
    render_standard_section,
    selectable_table,
    status_indicator,
    status_row,
)
from lumen.dashboard.data import (
    REVIEW_STATUS_LABELS,
    REVIEW_STATUS_TONES,
    artifact_path,
    candidate_event_rows,
    event_label,
    event_time_label,
    format_confidence,
    is_synthetic_run,
    review_counts,
    run_processing_fps,
)
from lumen.dashboard.registry import PAGES
from lumen.dashboard.runtime import (
    active_run,
    get_run_latency,
    load_repository,
    render_run_selector,
)
from lumen.demo.public import PUBLIC_DEMO_LABEL
from lumen.schemas import Event, EventType, ReviewStatus
from lumen.storage import EventFilter, Repository, StoredRun

PAGE = next(page for page in PAGES if page.slug == "events-review")

_FLASH_KEY = "events_review_flash"
_LAST_TABLE_ROW_KEY = "events_review_last_table_row"
_FILTERS_KEY = "events_review_filters"
_OFFSET_KEY = "events_review_offset"
_NEXT_INDEX_KEY = "events_review_next_index"
_PAGE_SIZE = 50


def _render_run_summary(selected_run: StoredRun, counts: dict[ReviewStatus, int]) -> None:
    total_events = sum(counts.values())
    pending = counts[ReviewStatus.PENDING]
    confirmed = counts[ReviewStatus.CONFIRMED]
    dismissed = counts[ReviewStatus.DISMISSED]
    uncertain = counts[ReviewStatus.UNCERTAIN]
    fps = run_processing_fps(selected_run)
    run_latency = get_run_latency(selected_run)

    latency_context = (
        f"p50 {run_latency.p50_ms:.1f} ms · p95 {run_latency.p95_ms:.1f} ms"
        if run_latency.p50_ms is not None and run_latency.p95_ms is not None
        else f"{selected_run.manifest.processed_frames} processed frames"
    )

    cards = (
        KpiCard(
            "Run candidates",
            value=total_events,
            context=f"Camera {selected_run.manifest.camera_id} · {selected_run.manifest.status.value}",
        ),
        KpiCard(
            "Pending review",
            value=pending,
            context="Candidates awaiting human decision.",
            tone="warning" if pending > 0 else "success",
            tone_label="Needs review" if pending > 0 else "Queue clear",
        ),
        KpiCard(
            "Reviewed outcomes",
            value=confirmed + dismissed + uncertain,
            context=f"Confirmed: {confirmed} · Dismissed: {dismissed} · Uncertain: {uncertain}",
            tone="info" if (confirmed + dismissed + uncertain) > 0 else "neutral",
            tone_label="Audited" if (confirmed + dismissed + uncertain) > 0 else None,
        ),
        KpiCard(
            "Run throughput",
            value=None if fps is None else f"{fps:.1f} fps",
            context=latency_context,
            unavailable_reason="Elapsed run duration or frame count unavailable.",
        ),
    )
    kpi_row(cards, key_prefix="run_summary_kpi")


def _render_active_filters(
    selected_run_id: str,
    event_type: EventType | None,
    review_status: ReviewStatus | None,
    zone_id: str | None,
) -> None:
    items: list[tuple[str, str]] = [(f"Run: {selected_run_id}", "info")]
    if event_type is not None:
        items.append((f"Type: {event_type.value}", "accent"))
    if review_status is not None:
        items.append(
            (f"Status: {review_status.value}", REVIEW_STATUS_TONES[review_status])
        )
    if zone_id is not None:
        items.append((f"Zone: {zone_id}", "neutral"))
    status_row(items)


def _render_event_queue(
    events: list[Event], total: int, offset: int, next_index: int | None
) -> str:
    with panel(
        "Candidate events",
        eyebrow="Review queue",
        description=(
            "Candidates are rule observations, not verdicts. Click a row or use the selector "
            "below, inspect its evidence, then record an explicit review decision."
        ),
        key="events-card",
    ):
        rows = candidate_event_rows(events)
        frame = pd.DataFrame(rows)
        row_ids = [event.event_id for event in events]
        selected_from_table = selectable_table(
            frame,
            row_ids=row_ids,
            key=f"events_table_{hash(tuple(row_ids))}",
            columns={
                "Video time (s)": st.column_config.NumberColumn("Video time (s)", format="%.1f s"),
            },
            hide_index=True,
            empty_title="No candidate events",
            empty_description="No events match the current run and filter selection.",
            alt="Candidate events for the selected run",
        )
        if total > _PAGE_SIZE:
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
                disabled=offset + len(events) >= total,
                on_click=st.session_state.__setitem__,
                args=(_OFFSET_KEY, offset + _PAGE_SIZE),
            )

        last_table_row = st.session_state.get(_LAST_TABLE_ROW_KEY)
        if selected_from_table is not None and selected_from_table != last_table_row:
            st.session_state[_LAST_TABLE_ROW_KEY] = selected_from_table
            st.session_state["event_selector"] = selected_from_table
        elif selected_from_table is None:
            st.session_state[_LAST_TABLE_ROW_KEY] = None

        events_by_id = {event.event_id: event for event in events}
        if next_index is not None:
            index = min(max(0, next_index - offset), len(row_ids) - 1)
            st.session_state["event_selector"] = row_ids[index]
        elif st.session_state.get("event_selector") not in events_by_id:
            st.session_state["event_selector"] = row_ids[0]

        return st.selectbox(
            "Select event",
            options=row_ids,
            format_func=lambda event_id: event_label(events_by_id[event_id]),
            key="event_selector",
            help="Choose one candidate to inspect before recording a review decision.",
        )


def _render_evidence(repository: Repository, event: Event, run: StoredRun) -> None:
    with panel(
        "Evidence",
        eyebrow="Recorded media",
        description="Event clip and keyframes for operator verification. Head blur is applied by default.",
        key="evidence-card",
    ):
        clip = repository.get_clip(event.event_id)
        clip_path = repository.resolve_clip_path(clip) if clip is not None else None
        if clip_path is not None and clip is not None:
            st.video(
                str(clip_path),
                alt=f"Evidence clip for event {event.event_id}",
            )
            st.caption(f"Evidence clip: {clip.path}. Head blur is applied by default.")
        else:
            empty_state(
                "No evidence clip registered",
                "No local video clip is linked to this event candidate in the repository.",
                tone="warning",
            )

        keyframes = [
            path
            for path in (
                artifact_path(run, relative)
                for relative in event.evidence.keyframe_paths
            )
            if path is not None
        ]
        if keyframes:
            st.markdown("**Keyframes**")
            columns = st.columns(min(3, len(keyframes)))
            for index, path in enumerate(keyframes):
                columns[index % len(columns)].image(
                    str(path),
                    caption=path.name,
                    alt=f"Keyframe {path.name} for event {event.event_id}",
                )

        if event.evidence.frame_count is not None:
            st.caption(f"Evidence frame count: {event.evidence.frame_count}")

        annotated = artifact_path(run, run.manifest.outputs.get("annotated_video"))
        if annotated is not None:
            with st.expander("Annotated run video", expanded=False):
                st.video(
                    str(annotated),
                    alt=f"Annotated run video for run {run.manifest.run_id}",
                )
                st.caption("Annotated video for the whole run; head blur is applied by default.")


def _render_review(repository: Repository, event: Event) -> bool:
    public_demo = get_settings().is_public_demo
    with panel(
        "Human review",
        eyebrow="Explicit decision",
        description=(
            "Review controls are disabled in the public demonstration; recorded review "
            "state and audit history remain visible."
            if public_demo
            else (
                "Reviews are explicit human decisions recorded in the audit log. "
                "A non-empty review note is required for every decision."
            )
        ),
        key="review-card",
    ):
        status_indicator(
            f"Current status: {REVIEW_STATUS_LABELS[event.review_status]}",
            tone=REVIEW_STATUS_TONES[event.review_status],
        )
        if public_demo:
            st.info(
                f"{PUBLIC_DEMO_LABEL}. Review decisions are not accepted by this instance.",
                icon=":material/lock:",
            )
            st.markdown("**Recorded review note**")
            st.write(event.review_note or "No human review note is recorded for this candidate.")
            if event.reviewed_at is not None:
                st.caption(
                    "Reviewed at "
                    f"{event.reviewed_at.strftime('%Y-%m-%d %H:%M:%S UTC')}"
                )
            return False

        reviewed_at_key = event.reviewed_at.isoformat() if event.reviewed_at is not None else "none"
        note_key = (
            f"review_note_{event.event_id}_{event.review_status.value}_{reviewed_at_key}"
        )
        note = st.text_area(
            "Review note (required)",
            value=event.review_note or "",
            key=note_key,
            max_chars=2000,
            help="Required before recording Confirm, Dismiss, or Uncertain.",
        )
        actions = (
            (ReviewStatus.CONFIRMED, "Confirm", "review_confirmed", "primary"),
            (ReviewStatus.DISMISSED, "Dismiss", "review_dismissed", "secondary"),
            (ReviewStatus.UNCERTAIN, "Uncertain", "review_uncertain", "secondary"),
        )
        columns = st.columns(3, gap="small")
        for column, (status, label, key, button_type) in zip(columns, actions, strict=True):
            if column.button(label, key=key, type=button_type, width="stretch"):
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
                try:
                    repository.review_event(
                        event.event_id, status, note=note.strip(), actor="local"
                    )
                except Exception as exc:
                    st.error(f"Review failed: {exc}")
                else:
                    st.session_state[_FLASH_KEY] = (
                        f"Event {event.event_id} marked {status.value}."
                    )
                    return True
    return False


def _render_audit(repository: Repository, event: Event) -> None:
    with panel(
        "Audit history",
        eyebrow="Audit log",
        description="Chronological record of human review actions for this candidate.",
        key="audit-card",
    ):
        entries = repository.list_audit(event.event_id)
        rows = [
            {
                "When": entry.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "Action": entry.action,
                "Actor": entry.actor,
                "Previous": (entry.previous_value or {}).get("review_status", "n/a"),
                "New": (entry.new_value or {}).get("review_status", "n/a"),
                "Note": entry.note or "",
            }
            for entry in entries
        ]
        frame = pd.DataFrame(rows) if rows else None
        data_table(
            frame,
            hide_index=True,
            key="audit_table",
            empty_title="No review actions yet",
            empty_description=(
                "Submit Confirm, Dismiss, or Uncertain with a rationale to create the first audit entry."
            ),
            empty_tone="info",
            alt="Audit history for the selected event",
        )


def _render_event_detail(repository: Repository, event: Event, run: StoredRun) -> bool:
    candidate_title = f"{event.event_type.value.replace('_', ' ').title()} candidate"
    with panel(
        candidate_title,
        eyebrow="Selected candidate",
        description=(
            f"Event {event.event_id} · run {event.run_id} · camera {event.camera_id}. "
            "Track ids are temporary and per-run."
        ),
        key="detail-card",
    ):
        st.html('<span id="triggering-rule-detail" aria-hidden="true"></span>')
        status_indicator(
            REVIEW_STATUS_LABELS[event.review_status],
            tone=REVIEW_STATUS_TONES[event.review_status],
        )
        candidate_cards = (
            KpiCard(
                "Confidence",
                value=None if event.confidence is None else format_confidence(event.confidence),
                context=f"Basis: {event.confidence_basis}",
                unavailable_reason="No confidence score reported.",
            ),
            KpiCard(
                "Temporary track",
                value=None if event.track_id is None else str(event.track_id),
                context="Per-run temporary track reference.",
                unavailable_reason="No track associated.",
            ),
            KpiCard(
                "Zone",
                value=event.zone_id,
                context=f"Camera {event.camera_id}",
                unavailable_reason="No zone assigned.",
            ),
            KpiCard(
                "Start time",
                value=event_time_label(event),
                context=f"Source: {event.timestamp_source.value}",
            ),
        )
        kpi_row(candidate_cards, key_prefix="event_detail_kpi")

        st.markdown("**Rule explanation**")
        st.write(event.explanation)
        st.caption(
            f"Rule {event.rule_id} v{event.rule_version} · confidence basis: "
            f"{event.confidence_basis} · timestamp source: {event.timestamp_source.value}"
        )
        with st.expander("Rule parameters", expanded=False):
            st.json(event.params)

    evidence_col, review_col = st.columns([1.25, 1.0], gap="large")
    with evidence_col:
        _render_evidence(repository, event, run)
    with review_col:
        if _render_review(repository, event):
            return True
        _render_audit(repository, event)
    return False


def render() -> None:
    """Render the Events & Review page from the Lumen repository."""
    repository = load_repository()
    runs = repository.list_runs(limit=200)
    if not runs:
        render_page_header(
            PAGE.title,
            PAGE.purpose,
            eyebrow=PAGE.group,
            status_label="No runs recorded",
            status_tone="warning",
            show_logo=True,
        )
        st.info(
            "Event candidates are rule-generated observations, not confirmed violations. "
            "Every human review requires a rationale.",
            icon=":material/fact_check:",
        )
        render_standard_section(
            "Candidate events",
            "Rule-generated event candidates persisted by Lumen runs.",
            empty_title="No runs yet",
            empty_message=(
                "Run `lumen demo` or `lumen run` first to populate candidate observations "
                "and evidence."
            ),
            empty_tone="info",
            eyebrow="Review queue",
            key="events_review_no_runs",
        )
        return

    selected_run = render_run_selector(
        runs,
        key="run_selector",
        label="Run",
    ) or active_run(runs)
    assert selected_run is not None
    selected_run_id = selected_run.manifest.run_id
    synthetic = is_synthetic_run(selected_run)
    public_demo = get_settings().is_public_demo

    render_page_header(
        PAGE.title,
        PAGE.purpose,
        eyebrow=PAGE.group,
        status_label=(
            "Synthetic demo run · read-only"
            if public_demo
            else ("Synthetic demo run" if synthetic else "Local review repository")
        ),
        status_tone="warning" if synthetic or public_demo else "success",
        notice=(
            "Candidate observations for human review. Not a worker score, intent, or "
            "productivity measure."
        ),
        show_logo=True,
    )

    flash = st.session_state.pop(_FLASH_KEY, None)
    if not public_demo and flash:
        st.success(flash, icon=":material/check_circle:")

    st.info(
        (
            f"{PUBLIC_DEMO_LABEL}. Candidates, evidence, and existing review history are "
            "viewable, but new review decisions cannot be recorded."
            if public_demo
            else (
                "Event candidates are rule-generated suggestions until reviewed by a person. "
                "This page records an operator's decision and rationale in the append-only "
                "audit log."
            )
        ),
        icon=":material/lock:" if public_demo else ":material/fact_check:",
    )

    zones = repository.list_event_zones(selected_run_id)

    filter_col1, filter_col2, filter_col3 = st.columns(3, gap="medium")
    with filter_col1:
        selected_type = st.selectbox(
            "Event type",
            options=["all", *(event_type.value for event_type in EventType)],
            key="type_filter",
        )
    with filter_col2:
        selected_status = st.selectbox(
            "Review status",
            options=["all", *(status.value for status in ReviewStatus)],
            index=1,
            key="status_filter",
        )
    with filter_col3:
        selected_zone = st.selectbox(
            "Zone",
            options=["all", *zones],
            key="zone_filter",
        )

    event_type = None if selected_type == "all" else EventType(selected_type)
    review_status = None if selected_status == "all" else ReviewStatus(selected_status)
    zone_id = None if selected_zone == "all" else selected_zone

    _render_active_filters(selected_run_id, event_type, review_status, zone_id)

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
    offset = st.session_state[_OFFSET_KEY]
    next_index = st.session_state.pop(_NEXT_INDEX_KEY, None)
    events, total = repository.list_events(replace(filters, offset=offset))
    last_offset = max(0, (total - 1) // _PAGE_SIZE) * _PAGE_SIZE
    if offset > last_offset:
        offset = st.session_state[_OFFSET_KEY] = last_offset
        events, total = repository.list_events(replace(filters, offset=offset))

    if not events:
        with panel(
            "Candidate events",
            eyebrow="Review queue",
            description="Filtered candidate observations for the selected run.",
            key="events-card",
        ):
            empty_state(
                "No events match the current filters",
                "Reset or broaden Event type, Review status, or Zone filters above.",
                tone="info",
            )
    else:
        selected_event_id = _render_event_queue(events, total, offset, next_index)
        event = repository.get_event(selected_event_id)
        if event is None:
            empty_state(
                "Selected event unavailable",
                "The selected event no longer exists; it may have been purged.",
                tone="warning",
            )
        elif _render_event_detail(repository, event, selected_run):
            if review_status is ReviewStatus.PENDING:
                # The next candidate takes this position once the reviewed event leaves the queue.
                index = next(
                    i for i, candidate in enumerate(events) if candidate.event_id == event.event_id
                )
                st.session_state[_NEXT_INDEX_KEY] = offset + index
            st.rerun()

    counts = review_counts(repository, run_id=selected_run_id)
    _render_run_summary(selected_run, counts)


if __name__ == "__main__":
    render()
