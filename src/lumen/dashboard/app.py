"""Streamlit dashboard for reviewing candidate events and evidence.

The dashboard reads the shared repository directly (D-007). It never computes worker scores or
intent; it only presents candidate observations, evidence, and explicit human review state.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from lumen.config import get_settings
from lumen.dashboard.data import (
    LatencySummary,
    artifact_path,
    event_label,
    event_time_label,
    format_confidence,
    frame_latency_summary,
    review_counts,
    run_label,
    run_processing_fps,
)
from lumen.schemas import Event, EventType, ReviewStatus
from lumen.storage import EventFilter, Repository, StoredRun

st.set_page_config(page_title="Lumen review", page_icon="L", layout="wide")


@st.cache_resource
def _open_repository(database_url: str) -> Repository:
    """Create one repository per database URL for this Streamlit process."""
    repository = Repository.from_url(database_url)
    repository.initialize()
    return repository


@st.cache_data(show_spinner=False)
def _cached_latency(frames_path: str | None, modified_ns: int) -> LatencySummary:
    """Cache frame latency stats until frames.jsonl changes."""
    _ = modified_ns
    return frame_latency_summary(Path(frames_path) if frames_path is not None else None)


def _load_repository() -> Repository:
    settings = get_settings()
    try:
        repository = _open_repository(settings.database_url)
        repository.ping()
    except Exception as exc:
        st.error(f"Database unavailable: {exc}")
        st.stop()
    return repository


def _review_counts_line(counts: dict[ReviewStatus, int]) -> str:
    return " · ".join(f"{status.value}: {counts[status]}" for status in ReviewStatus)


def _render_sidebar(
    repository: Repository,
    runs: list[StoredRun],
    selected_run_id: str,
    event_types: list[str],
    review_statuses: list[str],
    zones: list[str],
) -> tuple[str, EventType | None, ReviewStatus | None, str | None]:
    runs_by_id = {run.manifest.run_id: run for run in runs}
    with st.sidebar:
        st.header("Run")
        selected_run_id = st.selectbox(
            "Run",
            options=[run.manifest.run_id for run in runs],
            index=[run.manifest.run_id for run in runs].index(selected_run_id),
            format_func=lambda run_id: run_label(runs_by_id[run_id]),
            key="run_selector",
        )

        st.header("Filters")
        selected_type = st.selectbox("Event type", options=["all", *event_types], key="type_filter")
        selected_status = st.selectbox(
            "Review status",
            options=["all", *review_statuses],
            key="status_filter",
        )
        selected_zone = st.selectbox("Zone", options=["all", *zones], key="zone_filter")

        st.divider()
        st.header("System health")
        st.success("Database: ok")
        latest = runs[0]
        fps = run_processing_fps(latest)
        st.metric(
            "Latest run throughput",
            "n/a" if fps is None else f"{fps:.1f} fps",
            help="Processed frames divided by the run's wall-clock duration.",
        )
        frames_path = artifact_path(latest, latest.manifest.outputs.get("frames"))
        modified_ns = frames_path.stat().st_mtime_ns if frames_path is not None else 0
        latency = _cached_latency(
            str(frames_path) if frames_path is not None else None,
            modified_ns,
        )
        st.metric(
            "Latest run p50 latency",
            "n/a" if latency.p50_ms is None else f"{latency.p50_ms:.1f} ms",
        )
        st.metric(
            "Latest run p95 latency",
            "n/a" if latency.p95_ms is None else f"{latency.p95_ms:.1f} ms",
        )
        st.caption(f"Latency frames: {latency.frame_count}")
        st.caption(f"Runs loaded: {len(runs)}")
        st.caption(f"Selected run events: {_review_counts_line(review_counts(repository, run_id=selected_run_id))}")

    event_type = None if selected_type == "all" else EventType(selected_type)
    review_status = None if selected_status == "all" else ReviewStatus(selected_status)
    zone_id = None if selected_zone == "all" else selected_zone
    return selected_run_id, event_type, review_status, zone_id


def _render_event_list(events: list[Event], total: int) -> str:
    st.subheader("Candidate events")
    st.caption(
        "Candidates are rule observations, not verdicts. Select an event, inspect its evidence, "
        "then record an explicit review decision."
    )
    rows = [
        {
            "Time": event_time_label(event),
            "Video time (s)": round(event.start_video_time_s, 1),
            "Type": event.event_type.value,
            "Track": "n/a" if event.track_id is None else event.track_id,
            "Zone": event.zone_id or "n/a",
            "Confidence": format_confidence(event.confidence),
            "Review": event.review_status.value,
            "Event id": event.event_id,
        }
        for event in events
    ]
    st.dataframe(rows, hide_index=True)
    if total > len(events):
        st.caption(f"Showing {len(events)} of {total} matching events.")
    events_by_id = {event.event_id: event for event in events}
    return st.selectbox(
        "Select event",
        options=[event.event_id for event in events],
        format_func=lambda event_id: event_label(events_by_id[event_id]),
        key="event_selector",
        help="Choose one candidate to inspect before recording a review decision.",
    )


def _render_evidence(repository: Repository, event: Event, run: StoredRun) -> None:
    st.subheader("Evidence")
    clip = repository.get_clip(event.event_id)
    clip_path = repository.resolve_clip_path(clip) if clip is not None else None
    if clip_path is not None:
        st.video(str(clip_path))
        st.caption(f"Evidence clip: {clip.path}. Head blur is applied by default.")
    else:
        st.warning("No evidence clip is registered for this event.")

    annotated = artifact_path(run, run.manifest.outputs.get("annotated_video"))
    if annotated is not None:
        st.markdown("**Annotated run video**")
        st.video(str(annotated))
        st.caption("Annotated video for the whole run; head blur is applied by default.")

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
            columns[index % len(columns)].image(str(path), caption=path.name)

    if event.evidence.frame_count is not None:
        st.caption(f"Evidence frame count: {event.evidence.frame_count}")


def _render_review(repository: Repository, event: Event) -> None:
    st.subheader("Human review")
    st.caption(
        "Reviews are explicit human decisions recorded in the audit log. "
        "A non-empty review note is required for every decision."
    )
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
        (ReviewStatus.CONFIRMED, "Confirm", "review_confirmed"),
        (ReviewStatus.DISMISSED, "Dismiss", "review_dismissed"),
        (ReviewStatus.UNCERTAIN, "Uncertain", "review_uncertain"),
    )
    columns = st.columns(3)
    for column, (status, label, key) in zip(columns, actions, strict=True):
        if column.button(label, key=key):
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
                st.success(f"Event marked {status.value}.")
                st.rerun()


def _render_audit(repository: Repository, event: Event) -> None:
    st.subheader("Audit history")
    entries = repository.list_audit(event.event_id)
    if not entries:
        st.caption("No review actions yet.")
        return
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
    st.table(rows)


def _render_event_detail(repository: Repository, event: Event, run: StoredRun) -> None:
    st.subheader(f"{event.event_type.value.replace('_', ' ').title()} candidate")
    st.caption(
        f"Event {event.event_id} · run {event.run_id} · camera {event.camera_id}. "
        "Track ids are temporary and per-run."
    )
    metrics = st.columns(5)
    metrics[0].metric("Review", event.review_status.value)
    metrics[1].metric("Confidence", format_confidence(event.confidence))
    metrics[2].metric("Track", "n/a" if event.track_id is None else event.track_id)
    metrics[3].metric("Zone", event.zone_id or "n/a")
    metrics[4].metric("Start", event_time_label(event))

    st.markdown("**Rule explanation**")
    st.write(event.explanation)
    st.caption(
        f"Rule {event.rule_id} v{event.rule_version} · confidence basis: "
        f"{event.confidence_basis} · timestamp source: {event.timestamp_source.value}"
    )
    st.markdown("**Rule parameters**")
    st.json(event.params)

    _render_evidence(repository, event, run)
    _render_review(repository, event)
    _render_audit(repository, event)


def main() -> None:
    st.title("Lumen review")
    st.caption(
        "Candidate observations for human review. Not a worker score, intent, or productivity "
        "measure."
    )
    repository = _load_repository()
    runs = repository.list_runs(limit=200)
    if not runs:
        st.info("No runs yet. Run `lumen demo` or `lumen run` first.")
        st.stop()

    run_ids = [run.manifest.run_id for run in runs]
    selected_run_id = st.session_state.get("run_selector", run_ids[0])
    if selected_run_id not in run_ids:
        selected_run_id = run_ids[0]
    runs_by_id = {run.manifest.run_id: run for run in runs}
    all_events, all_total = repository.list_events(
        EventFilter(run_id=selected_run_id, limit=1000)
    )
    zones = sorted({event.zone_id for event in all_events if event.zone_id is not None})

    selected_run_id, event_type, review_status, zone_id = _render_sidebar(
        repository,
        runs,
        selected_run_id,
        [event_type.value for event_type in EventType],
        [status.value for status in ReviewStatus],
        zones,
    )
    selected_run = runs_by_id[selected_run_id]

    events, total = repository.list_events(
        EventFilter(
            run_id=selected_run_id,
            event_type=event_type,
            review_status=review_status,
            zone_id=zone_id,
            limit=500,
        )
    )
    if all_total > len(all_events):
        st.caption(
            f"Zone options use the first {len(all_events)} of {all_total} events in this run."
        )
    if not events:
        st.subheader("Candidate events")
        st.info("No events match the current filters.")
        st.stop()

    selected_event_id = _render_event_list(events, total)
    event = repository.get_event(selected_event_id)
    if event is None:
        st.warning("The selected event no longer exists; it may have been purged.")
        st.stop()
    _render_event_detail(repository, event, selected_run)

    st.divider()
    st.caption(
        "Candidate observations only. No face recognition, cross-camera identity, audio, or "
        "per-person productivity metric is stored or displayed."
    )


if __name__ == "__main__":
    main()
