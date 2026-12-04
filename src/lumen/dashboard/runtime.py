"""Shared Streamlit runtime access for dashboard pages.

Centralizes cached repository access, runtime latency caching, and active-run
selection so page modules never duplicate connection or caching logic.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from lumen.config import get_settings
from lumen.dashboard.data import (
    LatencySummary,
    artifact_path,
    frame_latency_summary,
    run_label,
)
from lumen.eval.runtime import RuntimeEvaluation, evaluate_runtime
from lumen.storage import Repository, StoredRun

ACTIVE_RUN_KEY = "selected_run_id"


@st.cache_resource
def _open_repository(database_url: str) -> Repository:
    """Create one repository per database URL for this Streamlit process."""
    repository = Repository.from_url(database_url)
    repository.initialize()
    return repository


@st.cache_data(show_spinner=False)
def cached_latency(frames_path: str | None, modified_ns: int) -> LatencySummary:
    """Cache frame latency stats until ``frames.jsonl`` changes."""
    _ = modified_ns
    return frame_latency_summary(Path(frames_path) if frames_path is not None else None)


@st.cache_data(show_spinner=False)
def cached_runtime_evaluation(
    manifest_json: str,
    frames_path: str | None,
    modified_ns: int,
) -> RuntimeEvaluation:
    """Cache runtime and stage latency evaluation until ``frames.jsonl`` changes."""
    from lumen.schemas import RunManifest

    _ = modified_ns
    manifest = RunManifest.model_validate_json(manifest_json)
    return evaluate_runtime(manifest, Path(frames_path) if frames_path is not None else None)


def load_repository() -> Repository:
    """Connect to and ping the configured Lumen repository, stopping on failure."""
    settings = get_settings()
    try:
        repository = _open_repository(settings.database_url)
        repository.ping()
    except Exception as exc:
        st.error(f"Database unavailable: {exc}", icon=":material/error:")
        st.stop()
    return repository


def get_run_latency(run: StoredRun) -> LatencySummary:
    """Return cached latency summary for ``run``."""
    frames_path = artifact_path(run, run.manifest.outputs.get("frames"))
    modified_ns = frames_path.stat().st_mtime_ns if frames_path is not None else 0
    return cached_latency(
        str(frames_path) if frames_path is not None else None,
        modified_ns,
    )


def get_run_runtime(run: StoredRun) -> RuntimeEvaluation:
    """Return cached runtime evaluation (frame + stage latencies) for ``run``."""
    frames_path = artifact_path(run, run.manifest.outputs.get("frames"))
    modified_ns = frames_path.stat().st_mtime_ns if frames_path is not None else 0
    return cached_runtime_evaluation(
        run.manifest.model_dump_json(),
        str(frames_path) if frames_path is not None else None,
        modified_ns,
    )


def active_run(runs: list[StoredRun]) -> StoredRun | None:
    """Return the currently selected run from session state, defaulting to newest."""
    if not runs:
        return None
    runs_by_id = {run.manifest.run_id: run for run in runs}
    selected_id = st.session_state.get(ACTIVE_RUN_KEY)
    if selected_id in runs_by_id:
        return runs_by_id[selected_id]
    st.session_state[ACTIVE_RUN_KEY] = runs[0].manifest.run_id
    return runs[0]


def render_run_selector(
    runs: list[StoredRun],
    *,
    key: str = "run_selector_inline",
    label: str = "Active run",
) -> StoredRun | None:
    """Render a run selector synced to ``st.session_state[ACTIVE_RUN_KEY]``."""
    if not runs:
        return None
    runs_by_id = {run.manifest.run_id: run for run in runs}
    run_ids = [run.manifest.run_id for run in runs]
    current = st.session_state.get(ACTIVE_RUN_KEY, run_ids[0])
    if current not in runs_by_id:
        current = run_ids[0]
    selected_id = st.selectbox(
        label,
        options=run_ids,
        index=run_ids.index(current),
        format_func=lambda run_id: run_label(runs_by_id[run_id]),
        key=key,
    )
    st.session_state[ACTIVE_RUN_KEY] = selected_id
    return runs_by_id[selected_id]
