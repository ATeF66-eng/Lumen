"""Shared Streamlit runtime access for dashboard pages.

Centralizes cached repository access, runtime latency caching, and active-run
selection so page modules never duplicate connection or caching logic.
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from lumen.config import Settings, get_settings
from lumen.dashboard.data import (
    LatencySummary,
    artifact_path,
    frame_latency_summary,
    run_label,
)
from lumen.eval.runtime import RuntimeEvaluation, evaluate_runtime
from lumen.storage import Repository, StoredRun

ACTIVE_RUN_KEY = "selected_run_id"

logger = logging.getLogger(__name__)


@st.cache_resource
def _open_repository(database_url: str, read_only: bool = False) -> Repository:
    """Create one repository per database URL for this Streamlit process."""
    repository = Repository.from_url(database_url, read_only=read_only)
    if not read_only:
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


def _prepare_public_repository(settings: Settings) -> Repository:
    """Bootstrap, validate, and open the isolated public demo repository read-only."""
    from lumen.demo.public import PublicDemoError, ensure_public_demo, public_demo_is_ready

    if settings.demo_auto_seed:
        try:
            bootstrap = ensure_public_demo(settings)
            if bootstrap.seeded:
                # A rebuild replaces the isolated SQLite file; drop any cached
                # read-only engine so later reruns cannot keep a deleted inode.
                _open_repository.clear()
        except PublicDemoError:
            logger.exception("public demo bootstrap failed")
            st.error(
                "Public demonstration data is unavailable. The isolated synthetic demo "
                "could not be prepared; no operational storage was used.",
                icon=":material/error:",
            )
            st.stop()
        except Exception:
            logger.exception("unexpected public demo bootstrap failure")
            st.error(
                "Public demonstration data is unavailable. The isolated synthetic demo "
                "could not be prepared; no operational storage was used.",
                icon=":material/error:",
            )
            st.stop()
    elif not public_demo_is_ready(settings):
        st.error(
            "Public demonstration data is unavailable and automatic demo seeding is disabled. "
            "Prepare the isolated demo dataset before opening the dashboard.",
            icon=":material/error:",
        )
        st.stop()

    try:
        return _open_repository(settings.effective_database_url, read_only=True)
    except Exception:
        logger.exception("public demo repository could not be opened read-only")
        st.error(
            "The read-only public demonstration repository is unavailable.",
            icon=":material/error:",
        )
        st.stop()


def load_repository() -> Repository:
    """Connect to and ping the configured Lumen repository, stopping on failure."""
    settings = get_settings()
    if settings.is_public_demo:
        repository = _prepare_public_repository(settings)
        try:
            repository.ping()
        except Exception:
            logger.exception("public demo repository ping failed")
            st.error(
                "The read-only public demonstration repository is unavailable.",
                icon=":material/error:",
            )
            st.stop()
        return repository

    try:
        repository = _open_repository(settings.effective_database_url)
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
