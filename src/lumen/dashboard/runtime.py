"""Shared Streamlit runtime access for dashboard pages.

Centralizes cached repository access, runtime latency caching, and active-run
selection so page modules never duplicate connection or caching logic.
"""

from __future__ import annotations

import inspect
import logging
import threading
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary, WeakSet

import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import Settings, get_settings
from lumen.dashboard.data import (
    LatencySummary,
    artifact_path,
    frame_latency_summary,
    recorded_ml_runs,
    run_label,
)
from lumen.dashboard.i18n import own, words_of
from lumen.eval.runtime import RuntimeEvaluation, evaluate_runtime
from lumen.storage import Repository, StorageError, StoredRun

logger = logging.getLogger(__name__)

_CACHED_REPOSITORIES_LOCK = threading.Lock()
_CACHED_REPOSITORIES: WeakSet[Repository] = WeakSet()
_CACHED_PUBLIC_GENERATIONS: WeakKeyDictionary[Repository, tuple[str, int]] = WeakKeyDictionary()


def _dispose_repository(repository: Repository | None) -> None:
    """Safely dispose a cached repository engine when evicted or cleared."""
    if repository is None:
        return
    with _CACHED_REPOSITORIES_LOCK:
        _CACHED_REPOSITORIES.discard(repository)
        _CACHED_PUBLIC_GENERATIONS.pop(repository, None)
    with suppress(Exception):
        repository.dispose()


def _dispose_stale_public_repositories(public_output_dir: str, current_generation: int) -> None:
    """Dispose cached public repositories whose generation predates ``current_generation``."""
    stale: list[Repository] = []
    with _CACHED_REPOSITORIES_LOCK:
        for repo, (out_dir, gen) in list(_CACHED_PUBLIC_GENERATIONS.items()):
            if out_dir == public_output_dir and gen < current_generation:
                stale.append(repo)
                _CACHED_REPOSITORIES.discard(repo)
                _CACHED_PUBLIC_GENERATIONS.pop(repo, None)
    for repo in stale:
        with suppress(Exception):
            repo.dispose()


def clear_cached_repositories() -> None:
    """Dispose all cached repository engines before clearing Streamlit's resource cache."""
    with _CACHED_REPOSITORIES_LOCK:
        cached = list(_CACHED_REPOSITORIES)
        _CACHED_REPOSITORIES.clear()
        _CACHED_PUBLIC_GENERATIONS.clear()
    for repository in cached:
        with suppress(Exception):
            repository.dispose()
    _open_repository.clear()


_CACHE_RESOURCE_KWARGS: dict[str, Any] = {}
if "on_release" in inspect.signature(st.cache_resource).parameters:
    _CACHE_RESOURCE_KWARGS["on_release"] = _dispose_repository


@st.cache_resource(**_CACHE_RESOURCE_KWARGS)
def _open_repository(
    database_url: str,
    read_only: bool = False,
    public_output_dir: str | None = None,
    cache_generation: int = 0,
) -> Repository:
    """Create one repository per database URL and cache generation for this Streamlit process."""
    if public_output_dir is not None:
        from lumen.demo.public import open_verified_public_repository

        repository = open_verified_public_repository(
            output_dir=Path(public_output_dir),
            database_url=database_url,
            read_only=True,
            expected_generation=cache_generation if cache_generation > 0 else None,
        )
    else:
        repository = Repository.from_url(database_url, read_only=read_only)
        if not read_only:
            repository.initialize()
    with _CACHED_REPOSITORIES_LOCK:
        _CACHED_REPOSITORIES.add(repository)
        if public_output_dir is not None:
            _CACHED_PUBLIC_GENERATIONS[repository] = (public_output_dir, cache_generation)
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
    from lumen.demo.public import (
        PublicDemoError,
        PublicDemoGenerationMismatchError,
        ensure_public_demo,
        public_demo_generation,
        public_demo_is_ready,
    )

    if settings.demo_auto_seed:
        try:
            if not public_demo_is_ready(settings):
                clear_cached_repositories()
            bootstrap = ensure_public_demo(settings)
            if bootstrap.seeded:
                # A rebuild replaces the isolated SQLite file; dispose and drop
                # any cached read-only engine so later reruns cannot keep a deleted inode.
                clear_cached_repositories()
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

    public_dir = str(settings.public_demo_paths.output_dir)
    for _attempt in range(3):
        try:
            generation = public_demo_generation(settings)
            _dispose_stale_public_repositories(public_dir, generation)
            repository = _open_repository(
                settings.effective_database_url,
                read_only=True,
                public_output_dir=public_dir,
                cache_generation=generation,
            )
            if repository.database.is_disposed:
                _dispose_repository(repository)
                continue
            if public_demo_generation(settings) != generation:
                _dispose_stale_public_repositories(public_dir, public_demo_generation(settings))
                continue
            return repository
        except PublicDemoGenerationMismatchError:
            clear_cached_repositories()
            continue
        except StorageError:
            clear_cached_repositories()
            continue
        except Exception:
            logger.exception("public demo repository could not be opened read-only")
            st.error(
                "The read-only public demonstration repository is unavailable.",
                icon=":material/error:",
            )
            st.stop()

    logger.error("public demo repository could not stabilize across concurrent rebuilds")
    st.error(
        "The read-only public demonstration repository is unavailable.",
        icon=":material/error:",
    )
    st.stop()


def load_repository() -> Repository:
    """Return the repository, limited to what the signed-in person may read.

    Someone without any read permission, such as a Guest, is stopped here even if a page forgets
    to check.
    """
    from lumen.dashboard.auth import current_auth_context

    context = current_auth_context()
    if context is not None and not get_settings().is_public_demo and not (
        context.can(Permission.RUNS_READ) or context.can(Permission.EVENTS_READ)
    ):
        st.error("Access denied: this account cannot open site data.", icon=":material/block:")
        st.stop()
    repository = connect_repository()
    if context is None or get_settings().is_public_demo:
        return repository
    return repository.scoped_to(context.camera_scope)


def connect_repository() -> Repository:
    """Connect to and ping the configured Lumen repository, stopping on failure.

    Only sign-in uses this directly: accounts share the database with the site's data.
    """
    settings = get_settings()
    if settings.is_public_demo:
        for attempt in range(2):
            repository = _prepare_public_repository(settings)
            try:
                repository.ping()
                return repository
            except (StorageError, Exception):
                if attempt == 0 and repository.database.is_disposed:
                    clear_cached_repositories()
                    continue
                logger.exception("public demo repository ping failed")
                clear_cached_repositories()
                st.error(
                    "The read-only public demonstration repository is unavailable.",
                    icon=":material/error:",
                )
                st.stop()

    try:
        repository = _open_repository(settings.effective_database_url)
        repository.ping()
    except Exception as exc:
        logger.error("Dashboard repository unavailable (%s)", type(exc).__name__)
        st.error(
            "Database unavailable. Check the dashboard repository connection.",
            icon=":material/error:",
        )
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


def set_run_selection(key: str, run_id: str) -> None:
    """Set the destination page's selection before its widget is rendered."""
    st.session_state[f"{key}_selection"] = run_id
    st.session_state[key] = run_id


def render_run_selector(
    runs: list[StoredRun],
    *,
    key: str,
    label: str = "Active run",
) -> StoredRun | None:
    """Persist each page's selection after Streamlit cleans up its widget state."""
    if not runs:
        return None
    runs_by_id = {run.manifest.run_id: run for run in runs}
    run_ids = [run.manifest.run_id for run in runs]
    labels = {run_id: run_label(run) for run_id, run in runs_by_id.items()}
    label_counts = Counter(labels.values())
    for run_id, label_text in labels.items():
        if label_counts[label_text] > 1:
            labels[run_id] = f"{label_text} · {own(run_id)}"
    preferred = recorded_ml_runs(runs)
    default = preferred[0] if preferred else (runs[0] if get_settings().is_public_demo else None)
    saved_key = f"{key}_selection"
    current = st.session_state.get(saved_key)
    if current not in runs_by_id and default is not None:
        current = default.manifest.run_id
    if current not in runs_by_id:
        current = None
    selected_id = st.selectbox(
        label,
        options=run_ids,
        index=run_ids.index(current) if current is not None else None,
        format_func=words_of(labels),
        key=key,
    )
    st.session_state[saved_key] = selected_id
    return runs_by_id.get(selected_id)
