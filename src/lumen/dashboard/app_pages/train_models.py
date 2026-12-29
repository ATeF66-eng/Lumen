"""Train Models page — improve the detection models with reviewed events."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from lumen.auth.audit import SecurityAuditError
from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import ConfigError, get_settings
from lumen.dashboard.auth import (
    enforce_dashboard_auth,
    get_dashboard_auth_service,
    require_backend_permission,
    require_dashboard_access,
)
from lumen.dashboard.components import data_table, empty_state, panel, render_page_header
from lumen.dashboard.illustrations import illustration
from lumen.dashboard.model_training import (
    Job,
    latest_jobs,
    model_in_use,
    read_job,
    running_job,
    start_training,
    stop_training,
    use_configured_model,
    use_model,
)
from lumen.dashboard.registry import TOOL_PAGES
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.usb_panel import live_detection_running
from lumen.eval.review_learning import MIN_IMAGES, MIN_RECORDINGS
from lumen.eval.review_training import count_reviews

PAGE = next(page for page in TOOL_PAGES if page.slug == "train-models")
MODEL_LABELS = {"phone": "Phones", "ppe": "Helmets and vests", "person": "People"}
_FLASH_KEY = "train_models_flash"


def _apply(auth: AuthContext, action: str, model: str, change: Callable[[], Any], done: str) -> None:
    """Run one change, record it, and show the result after the page reloads."""
    try:
        require_backend_permission(auth, Permission.MODELS_MANAGE)
        if action == "model.training_started":
            require_backend_permission(auth, Permission.REVIEW_EXPORT)
            audit = get_dashboard_auth_service()
            if (
                not auth.is_authenticated
                or auth.auth_method != "session"
                or not auth.user_id
                or not auth.session_id
                or audit is None
                or audit.read_only
            ):
                raise PermissionError("A named account and writable security audit are required.")
        change()
        # For model.training_started, the worker atomically commits both
        # reviews.training_export_requested and model.training_started before
        # accepting the job or processing review data.
        if action != "model.training_started":
            service = get_dashboard_auth_service() if auth.is_authenticated else None
            if service is not None and not service.read_only:
                service.record_audit_event(
                    actor=auth, action=action, outcome="success", target_type="model",
                    target_id=model, fail_closed=False,
                )
    except (SecurityAuditError, PermissionError, ValueError, OSError, RuntimeError) as exc:
        st.error(f"Not done: {exc}")
    else:
        st.session_state[_FLASH_KEY] = done
        st.rerun(scope="app")


def _launch_training(model: str, auth: AuthContext) -> Job:
    audit = get_dashboard_auth_service()
    if (
        not auth.is_authenticated
        or auth.auth_method != "session"
        or not auth.user_id
        or not auth.session_id
        or audit is None
        or audit.read_only
    ):
        raise PermissionError("A named account and writable security audit are required.")
    return start_training(model, actor=auth, auth_service=audit)


@st.fragment(run_every=3)
def _render_progress(job: Job) -> None:
    auth = enforce_dashboard_auth()
    if not auth.can(Permission.MODELS_MANAGE):
        st.stop()
    job = read_job(job.folder)
    if not job.running:
        st.rerun(scope="app")
    st.progress(job.progress, text=f"{MODEL_LABELS[job.model]} · {job.step}")
    st.caption("You can leave this page. Live detection stays off until training ends.")
    if st.button("Stop training", key="train_stop"):
        _apply(auth, "model.training_stopped", job.model, lambda: stop_training(job), "Training stopped.")


def _score_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for label, part in (("Your held-out reviews", "reviews"), ("Older test images", "general")):
        for name, key in (("Current", "current"), ("New", "new")):
            score = report[f"{part}_{key}"]
            rows.append({
                "Test": label,
                "Model": name,
                "Found": f"{score['found']} of {score['objects']}",
                "False detections": score["false"],
                "Images": score["images"],
            })
    return rows


def _render_result(job: Job, auth: AuthContext) -> None:
    label = MODEL_LABELS[job.model]
    with panel(f"Last training: {label}", eyebrow="Result", key=f"train_result_{job.model}"):
        if job.report is None:
            st.warning(job.step)
            return
        better = job.report["better"]
        (st.success if better else st.info)(job.report["reason"])
        data_table(
            pd.DataFrame(_score_rows(job.report)),
            key=f"train_scores_{job.model}",
            alt=f"Current and new {label} model on the same test images",
        )
        held_out = job.report["reviews_new"]["images"]
        if held_out < MIN_IMAGES:
            st.caption(
                f"Only {held_out} held-out images were available, so a small difference can be chance. "
                "More reviews give a surer result."
            )
        in_use = model_in_use(job.model) == job.checkpoint
        if better and in_use:
            st.caption("This new model is in use.")
        elif better:
            st.caption("The current model stays in use until you switch.")
            if st.button("Use the new model", type="primary", key=f"train_use_{job.model}"):
                _apply(
                    auth, "model.switched", job.model, lambda: use_model(job),
                    f"{label}: the new model is used from the next recording or live start.",
                )


def render() -> None:
    """Render training from reviews, or explain why it is unavailable."""
    auth = require_dashboard_access(Permission.MODELS_MANAGE, allow_public_demo=True)
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="network")
    if get_settings().is_public_demo:
        empty_state("Not available in the public demo", "Training needs your own reviewed events.")
        return
    repository = load_repository()
    if flash := st.session_state.pop(_FLASH_KEY, None):
        st.success(flash)

    job = running_job()
    if job is not None:
        with panel("Training now", eyebrow="Progress", key="train_progress_panel"):
            # Outside the part that refreshes, so the motion never restarts.
            illustration("training")
            _render_progress(job)

    counts = count_reviews(repository)
    live = live_detection_running()
    with panel(
        "Learn from your reviews",
        eyebrow="Training",
        description=(
            f"Each model needs at least {MIN_IMAGES} images from {MIN_RECORDINGS} recordings; 100 or "
            "more is better. Some recordings are kept aside to test the result."
        ),
        key="train_start_panel",
    ):
        if live:
            st.info("Stop live detection first. Training needs the graphics card.")
        for model, label in MODEL_LABELS.items():
            images, recordings = counts[model]
            enough = images >= MIN_IMAGES and recordings >= MIN_RECORDINGS
            text, action = st.columns([3, 1], vertical_alignment="center")
            text.markdown(f"**{label}** · {images} images from {recordings} recordings")
            if action.button(
                "Train", key=f"train_start_{model}", width="stretch",
                disabled=(
                    not enough or live or job is not None
                    or not get_settings().review_export_allowed
                    or not auth.can(Permission.REVIEW_EXPORT)
                ),
                help=None if enough else "Review more events first.",
            ):
                _apply(
                    auth, "model.training_started", model,
                    lambda model=model: _launch_training(model, auth),
                    f"{label}: training started.",
                )

    for model, last in latest_jobs().items():
        if not last.running and model in MODEL_LABELS:
            _render_result(last, auth)

    try:
        replaced = [model for model in MODEL_LABELS if "_reviews_" in model_in_use(model)]
    except ConfigError as exc:
        st.error(str(exc))
        return
    if replaced:
        with panel(
            "Models trained from your reviews",
            eyebrow="In use",
            description="Go back at any time. The new model file is kept.",
            key="train_in_use_panel",
        ):
            for model in replaced:
                text, action = st.columns([3, 1], vertical_alignment="center")
                text.markdown(f"**{MODEL_LABELS[model]}** · `{model_in_use(model)}`")
                if action.button("Go back", key=f"train_revert_{model}", width="stretch"):
                    _apply(
                        auth, "model.reverted", model,
                        lambda model=model: use_configured_model(model),
                        f"{MODEL_LABELS[model]}: back to the original model.",
                    )


if __name__ == "__main__":
    render()
