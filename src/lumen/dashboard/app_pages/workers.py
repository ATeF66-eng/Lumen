"""Workers page — register workers, print their tags, and remove their stored identity."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.auth import require_backend_permission, require_dashboard_access
from lumen.dashboard.components import data_table, empty_state, panel, render_page_header
from lumen.dashboard.i18n import own
from lumen.dashboard.illustrations import illustration
from lumen.dashboard.registry import TOOL_PAGES
from lumen.dashboard.runtime import load_repository
from lumen.dashboard.worker_tags import tag_sheet_pdf
from lumen.storage import StorageError, Worker, WorkerRegister

PAGE = next(page for page in TOOL_PAGES if page.slug == "workers")
_FLASH_KEY = "workers_flash"
_SELECTED_KEY = "workers_selected"


def _apply(auth: AuthContext, change: Callable[[], str]) -> None:
    """Run one register change and show its result after the page reloads."""
    try:
        require_backend_permission(auth, Permission.WORKERS_WRITE)
        message = change()
    except (StorageError, PermissionError) as exc:
        st.error(f"Not saved: {exc}")
    else:
        st.session_state[_FLASH_KEY] = message
        st.rerun()


def _render_add(register: WorkerRegister, auth: AuthContext) -> None:
    with panel(
        "Add a worker",
        eyebrow="Register",
        description="Lumen gives each worker a permanent ID and their own tag.",
        key="workers_add_panel",
    ):
        with st.form("workers_add_form", clear_on_submit=True):
            name = st.text_input("Full name", max_chars=128, key="workers_add_name")
            number = st.text_input(
                "Employee number (optional)", max_chars=64, key="workers_add_number"
            )
            informed = st.checkbox(
                "This worker has been told that Lumen will recognize their tag",
                key="workers_add_informed",
            )
            submitted = st.form_submit_button("Add worker", type="primary", key="workers_add_submit")
        if submitted and not informed:
            st.error("Tell the worker first, then tick the box.")
        elif submitted:

            def add() -> str:
                worker = register.add(name, employee_number=number, actor=auth.actor_label)
                st.session_state[_SELECTED_KEY] = worker.worker_id
                return f"Added {worker.worker_id}. Print the tag below."

            _apply(auth, add)


def _render_worker(register: WorkerRegister, worker: Worker, auth: AuthContext) -> None:
    worker_id = worker.worker_id
    with panel(
        f"{own(worker_id)} · {own(worker.name)}",
        eyebrow="Tag and status",
        description=(
            "Print both pages at 100% on matte paper. Wear one tag on the chest and one on the back."
        ),
        key="workers_detail_panel",
    ):
        print_col, replace_col, active_col = st.columns(3, gap="small")
        if worker.is_active and worker.tag_code is not None:
            print_col.download_button(
                "Print tag (PDF)",
                data=tag_sheet_pdf(worker_id, worker.tag_code),
                file_name=f"{worker_id}-tag.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
                key="workers_print",
            )
        if replace_col.button(
            "Replace lost tag",
            disabled=not worker.is_active,
            help="The old tag stops working for good.",
            width="stretch",
            key="workers_replace",
        ):
            _apply(auth, lambda: (
                f"{worker_id} now uses tag {register.replace_tag(worker_id, actor=auth.actor_label)}. "
                "Print it and destroy the old one."
            ))
        if active_col.button(
            "Deactivate" if worker.is_active else "Activate",
            help="A deactivated worker is no longer recognized. Past events keep the ID.",
            width="stretch",
            key="workers_active",
        ):

            def toggle() -> str:
                register.set_active(worker_id, not worker.is_active, actor=auth.actor_label)
                return f"{worker_id} is now {'inactive' if worker.is_active else 'active'}."

            _apply(auth, toggle)

        with st.expander("Erase this worker's identity"):
            st.write(
                "Removes the name, employee number, and links to past events for good. "
                f"Recorded video may still show {worker_id}, but nothing links it to a person."
            )
            typed = st.text_input(f"Type {worker_id} to confirm", key="workers_erase_confirm")
            if st.button("Erase identity", disabled=typed.strip() != worker_id, key="workers_erase"):

                def erase() -> str:
                    unlinked = register.erase(worker_id, actor=auth.actor_label)
                    st.session_state.pop(_SELECTED_KEY, None)
                    return f"Erased {worker_id} and removed {unlinked} event link(s)."

                _apply(auth, erase)


def render() -> None:
    """Render the Workers page."""
    auth = require_dashboard_access(Permission.WORKERS_WRITE)
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="tag")
    if get_settings().is_public_demo:
        empty_state(
            "Worker identities are disabled here",
            "The public demonstration stores no worker names or tags.",
        )
        return

    flash = st.session_state.pop(_FLASH_KEY, None)
    if isinstance(flash, str):
        st.success(flash)

    register = load_repository().workers
    workers = register.list()
    add_col, list_col = st.columns([1, 1.25], gap="medium")
    with add_col:
        _render_add(register, auth)
    with list_col, panel("Registered workers", eyebrow="Register", key="workers_list_panel"):
        rows = [
            {
                "ID": worker.worker_id,
                "Name": worker.name,
                "Employee number": worker.employee_number or "",
                "Tag": worker.tag_code,
                "Status": "Active" if worker.is_active else "Inactive",
            }
            for worker in workers
        ]
        if not rows:
            illustration("worker")
        data_table(
            pd.DataFrame(rows) if rows else None,
            hide_index=True,
            key="workers_table",
            empty_title="No workers yet",
            empty_description="Until a worker is added, videos show Person 1, Person 2, and so on.",
        )
    if workers:
        by_id = {worker.worker_id: worker for worker in workers}
        if st.session_state.get(_SELECTED_KEY) not in by_id:
            st.session_state[_SELECTED_KEY] = workers[0].worker_id
        selected = st.selectbox(
            "Manage worker",
            list(by_id),
            format_func=lambda worker_id: f"{worker_id} · {by_id[worker_id].name}",
            key=_SELECTED_KEY,
        )
        _render_worker(register, by_id[selected], auth)


if __name__ == "__main__":
    render()
