"""Workers page and the worker shown on an event."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Permission, Role, has_permission
from lumen.config import get_settings
from lumen.dashboard.data import OVERVIEW_REVIEW_TARGET_KEY
from lumen.dashboard.registry import TOOL_PAGES, permission_for_page
from lumen.schemas import WorkerIdentity
from lumen.storage import Repository
from tests.helpers import make_event, make_manifest

PAGES_DIR = Path(__file__).resolve().parents[1] / "src" / "lumen" / "dashboard" / "app_pages"


@pytest.fixture
def register(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    url = f"sqlite:///{(tmp_path / 'workers.db').as_posix()}"
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(tmp_path / "outputs"))
    for name in ("LUMEN_AUTH_ENABLED", "LUMEN_AUTH_SECRET", "LUMEN_DASHBOARD_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    repository = Repository.from_url(url)
    repository.initialize()
    yield repository
    repository.dispose()
    get_settings.cache_clear()


def page(name: str) -> AppTest:
    return AppTest.from_file(str(PAGES_DIR / f"{name}.py"), default_timeout=30).run()


def test_only_administrators_manage_workers_and_viewers_do_not_see_names() -> None:
    assert any(item.slug == "workers" for item in TOOL_PAGES)
    assert permission_for_page("workers") is Permission.WORKERS_WRITE
    assert [role for role in Role if has_permission(role, Permission.WORKERS_WRITE)] == [Role.ADMIN]
    assert not has_permission(Role.VIEWER, Permission.WORKERS_READ)


def test_add_replace_deactivate_and_erase(register: Repository) -> None:
    app = page("workers")
    assert not app.exception
    app.text_input(key="workers_add_name").input("Sara Ali")
    app = app.button(key="workers_add_submit").click().run()
    assert "Tell the worker first" in app.error[0].value
    assert register.workers.list() == []

    app.text_input(key="workers_add_name").input("Sara Ali")
    app.checkbox(key="workers_add_informed").check()
    app = app.button(key="workers_add_submit").click().run()
    assert not app.exception
    assert "W-001" in app.success[0].value

    app = app.button(key="workers_replace").click().run()
    assert register.workers.get("W-001").tag_code == 1
    app = app.button(key="workers_active").click().run()
    assert register.workers.active_tags() == {}

    assert app.button(key="workers_erase").disabled
    app = app.text_input(key="workers_erase_confirm").input("W-001").run()
    app = app.button(key="workers_erase").click().run()
    assert not app.exception
    assert register.workers.list() == []


def test_public_demo_shows_no_register(register: Repository, monkeypatch: pytest.MonkeyPatch) -> None:
    register.workers.add("Sara Ali", actor="admin")
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    app = page("workers")
    assert "Sara" not in " ".join(str(item.value) for item in (*app.markdown, *app.caption))
    assert not app.button


def test_event_shows_and_corrects_the_worker(register: Repository, tmp_path: Path) -> None:
    register.workers.add("Sara Ali", actor="admin")
    register.workers.add("Omar", actor="admin")
    event = make_event().model_copy(
        update={"worker": WorkerIdentity(worker_id="W-001", tag_code=0, tag_reads=12)}
    )
    register.save_run(make_manifest(), tmp_path, events=[event])
    app = AppTest.from_file(str(PAGES_DIR / "events_review.py"), default_timeout=30)
    app.session_state[OVERVIEW_REVIEW_TARGET_KEY] = (event.run_id, event.event_id)
    app = app.run()
    assert not app.exception
    assert any("W-001" in item.value and "Sara Ali" in item.value for item in app.markdown)
    app.selectbox(key=f"event_worker_{event.event_id}").select("W-002")
    app.text_input(key=f"event_worker_note_{event.event_id}").input("Omar wore the wrong tag")
    app = app.button(key="event_worker_save").click().run()
    assert not app.exception
    linked = register.get_event_worker(event.event_id)
    assert (linked.worker_id, linked.source) == ("W-002", "reviewer")
