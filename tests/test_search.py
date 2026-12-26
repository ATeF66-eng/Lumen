"""Search finds only what an account may open, in English and Arabic, and filters never lose the open observation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import palette as palette_module
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.registry import PAGES, TOOL_PAGES
from lumen.dashboard.runtime import _open_repository
from lumen.dashboard.search import MOST_WORDS, Choice, find, fold, search_word, words_of
from lumen.schemas import EventType, ReviewStatus
from lumen.storage import EventFilter
from tests.test_reports import DAY, R, account, add

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
PASSWORD = "A long password for tests only"
MENU = (*PAGES, *TOOL_PAGES)


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_SECRET": "search-signing-value-0001-abcdefghijk",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        get_settings.cache_clear()
        _open_repository.clear()
        clear_auth_context_cache()

    fresh()
    yield
    fresh()


@pytest.fixture
def filled(repository, tmp_path):
    """Two cameras, three kinds, and a video without a real time."""
    add(repository, tmp_path, "rec-a", DAY + timedelta(hours=8), reviews=(R.PENDING, R.CONFIRMED, R.DISMISSED), zone="weld_line")
    add(repository, tmp_path, "rec-b", DAY + timedelta(days=1, hours=8), camera="gate", reviews=(R.PENDING,) * 2,
        kind=EventType.POSSIBLE_MISSING_PPE, zone="gate-1")
    add(repository, tmp_path, "rec-c", DAY + timedelta(days=2), camera="secret-cam", reviews=(R.PENDING,) * 4,
        kind=EventType.POSSIBLE_PHONE_USE, zone="secret-zone")
    return repository


def look(repository, query: str, context=None, **more):
    return find(context or account(Role.ADMIN), repository, MENU, query, **more)


# ---------- Finding ----------


@pytest.mark.parametrize(("query", "count"), [
    ("helmet", 2), ("HELMET vest", 2), ("خوذة", 2), ("الخوذة", 2), ("خوذه", 2), ("هاتف", 4), ("phone", 4),
    ("مؤكدة", 1), ("موكده", 1), ("confirmed", 1), ("confirmed gate", 0), ("2026-11-02", 3), ("gate 2026-11-03", 2),
    ("rec-a-1", 1), ("weld_line", 3), ("weld%line", 0), ("100%", 0), ("_", 3), ("nothing-like-this", 0),
])
def test_what_words_find(filled, query, count) -> None:
    found = look(filled, query)
    assert found.events_total == count and len(found.events) == min(8, count)


def test_pages_cameras_and_recordings(filled) -> None:
    def titles(query):
        return [page.title for page in look(filled, query).pages]

    assert titles("") == [page.title for page in MENU]
    assert titles("zones") == ["Zones & Workstations", "Draw Zones"]
    assert "Alerts" in titles("التنبيهات") and "Alerts" in titles("تنبيهات") and "Workers" in titles("عمال")
    assert look(filled, "gate").cameras == ("gate",)
    found = look(filled, "2026-11-03")
    assert [run.manifest.run_id for run in found.runs] == ["rec-b"] and found.runs_total == 1
    assert look(filled, "").events == () and look(filled, "").runs == ()


def test_private_things_are_never_searched(repository, tmp_path) -> None:
    add(repository, tmp_path / "hidden-folder", "rec", DAY, reviews=(R.PENDING,), video_path="C:/people/ahmed.mp4")
    repository.review_event("rec-0", R.CONFIRMED, note="spoke with samira")
    for query in ("ahmed", "samira", "hidden-folder", "people", ".mp4", "output_dir"):
        assert look(repository, query).nothing, query


def test_long_and_strange_queries_stay_small(filled) -> None:
    assert len(words_of("a " * 500)) == MOST_WORDS and len(words_of("x" * 5000)[0]) == 80
    for query in ("'; DROP TABLE events; --", "\\", "%" * 80, "\x00", "🙂", "٢٠٢٦"):
        look(filled, query)
    assert filled.event_page(EventFilter()).total == 9
    assert fold("أُعيد") == fold("اعيد") and fold("Señal") == "senal"


def test_a_reviewer_finds_only_the_own_camera(filled) -> None:
    reviewer = account(Role.REVIEWER, "gate")
    for query in ("secret-cam", "secret-zone", "secret", "phone", "rec-c", "rec-a", "2026-11-04"):
        found = find(reviewer, filled, (), query)
        assert found.nothing and (found.events_total, found.runs_total) == (0, 0), query
    assert find(reviewer, filled, (), "pending").events_total == 2
    assert filled.scoped_to(frozenset({"gate"})).camera_ids() == ["gate"]
    assert filled.scoped_to(frozenset({"gate"})).zone_ids() == ["gate-1"]
    assert filled.zone_ids("cam01") == ["weld_line"]


def test_a_guest_finds_nothing_at_all(filled) -> None:
    assert find(account(Role.GUEST), filled, (), "gate").nothing


def test_days_follow_the_clock_of_the_site(repository, tmp_path) -> None:
    add(repository, tmp_path, "late", datetime(2026, 11, 2, 23, tzinfo=UTC), reviews=(R.PENDING,), offsets=[0])
    assert look(repository, "2026-11-03", timezone="Africa/Cairo").events_total == 1
    assert look(repository, "2026-11-02", timezone="Africa/Cairo").events_total == 0
    word = search_word("2026-11-03", "Africa/Cairo")
    assert word.start == datetime(2026, 11, 2, 22, tzinfo=UTC)


# ---------- Filters ----------


@pytest.mark.parametrize(("choice", "count"), [
    (Choice(), 9), (Choice(camera="gate"), 2), (Choice(run="rec-a"), 3), (Choice(zone="weld_line"), 3),
    (Choice(kind=EventType.POSSIBLE_PHONE_USE), 4), (Choice(status=ReviewStatus.PENDING), 7),
    (Choice(first=date(2026, 11, 3)), 6), (Choice(last=date(2026, 11, 3)), 5), (Choice(first=date(2026, 11, 3), last=date(2026, 11, 3)), 2),
    (Choice(text="helmet", camera="gate", status=ReviewStatus.PENDING, first=date(2026, 11, 3)), 2),
    (Choice(camera="gate", zone="weld_line"), 0),
])
def test_filters_combine(filled, choice, count) -> None:
    assert filled.event_page(choice.filters("UTC", 50)).total == count


def test_every_filter_that_is_set_has_a_label() -> None:
    choice = Choice("x", date(2026, 1, 1), date(2026, 1, 2), "cam", "run", "zone", EventType.ZONE_ENTRY, ReviewStatus.PENDING)
    assert set(choice.active(str)) == set(Choice.__dataclass_fields__) and Choice().active(str) == {}


# ---------- The pages ----------


@pytest.fixture
def staff(filled):
    service = AuthService(filled.database, get_settings())
    service.bootstrap_admin(username="boss", password=PASSWORD)

    class Staff:
        auth = service

        def token(self, role: Role, *cameras: str) -> str:
            user = service.create_user(username=role.value, password=PASSWORD, role=role)
            if cameras:
                service.set_camera_grants(user.user_id, list(cameras), actor=_cli_actor())
            return service.authenticate_password(identifier=role.value, password=PASSWORD).token

    return Staff()


def start(token: str, page: str | None = "events_review") -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    if page:
        at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.text) for item in group]
    return " ".join([*parts, *(item.value.to_string() for group in (at.table, at.dataframe) for item in group)])


def box(at: AppTest, name: str):
    """Return the box of a filter. Its key holds a number that grows."""
    return next(item for kind in (at.selectbox, at.text_input, at.date_input) for item in kind
                if (item.key or "").startswith("events_find_") and f"_{name}" in item.key)


def test_filters_on_the_page_keep_the_open_observation(staff, repository, tmp_path) -> None:
    add(repository, tmp_path, "many", DAY + timedelta(days=5), camera="gate", hours=3, reviews=(R.PENDING,) * 120)
    at = start(staff.token(Role.OPERATOR))
    at.segmented_control(key="events_review_queue").set_value("Find in all recordings").run()
    assert "**129 observations**" in text(at) and "No filters are set" in text(at)
    box(at, "camera").set_value("cam01").run()
    assert "**3 observations**" in text(at)
    box(at, "open").set_value("rec-a-1").run()
    at.button(key="events_find_clear").click().run()
    assert not at.exception, at.exception
    # Everything is listed again, and the open one stays open although it is far down.
    assert "**129 observations**" in text(at) and box(at, "open").value == "rec-a-1"
    at.button(key="events_find_next").click().run()
    assert "Showing 51–100 of 129" in text(at) and box(at, "open").value == "rec-a-1"
    at.button(key="events_find_next").click().run()
    assert "Showing 101–129 of 129" in text(at) and at.button(key="events_find_next").disabled
    at.button(key="events_find_back").click().run()
    # Another filter starts at its first page again.
    box(at, "status").set_value(ReviewStatus.PENDING).run()
    assert "Showing 1–50 of 127" in text(at) and box(at, "open").value == "rec-a-1"
    at.button(key="events_find_drop_status").click().run()
    assert "No filters are set" in text(at)


def test_nothing_fits_on_the_page(staff) -> None:
    at = start(staff.token(Role.VIEWER))
    at.segmented_control(key="events_review_queue").set_value("Find in all recordings").run()
    box(at, "text").set_value("nothing-like-this").run()
    assert not at.exception and "**0 observations**" in text(at)
    box(at, "text").set_value("").run()
    box(at, "first").set_value(date(2026, 11, 4)).run()
    box(at, "last").set_value(date(2026, 11, 2)).run()
    assert "The last day is before the first" in text(at)


def test_a_reviewer_who_loses_a_camera_loses_the_search(staff) -> None:
    at = start(staff.token(Role.REVIEWER, "gate", "secret-cam"))
    at.segmented_control(key="events_review_queue").set_value("Find in all recordings").run()
    assert "**6 observations**" in text(at) and "cam01" not in text(at)
    box(at, "camera").set_value("secret-cam").run()
    box(at, "open").set_value("rec-c-1").run()
    user = staff.auth.get_user_by_username("reviewer")
    staff.auth.set_camera_grants(user.user_id, ["gate"], actor=_cli_actor())
    clear_auth_context_cache()
    at.run()
    assert not at.exception, at.exception
    assert "**2 observations**" in text(at) and "secret" not in text(at)
    assert not any("secret" in str(option) for item in at.selectbox for option in item.options)


@pytest.fixture
def always_open(monkeypatch):
    """A test always draws the whole page, which closes a dialog. So its content is drawn on the page instead."""
    monkeypatch.setattr(palette_module, "render_palette", lambda _context, pages: palette_module.render_search(tuple(pages)))


def palette(at: AppTest, query: str) -> AppTest:
    next(item for item in at.text_input if (item.key or "").startswith("lumen_palette_query_")).set_value(query).run()
    assert not at.exception, at.exception
    return at


def hits(at: AppTest) -> dict[str, object]:
    return {item.label: item for item in at.button if (item.key or "").startswith("lumen_palette_hit_")}


def test_the_dialog_opens_an_observation(staff, always_open) -> None:
    at = palette(start(staff.token(Role.OPERATOR), None), "helmet")
    found = hits(at)
    assert sum("gate" in label for label in found) == 2 and "See all 2 with filters" in found
    found["See all 2 with filters"].click().run()
    assert not at.exception, at.exception
    assert "**2 observations**" in text(at) and "Words: helmet" in str([item.label for item in at.button])
    found = hits(palette(at, "rec-c-1"))
    next(item for label, item in found.items() if "secret-cam" in label and "Possible phone use" in label).click().run()
    assert not at.exception, at.exception
    # One observation opens in the queue of its own recording.
    assert at.selectbox(key="event_selector").value == "rec-c-1" and at.segmented_control(key="events_review_queue").value == "In order of time"


def test_an_observation_deleted_after_the_search(staff, always_open, filled) -> None:
    at = palette(start(staff.token(Role.OPERATOR), None), "rec-c-1")
    filled.purge(0)
    next(item for label, item in hits(at).items() if "Possible phone use" in label).click().run()
    assert not at.exception, at.exception


def test_the_button_opens_the_dialog(staff) -> None:
    at = start(staff.token(Role.VIEWER), None)
    assert not hits(at)
    at.button(key="lumen_palette_open").click().run()
    assert "Overview" in hits(at) and not at.exception


def test_the_dialog_offers_only_the_own_menu(staff, always_open) -> None:
    at = start(staff.token(Role.REVIEWER, "gate"), None)
    assert set(hits(at)) == {"Live Monitoring", "Events & Review"}
    found = hits(palette(at, "alerts"))
    assert found == {}
    assert "Alerts" not in hits(palette(start(staff.token(Role.VIEWER), None), "alerts"))


def test_a_role_that_changed_while_the_dialog_was_open(staff, always_open) -> None:
    at = start(staff.token(Role.ENGINEER), None)
    assert "Rule Builder" in hits(palette(at, "rule"))
    user = staff.auth.get_user_by_username("engineer")
    staff.auth.change_user_role(user.user_id, new_role=Role.VIEWER, actor=_cli_actor())
    clear_auth_context_cache()
    at.run()
    # The account has to sign in again, and nothing of the search is left on the screen.
    assert "Rule Builder" not in hits(at) and not any("lumen_palette" in (item.key or "") for item in at.button)


def test_a_guest_sees_no_search_and_no_page_names(staff) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = staff.token(Role.GUEST)
    at.run()
    assert not at.exception and not any("lumen_palette" in (item.key or "") for item in at.button)
    assert "Rule Builder" not in text(at) and "Alerts" not in text(at)


def test_the_script_listens_once() -> None:
    script = (APP.parent / "assets/effects.js").read_text(encoding="utf-8")
    assert "if (window.lumenEffects) return;" in script and script.count('addEventListener("keydown"') == 1
