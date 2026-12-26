"""An own order of the overview and a tour: remembered for one account, limited by its role, and never in the way."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Permission, Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import preferences
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.overview_layout import CARDS, layout_of, moved
from lumen.dashboard.preferences import CardChoice, Preferences
from lumen.dashboard.registry import GUEST_PAGE, PAGES, TOOL_PAGES
from lumen.dashboard.runtime import _open_repository
from lumen.dashboard.tour import STEPS, steps_for
from tests.test_reports import DAY, SIX_TWO_ONE_ONE, account, add

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
PASSWORD = "A long password for tests only"
USUAL = ["numbers", "attention", "recent"]


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_SECRET": "layout-signing-value-0001-abcdefghijk",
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


def choice(*cards: str, hidden: tuple[str, ...] = ()) -> list[CardChoice]:
    return [CardChoice(id=card, shown=card not in hidden) for card in cards]


def shown(layout) -> list[str]:
    return [item.id for item in layout if item.shown]


# ---------- The order ----------


def test_the_usual_order_is_what_was_there_before() -> None:
    assert shown(layout_of(account(Role.ADMIN), None)) == USUAL


def test_unknown_and_double_cards_mean_nothing_and_new_ones_come_last() -> None:
    saved = choice("recent", "gone", "numbers", "recent", hidden=("numbers",))
    layout = layout_of(account(Role.ADMIN), saved)
    assert [item.id for item in layout] == ["recent", "numbers", "attention", "cameras", "reports", "shortcuts"]
    assert shown(layout) == ["recent", "attention"]


def test_a_card_the_role_may_not_see_is_left_out() -> None:
    limited = account(Role.VIEWER)
    limited = type(limited)(**{**{name: getattr(limited, name) for name in limited.__slots__},
                               "permissions": limited.permissions - {Permission.EVENTS_READ}})
    assert {"attention", "reports"}.isdisjoint(item.id for item in layout_of(limited, choice("attention", "numbers")))


def test_moving_stops_at_the_ends() -> None:
    layout = layout_of(account(Role.ADMIN), None)
    assert moved(layout, "numbers", -1) == layout and moved(layout, "shortcuts", 1) == layout
    assert [item.id for item in moved(layout, "recent", -1)][:3] == ["numbers", "recent", "attention"]


# ---------- Remembering ----------


def test_everybody_has_an_own_file_without_names(tmp_path) -> None:
    preferences.save(account(Role.ADMIN), {"tour_done": True})
    preferences.save(account(Role.VIEWER), {"tour_step": "find"})
    assert preferences.load(account(Role.ADMIN)) == Preferences(tour_done=True)
    assert preferences.load(account(Role.VIEWER)) == Preferences(tour_step="find")
    files = list((tmp_path / "out/preferences").iterdir())
    assert len(files) == 2 and all(file.suffix == ".json" for file in files)
    assert not any(role in file.read_text() + file.name for file in files for role in ("admin", "viewer"))


@pytest.mark.parametrize("body", ["{broken", "[]", '{"version": 2, "tour_done": true}', '{"version": 0, "cards": ["numbers"]}',
                                  '{"version": 1, "overview": [{"id": "../../x"}]}', '{"version": 1, "overview": 5}', " " * 70_000])
def test_a_file_that_cannot_be_used_counts_as_empty(body) -> None:
    preferences.save(account(Role.ADMIN), {"tour_done": True})
    path = preferences._path(account(Role.ADMIN), get_settings())
    path.write_text(body, encoding="utf-8")
    assert preferences.load(account(Role.ADMIN)) == Preferences()
    # Saving again repairs it.
    assert preferences.save(account(Role.ADMIN), {"tour_step": "find"}).tour_step == "find"
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 1


def test_one_change_keeps_the_others() -> None:
    who = account(Role.ADMIN)
    preferences.save(who, {"overview": [item.model_dump() for item in choice("recent")]})
    preferences.save(who, {"tour_done": True})
    assert preferences.load(who).overview == (CardChoice(id="recent"),) and preferences.load(who).tour_done


def test_nobody_without_an_account_saves_anything(tmp_path) -> None:
    with pytest.raises(PermissionError):
        preferences.save(_cli_actor(), {"tour_done": True})
    assert not (tmp_path / "out/preferences").exists()


# ---------- The tour ----------


def test_the_steps_fit_the_menu_and_the_role() -> None:
    menu = (*PAGES, *TOOL_PAGES)
    assert [step.id for step in steps_for(account(Role.ADMIN), menu)] == [step.id for step in STEPS]
    assert "decide" not in {step.id for step in steps_for(account(Role.VIEWER), menu)}
    reviewer = [page for page in PAGES if page.slug in {"live-monitoring", "events-review"}]
    found = {step.id for step in steps_for(account(Role.REVIEWER, "cam01"), reviewer)}
    assert found == {"search", "find", "evidence", "decide", "dash", "live"}
    # No text names a page the person does not have.
    words = " ".join(step.title + step.text for step in steps_for(account(Role.REVIEWER, "cam01"), reviewer))
    assert not any(page.title in words for page in TOOL_PAGES)
    assert len({step.id for step in STEPS}) == len(STEPS) and {step.page for step in STEPS} <= {None, *(page.slug for page in PAGES)}


# ---------- The page ----------


@pytest.fixture
def staff(repository):
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="boss", password=PASSWORD)

    def token(role: Role, *cameras: str) -> str:
        if service.get_user_by_username(role.value) is None:
            user = service.create_user(username=role.value, password=PASSWORD, role=role)
            if cameras:
                service.set_camera_grants(user.user_id, list(cameras), actor=_cli_actor())
        return service.authenticate_password(identifier=role.value, password=PASSWORD).token

    token.service = service
    return token


def start(token: str, at: AppTest | None = None) -> AppTest:
    at = at or AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    clear_auth_context_cache()
    at.run()
    assert not at.exception, at.exception
    return at


def press(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click().run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    return " ".join(item.value for group in (at.markdown, at.caption, at.info, at.subheader) for item in group)


def rows(at: AppTest) -> list[str]:
    return [box.key.removeprefix("overview_layout_show_") for box in at.checkbox if box.key.startswith("overview_layout_show_")]


def test_preview_save_and_restore(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.OPERATOR))
    assert "Needs attention" in text(at) and rows(at)[:3] == USUAL
    before = [metric.value for metric in at.metric]
    press(at, "overview_layout_up_recent")
    assert "This is a preview" in text(at) and rows(at)[:3] == ["numbers", "recent", "attention"]
    at.checkbox(key="overview_layout_show_attention").uncheck().run()
    assert "Needs attention" not in text(at).replace("**", "")
    # What waits for a decision is still there, with the right number.
    assert "1 candidate observation awaits human review" in text(at)
    assert [metric.value for metric in at.metric] == before
    who = staff.service.account_context(staff.service.get_user_by_username("operator").user_id)
    assert preferences.load(who).overview is None
    press(at, "overview_layout_save")
    assert "This is a preview" not in text(at) and shown(preferences.load(who).overview) == ["numbers", "recent"]
    # Another visit shows the same.
    assert rows(start(staff(Role.OPERATOR)))[:3] == ["numbers", "recent", "attention"]
    press(at, "overview_layout_usual")
    assert preferences.load(who).overview is None and rows(at)[:3] == USUAL


def test_cancel_forgets_the_preview(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = press(start(staff(Role.OPERATOR)), "overview_layout_down_numbers")
    press(at, "overview_layout_cancel")
    assert rows(at)[:3] == USUAL and "This is a preview" not in text(at)


def test_two_people_in_the_same_browser(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = press(start(staff(Role.OPERATOR)), "overview_layout_down_numbers")
    press(at, "lumen_tour_start")
    assert "What waits for you" in text(at)
    # The next person signs in without closing the page, and finds nothing of the first one.
    start(staff(Role.VIEWER), at)
    assert rows(at)[:3] == USUAL and "This is a preview" not in text(at) and "What waits for you" not in text(at)


def test_optional_cards_draw(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.VIEWER))
    for card in ("cameras", "reports", "shortcuts"):
        at.checkbox(key=f"overview_layout_show_{card}").check().run()
        assert not at.exception, at.exception
    assert "No camera is being watched right now" in text(at) and "Your inbox is empty" in text(at)


def test_a_role_change_takes_a_card_away(repository, tmp_path, staff, monkeypatch) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    who = account(Role.ADMIN)
    monkeypatch.setattr("lumen.dashboard.overview_layout.CARDS", (*CARDS[:3], CARDS[3].__class__("cameras", "Cameras now", Permission.USERS_WRITE)))
    assert "cameras" in {item.id for item in layout_of(who, choice("cameras", "numbers"))}
    assert "cameras" not in {item.id for item in layout_of(account(Role.VIEWER), choice("cameras", "numbers"))}


def test_the_tour_is_offered_once_and_can_be_taken_again(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.OPERATOR))
    assert "New here?" in text(at)
    press(at, "lumen_tour_no")
    assert "New here?" not in text(at)
    at = start(staff(Role.OPERATOR))
    assert "New here?" not in text(at) and at.button(key="lumen_tour_start").label == "Take the tour"
    press(at, "lumen_tour_start")
    assert "1 of 8" in text(at)


def test_pausing_and_going_on(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = press(start(staff(Role.OPERATOR)), "lumen_tour_start")
    press(press(at, "lumen_tour_next"), "lumen_tour_next")
    assert "Find an observation" in text(at)
    press(at, "lumen_tour_later")
    assert "Find an observation" not in text(at)
    at = start(staff(Role.OPERATOR))
    assert at.button(key="lumen_tour_start").label == "Go on with the tour"
    press(at, "lumen_tour_start")
    assert "Find an observation" in text(at)
    # The page of the step opens, and the tour stays open there.
    press(at, "lumen_tour_go")
    assert "Find an observation" in text(at) and not any(item.key == "lumen_tour_go" for item in at.button)
    while at.button(key="lumen_tour_next").label == "Next":
        press(at, "lumen_tour_next")
    press(at, "lumen_tour_next")
    assert at.button(key="lumen_tour_start").label == "Take the tour" and "New here?" not in text(at)


def test_guests_get_no_tour(staff) -> None:
    at = start(staff(Role.GUEST))
    assert not any((item.key or "").startswith("lumen_tour") for item in at.button)
    assert steps_for(account(Role.GUEST), (GUEST_PAGE,)) == tuple(step for step in STEPS if step.page is None)


def test_a_reviewer_has_a_tour_of_the_own_pages(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = press(start(staff(Role.REVIEWER, "cam01")), "lumen_tour_start")
    assert "1 of 6" in text(at) and "Find anything" in text(at)
