"""A name is never translated, also when it is a word of Lumen. Two sites that differ only in their names must look the same.

The first site has names that mean nothing. The second one calls its camera "Open" and its zone "Confirmed". Every page of the
second one has to show exactly what the first one shows, with the other names in the same places. So any place that translates a
name is found, without a list of places.
"""

from __future__ import annotations

import re
import shutil
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from lumen import alerts
from lumen.auth.rbac import Role
from lumen.auth.service import AuthService
from lumen.config import get_settings
from lumen.dashboard import i18n, preferences, rule_drafts
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.i18n import catalog, own, translate, translate_html, word_parts
from lumen.dashboard.report_schedules import authorized_report_schedules
from lumen.dashboard.rule_drafts import authorized_rule_drafts
from lumen.dashboard.runtime import _open_repository
from lumen.reporting.schedule import Plan
from lumen.schemas import ReviewStatus
from lumen.storage import Repository, WorkerRegister
from tests.test_i18n import ARABIC, staff, start, words  # noqa: F401
from tests.test_i18n import _settings as _settings  # noqa: PLC0414
from tests.test_reports import DAY, PASSWORD, SIX_TWO_ONE_ONE, add

# ruff: noqa: F811

#: What the first site calls something, and the word of Lumen the second one uses for it. Both sort the same way.
NAMES = {
    "camera": ("Zqa", "Open"), "yard": ("Zqa b", "Open yard"), "zone": ("Zqzone", "Confirmed"), "station": ("Zqstation", "Save"),
    "video": ("Zqvideo", "Settings"), "worker": ("Zqworker", "Unknown"), "draft": ("Zqdraft", "Nothing changes."),
    "note": ("Zqnote", "Not known: Everything."), "plan": ("Zqplan", "Overview"), "review": ("Zqreview", "Pending review"),
    "person": ("Zqperson", "Search"), "place": ("Zqplace", "Evidence"), "chat": ("Zqchat", "Latest alerts"),
}
PAGES = ("overview", "events_review", "live_monitoring", "analytics_reports", "scheduled_reports", "alerts", "settings_access",
         "system_health", "detection_tracking", "rule_builder", "upload_run", "workers", "zones_workstations", "train_models")
REAL = Path(__file__).resolve().parents[1] / "configs"


def test_the_words_are_really_words_of_lumen() -> None:
    """Otherwise the comparison below would prove nothing."""
    for name, (neutral, word) in NAMES.items():
        assert ARABIC.search(translate(word, "ar")), name
        assert translate(neutral, "ar") == neutral


def build(repository, root: Path, monkeypatch, side: int) -> tuple[str, str]:
    names = {key: pair[side] for key, pair in NAMES.items()}
    camera, zone = names["camera"], names["zone"]
    for folder in ("zones", "workstations"):
        (root / "configs" / folder).mkdir(parents=True)
    shutil.copy(REAL / "final_config.yaml", root / "configs")
    shape = {"id": zone, "name": names["place"], "camera_id": camera, "resolution": [1280, 720], "kind": "work_area",
             "polygon": [[10, 10], [900, 10], [900, 700]]}
    (root / "configs/zones/file.yaml").write_text(yaml.safe_dump({
        "schema_version": "1.3", "camera_id": camera, "resolution": [1280, 720], "zones": [shape]}), encoding="utf-8")
    (root / "configs/workstations/file.yaml").write_text(yaml.safe_dump({
        "id": "bench", "name": names["station"], "camera_id": camera, "zone_ids": [zone], "expected_occupancy": [
            {"days": ["mon"], "start_time": "06:00", "end_time": "18:00", "timezone": "UTC"}]}), encoding="utf-8")
    monkeypatch.setattr(rule_drafts, "_ROOT", root)
    file = f"/videos/{names['video']}"
    add(repository, root, "run-1", DAY + timedelta(hours=8), camera=camera, zone=zone, reviews=SIX_TWO_ONE_ONE, video_path=file,
        params={"zone_name": names["place"]})
    add(repository, root, "run-2", DAY + timedelta(hours=6), camera=names["yard"], zone=zone, reviews=(ReviewStatus.PENDING,),
        video_path=file)
    repository.review_event("run-1-0", ReviewStatus.UNCERTAIN, note=names["review"], actor=names["person"])
    WorkerRegister(repository.database).add(names["worker"], employee_number="7", actor=names["person"])
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="boss", password=PASSWORD)
    user = service.get_user_by_username("boss")
    service.create_user(username="other", display_name=names["person"], password=PASSWORD, role=Role.VIEWER)
    preferences.save(service.account_context(user.user_id), {"language": "ar"})
    context = service.account_context(user.user_id)
    draft = authorized_rule_drafts(context, repository, models=lambda config, roots: ()).new(
        names["draft"], camera, "final_config.yaml", zones_name="file.yaml", workstation_names=["file.yaml"], note=names["note"])
    authorized_rule_drafts(context, repository, models=lambda config, roots: ()).duplicate(draft.draft_id, names["draft"])
    schedule = authorized_report_schedules(context, service, get_settings()).create(Plan(
        name=names["plan"], kind="daily", timezone="UTC", recipients=(user.user_id,), cameras=(camera,)))
    rules = alerts.AlertRules(enabled=True, chat_id=5, chat_name=names["chat"])
    alerts.save_rules(get_settings(), rules)
    alerts._record(get_settings(), alerts.Alert(
        alerts.EventType.POSSIBLE_PHONE_USE, camera, camera, DAY, zone_id=zone), "sent")
    return schedule.schedule_id, service.authenticate_password(identifier="boss", password=PASSWORD).token


def seen(at: AppTest) -> list[str]:
    """Return everything a person reads: texts, choices of boxes, and cells of tables."""
    found = words(at)
    for kind in ("selectbox", "multiselect", "radio", "segmented_control", "pills"):
        for box in at.get(kind):
            found += [f"choice: {getattr(option, 'content', option)}" for option in getattr(box, "options", ())]
    for table in (*at.table, *at.dataframe):
        found += [f"head: {name}" for name in table.value.columns]
        found += [f"cell of {column}: {cell}" for column in table.value.columns for cell in table.value[column]]
    assert not [text for text in found if re.search("[\u2063\ue000-\uf8ff]", text)], "a mark reached the browser"
    return found


def visit(at: AppTest, page: str) -> list[str]:
    """Open what a page keeps behind a choice too."""
    found = seen(at)
    if page == "events_review":
        for queue in at.segmented_control(key="events_review_queue").options[1:]:
            at.segmented_control(key="events_review_queue").set_value(queue).run()
            assert not at.exception, at.exception
            found += seen(at)
    if page == "analytics_reports":
        at.date_input(key="report_day").set_value(DAY.date()).run()
        at.button(key="report_make").click().run()
        assert not at.exception, at.exception
        found += seen(at)
    if page == "scheduled_reports":
        # The test program would look for the label of a choice, but the page works with the number of the schedule.
        at.session_state["report_plan_which"] = next(iter(at.session_state["_test_schedules"]))
        at.run()
        assert not at.exception, at.exception
        found += seen(at)
    return found


def neutral(text: str) -> str:
    """Take varying parts out: times of now, random numbers, and the order inside the page."""
    text = re.sub(r"\b[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\b[0-9a-f]{12,}\b", "<id>", text)
    text = re.sub(r"\b[0-9a-f]{6,8}\b", "<id>", text)
    return re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?|\b\d+(\.\d+)?\b", "<n>", text)


def _open(at: AppTest, schedule: str) -> AppTest:
    at.session_state["_test_schedules"] = [schedule]
    return at


def show(side: int, page: str, root: Path, monkeypatch) -> list[str]:
    """Build one of the two sites in a folder and a database of its own, and return what a page of it shows."""
    root.mkdir()
    url = f"sqlite:///{(root / 'site.db').as_posix()}"
    monkeypatch.setenv("LUMEN_DATABASE_URL", url)
    monkeypatch.setenv("LUMEN_OUTPUT_DIR", str(root / "out"))
    for forget in (get_settings.cache_clear, _open_repository.clear, clear_auth_context_cache):
        forget()
    repository = Repository.from_url(url)
    repository.initialize()
    try:
        schedule, token = build(repository, root, monkeypatch, side)
        found = [neutral(text) for text in visit(_open(start(token, page), schedule), page)]
    finally:
        repository.dispose()
    if side == 0:
        # Longer names first, so "Zqa b" is not taken for "Zqa".
        for first, second in sorted(NAMES.values(), key=lambda pair: -len(pair[0])):
            found = [text.replace(first, second) for text in found]
    return sorted(found)


@pytest.mark.parametrize("page", PAGES)
def test_a_page_looks_the_same_whatever_the_names_are(page, tmp_path, monkeypatch) -> None:
    lost, added = show(0, page, tmp_path / "neutral", monkeypatch), []
    assert any(ARABIC.search(text) for text in lost)
    for text in show(1, page, tmp_path / "words", monkeypatch):
        lost.remove(text) if text in lost else added.append(text)
    assert (added[:12], lost[:12]) == ([], [])


# ---------- The parts ----------


def test_every_word_part_exists() -> None:
    for text, places in word_parts().items():
        assert text in catalog() and places and max(places) < text.count("{}"), text


def test_a_part_is_a_name_unless_it_is_declared() -> None:
    assert "Confirmed" in translate("Zone Confirmed", "ar") and "Open" in translate("Observations of Open", "ar")
    assert translate("Status: Failed", "ar") != "Status: Failed" and "Failed" not in translate("Status: Failed", "ar")


def test_marked_names_pass_untouched(monkeypatch) -> None:
    assert own("Open") == "Open"
    monkeypatch.setattr(i18n, "current_language", lambda: "ar")
    assert translate(own("Open"), "ar") == "Open" and translate(f"Pending review · {own('Save')}", "ar") == "بانتظار المراجعة · \u2068Save\u2069"
    assert translate(f"**{own('Open')}** · No findings", "ar").startswith("**\u2068Open\u2069** · ")
    assert translate(f"{own('Open yard')} · {own('Save. Settings')}", "ar") == "Open yard · Save. Settings"
    assert translate_html(f"<b>{own('Save')}</b><i>Save</i>") == "<b>Save</b><i>احفظ</i>"
    # A text that was cut in the middle of a name loses the marks and nothing else.
    assert translate(own("Open")[:-1], "ar") == "Open" and own("") == ""


def test_choices_are_names_unless_the_page_translates_them(repository, tmp_path, staff) -> None:
    script = """
import streamlit as st
from lumen.dashboard.i18n import install, set_language, t, words_of
install(); set_language("ar")
st.selectbox("Camera", ["Open", "Save"], key="names")
st.selectbox("Status", ["Open", "Save"], format_func=t, key="words")
st.radio("Models", [1, 2], format_func=words_of({1: "Save", 2: "Search"}), key="labels")
st.text("Save")
"""
    at = AppTest.from_string(script).run()
    assert not at.exception and at.selectbox(key="names").options == ["Open", "Save"]
    assert at.selectbox(key="words").options == ["افتح", "احفظ"] and at.radio(key="labels").options == ["احفظ", "بحث"]
    # What people wrote is not a text of Lumen.
    assert at.text[0].value == "Save"
    at.selectbox(key="words").set_value("Save").run()
    assert at.selectbox(key="words").value == "Save" and at.selectbox(key="names").value == "Open"


def test_english_never_carries_a_mark(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    assert not any("\u2063" in text for text in seen(start(staff(Role.ADMIN), "events_review")))
