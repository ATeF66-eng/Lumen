"""Arabic: complete, right to left, chosen for each account, and only what people read is ever changed."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from lumen.auth.rbac import Role
from lumen.auth.service import AuthService
from lumen.cli_auth import _cli_actor
from lumen.config import get_settings
from lumen.dashboard import i18n, preferences
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.i18n import catalog, plural, translate, translate_html
from lumen.dashboard.i18n.scan import texts_of
from lumen.dashboard.registry import DEMO_PAGES, GUEST_PAGE, PAGES, TOOL_PAGES
from lumen.dashboard.runtime import _open_repository
from tests.test_reports import DAY, SIX_TWO_ONE_ONE, add

ROOT = Path(i18n.__file__).parents[1]
APP = ROOT / "app.py"
PASSWORD = "A long password for tests only"
ARABIC = re.compile(r"[\u0600-\u06ff]")
#: Texts for logs, for searching, or in Arabic already. Nobody reads them on a page in English.
NOT_SHOWN = re.compile(r"%s|^a (stored|rule draft|replay|part|report|scheduled|notice|visitor)|^A visitor detection process sent|^the (camera worker|evaluation process) sent"
                       r"|^English$|^\{\} UTC · \{\}$|^public demo repository|^preferences could|[\u0600-\u06ff]")


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_SECRET": "language-signing-value-0001-abcdefgh", "LUMEN_REPORT_SCHEDULES": "true",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("LUMEN_DASHBOARD_PASSWORD", raising=False)

    def fresh() -> None:
        get_settings.cache_clear()
        _open_repository.clear()
        clear_auth_context_cache()
        i18n._sessions.clear()

    fresh()
    yield
    fresh()


# ---------- The catalog ----------


def sources() -> list[Path]:
    return [path for path in ROOT.rglob("*.py") if "i18n" not in path.parts] + [
        ROOT.parent / "demo/guided.py", ROOT.parent / "camera/scene.py", *(ROOT.parent / "rule_builder").glob("*.py")]


def test_every_visible_text_has_arabic() -> None:
    known, missing = catalog(), []
    for path in sources():
        missing += [f"{path.name}:{line} {text}" for text, line in texts_of(path).items()
                    if not NOT_SHOWN.search(text) and text not in known and i18n._arabic(text.replace("{}", "7")) is None]
    assert not missing, "\n".join(missing)


def test_the_scan_sees_tables_and_not_only_calls(tmp_path) -> None:
    code = tmp_path / "page.py"
    code.write_text(
        '_FOUND = {"dark": ("The picture is dark", "Check the lighting."), "sql": "SELECT a FROM b WHERE c = 1"}\n'
        'HEADERS = {"Authorization": "x", "Cache-Control": "no-cache"}\n'
        'def rows(item):\n'
        '    label = t("The same recording") if item else item.name\n'
        '    return [{"Seen for": item.time, "Used for": "Checking" if item else "Fitting", "run_id": label}]\n', encoding="utf-8")
    assert set(texts_of(code)) == {
        "The picture is dark", "Check the lighting.", "The same recording", "Seen for", "Used for", "Checking", "Fitting"}


def test_the_catalog_is_whole() -> None:
    for english, value in catalog().items():
        for arabic in value if isinstance(value, list) else [value]:
            assert ARABIC.search(arabic) or english in {"Lumen", "Telegram Bot API (OFF by default — env token)"} or not re.search("[a-z]{3}", english), english
            numbered = set(re.findall(r"\{(\d+)\}", arabic))
            if isinstance(value, str) and not numbered:
                assert arabic.count("{}") == english.count("{}"), english
            assert all(int(number) < english.count("{}") for number in numbered), english
            # Commands, settings, and addresses stay as they are.
            for code in re.findall(r"`[^`{}]+`|\b[A-Z]+_[A-Z_]+\b|https?://[^\s)]+", english.replace("`{}`", "")):
                assert code in arabic, (english, code)
        if isinstance(value, list):
            assert len(value) == 4, english
    assert json.loads((ROOT / "i18n/ar.json").read_text(encoding="utf-8"))


def test_choices_in_one_box_stay_different() -> None:
    from lumen.dashboard.data import REVIEW_STATUS_LABELS, event_display_title
    from lumen.schemas import EventType

    for words in (REVIEW_STATUS_LABELS.values(), map(event_display_title, EventType), (page.title for page in (*PAGES, *TOOL_PAGES, *DEMO_PAGES))):
        shown = [translate(word, "ar") for word in words]
        assert len(set(shown)) == len(shown) and all(ARABIC.search(word) for word in shown)


@pytest.mark.parametrize(("count", "expected"), [
    (0, "0 ملاحظة"), (1, "ملاحظة واحدة"), (2, "ملاحظتان"), (3, "3 ملاحظات"), (10, "10 ملاحظات"), (11, "11 ملاحظة"), (100, "100 ملاحظة"), (103, "103 ملاحظات")])
def test_plural_forms(count, expected) -> None:
    source = f"**{count:,} observation{'' if count == 1 else 's'}**"
    assert translate(source, "ar") == f"**{expected}**"
    assert plural(count, ["a", "b", "c", "d"]) in "abcd"


# ---------- Sentences ----------


def test_open_parts_keep_their_order_and_are_translated_too() -> None:
    assert translate("Go to Events & Review", "ar") == "انتقل إلى الأحداث والمراجعة"
    shown = translate("Camera: cam01 · Location: Location not recorded", "ar")
    assert "\u2068cam01\u2069" in shown and "المكان غير مسجل" in shown
    shown = translate("Days are days on the clock of Africa/Cairo. Observations without a real time only appear while no day is set.", "ar")
    assert "\u2068Africa/Cairo\u2069" in shown
    # A time keeps its order from left to right.
    assert "\u20662026-12-25 08:00\u2069" in translate("Observed at 2026-12-25 08:00", "ar")


def test_what_is_not_known_stays_english() -> None:
    for text in ("cam01", "yolo11s.pt", "Quarterly pump inspection", "evt_123", "", "  ", "🙂", "12:30"):
        assert translate(text, "ar") == text
    assert translate("Save", "en") == "Save"


def test_markup_and_joined_sentences() -> None:
    assert translate("**Why this one**", "ar") == "**لماذا هذه**"
    assert translate("### Evidence", "ar") == "### الدليل"
    mixed = translate("Nothing fits. Quarterly pump inspection.", "ar")
    assert mixed == "Nothing fits. Quarterly pump inspection." or ARABIC.search(mixed)
    assert translate("Pending review · cam01", "ar") == "بانتظار المراجعة · \u2068cam01\u2069"


def test_only_words_in_html_are_translated() -> None:
    body = '<div class="Save" data-x="Save" aria-label="Search"><b>Save</b><script>var a = "Save";</script><style>.Save{}</style>&lt;b&gt;</div>'
    done = translate_html(body)
    assert done == body.replace('aria-label="Search"', 'aria-label="بحث"').replace("<b>Save</b>", "<b>احفظ</b>")
    # A name with marks of HTML stays harmless.
    assert "<img" not in translate_html("<p>Go to &lt;img src=x&gt;</p>")


# ---------- The pages ----------


@pytest.fixture
def staff(repository):
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="boss", password=PASSWORD)

    def token(role: Role, *cameras: str, language: str | None = None) -> str:
        user = service.get_user_by_username(role.value) or service.create_user(username=role.value, password=PASSWORD, role=role)
        if cameras:
            service.set_camera_grants(user.user_id, list(cameras), actor=_cli_actor())
        if language:
            preferences.save(service.account_context(user.user_id), {"language": language})
        return service.authenticate_password(identifier=role.value, password=PASSWORD).token

    token.service = service
    return token


def start(token: str, page: str | None = None, at: AppTest | None = None) -> AppTest:
    at = at or AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    clear_auth_context_cache()
    at.run()
    if page:
        at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def words(at: AppTest) -> list[str]:
    """Return what a person reads: text of elements, labels, help, and the text inside HTML."""
    found = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.success, at.subheader, at.title) for item in group]
    for group in (at.button, at.selectbox, at.multiselect, at.text_input, at.checkbox, at.toggle, at.number_input, at.date_input, at.segmented_control, at.metric):
        for item in group:
            found += [item.label, getattr(item, "help", "") or ""]
    for item in at.get("html"):
        body = re.sub(r"<(script|style)\b.*?</\1>", " ", item.proto.body, flags=re.DOTALL)
        found += re.sub(r"<[^>]+>", "\n", body).split("\n")
    return [text.strip() for text in found if text and text.strip() and not text.lstrip().startswith("<style")]


def left_in_english(at: AppTest) -> list[str]:
    """Return texts without any Arabic that hold real words, and not only names and codes."""
    allowed = re.compile(
        r"^(English|العربية|Lumen|lumen|L|cam\w*|zone-\w*|evt|Telegram|Admin\w*|admin|Ctrl.*|UTC|Africa/Cairo|[\w.-]+\.(yaml|pt|mp4|py|db).*|\W*[A-Z]{2,}\W*)$")
    plain = [re.sub(r"[\u2066-\u2069]|:material/\w+:|`[^`]*`|https?://\S+|&\w+;", " ", text).strip() for text in words(at) if not ARABIC.search(text)]
    return sorted({text for text in plain if re.search(r"[A-Za-z]{3,} [A-Za-z]{2,}|^[A-Z][a-z]{3,}$", text) and not allowed.match(text)})


CRITICAL = ("overview", "events_review", "live_monitoring", "analytics_reports", "scheduled_reports", "alerts", "draw_zones", "demo_scenarios",
            "settings_access", "system_health", "detection_tracking", "rule_builder", "upload_run", "workers", "train_models", "zones_workstations")


@pytest.mark.parametrize("page", CRITICAL)
def test_each_page_is_arabic(repository, tmp_path, staff, page) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.ADMIN, language="ar"), page)
    assert left_in_english(at) == []
    # The choices of the filters too. Names of files, accounts, and stations stay as they were given.
    choices = {str(option) for box in (*at.selectbox, *at.multiselect) for option in box.options if not ARABIC.search(str(option))}
    assert [text for text in choices if re.search(r"[A-Za-z]{3,} [A-Za-z]{2,}|^[A-Z][a-z]{3,}$|^all$", text) and ".yaml" not in text] == []


def test_a_box_gives_back_its_own_value(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.OPERATOR, language="ar"), "events_review")
    box = at.selectbox(key="status_filter")
    assert "مؤكدة" in box.options and "Confirmed" not in box.options
    box.set_value("confirmed").run()
    assert not at.exception and at.selectbox(key="status_filter").value == "confirmed"
    # What is stored stays as it was, whatever language the reviewer reads.
    note = next(item for item in at.text_area if item.key.startswith("review_note_"))
    note.set_value("looked at it").run()
    at.button(key="review_uncertain").click().run()
    assert not at.exception, at.exception
    assert repository.review_counts_by_type()["zone_entry"] and all(
        event.review_status.value in {"confirmed", "dismissed", "pending", "uncertain"} for event in repository.list_events()[0])


def test_two_accounts_in_one_browser_read_their_own_language(staff) -> None:
    at = start(staff(Role.OPERATOR, language="ar"))
    assert any("direction: rtl" in item.proto.body for item in at.get("html")) and at.button(key="lumen_dashboard_sign_out").label == "تسجيل الخروج"
    start(staff(Role.VIEWER), at=at)
    assert not any("direction: rtl" in item.proto.body for item in at.get("html")) and at.button(key="lumen_dashboard_sign_out").label == "Sign out"


def test_choosing_a_language_saves_it_for_the_account(staff) -> None:
    at = start(staff(Role.VIEWER))
    at.segmented_control(key="lumen_language_en").set_value("ar").run()
    assert not at.exception and at.button(key="lumen_dashboard_sign_out").label == "تسجيل الخروج"
    assert start(staff(Role.VIEWER)).button(key="lumen_dashboard_sign_out").label == "تسجيل الخروج"
    # The way back is written in English.
    assert "English" in at.segmented_control(key="lumen_language_ar").options


def test_a_refusal_and_an_empty_page(staff) -> None:
    at = start(staff(Role.VIEWER, language="ar"), "alerts")
    (refused,) = at.error
    assert ARABIC.search(refused.value) and "`viewer`" in refused.value.replace("\u2068", "").replace("\u2069", "")
    empty = " ".join(words(start(staff(Role.VIEWER), "events_review")))
    assert "لا توجد تحليلات بعد" in empty


def test_a_reviewer_and_a_guest(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.REVIEWER, "cam01", language="ar"), "events_review")
    assert left_in_english(at) == []
    visitor = start(staff(Role.GUEST, language="ar"))
    guest = " ".join(words(visitor))
    assert left_in_english(visitor) == [] and "كاميرتك" in guest and "تسجيل الخروج" in guest and GUEST_PAGE.title == "Try Lumen"


def test_tables_translate_words_and_never_names(monkeypatch) -> None:
    monkeypatch.setattr(i18n, "current_language", lambda: "ar")
    frame = pd.DataFrame([{"Status": "Confirmed", "Camera": "Confirmed", "Count": 3}])
    done = i18n.translate_frame(frame)
    assert list(done.columns)[0] == "الحالة" and done.iloc[0, 0] == "مؤكدة" and done.iloc[0, 1] == "Confirmed" and done.iloc[0, 2] == 3
    assert list(frame.columns) == ["Status", "Camera", "Count"]
    places = i18n.translate_frame(pd.DataFrame({"Location": ["Location not recorded", "Confirmed"]})).iloc[:, 0]
    assert list(places) == ["المكان غير مسجل", "Confirmed"]


def test_the_style_and_charts_after_a_rerun(repository, tmp_path, staff) -> None:
    """The style is written before the page knows its reader, so only a second run could spoil it."""
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = start(staff(Role.ADMIN, language="ar"), "analytics_reports").run()
    styles = [item.value for item in at.markdown if "<style" in item.value]
    assert styles and all(text.lstrip().startswith("<style") and not re.search(r"[\u2066-\u2069]", text) for text in styles)
    charts = [item.proto.spec for item in at.get("vega_lite_chart")]
    assert charts and "عدد الملاحظات" in json.loads(charts[0])["encoding"]["x"]["title"] and "Review status\"" not in json.loads(charts[0])["encoding"]["color"]["title"]


def test_english_passes_untouched(staff) -> None:
    at = start(staff(Role.VIEWER))
    assert not any(ARABIC.search(text) for text in words(at) if text != "العربية")
