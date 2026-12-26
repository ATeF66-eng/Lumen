"""Reports: every recording counts once, unknown is not zero, all files say the same, and nobody sees more than allowed."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from io import BytesIO
from pathlib import Path
from time import sleep
from zipfile import ZipFile

import openpyxl
import pypdfium2
import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from lumen.auth.context import AuthContext
from lumen.auth.rbac import Permission, Role, permissions_for_role
from lumen.auth.service import AuthService
from lumen.config import Settings, get_settings
from lumen.dashboard import report_panel, reports
from lumen.dashboard.auth import clear_auth_context_cache
from lumen.dashboard.report_panel import file_name, make_file
from lumen.dashboard.reports import ReportRefused, ReportRequest, check_report, make_report
from lumen.dashboard.runtime import _open_repository
from lumen.reporting.layout import arrange
from lumen.reporting.pdf import make_pdf
from lumen.reporting.period import custom, daily, monthly, previous, shift, weekly
from lumen.reporting.snapshot import Counts, Section, SectionLine
from lumen.reporting.words import WORDS, word
from lumen.reporting.xlsx import make_xlsx
from lumen.schemas import (
    DismissalReason,
    EventType,
    ModelInfo,
    ReviewStatus,
    RuleCoverage,
    RunRuleCoverage,
    RunStatus,
    TimestampSource,
)
from tests.helpers import make_event, make_manifest

APP = Path(__file__).resolve().parents[1] / "src/lumen/dashboard/app.py"
DAY = datetime(2026, 11, 2, tzinfo=UTC)
LATE = DAY + timedelta(days=5)
R = ReviewStatus
SIX_TWO_ONE_ONE = (*[R.CONFIRMED] * 6, *[R.DISMISSED] * 2, R.PENDING, R.UNCERTAIN)
PASSWORD = "A long password for tests only"


@pytest.fixture(autouse=True)
def _settings(tmp_path, repository, monkeypatch):
    for name, value in {
        "LUMEN_DEMO_MODE": "normal", "LUMEN_DATABASE_URL": repository.database_url, "LUMEN_OUTPUT_DIR": str(tmp_path / "out"),
        "LUMEN_AUTH_SECRET": "report-signing-value-0001-abcdefghijk",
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


def account(role=Role.OPERATOR, *cameras, extra=()) -> AuthContext:
    return AuthContext(
        user_id=role.value, username=role.value, display_name=role.value, role=role,
        permissions=permissions_for_role(role) | set(extra), auth_method="session", actor_label=role.value,
        camera_grants=frozenset(cameras))


def add(repository, root: Path, run_id: str, at: datetime | None, *, camera="cam01", hours=1.0, reviews=(), kind=EventType.ZONE_ENTRY,
        zone="zone-a", offsets=None, params=None, **changes) -> None:
    """Store a recording with observations a minute apart."""
    started = at or DAY + timedelta(hours=12)
    manifest = make_manifest(run_id=run_id, camera_id=camera, started_at=started, recorded_ml=True).model_copy(update={
        "duration_s": hours * 3600, "finished_at": started + timedelta(hours=hours, minutes=5), "timestamp_anchor": at,
        **({} if at else {"timestamp_source": TimestampSource.VIDEO_RELATIVE}), **changes})
    events = []
    for number, status in enumerate(reviews):
        offset = offsets[number] if offsets else 60 * number + 30
        event = make_event(
            event_id=f"{run_id}-{number}", run_id=run_id, camera_id=camera, event_type=kind, zone_id=zone,
            start_timestamp=started + timedelta(seconds=offset), review_status=status,
            reviewed_at=None if status is R.PENDING else started + timedelta(hours=2))
        events.append(event.model_copy(update={
            "created_at": started + timedelta(hours=hours), "params": params or {}, "start_video_time_s": float(offset),
            "end_video_time_s": offset + event.end_video_time_s}))
    repository.save_run(manifest, root / run_id, events=events)


def report(repository, period=None, *, context=None, cutoff=LATE, cameras=None):
    return make_report(
        context or account(), repository, ReportRequest(period=period or daily(DAY.date(), "UTC"), cameras=cameras), cutoff=cutoff)


# ---------- Periods ----------


@pytest.mark.parametrize(("period", "start", "end"), [
    (daily(date(2026, 1, 5), "Africa/Cairo"), "2026-01-04T22:00", "2026-01-05T22:00"),
    # In Cairo the clock goes from 00:00 to 01:00, so this day starts at 01:00.
    (daily(date(2026, 4, 24), "Africa/Cairo"), "2026-04-23T22:00", "2026-04-24T21:00"),
    (daily(date(2026, 10, 29), "Africa/Cairo"), "2026-10-28T21:00", "2026-10-29T22:00"),
    (shift(date(2026, 3, 28), "22:00-06:00", "Europe/Berlin"), "2026-03-28T21:00", "2026-03-29T04:00"),
    (shift(date(2026, 10, 24), "22:00-06:00", "Europe/Berlin"), "2026-10-24T20:00", "2026-10-25T05:00"),
    (shift(date(2026, 1, 5), "06:00-14:00", "UTC"), "2026-01-05T06:00", "2026-01-05T14:00"),
    (weekly(date(2026, 1, 1), "UTC"), "2025-12-29T00:00", "2026-01-05T00:00"),
    (weekly(date(2026, 1, 1), "UTC", "saturday"), "2025-12-27T00:00", "2026-01-03T00:00"),
    (monthly(date(2028, 2, 29), "UTC"), "2028-02-01T00:00", "2028-03-01T00:00"),
    (monthly(date(2026, 12, 31), "UTC"), "2026-12-01T00:00", "2027-01-01T00:00"),
    # 02:30 is skipped, and comes twice.
    (custom(datetime(2026, 3, 29, 2, 30), datetime(2026, 3, 29, 5), "Europe/Berlin"), "2026-03-29T01:00", "2026-03-29T03:00"),
    (custom(datetime(2026, 10, 25, 2, 30), datetime(2026, 10, 25, 5), "Europe/Berlin"), "2026-10-25T00:30", "2026-10-25T04:00"),
])
def test_periods_on_the_clock_of_the_site(period, start, end) -> None:
    assert (f"{period.start:%Y-%m-%dT%H:%M}", f"{period.end:%Y-%m-%dT%H:%M}") == (start, end)


@pytest.mark.parametrize("zone", ["Africa/Cairo", "Europe/Berlin", "America/New_York", "UTC"])
def test_days_and_nights_leave_no_gap_and_no_overlap(zone) -> None:
    day = date(2026, 1, 1)
    for number in range(400):
        today, tomorrow = day + timedelta(days=number), day + timedelta(days=number + 1)
        assert daily(today, zone).end == daily(tomorrow, zone).start
        shifts = [shift(today, hours, zone) for hours in ("06:00-14:00", "14:00-22:00", "22:00-06:00")]
        assert shifts[0].end == shifts[1].start and shifts[1].end == shifts[2].start
        assert shifts[2].end == shift(tomorrow, "06:00-14:00", zone).start
        assert previous(daily(tomorrow, zone)) == daily(today, zone)
    assert {daily(day + timedelta(days=number), zone).hours for number in range(400)} == (
        {24.0} if zone == "UTC" else {23.0, 24.0, 25.0})


def test_the_period_before_has_the_same_shape() -> None:
    assert previous(monthly(date(2026, 3, 9), "UTC")) == monthly(date(2026, 2, 1), "UTC")
    assert previous(monthly(date(2026, 1, 9), "UTC")) == monthly(date(2025, 12, 1), "UTC")
    assert previous(weekly(date(2026, 1, 5), "UTC")) == weekly(date(2026, 1, 4), "UTC")
    night = shift(date(2026, 1, 5), "22:00-06:00", "UTC", "Night")
    assert previous(night) == shift(date(2026, 1, 4), "22:00-06:00", "UTC", "Night")
    part = custom(datetime(2026, 1, 5, 8), datetime(2026, 1, 5, 11), "UTC")
    assert (previous(part).start, previous(part).end) == (part.start - timedelta(hours=3), part.start)
    with pytest.raises(ValidationError):
        custom(datetime(2026, 1, 5, 8), datetime(2026, 1, 5, 8), "UTC")


def test_settings_of_the_site_are_checked(monkeypatch) -> None:
    for name, value in (("site_timezone", "Cairo"), ("site_shifts", {"Night": "22-6"}), ("site_shifts", {" ": "22:00-06:00"}),
                        ("site_week_starts", "friday")):
        with pytest.raises(ValidationError):
            Settings(**{name: value})
    monkeypatch.setenv("LUMEN_SITE_SHIFTS", '{"Night": "22:00-06:00"}')
    assert Settings(site_timezone="Africa/Cairo").site_shifts == {"Night": "22:00-06:00"}


# ---------- Counting ----------


def test_six_two_one_one_everywhere(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    snapshot = report(repository)
    counts = snapshot.totals.counts
    assert (counts.total, counts.precision, counts.decided_share) == (10, 0.75, 0.8)
    assert (counts.confirmed, counts.dismissed, counts.pending, counts.uncertain) == (6, 2, 1, 1)
    for language in ("en", "ar"):
        layout = arrange(snapshot, language)
        shown = {row[0].text(): row[1].text() for row in layout.tables[0].rows}
        assert shown[word("observations", language)] == "10"
        assert (shown[word("precision", language)], shown[word("decided_share", language)]) == ("75.0%", "80.0%")
        book = openpyxl.load_workbook(BytesIO(make_xlsx(snapshot, language)))
        values = {row[0].value: row[1].value for row in book.worksheets[0].iter_rows() if row[0].value}
        assert (values[word("observations", language)], values[word("precision", language)],
                values[word("decided_share", language)]) == (10, 0.75, 0.8)
        for table in layout.tables[1:4]:
            assert sum(row[-9 if table.key == "by_type" else 1 if table.key == "by_camera" else 2].value for row in table.rows) == 10
    printed = pdf_text(make_pdf(snapshot, "en"))
    assert "Observations 10" in printed and "75.0%" in printed and "80.0%" in printed


def test_more_than_two_hundred_recordings(repository, tmp_path) -> None:
    for number in range(260):
        add(repository, tmp_path, f"run-{number:03d}", DAY + timedelta(minutes=5 * number), hours=5 / 60,
            camera=f"cam{number % 3}", reviews=(R.CONFIRMED if number % 2 else R.DISMISSED,), offsets=[1])
    snapshot = report(repository)
    assert (snapshot.totals.recordings, snapshot.totals.counts.total, len(snapshot.rows)) == (260, 260, 260)
    assert snapshot.totals.counts.precision == 0.5 and snapshot.totals.camera_hours == pytest.approx(260 / 12, abs=1e-4)
    assert snapshot.totals.elapsed_hours == 24
    assert {item.camera_id for item in snapshot.by_camera} == {"cam0", "cam1", "cam2"}


def test_midnight_belongs_to_one_day(repository, tmp_path) -> None:
    midnight = datetime(2026, 11, 3, tzinfo=UTC)
    add(repository, tmp_path, "run", midnight - timedelta(hours=1), hours=2, reviews=(R.PENDING,) * 3, offsets=[3599, 3600, 3601])
    first, second = report(repository), report(repository, daily(midnight.date(), "UTC"))
    assert [row.event_id for row in first.rows] == ["run-0"]
    assert [row.event_id for row in second.rows] == ["run-1", "run-2"]
    # The recording gives each day the hour that belongs to it.
    assert (first.totals.camera_hours, second.totals.camera_hours) == (1, 1)
    # In Cairo it was one o'clock at night, so all of it belongs to the third.
    cairo = report(repository, daily(date(2026, 11, 3), "Africa/Cairo"))
    assert cairo.totals.counts.total == 3


def test_a_day_with_a_changed_clock(repository, tmp_path) -> None:
    period = daily(date(2026, 10, 29), "Africa/Cairo")
    add(repository, tmp_path, "run", period.start, hours=25, reviews=(R.PENDING,), offsets=[25 * 3600 - 1])
    snapshot = report(repository, period)
    assert (snapshot.totals.elapsed_hours, snapshot.totals.camera_hours, snapshot.totals.counts.total) == (25, 25, 1)
    assert "25 hours" in arrange(snapshot, "en").warnings[0]


def test_nothing_recorded_is_unknown_and_not_perfect(repository) -> None:
    snapshot = report(repository)
    totals = snapshot.totals
    assert (totals.counts.total, totals.counts.precision, totals.counts.decided_share, totals.per_camera_hour) == (0, None, None, None)
    assert totals.camera_hours == 0 and {"no_recordings_now", "no_recordings_before"} <= set(snapshot.before_problems)
    rows = {row[0].text(): row[1].text() for row in arrange(snapshot, "en").tables[0].rows}
    assert rows["Review precision"] == rows["Observations per camera-hour"] == "–"
    compliance = snapshot.section("compliance")
    assert not compliance.available and compliance.reasons == ("no_independent_checks",)
    assert not snapshot.section("actions").available
    for language in ("en", "ar"):
        assert make_pdf(snapshot, language)[:4] == b"%PDF" and make_xlsx(snapshot, language)[:2] == b"PK"


def test_the_same_time_counts_once(repository, tmp_path) -> None:
    at = DAY + timedelta(hours=8)
    add(repository, tmp_path, "first", at, reviews=(R.CONFIRMED, R.DISMISSED), offsets=[100, 3000])
    # Analyzed again later, only the second half.
    add(repository, tmp_path, "again", at + timedelta(minutes=30), hours=1, reviews=(R.PENDING,) * 3, offsets=[100, 1200, 3000],
        started_at=DAY + timedelta(days=1), finished_at=DAY + timedelta(days=1, hours=1))
    add(repository, tmp_path, "neighbor", at, camera="cam02", reviews=(R.PENDING,))
    snapshot = report(repository)
    # The one people decided about counts for its own hour, and the other one for the rest.
    assert sorted(row.event_id for row in snapshot.rows) == ["again-2", "first-0", "first-1", "neighbor-0"]
    hours = {item.camera_id: item.hours for item in snapshot.by_camera}
    assert hours == {"cam01": 1.5, "cam02": 1.0} and snapshot.totals.camera_hours == 2.5
    assert [(item.code, item.observations) for item in snapshot.exclusions] == [("analyzed_twice", 2)]


def test_what_does_not_belong_into_a_report(repository, tmp_path) -> None:
    at = DAY + timedelta(hours=8)
    add(repository, tmp_path, "real", at, reviews=(R.PENDING,))
    add(repository, tmp_path, "test", at, camera="cam02", reviews=(R.PENDING,) * 2, models=[ModelInfo(name="x", backend="fake")])
    add(repository, tmp_path, "demo", at, camera="cam03", reviews=(R.PENDING,), timestamp_source=TimestampSource.SYNTHETIC)
    add(repository, tmp_path, "unknown", at, camera="cam04", reviews=(R.PENDING,), models=[])
    add(repository, tmp_path, "failed", at, camera="cam05", status=RunStatus.FAILED, error="x")
    add(repository, tmp_path, "video", None, camera="cam06")
    snapshot = report(repository)
    assert [row.event_id for row in snapshot.rows] == ["real-0"] and snapshot.totals.recordings == 1
    assert {item.code: (item.recordings, item.observations) for item in snapshot.exclusions} == {
        "not_industrial": (3, 4), "not_finished": (1, 0), "no_real_time": (1, 0)}
    text = " ".join(cell.text() for row in arrange(snapshot, "en").tables[-2].rows for cell in row)
    assert "no known real time" in text


def test_an_open_period_and_a_cutoff(repository, tmp_path) -> None:
    add(repository, tmp_path, "early", DAY + timedelta(hours=1), reviews=(R.CONFIRMED,))
    add(repository, tmp_path, "late", DAY + timedelta(hours=9), reviews=(R.CONFIRMED,))
    now = DAY + timedelta(hours=6)
    snapshot = report(repository, cutoff=now)
    assert [row.event_id for row in snapshot.rows] == ["early-0"] and not snapshot.finished
    assert (snapshot.totals.elapsed_hours, snapshot.totals.recordings) == (6, 1)
    assert "period_not_over" in snapshot.before_problems
    assert report(repository, cutoff=now) == snapshot and report(repository, cutoff=now).digest == snapshot.digest


def test_decisions_and_later_corrections(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=(R.PENDING,) * 3)
    repository.review_event("run-0", R.CONFIRMED, note="a")
    first = datetime.now(UTC)
    # The clock of Windows moves in steps of about 16 ms.
    sleep(0.05)
    repository.review_event("run-0", R.DISMISSED, note="b", dismissal_reason=DismissalReason.OTHER)
    repository.review_event("run-1", R.CONFIRMED, note="c")
    second = datetime.now(UTC)
    before, after = report(repository, cutoff=first), report(repository, cutoff=second)
    old = report(repository, cutoff=DAY + timedelta(days=1))
    assert old.totals.counts == Counts(pending=3) and old.decided_again == 0
    assert before.totals.counts == Counts(confirmed=1, pending=2) and before.decided_again == 0
    assert after.totals.counts == Counts(confirmed=1, dismissed=1, pending=1) and after.decided_again == 1
    assert {row.event_id: row.dismissal for row in after.rows}["run-0"] == "other"
    # The decisions were made today, about observations of an earlier day.
    today = report(repository, daily(second.date(), "UTC"), cutoff=second)
    assert today.totals.counts.total == 0 and today.decisions_made == 2 and after.decisions_made == 0


def test_a_decision_at_the_very_moment_of_the_cutoff_counts_everywhere(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=(R.CONFIRMED,))
    decided = DAY + timedelta(hours=10)
    snapshot = report(repository, cutoff=decided)
    assert (snapshot.totals.counts.confirmed, snapshot.decisions_made) == (1, 1)
    snapshot = report(repository, cutoff=decided - timedelta(microseconds=1))
    assert (snapshot.totals.counts.confirmed, snapshot.decisions_made) == (0, 0)


def test_the_period_before_is_counted_the_same_way(repository, tmp_path) -> None:
    add(repository, tmp_path, "now", DAY + timedelta(hours=8), hours=2, reviews=(R.CONFIRMED,) * 4)
    add(repository, tmp_path, "then", DAY - timedelta(hours=8), hours=1, reviews=(R.DISMISSED,) * 4, config_hash="b" * 64)
    snapshot = report(repository)
    assert (snapshot.totals.per_camera_hour, snapshot.before.per_camera_hour) == (2, 4)
    assert snapshot.before_problems == ("other_settings",)


def coverage(kind: EventType, readiness: str, evaluated=None, applicable=None) -> RunRuleCoverage:
    reasons = {"ready": [], "skipped": ["missing_context"]}[readiness]
    return RunRuleCoverage(schema_version="1.0", outcome="unknown", config_hash="a" * 64, rules=[RuleCoverage(
        rule_id=kind, rule_version="1.0", intent="optional", readiness=readiness, evaluation="not_started",
        reason_codes=reasons, evaluated_opportunities=evaluated, applicable_opportunities=applicable)])


def test_a_rule_that_nobody_ran_is_not_a_quiet_day(repository, tmp_path) -> None:
    at, kind = DAY + timedelta(hours=8), EventType.POSSIBLE_PHONE_USE
    add(repository, tmp_path, "on", at, rule_coverage=coverage(kind, "ready"), config_hash="a" * 64)
    add(repository, tmp_path, "off", at + timedelta(hours=2), hours=3, rule_coverage=coverage(kind, "skipped"), config_hash="a" * 64)
    (line,) = report(repository).types
    assert (line.event_type, line.counts.total, line.watched_hours, line.judged_share) == (kind, 0, 1, None)
    assert report(repository).totals.camera_hours == 4


def test_places(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), zone=None, reviews=(R.PENDING,), kind=EventType.POSSIBLE_MISSING_PPE,
        params={"zone_ids": ["weld", "gate"]})
    add(repository, tmp_path, "other", DAY + timedelta(hours=10), zone=None, reviews=(R.PENDING,))
    assert [(item.place, item.counts.total) for item in report(repository).by_place] == [("weld, gate", 1), (None, 1)]


# ---------- Other parts of Lumen ----------


def test_missing_parts_have_a_reason_and_broken_ones_do_not_stop_a_report(repository, tmp_path, monkeypatch) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=(R.PENDING,))
    snapshot = report(repository)
    reasons = {section.key: section.reasons for section in snapshot.sections if not section.available}
    assert reasons["availability"] == ("not_watched",) and reasons["models"] == ("not_for_this_account",)
    assert reasons["drift"] == ("no_reference",) and reasons["presence"]
    assert report(repository, context=account(Role.ENGINEER)).section("models").reasons == ("not_measured",)
    rules = snapshot.section("rules")
    assert [(line.subject, line.values[0].value, line.values[1].value) for line in rules.lines] == [("cam01", None, 1)]

    def broken(*_, **__):
        raise RuntimeError("secret path")

    for name in ("authorized_health_reader", "authorized_spatial_reader", "authorized_comparison_reader", "authorized_drift_reader"):
        monkeypatch.setattr(reports, name, broken)
    snapshot = report(repository, context=account(Role.ENGINEER))
    assert snapshot.section("availability").reasons == ("could_not_be_read",) and snapshot.totals.counts.total == 1
    assert "secret path" not in snapshot.model_dump_json()


def test_camera_availability_comes_from_camera_health(repository, tmp_path) -> None:
    from lumen.camera.history import HealthHistory, history_path

    add(repository, tmp_path, "run", DAY + timedelta(hours=8))
    with HealthHistory(history_path(get_settings())).write() as connection:
        for state, first, last in (("arriving", 8, 11), ("not_arriving", 11, 12)):
            connection.execute("INSERT INTO intervals VALUES (?,?,?,?,?,?,?)", (
                "s", "cam01", "usb", "camera", state, (DAY + timedelta(hours=first)).timestamp(), (DAY + timedelta(hours=last)).timestamp()))
    (line,) = report(repository).section("availability").lines
    assert {item.name: item.value for item in line.values} == {"watched": 4, "with_pictures": 0.75}


# ---------- Who ----------


def test_a_reviewer_gets_only_the_own_cameras(repository, tmp_path) -> None:
    for camera in ("cam01", "secret-cam"):
        add(repository, tmp_path, f"run-{camera}", DAY + timedelta(hours=8), camera=camera, zone=f"zone-of-{camera}", reviews=SIX_TWO_ONE_ONE)
    reviewer = account(Role.REVIEWER, "cam01")
    snapshot = report(repository, context=reviewer)
    assert snapshot.cameras == ("cam01",) and snapshot.totals.counts.total == 10
    everything = [snapshot.model_dump_json(), pdf_text(make_pdf(snapshot, "en"))]
    with ZipFile(BytesIO(make_xlsx(snapshot, "ar"))) as archive:
        everything += [archive.read(name).decode("utf-8", "replace") for name in archive.namelist()]
    assert not any("secret-cam" in text for text in everything)
    with pytest.raises(ReportRefused) as problem:
        report(repository, context=reviewer, cameras=("secret-cam",))
    assert problem.value.code == "camera_not_allowed"
    whole = report(repository)
    for context, code in ((reviewer, "camera_not_allowed"), (account(Role.GUEST), "no_right")):
        with pytest.raises(ReportRefused) as problem:
            check_report(context, repository, whole)
        assert problem.value.code == code
    assert report(repository, cameras=("cam01",)).totals.counts.total == 10
    with pytest.raises(ReportRefused):
        report(repository, context=account(Role.GUEST))


def test_deleted_observations_end_a_report(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    snapshot = report(repository)
    check_report(account(), repository, snapshot)
    # New observations do not make an old report wrong.
    add(repository, tmp_path, "more", DAY + timedelta(hours=12), reviews=(R.PENDING,))
    check_report(account(), repository, snapshot)
    repository.purge(0)
    with pytest.raises(ReportRefused) as problem:
        make_file("pdf", snapshot, "en", account(), None, repository)
    assert problem.value.code in {"source_deleted", "no_right"}
    with pytest.raises(ReportRefused) as problem:
        check_report(account(), repository, snapshot)
    assert problem.value.code == "source_deleted"


def test_new_observations_do_not_hide_deleted_ones(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=(R.PENDING,) * 2)
    snapshot = report(repository)
    repository.purge(0)
    add(repository, tmp_path, "more", DAY + timedelta(hours=9), reviews=(R.PENDING,) * 5)
    with pytest.raises(ReportRefused) as problem:
        check_report(account(), repository, snapshot)
    assert problem.value.code == "source_deleted"


def test_a_lower_role_does_not_keep_the_measurements(repository, monkeypatch) -> None:
    lines = (SectionLine(subject="x", values=()),)
    snapshot = report(repository, context=account(Role.ENGINEER))
    snapshot = snapshot.model_copy(update={"sections": (Section(key="models", lines=lines),)})
    check_report(account(Role.ENGINEER), repository, snapshot)
    with pytest.raises(ReportRefused) as problem:
        check_report(account(Role.VIEWER), repository, snapshot)
    assert problem.value.code == "no_right"


def test_a_download_checks_the_account_of_that_moment(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=(R.PENDING,))
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)
    user = service.create_user(username="rita", password=PASSWORD, role=Role.VIEWER)
    token = service.authenticate_password(identifier="rita", password=PASSWORD).token
    context, snapshot = service.validate_session_token(token), report(repository)
    before = {path for path in tmp_path.rglob("*") if path.suffix in {".pdf", ".xlsx"}}
    assert make_file("pdf", snapshot, "en", context, token, repository)[:4] == b"%PDF"
    assert {path for path in tmp_path.rglob("*") if path.suffix in {".pdf", ".xlsx"}} == before == set()
    # The page still believes in the old account. The download does not.
    from lumen.cli_auth import _cli_actor
    service.set_user_active(user.user_id, is_active=False, actor=_cli_actor())
    for kind in ("pdf", "xlsx"):
        with pytest.raises(ReportRefused):
            make_file(kind, snapshot, "en", context, token, repository)
    with pytest.raises(ReportRefused, match="Sign in"):
        make_file("pdf", snapshot, "en", context, None, repository)


def test_the_public_demo_has_no_reports(repository, monkeypatch) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "public")
    get_settings.cache_clear()
    with pytest.raises(ReportRefused):
        report(repository)


# ---------- Files ----------

NASTY = ("=1+1", "+cmd|' /C calc'!A0", "@SUM(A1)", "http://evil.example/x", "-2+3", "كاميرا البوابة رقم ٣ CNC-7", "tab\tand\x07bell", "a" * 300)


def pdf_text(data: bytes) -> str:
    document = pypdfium2.PdfDocument(data)
    return re.sub(r"\s+", " ", re.sub("[\u2066-\u2069]", "", " ".join(
        page.get_textpage().get_text_bounded() for page in document)))


def nasty(repository, tmp_path):
    for number, name in enumerate(NASTY):
        add(repository, tmp_path, f"run-{number}", DAY + timedelta(hours=8), camera=f"cam-{number}", zone=name, reviews=SIX_TWO_ONE_ONE)
    return report(repository)


@pytest.mark.parametrize("language", ["en", "ar"])
def test_the_excel_file_opens_with_real_values_and_plain_texts(repository, tmp_path, language) -> None:
    snapshot = nasty(repository, tmp_path)
    data = make_xlsx(snapshot, language)
    book = openpyxl.load_workbook(BytesIO(data))
    with ZipFile(BytesIO(data)) as archive:
        sheets = [archive.read(name).decode() for name in archive.namelist() if name.startswith("xl/worksheets/sheet")]
    assert not any("<f>" in text or "<hyperlink" in text or 'hidden="1"' in text for text in sheets)
    details = book[word("details", language)]
    assert details.auto_filter.ref and details.freeze_panes == "A2" and details.max_row == 81
    assert bool(details.sheet_view.rightToLeft) is (language == "ar")
    head = {cell.value: cell.column - 1 for cell in details[1]}
    rows = list(details.iter_rows(min_row=2))
    places = {row[head[word("place", language)]].value for row in rows}
    assert {"=1+1", "@SUM(A1)", "http://evil.example/x", "كاميرا البوابة رقم ٣ CNC-7", "a" * 300} <= places
    assert any("\ufffd" in place for place in places) and all(cell.data_type != "f" for row in rows for cell in row)
    assert all(isinstance(row[0].value, datetime) and isinstance(row[head[word("seconds", language)]].value, int | float) for row in rows)
    assert min(row[1].value for row in rows) == datetime(2026, 11, 2, 8, 0, 30)
    camera = book[word("by_camera", language)]
    assert sum(row[1].value for row in camera.iter_rows(min_row=2)) == snapshot.totals.counts.total == 80
    assert camera["G2"].value == 0.75 and camera["G2"].number_format == "0.0%"


def test_times_in_the_excel_file_are_on_the_clock_of_the_site(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", datetime(2026, 11, 1, 23, tzinfo=UTC), reviews=(R.PENDING,), offsets=[0])
    snapshot = report(repository, daily(DAY.date(), "Africa/Cairo"))
    row = next(openpyxl.load_workbook(BytesIO(make_xlsx(snapshot)))["Observations"].iter_rows(min_row=2))
    assert (row[0].value, row[1].value) == (datetime(2026, 11, 2, 1), datetime(2026, 11, 1, 23))


@pytest.mark.parametrize("language", ["en", "ar"])
def test_every_printed_page_is_whole(repository, tmp_path, language) -> None:
    snapshot = nasty(repository, tmp_path)
    for number in range(60):
        add(repository, tmp_path, f"wide-{number}", DAY + timedelta(hours=14), camera=f"wide-{number:02d}", zone=f"منطقة {number}", reviews=(R.PENDING,))
    snapshot = report(repository)
    data = make_pdf(snapshot, language)
    assert make_pdf(snapshot, language) == data
    document = pypdfium2.PdfDocument(data)
    assert len(document) >= 4
    heads = 0
    for number, page in enumerate(document):
        width, height = page.get_size()
        picture = page.render(scale=1).to_numpy()
        ink = (picture[..., :3].min(axis=2) < 200)
        rows, columns = ink.any(axis=1).nonzero()[0], ink.any(axis=0).nonzero()[0]
        # Nothing reaches the edge, so nothing is cut off.
        assert rows[0] > 15 and rows[-1] < height - 15 and columns[0] > 15 and columns[-1] < width - 15
        heads += word("place", language)[:4] in page.get_textpage().get_text_bounded() if language == "en" else 1
        assert str(number + 1) in page.get_textpage().get_text_bounded()[-60:]
    assert heads >= 2
    fonts = data.count(b"/FontFile2")
    assert fonts >= 2


def test_arabic_letters_are_joined_and_dates_keep_their_order(repository) -> None:
    layout = arrange(report(repository, shift(DAY.date(), "22:00-06:00", "Africa/Cairo", "وردية الليل")), "ar")
    assert layout.rtl and "\u20662026-11-02 22:00 – 2026-11-03 06:00\u2069" in layout.head[0][1]
    period = shift(DAY.date(), "22:00-06:00", "Africa/Cairo", "وردية الليل")
    page = pypdfium2.PdfDocument(make_pdf(report(repository, period), "ar"))[0].get_textpage()

    def left(text: str) -> float:
        index, _ = page.search(text).get_next()
        return page.get_charbox(index)[0]

    # A PDF reader copies the parts in another order, so the places on the paper count.
    assert left("2026-11-02") < left("22:00") < left("2026-11-03") < left("06:00")


def test_every_word_exists_in_both_languages() -> None:
    for key, (english, arabic) in WORDS.items():
        assert english.strip() and re.search(r"[\u0600-\u06ff]", arabic), key
        assert re.findall(r"{(\w+)}", english) == re.findall(r"{(\w+)}", arabic), key
    for key in (*EventType, *ReviewStatus, *DismissalReason):
        assert key.value in WORDS


def test_a_file_name_says_only_the_period(repository) -> None:
    assert file_name(report(repository), "pdf") == "lumen-report-daily-2026-11-02.pdf"
    assert file_name(report(repository, shift(DAY.date(), "22:00-06:00", "UTC", "secret")), "xlsx") == "lumen-report-shift-2026-11-02-2200.xlsx"


# ---------- The page ----------


@pytest.fixture
def staff(repository):
    service = AuthService(repository.database, get_settings())
    service.bootstrap_admin(username="admin", password=PASSWORD)

    def token(role: Role) -> str:
        service.create_user(username=role.value, password=PASSWORD, role=role)
        return service.authenticate_password(identifier=role.value, password=PASSWORD).token

    return token


def show(token: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = token
    at.run()
    at.switch_page("app_pages/analytics_reports.py").run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [item.value for group in (at.markdown, at.caption, at.info, at.warning, at.error, at.text) for item in group]
    return " ".join([*parts, *(item.value.to_string() for group in (at.table, at.dataframe) for item in group)])


def test_a_report_on_the_page(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    at = show(staff(Role.VIEWER))
    assert not at.get("download_button") or "Save as PDF" not in str([item.proto.label for item in at.get("download_button")])
    at.date_input(key="report_day").set_value(DAY.date()).run()
    at.button(key="report_make").click().run()
    assert not at.exception, at.exception
    assert "75.0%" in text(at) and "80.0%" in text(at) and "PPE compliance: Not available" in text(at)
    assert {"Save as PDF", "Save as Excel"} <= {item.proto.label for item in at.get("download_button")}
    at.segmented_control(key="report_language").set_value("ar").run()
    assert "دقة المراجعة" in text(at) and "75.0%" in text(at)
    # A purge while the page is open removes the report from it.
    repository.purge(0)
    at.run()
    assert "The report was removed" in text(at) and "75.0%" not in text(at)
    assert "report_snapshot" not in at.session_state


def test_a_report_never_passes_to_the_next_account(repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8), reviews=SIX_TWO_ONE_ONE)
    snapshot = report(repository)
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["_lumen_dashboard_session_token"] = staff(Role.VIEWER)
    at.session_state["report_snapshot"] = ("somebody else", snapshot)
    at.run()
    at.switch_page("app_pages/analytics_reports.py").run()
    assert "belongs to another account" in text(at) and "report_snapshot" not in at.session_state


def test_periods_on_the_page(monkeypatch, repository, tmp_path, staff) -> None:
    add(repository, tmp_path, "run", DAY + timedelta(hours=8))
    monkeypatch.setenv("LUMEN_SITE_TIMEZONE", "Africa/Cairo")
    monkeypatch.setenv("LUMEN_SITE_SHIFTS", '{"Night": "22:00-06:00"}')
    get_settings.cache_clear()
    seen = []
    monkeypatch.setattr(report_panel, "make_report", lambda context, repository, request: seen.append(request.period) or (_ for _ in ()).throw(
        ReportRefused("no_right", "stop")))
    at = show(staff(Role.VIEWER))
    assert "clock of Africa/Cairo" in text(at)
    for kind in ("daily", "shift", "weekly", "monthly", "custom"):
        at.segmented_control(key="report_kind").set_value(kind).run()
        if kind != "custom":
            at.date_input(key="report_day").set_value(DAY.date()).run()
        at.button(key="report_make").click().run()
        assert not at.exception, at.exception
    assert [item.kind for item in seen] == ["daily", "shift", "weekly", "monthly", "custom"]
    assert (seen[1].name, seen[1].hours, seen[1].start_local.time()) == ("Night", 8, time(22))
    at.date_input(key="report_to").set_value(date(2020, 1, 1)).run()
    assert "The end must be after the start" in text(at) and at.button(key="report_make").disabled


def test_reports_need_both_rights(repository) -> None:
    for missing in (Permission.RUNS_READ, Permission.EVENTS_READ):
        context = account(Role.VIEWER)
        with pytest.raises(ReportRefused):
            report(repository, context=replace(context, permissions=context.permissions - {missing}))
