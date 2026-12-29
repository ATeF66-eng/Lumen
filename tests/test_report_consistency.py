"""One moment decides about everything in a report, both periods stay checked, and nothing is said that recordings do not tell."""

from __future__ import annotations

from datetime import timedelta
from io import BytesIO

import openpyxl
import pytest

from lumen.dashboard import reports
from lumen.dashboard.report_panel import make_file
from lumen.dashboard.reports import ReportRefused, _judged_share, check_report
from lumen.reporting.layout import arrange
from lumen.reporting.pdf import make_pdf
from lumen.reporting.period import daily
from lumen.reporting.snapshot import ReportSnapshot
from lumen.reporting.words import word
from lumen.reporting.xlsx import make_xlsx
from lumen.schemas import DismissalReason, EventType
from tests.test_report_schedules import DUE, Site
from tests.test_report_schedules import _settings as _settings  # noqa: PLC0414
from tests.test_reports import (
    DAY,
    PASSWORD,
    SIX_TWO_ONE_ONE,
    R,
    account,
    add,
    coverage,
    pdf_text,
    report,
)

EIGHT, PHONE = DAY + timedelta(hours=8), EventType.POSSIBLE_PHONE_USE


def judged(evaluated: int, applicable: int):
    found = coverage(PHONE, "ready")
    rule = found.rules[0]
    # Only the reviewed numbers matter here. A part that was not judged needs a reason.
    rule.reason_codes = [] if evaluated == applicable else ["insufficient_observations"]
    rule.evaluation = "evaluated" if evaluated == applicable else "partial" if evaluated else "not_started"
    rule.applicable_opportunities, rule.evaluated_opportunities = applicable, evaluated
    return found


# ---------- One moment ----------


def test_an_analysis_that_was_still_running_gives_nothing_to_any_number(repository, tmp_path) -> None:
    # Recorded and observed until 09:00, decided at 09:02, and finished at 09:05.
    add(repository, tmp_path, "late", EIGHT, reviews=SIX_TWO_ONE_ONE, kind=PHONE, rule_coverage=judged(50, 100), config_hash="a" * 64)
    during = report(repository, cutoff=EIGHT + timedelta(minutes=63))
    assert during.totals.counts.total == during.totals.recordings == during.decisions_made == during.decided_again == 0
    assert (during.rows, during.types, during.by_camera, during.by_place) == ((), (), (), ())
    assert [(item.code, item.recordings, item.observations) for item in during.exclusions] == [("not_finished", 1, 10)]
    # The moment it ended it counts, with everything in it.
    after = report(repository, cutoff=EIGHT + timedelta(minutes=65))
    assert (after.totals.counts.total, after.totals.recordings) == (10, 1) and after.exclusions == ()
    # Made later for the same moment, the report is the same one.
    assert report(repository, cutoff=EIGHT + timedelta(minutes=63)) == during


def test_decisions_of_an_unfinished_analysis_do_not_count(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", EIGHT, hours=3, reviews=(R.CONFIRMED,), finished_at=EIGHT + timedelta(hours=4))
    # Decided at 10:00, while the analysis went on until 12:00.
    assert report(repository, cutoff=EIGHT + timedelta(hours=3, minutes=30)).decisions_made == 0
    assert report(repository, cutoff=EIGHT + timedelta(hours=4)).decisions_made == 1


# ---------- Both periods ----------


def test_the_period_before_is_checked_even_if_it_has_only_unlisted_numbers(repository, tmp_path, monkeypatch) -> None:
    add(repository, tmp_path, "now", EIGHT, reviews=(R.PENDING,) * 3)
    add(repository, tmp_path, "then", EIGHT - timedelta(days=1), reviews=(R.CONFIRMED,) * 2)
    monkeypatch.setattr(reports, "_MOST_ROWS", 1)
    snapshot = report(repository)
    assert len(snapshot.rows) == 1 and set(snapshot.sources) == {"now-1", "now-2", "then-0", "then-1"}
    check_report(account(), repository, snapshot)
    # Only the older day is deleted by the retention. Everything this day shows is still there.
    repository.purge(1, now=DAY + timedelta(days=1))
    assert repository.count_existing(["now-0", "now-1", "now-2", "then-0", "then-1"]) == 3
    site = Site(repository)
    token = site.auth.authenticate_password(identifier="vic", password=PASSWORD).token
    for attempt in (lambda: check_report(account(), repository, snapshot),
                    lambda: make_file("pdf", snapshot, "en", account(), token, repository),
                    lambda: make_file("xlsx", snapshot, "ar", account(), token, repository)):
        with pytest.raises(ReportRefused) as problem:
            attempt()
        assert problem.value.code == "source_deleted"
    # Made again, it says that there is nothing to compare with.
    again = report(repository)
    assert again.before.counts.total == 0
    check_report(account(), repository, again)


def test_an_older_observation_that_was_only_decided_in_the_period(repository, tmp_path) -> None:
    add(repository, tmp_path, "old", EIGHT - timedelta(days=20), reviews=(R.PENDING,))
    repository.review_event("old-0", R.DISMISSED, note="x", dismissal_reason=DismissalReason.OTHER)
    decided = repository.get_event("old-0").reviewed_at
    snapshot = report(repository, daily(decided.date(), "UTC"), cutoff=decided)
    assert snapshot.decisions_made == 1 and snapshot.sources == ("old-0",)
    check_report(account(), repository, snapshot)
    repository.purge(0)
    with pytest.raises(ReportRefused):
        check_report(account(), repository, snapshot)


def test_new_observations_do_not_end_a_report(repository, tmp_path) -> None:
    add(repository, tmp_path, "run", EIGHT, reviews=(R.PENDING,))
    snapshot = report(repository)
    add(repository, tmp_path, "more", EIGHT + timedelta(hours=3), reviews=(R.PENDING,) * 4)
    add(repository, tmp_path, "before", EIGHT - timedelta(days=1), reviews=(R.PENDING,) * 4)
    check_report(account(), repository, snapshot)


def test_reports_of_older_versions_are_checked_as_far_as_possible(repository, tmp_path) -> None:
    import hashlib

    add(repository, tmp_path, "now", EIGHT, reviews=(R.PENDING,))
    add(repository, tmp_path, "then", EIGHT - timedelta(days=1), reviews=(R.PENDING,) * 2)
    made = report(repository)
    old = made.model_dump(mode="json")
    del old["sources"]
    snapshot = ReportSnapshot.model_validate(old)
    # It is read as before, and its fingerprint is the one that was stored with it.
    assert snapshot.sources is None and snapshot.digest == hashlib.sha256(
        snapshot.model_dump_json(exclude={"sources"}).encode()).hexdigest() != made.digest
    check_report(account(), repository, snapshot)
    repository.purge(1, now=DAY + timedelta(days=1))
    with pytest.raises(ReportRefused) as problem:
        check_report(account(), repository, snapshot)
    assert problem.value.code == "source_deleted"


def test_legacy_comparison_requires_intact_sources_even_when_all_totals_match(repository, tmp_path) -> None:
    then = EIGHT - timedelta(days=1)
    add(repository, tmp_path, "old", then, reviews=(R.CONFIRMED,))
    current = report(repository)
    legacy = ReportSnapshot.model_validate(current.model_dump(mode="json", exclude={"sources"}))
    # Neither an empty purge nor a dry run removes any source.
    repository.purge(1, now=DAY)
    repository.purge(1, now=DAY + timedelta(days=1), dry_run=True)
    check_report(account(), repository, legacy)
    repository.purge(1, now=DAY + timedelta(days=1))
    # A reviewed replacement takes precedence over the now empty recording at the same time.
    add(repository, tmp_path, "replacement", then, reviews=(R.CONFIRMED,))
    rebuilt = report(repository)
    assert rebuilt.before == legacy.before and rebuilt.before.counts.confirmed == 1
    with pytest.raises(ReportRefused) as problem:
        check_report(account(), repository, legacy)
    assert problem.value.code == "source_deleted"
    check_report(account(), repository, rebuilt)


def test_a_camera_of_the_period_before_that_was_taken_away(repository, tmp_path) -> None:
    from lumen.auth.rbac import Permission, Role

    both = account(Role.REVIEWER, "cam01", "cam02", extra=[Permission.RUNS_READ])
    add(repository, tmp_path, "now", EIGHT, reviews=(R.PENDING,))
    add(repository, tmp_path, "then", EIGHT - timedelta(days=1), camera="cam02", reviews=(R.PENDING,))
    snapshot = report(repository, context=both)
    assert snapshot.cameras == ("cam01", "cam02")
    with pytest.raises(ReportRefused) as problem:
        check_report(account(Role.REVIEWER, "cam01", extra=[Permission.RUNS_READ]), repository, snapshot)
    assert problem.value.code == "camera_not_allowed"


def test_the_inbox_notices_it_too(repository, tmp_path) -> None:
    site = Site(repository)
    add(repository, tmp_path, "now", EIGHT, reviews=(R.PENDING,))
    add(repository, tmp_path, "then", EIGHT - timedelta(days=1), reviews=(R.PENDING,))
    site.schedules().create(site.plan("vic"))
    assert site.tick(DUE) == {"delivered": 1}
    entry, = site.inbox("vic").entries()
    assert site.inbox("vic").open(entry.report_id).before.counts.total == 1
    repository.purge(1, now=DAY + timedelta(days=1))
    with pytest.raises(ReportRefused) as problem:
        site.inbox("vic").open(entry.report_id)
    assert problem.value.code == "source_deleted"
    # It is gone from the inbox too, by this or by the next look of the worker.
    site.clock.at = DUE + timedelta(hours=2)
    site.worker().tick()
    assert not site.inbox("vic").entries()


# ---------- The same time twice ----------


def test_a_second_analysis_changes_no_number(repository, tmp_path) -> None:
    options = {"kind": PHONE, "config_hash": "a" * 64}
    add(repository, tmp_path, "kept", EIGHT, reviews=(R.CONFIRMED,) * 2, rule_coverage=judged(90, 100), **options)
    alone = report(repository)
    for number in range(3):
        add(repository, tmp_path, f"again{number}", EIGHT, rule_coverage=judged(0, 1000), reviews=(R.PENDING,), **options)
    both = report(repository)
    for name in ("totals", "types", "by_camera", "by_place", "rows", "before"):
        assert getattr(both, name) == getattr(alone, name), name
    assert both.section("rules") == alone.section("rules") and both.types[0].judged_share == 0.9
    assert [(item.code, item.recordings, item.observations) for item in both.exclusions] == [("analyzed_twice", 3, 3)]


def test_a_recording_that_counts_in_part(repository, tmp_path) -> None:
    options = {"kind": PHONE, "config_hash": "a" * 64}
    add(repository, tmp_path, "kept", EIGHT, reviews=(R.CONFIRMED,), rule_coverage=judged(90, 100), **options)
    # Half of this hour is new. Nobody noted in which half the rule could judge nothing.
    add(repository, tmp_path, "half", EIGHT + timedelta(minutes=30), rule_coverage=judged(50, 100), **options)
    snapshot = report(repository)
    line, = snapshot.types
    assert (line.watched_hours, line.judged_share) == (1.5, None) and snapshot.totals.recordings == 2
    for language in ("en", "ar"):
        shown = next(row for row in next(table for table in arrange(snapshot, language).tables if table.key == "by_type").rows)
        assert shown[-1].text() == "–"
        sheet = next(sheet for sheet in openpyxl.load_workbook(BytesIO(make_xlsx(snapshot, language))).worksheets
                     if any(cell.value == word("judged_share", language) for row in sheet.iter_rows() for cell in row))
        cells = [[cell.value for cell in row] for row in sheet.iter_rows()]
        assert not any(isinstance(value, float) and 0.5 < value < 1 for row in cells for value in row)
    assert "90.0%" not in pdf_text(make_pdf(snapshot, "en"))


def test_a_recording_over_midnight(repository, tmp_path) -> None:
    midnight = DAY + timedelta(days=1)
    add(repository, tmp_path, "night", midnight - timedelta(minutes=30), kind=PHONE, rule_coverage=judged(500, 1000), config_hash="a" * 64)
    # Half of its hour belongs to each day, and nobody knows which half of its chances.
    assert [item.judged_share for item in report(repository).types] == [None]
    # In a whole day of recordings, one of them moves the share so little that it can be told.
    for hour in range(20):
        add(repository, tmp_path, f"r{hour}", DAY + timedelta(hours=hour), kind=PHONE, rule_coverage=judged(97_000, 100_000),
            config_hash="a" * 64)
    assert report(repository).types[0].judged_share == 0.97


@pytest.mark.parametrize(("judged_now", "possible", "unsure", "expected"), [
    (90, 100, [], 0.9), (0, 0, [], None), (0, 100, [], 0.0),
    # A rule that could always judge could do so in every part, and one that never could, too.
    (100, 100, [(50, 50)], 1.0), (0, 0, [(50, 50)], 1.0), (0, 0, [(0, 50)], 0.0), (0, 100, [(0, 50)], 0.0),
    (90, 100, [(50, 100)], None), (0, 0, [(25, 50)], None), (9_700, 10_000, [(9, 10)], 0.97), (100, 100, [(0, 50)], None),
])
def test_a_share_is_told_only_if_the_unknown_part_cannot_change_it(judged_now, possible, unsure, expected) -> None:
    assert _judged_share(judged_now, possible, unsure) == expected


def test_the_share_that_is_told_is_never_far_off() -> None:
    """Try every way the chances can lie in the part that counts."""
    import random

    chance, told = random.Random(5), 0
    for _ in range(400):
        possible = chance.randrange(0, 4000)
        base = chance.randrange(0, possible + 1)
        whole = chance.randrange(0, 40)
        good = chance.randrange(0, whole + 1)
        share = _judged_share(base, possible, [(good, whole)])
        if share is None:
            continue
        told += 1
        for inside_good in range(good + 1):
            for inside_bad in range(whole - good + 1):
                if possible + inside_good + inside_bad:
                    true = (base + inside_good) / (possible + inside_good + inside_bad)
                    assert abs(true - share) <= 0.0051
    assert told > 100
