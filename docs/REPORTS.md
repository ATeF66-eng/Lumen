# Reports

A report counts the observations of a shift, a day, a week, a month, or any other period, from every recording an account
may see. It is on **Analytics & Reports**, in the panel "Reports", and can be saved as PDF or Excel, in English or Arabic.
The older Markdown and CSV downloads and the training exports are unchanged.

## Settings

```
LUMEN_SITE_TIMEZONE=Africa/Cairo
LUMEN_SITE_WEEK_STARTS=saturday
LUMEN_SITE_SHIFTS={"Morning": "06:00-14:00", "Evening": "14:00-22:00", "Night": "22:00-06:00"}
```

Without them the clock is UTC, weeks start on Monday, and a shift is chosen by its hours. Restart Lumen after a change.

## Periods

- A period has a start and an end. The start belongs to it and the end does not, so no moment is in two days.
- It is chosen on the clock of the site and turned into UTC. A shift like 22:00-06:00 ends on the next day.
- When the clock changes, a day has 23 or 25 hours, and the report says so. A time that is skipped moves forward, and a time
  that comes twice means the first one.
- The period before has the same shape: the same shift a day earlier, or the month before.

## What is counted

| Number | Meaning |
|---|---|
| Observations | Began inside the period, also when they lasted longer. Candidates for review, not proven violations. |
| Confirmed, dismissed, waiting, uncertain | The newest decision until "Data until". A later correction is in later reports. |
| Review precision | confirmed / (confirmed + dismissed). A dismissal is not always a mistake of the model. |
| Decided | (confirmed + dismissed) / all |
| Decisions made in this period | About observations of any day. This is the only number that uses the time of the review. |
| Hours of the period | Real hours at the site until "Data until" |
| Recorded camera-hours | All cameras together. Overlapping recordings of one camera count once. |
| Rule watched, hours | Recorded time in which the rule was ready. 0 means nobody watched, not that nothing happened. |
| Rule could judge | Judged opportunities / opportunities where the rule applied |

**One moment decides about everything.** An analysis that ended after "Data until" was still running then. Its hours, its
observations, and decisions about them are left out together, and it is listed as not finished.

**A recording that counts only in part**, because it crosses midnight or overlaps another one: nobody noted when in it a rule could
judge. "Rule could judge" is shown if that cannot change it by more than half a point, and otherwise as "–".

A share without anything below the line is shown as "–", never as 0 or 100%.

Left out, with the reason and the number in the report: tests, demonstrations, and recordings of unknown origin; analyses that
did not finish; recordings without a known real time; and the second analysis of the same time of one camera. The analysis
people decided more about is kept, then the newer one. One whose whole time was counted already changes no number at all. Visitor trials and shadow evaluations are never stored as recordings,
so they cannot appear.

Camera availability, people in the picture, model quality, drift, and rule releases come from their own parts of Lumen
through `authorized_*_reader` and `release_of_run`. A part that is missing, off, or not allowed for the account says so.

Never in a report: a PPE compliance rate (nobody checks independently who wore what), corrective actions (Lumen does not
record them), names of workers, notes of reviewers, and pictures.

## Who

Reading a report needs `runs:read` and `events:read`. Cameras are limited in the database query, before anything is counted.
The account, its cameras, and whether the observations still exist are checked again when a report is shown and when a file is
saved. If one of these fails, the report is removed from the page.

All observations behind the numbers are looked up: of both periods, of the decisions, and those that are not listed. So a report
ends when the retention deletes the period before, although the period itself is still there. Make it again then; it says that
there is nothing to compare with. Reports made before 2026-12-27 lack some observation IDs. For their comparisons
and unlisted rows, Lumen checks the totals again at the original cutoff. If a retention purge could have removed
a source from that period, make a new report even if replacement observations give exactly the same totals.

A report lives in the memory of the browser session until it is replaced or the session ends. Files are made at the click.
Lumen keeps no copy.

## For other parts of Lumen

```python
from lumen.dashboard.reports import ReportRequest, check_report, make_report
from lumen.reporting.export import export
from lumen.reporting.period import daily

snapshot = make_report(context, repository, ReportRequest(period=daily(day, "Africa/Cairo"), cameras=("cam01",)), cutoff=moment)
snapshot.totals.counts.precision   # 0.75, or None
snapshot.digest                    # the same request, cutoff, and data give the same digest
check_report(context, repository, snapshot)   # raises ReportRefused(code) before it is shown, saved, or sent
data = export(snapshot, "pdf", "ar")          # bytes of the file, nothing is written
```

`EventFilter` got half-open time limits, and `Repository` got `run_page`, `decided_again`, and `count_existing`. No table
changed.

## Limits

- An Excel file lists at most 20,000 observations. The numbers always count all, and the report says how many are not listed.
- People in the picture is left out for a camera with more than 60 recordings in the period, because it reads every picture.
- The PDF has no single observations. They are in the Excel file.
- The PDF uses the font Cairo (SIL Open Font License, in `reporting/fonts/OFL.txt`). A sign the font does not have, for
  example Chinese, is printed as "¤". Excel shows it.
- Whole counts of the period before are only comparable if both periods are over. Compare the rate per camera-hour otherwise.

## Going back

Remove `render_report_panel()` from `app_pages/analytics_reports.py`. Nothing is stored, so nothing has to be cleaned.
