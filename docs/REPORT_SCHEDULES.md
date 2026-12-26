# Scheduled reports

Makes the [reports](REPORTS.md) of a shift, day, week, or month by itself and puts them into personal inboxes on
**Scheduled Reports**. Off by default:

```
LUMEN_REPORT_SCHEDULES=true
```

## The worker

Reports are made by one command outside the dashboard, which must keep running:

```
lumen report-worker
```

It looks every 60 seconds (`--every`). `lumen report-worker --once` does one round and ends, for a task planner of your own.
Lumen registers no Windows task. Stopping it at any moment is safe, and so is running two.

```
lumen report-worker --dry-run --at 2026-11-03T02:00
```

shows what would happen at another time (UTC, or with an offset). It works on a copy, sends nothing, and keeps nothing.

## Times

- A report is made when its period has ended and the time for reviews has passed (2 hours if not changed). It knows every
  decision until then, and nothing later, so it equals a report made by hand with that "Data until".
- An analysis that finishes after that moment is not in it. Give more time if videos are uploaded late.
- Periods follow the clock of the site, as in [Reports](REPORTS.md#periods). A month is a calendar month, so there is no
  problem with the 31st. A night with a changed clock has 7 or 9 hours.
- After a break of the worker, the newest reports are made (1 to 7, chosen for each schedule). Older ones are noted as
  "Missed", at most 40.
- What becomes due during a pause is not made afterwards. Other times count from the moment of the change.

The page shows the next three reports, with their exact period, before anything is saved.

## Who

| | |
|---|---|
| Plan reports for oneself | `reports:schedule` (new; engineers and administrators) |
| Choose other people, or a chat for notices | also `users:read` (administrators) |
| Get and read reports | `runs:read` and `events:read`, also Reviewers with their own cameras |

Everybody gets an own report. It covers the cameras that the schedule, the person who saved it last, and the reader all may
see. Rights and cameras are read from the accounts again when a job starts, right before the report enters the inbox, when it
is opened, and when a file is saved. A report that may not be read any more is deleted.

While schedules are on, Reviewers have "Scheduled Reports" in their menu. Otherwise their menu is unchanged.

## Notices

A notice only says that a report is ready. It has no name, number, or address. It is off until an administrator allows a chat:

```
LUMEN_REPORT_NOTICE_CHATS={"Safety team": -1001234567890}
```

and somebody chooses it for a schedule. The chat for alerts is never used. The bot is the one of `LUMEN_TELEGRAM_BOT_TOKEN`.
Lumen has no e-mail settings, so there are no notices by e-mail.

## What can go wrong

| State | Meaning |
|---|---|
| Waiting | Tried again after 1, 5, 15, and 60 minutes, five times in all |
| Failed | Not possible now, for example because a right is gone. "Try again" starts it over and checks everything again. |
| Not known | Telegram did not answer, or the worker stopped while sending. The notice may have arrived, so it is not sent again. |
| Missed, Cancelled | Not made, with the reason |

A report enters an inbox once: its schedule, revision, period, and reader make one name that can exist only once. A notice is
sent at most once if the answer is lost. If Telegram reports an error of its own, it is sent again and could in rare cases
arrive twice.

## What is kept

Everything is in `outputs/report-schedules/jobs.db`: schedules, jobs (times, state, attempts, a short reason), and the
reports. Reports disappear after 1 to 90 days (14 if not changed), when their reader may not have them any more, or, within
about an hour, when their observations were purged. Until then opening one already fails. Jobs are kept for 90 days. PDF and
Excel files are made at the click and never stored. Who planned or changed something is in the audit log.

## For other parts of Lumen

```python
schedules = authorized_report_schedules(context, auth, settings)
schedules.preview(plan)                    # the next three (period, due)
schedules.create(plan)                     # also change, set_status, jobs, retry
authorized_report_inbox(context, repository, settings).open(report_id)   # a ReportSnapshot, or ReportRefused
Worker(repository, auth, settings, transport=..., clock=...).tick()      # one round
```

Shared parts: permission `reports:schedule`, `AuthService.account_context(user_id)` (the rights of an active account of this
moment, without a session), and two settings. No table of the main database changed.

## Going back

Stop the worker and remove `LUMEN_REPORT_SCHEDULES`. Nothing is made any more, and inboxes can still be read. To remove
everything, also delete `outputs/report-schedules/`.
