# Project status

Phase 1 (Human Perception MVP) — milestone **M1.4 (Mock Data and Review Workflow)**.

Last updated: 2026-11-30

Git baseline before this finalization: `ecae329`.

## Automated verification (this run)

These results come from commands executed in this repository on 2026-11-30:

| Command | Actual result |
|---|---|
| `.venv/bin/python -m pytest -q` | `222 passed in 8.26s` |
| `.venv/bin/python -m compileall -q kai_dashboard app.py` | exit `0` (no errors) |
| `.venv/bin/python -m pip check` | `No broken requirements found.` |

Automated tests are listed first because they are reproducible from the
repository. They do not replace browser QA.

## Manual QA (user-reported)

Source: **project owner's manual browser QA** of the running Streamlit
dashboard. These results were reported by the user and were **not re-run** in
this automated session.

- Events & Review page loads correctly.
- Mock Data and safety notices are visible.
- Candidate selection displays the correct candidate details.
- Empty-selection state displays the appropriate messages.
- Review form requires Reviewer Name and Rationale.
- Confirm workflow works.
- Dismiss workflow works.
- Recorded Decisions displays reviewer and decision information.
- Overview KPI values updated after the review workflow.
- CSV export was previously tested successfully (the export itself was not
  re-run during this automated session).

## Implemented

- Design foundation (Dark Industrial tokens) and reusable components.
- Callable-based navigation (`st.Page` / `st.navigation`) over the eight-page
  sitemap.
- Deterministic Mock Data layer: 5 cameras, 4 zones, 10 event candidates.
- Repository interface (`DashboardRepository`) plus an in-memory
  implementation (`InMemoryMockRepository`).
- Session-scoped repository in `st.session_state` (survives reruns in one
  browser session).
- Overview page with labeled Mock Data KPIs and recent candidates.
- Working Events & Review page: candidate queue, detail panel, empty-selection
  state, validated decision form (reviewer name + rationale required), confirm
  and dismiss decisions, and a recorded-decisions table.
- Candidate frame carries source label and decision columns, which feed the
  Streamlit dataframe CSV export.
- Automated tests covering the Overview and Events & Review workflow via
  production page composition, including validation, confirm/dismiss, and
  session-only reset behavior.

Six pages remain shells: Live Monitoring, Detection & Tracking, Zones &
Workstations, Analytics & Reports, System Health, Settings & Access.

## Remaining limitations

- The current data repository is **in-memory**.
- **No persistent database is connected** (no PostgreSQL or other store).
- **No live cameras or upstream services are connected.**
- **Evidence storage is not connected.**
- **CV integration is not implemented yet** (camera ingestion, detection,
  tracking, pose, and activity analysis).
- **User-reported QA does not prove persistence across a fresh application
  session.** Recorded decisions live in `st.session_state`; a new session
  reseeds the deterministic Mock Data. Automated tests assert this reset.
- Page titles remain a proposal pending product-owner confirmation.
- No FastAPI service, PostgreSQL, or object storage exists yet.

## Product rules

- No automatic productivity score.
- No face recognition.
- No worker-intent inference from video.
- Track IDs are temporary and camera/session-scoped, not an Employee ID.
- A candidate is never a confirmed violation.
- No decision without a named reviewer and a rationale.
- All sample data is labeled Mock Data.

## Open items

- Landing page reconnaissance is complete; implementation is not started.
- Confirm the proposed page titles.
- Choose and confirm the next milestone.
- Plan persistence, FastAPI, PostgreSQL, object storage, and CV integration for
  later milestones.
- Obtain legal review before any pilot with real cameras.
