# KAI Human Intelligence Engine — Project Instructions

## Project identity

KAI Human Intelligence Engine (KHIE) is a modular computer-vision operations platform for industrial environments. The current deliverable is **Phase 1: Human Perception MVP**. The immediate development milestone is **M1 — Foundation**.

## Team role and boundaries

The project owner is **Member 4 — Integration, Events & Dashboard**. Responsibilities include:

- Defining API contracts with upstream team members.
- Integrating outputs from the camera/data, detection/tracking, and pose/activity workstreams.
- Configurable zone and workstation profiles.
- Rule-based event generation and event metadata.
- Streamlit dashboard implementation.
- FastAPI services and persistence in later milestones.
- Integration testing and final system verification.

Do not modify, replace, or invent the implementation of another team member's computer-vision modules. Do not invent API endpoints. Agree on contracts before integration.

## Approved technology decisions

- Language: Python.
- Frontend: Streamlit.
- Visualization: Plotly where it adds value.
- Data manipulation: Pandas where it adds value.
- Tests: Pytest; use Streamlit AppTest when appropriate and available.
- Backend: FastAPI in a later milestone, not M1.
- Database: PostgreSQL in a later milestone, not M1.
- Evidence/media storage: object storage in a later milestone, not M1.
- Initial API communication: REST.
- Initial live-update strategy: polling; consider SSE/WebSocket only after a concrete need is established.
- Initial development data: clearly labeled deterministic Mock Data.

Do not add a dependency unless a concrete requirement justifies it. Prefer the smallest understandable solution over speculative infrastructure or unnecessary abstractions.

## M1 boundaries

M1 establishes the Python environment, dependencies, project structure, design foundation, reusable UI components, navigation for the eight approved pages, a functional Overview using clearly labeled Mock Data, basic tests, and documentation.

Do not implement FastAPI, PostgreSQL, object storage, camera ingestion, the event engine, or real CV integration during the Skills/Environment setup. Do not create dashboard pages until the M1 implementation task explicitly starts.

The approved eight-page dashboard sitemap is:

1. Overview
2. Live Monitoring
3. Detection & Tracking
4. Events & Review
5. Zones & Workstations
6. Analytics & Reports
7. System Health
8. Settings & Access

Use callable-based Streamlit navigation (`st.Page` and `st.navigation`) when implementing the multipage app. Avoid a second top-level auto-discovered `pages/` directory when using this navigation approach.

## Design direction

The visual direction is **Dark Industrial**. Use these approved tokens consistently:

| Token | Value |
|---|---|
| Main background | `#070B12` |
| Surface | `#0E1520` |
| Elevated surface | `#121B28` |
| Border | `#1E2A3A` |
| Primary text | `#E6EDF7` |
| Muted text | `#7C8CA3` |
| Cyan accent | `#22D3EE` |
| Blue accent | `#3B82F6` |
| Success | `#34D399` |
| Warning | `#FBBF24` |
| Critical | `#F87171` |

Prioritize readable information hierarchy, consistent spacing, meaningful labels, accessible contrast, reusable components, and responsive layouts where Streamlit supports them. Avoid generic demo aesthetics and unnecessary decorative UI.

## Data, safety, and interpretation rules

- Label all mock/simulated data clearly and visibly. Never present it as a real camera observation, factory measurement, or connected service.
- Never infer a worker's intent from video.
- Never create automatic employee productivity scores.
- Do not implement face recognition as a Phase 1 dependency.
- A Track ID is temporary and camera/session-scoped; it is not an Employee ID or verified identity.
- Standing still is not proof of inactivity.
- An event candidate is not a confirmed violation. Human review remains central.
- Preserve evidence, confidence, timestamp, camera reference, and triggering rule wherever available.
- Use only authorized footage and appropriately permissioned data. Avoid exposing personal information in logs, screenshots, or reports.
- Distinguish implemented capabilities from placeholders and future plans.

## Engineering workflow

For each task:

1. Inspect the relevant files and current behavior before editing.
2. State the smallest implementation plan and acceptance criteria.
3. Make focused changes within the project directory.
4. Explain important design or architecture decisions.
5. Add or update tests for changed behavior.
6. Run the relevant tests and report their actual output.
7. Report changed files, verified outcomes, and known limitations.

Do not claim that a feature works merely because code was generated. Do not move to the next milestone until the current milestone's acceptance criteria are verified.

## Project layout

Use the approved modular structure as it becomes necessary:

- `app.py`
- `.streamlit/config.toml`
- `kai_dashboard/config/`
- `kai_dashboard/components/`
- `kai_dashboard/pages/`
- `kai_dashboard/services/`
- `kai_dashboard/data/`
- `kai_dashboard/utils/`
- `tests/`

This is the target structure, not a claim that all directories already exist. Create files only when they are needed by the active milestone.

## Environment and repository rules

- Use the project-local `.venv` for Python and package operations.
- Never use `sudo pip` or install project dependencies system-wide.
- Keep direct dependencies in `requirements.txt` and pin versions that were actually installed and verified.
- Keep secrets out of source control. Use Streamlit secrets/environment variables only when a real integration requires them.
- Do not initialize Git, change remotes, or perform Git operations unless explicitly requested.
- Do not modify files outside `~/projects/KAI-Project` unless explicitly authorized.
